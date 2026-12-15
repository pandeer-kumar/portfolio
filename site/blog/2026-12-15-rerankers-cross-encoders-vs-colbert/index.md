---
title: "Rerankers: cross-encoders vs late interaction (ColBERT), and the latency and recall trade-off of each"
hook: "Re-ranking BM25's top 1,000 on MS MARCO, a BERT cross-encoder took 10.7 seconds per query; ColBERT took 61 milliseconds for nearly the same MRR@10. Why reading the query and document together is accurate and slow, why late interaction is the compromise, and how to stack them."
domain: "Retrieval and knowledge"
format: deep-dive
tags: [reranking, cross-encoders, colbert, retrieval, rag]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

Most retrieval systems that work well have two stages. A fast first stage, keyword search like BM25 or a vector index, pulls a few hundred or thousand candidates out of millions of documents. A slower, more accurate second stage, the reranker, reorders those candidates so the best ones come first. In a RAG system, only the top handful reach the language model, so the reranker decides what the model sees.

There are two main families of neural reranker. A cross-encoder reads the query and a candidate document together through one transformer and outputs a relevance score. It is the most accurate option and the most expensive, because every query–document pair needs its own full forward pass. Late interaction, introduced by ColBERT, encodes the query and the document separately into one vector per token and scores them with a cheap matching step. Documents can be encoded ahead of time, so at query time only the query is run through the model.

This article explains how each works, uses the ColBERT paper's measurements on MS MARCO to show what the difference costs, demonstrates with a small simulation why token-level matching holds up where single-vector retrieval does not, works through the storage that late interaction needs, and ends with how to combine them in a pipeline.

```mermaid
flowchart LR
    Q["Query"] -->|"BM25 or vector index"| C["Top 1,000 candidates"]
    C -->|"late interaction, cheap per doc"| L["Top 100"]
    L -->|"cross-encoder, expensive per pair"| X["Top 10"]
    X -->|"into the prompt"| M["LLM"]
```

*A typical cascade: each stage is more accurate and more expensive per document than the one before, and sees fewer documents.*

## Part 1: Three ways to score a query against a document

### Bi-encoders: one vector each

A bi-encoder, the model behind most vector search, encodes the query into one vector and each document into one vector, and scores relevance as their similarity. Document vectors are computed once at indexing time. At query time, the system encodes the query and searches an index of document vectors for the nearest ones. This is fast enough for first-stage retrieval over millions of documents.

The cost is expressiveness. Everything about a document, every topic and detail, is compressed into a single vector before the query is known. The model must decide in advance what to keep.

### Cross-encoders: read them together

A cross-encoder concatenates the query and the document and feeds the pair through a transformer, which outputs a relevance score. Every token of the query can attend to every token of the document in every layer. This is the most expressive arrangement possible: the model can notice that a specific phrase in the document answers a specific part of the query, or that a negation in the document reverses an apparent match.

Nogueira and Cho's 2019 paper, a simple re-implementation of BERT for passage re-ranking, showed what this was worth. It reached the top of the MS MARCO passage retrieval leaderboard, improving on the previous state of the art by 27% relative in MRR@10.

The price is that nothing can be precomputed. The document representation depends on the query, so for every query, each candidate needs a full forward pass of the model over query plus document.

### Late interaction: encode separately, match per token

ColBERT (Khattab and Zaharia, 2020) sits between them. It encodes the query and the document separately with BERT, but keeps one vector per token rather than pooling into one. Relevance is computed with an operator the paper calls MaxSim: each query token vector is compared with all document token vectors, its maximum similarity is taken, and these maxima are summed over the query tokens.

Because the document is encoded without seeing the query, its token vectors can be computed and stored at indexing time. At query time, the model encodes only the short query, and the interaction is a set of dot products and maximums, cheap compared with a transformer pass. Because the matching is per token, a document does not have to summarize itself into one vector; each query term can find its own best match anywhere in it.

```mermaid
flowchart TD
    subgraph BI["Bi-encoder"]
    Q1["Query to 1 vector"] -->|"dot product"| S1["Score"]
    D1["Doc to 1 vector, precomputed"] -->|"dot product"| S1
    end
    subgraph LI["Late interaction"]
    Q2["Query to 1 vector per token"] -->|"MaxSim per query token, sum"| S2["Score"]
    D2["Doc to 1 vector per token, precomputed"] -->|"MaxSim"| S2
    end
    subgraph CE["Cross-encoder"]
    P["Query and doc together through the model"] -->|"full attention"| S3["Score"]
    end
```

*Where the interaction happens: after pooling for bi-encoders, after encoding but per token for late interaction, and inside every layer for cross-encoders.*

> **What to remember:** A bi-encoder compresses each document to one precomputed vector; a cross-encoder reads query and document together, the most accurate and least cacheable option; late interaction keeps one precomputed vector per document token and scores with MaxSim, a sum over query tokens of each one's best match.

## Part 2: What the difference costs

### The ColBERT paper's measurements

The ColBERT paper measured each approach re-ranking the official BM25 top 1,000 on MS MARCO, on a single Tesla V100 GPU. MRR@10 measures how high the first relevant passage appears in the top ten; higher is better.

| Re-ranker (over BM25 top 1,000) | MRR@10 (dev) | Re-ranking latency | FLOPs per query |
|---|---|---|---|
| BM25 alone (official) | 16.7 | – | – |
| BERT-base cross-encoder | 34.7 | 10,700 ms | 97T |
| BERT-base cross-encoder (authors' training) | 36.0 | 10,700 ms | 97T |
| BERT-large cross-encoder | 36.5 | 32,900 ms | 340T |
| ColBERT (over BERT-base) | 34.9 | 61 ms | 7B |

ColBERT matched the BERT-base cross-encoder from the original paper and came within about one MRR@10 point of the authors' better-trained BERT-base, at about 1/175th of the latency and roughly 13,900 times fewer FLOPs. BERT-large improved MRR@10 by 0.5 points over the better BERT-base and cost three times as much again.

These are 2020 measurements on 2020 hardware and software. Modern cross-encoders are often much smaller than BERT-base, and batching and lower precision make them far faster. The ratio between the approaches is the durable part: a cross-encoder does work proportional to the number of candidates times their length in a full transformer, while late interaction does a transformer pass only on the query.

### What fits in a latency budget

Scaling the paper's measurements linearly in the number of candidates gives a feel for what a budget allows on that hardware:

```text
 candidates  cross-encoder   ColBERT
         10         107 ms    0.6 ms
         50         535 ms    3.0 ms
        100       1,070 ms    6.1 ms
       1000      10,700 ms   61.0 ms
```

On this hardware, a 100 ms budget allows a BERT-base cross-encoder to re-rank about 10 candidates, and ColBERT to re-rank well over 1,000. Faster hardware and smaller models shift both columns down by similar factors; the order of magnitude between them stays. The practical consequence is that a cross-encoder can only see a short list, so its quality is capped by what the stage before it puts on the list.

### Why the cross-encoder cannot be cached

The cross-encoder's cost is structural. Its representation of a document depends on the query, so there is nothing to compute in advance. Two queries that retrieve the same document need two forward passes over it. Late interaction moves the document's share of the work to indexing time, which is why its query-time cost is dominated by encoding a short query and a number of cheap vector operations.

> **What to remember:** On MS MARCO, re-ranking BM25's top 1,000, a BERT-base cross-encoder reached 34.7–36.0 MRR@10 in 10.7 seconds; ColBERT reached 34.9 in 61 ms with about 13,900 times fewer FLOPs. A cross-encoder's cost is per pair and cannot be precomputed, so in practice it re-ranks short lists.

## Part 3: Why token-level matching holds up

### Recall is a first-stage problem too

A reranker can only reorder what it is given. If the relevant document is not among the candidates, no reranker can recover it. ColBERT's design allows something a cross-encoder does not: because MaxSim is built from vector similarities, it can use a vector index to retrieve directly from the full collection, not only re-rank another system's list.

The paper reports both uses. Re-ranking BM25's list caps recall at whatever BM25 found; end-to-end retrieval does not:

| Method | MRR@10 (dev) | Recall@50 | Recall@200 | Recall@1000 | Latency |
|---|---|---|---|---|---|
| BM25 (Anserini) | 18.7 | 59.2 | 73.8 | 85.7 | 62 ms |
| docTTTTTquery | 27.7 | 75.6 | 86.9 | 94.7 | 87 ms |
| ColBERT, re-ranking BM25 | 34.8 | 75.3 | 80.5 | 81.4 | – |
| ColBERT, end-to-end over 8.8M passages | 36.0 | 82.9 | 92.3 | 96.8 | 458 ms |

End-to-end, ColBERT found 96.8% of relevant passages in its top 1,000, against 85.7% for BM25, and its MRR@10 was higher than when re-ranking BM25's list, because some relevant passages were never in that list.

### A simulation of pooling against MaxSim

Why does token-level matching help? A single vector has to represent everything a document contains, and the more a document contains, the less any one thing contributes. The script tests this on synthetic embeddings. A query names two concepts. Five relevant documents contain both; sixty distractors contain one of them; the rest contain neither. Every document is padded with filler tokens drawn from 2,000 unrelated concepts, and the test varies how many tokens a document has. Each method ranks 200 documents, and the table reports how many of the five relevant documents reach the top five, averaged over 40 trials.

```python
maxsim = np.array([(q @ d.T).max(1).sum() for d in docs])            # per-token best match, summed
pooled_q = q.mean(0); pooled_q /= np.linalg.norm(pooled_q)
pooled = np.array([pooled_q @ (d.mean(0) / np.linalg.norm(d.mean(0))) for d in docs])  # one vector each
```

```text
 tokens per doc  MaxSim recall@5  pooled recall@5
              4             100%              99%
             16             100%              57%
             64             100%              31%
            256             100%              12%
```

With four tokens per document, pooling works: the two relevant concepts dominate the average. By 64 tokens, they are diluted to a small share of the pooled vector, and documents that match one concept plus noise compete with those that match both. MaxSim is unaffected by length, because each query token finds its best match wherever it is.

The simulation is deliberately clean: the concepts are random vectors, the relevant tokens are exact matches and the filler is unrelated. Real bi-encoders are trained to put what matters into their single vector, and do much better than naive pooling. The mechanism is still real: a single vector has a fixed capacity, and long or multi-topic documents strain it. This is one reason late interaction tends to hold up better out of domain, and why long documents are usually split into passages for single-vector retrieval.

```mermaid
flowchart LR
    D["Long document: many topics"] -->|"pool to one vector"| V["Topics averaged together"]
    V -->|"query topic is a small share"| W["Weak match"]
    D -->|"keep a vector per token"| T["Each topic intact"]
    T -->|"MaxSim finds the matching tokens"| S["Strong match"]
```

*Pooling dilutes any one topic as a document grows; per-token vectors keep each topic findable.*

> **What to remember:** A reranker cannot recover what the first stage missed. ColBERT can retrieve end-to-end, finding 96.8% of relevant MS MARCO passages in its top 1,000 against 85.7% for BM25. Per-token matching resists the dilution that a single vector suffers as documents grow longer and broader.

## Part 4: The storage cost of late interaction

### One vector per token adds up

Late interaction's precomputation is not free: it stores a vector for every token of every document. The script estimates index sizes for a collection the size of MS MARCO's 8.8 million passages, assuming 80 tokens per passage. The ColBERT vectors are 128-dimensional. The compressed variant uses ColBERTv2's default encoding: a 4-byte centroid identifier plus 2 bits per dimension for the residual, 36 bytes per token vector against 256 bytes at 16-bit precision.

```text
index for 8.8M passages                               size
single vector, 768 dims fp16                        13.5 GB
ColBERT, 128 dims per token fp16                   180.2 GB
ColBERT, 2 bits/dim residual + centroid             25.3 GB
cross-encoder (no index, raw text ~4 B/token)        2.8 GB
```

Uncompressed, the per-token index is more than ten times the size of a single-vector index. ColBERTv2 (Santhanam et al., 2022) addressed this directly. It notes that multi-vector representations inflate the space footprint by an order of magnitude, and introduces residual compression: each token vector is stored as a pointer to a nearby centroid plus a coarsely quantized difference. The paper reports 6 to 10 times smaller indexes, while also improving quality through a denoised training strategy. The original ColBERT paper had already reported indexing MS MARCO's roughly 9 million passages in about three hours on a single server with four GPUs, with a footprint as small as a few tens of gigabytes.

### Making search fast at scale

Storage is one problem; scanning many token vectors at query time is another. PLAID (Santhanam et al., 2022) is a search engine for ColBERTv2 that treats each passage first as a lightweight bag of centroids, using those centroids to eliminate low-scoring passages before doing full late interaction on the survivors. It reports latency reductions of up to 7 times on a GPU and 45 times on a CPU against vanilla ColBERTv2 without hurting quality, reaching tens of milliseconds on a GPU and tens to a few hundred milliseconds on a CPU even at 140 million passages.

```mermaid
flowchart TD
    Q["Query token vectors"] -->|"nearest centroids"| C["Candidate passages by centroid"]
    C -->|"centroid interaction, cheap"| P["Pruned shortlist"]
    P -->|"decompress residuals"| F["Full token vectors"]
    F -->|"exact MaxSim"| R["Final ranking"]
```

*PLAID's idea: score passages roughly from their centroids first, and spend full late interaction only on the passages that survive.*

> **What to remember:** Per-token vectors made an uncompressed late-interaction index more than ten times larger than a single-vector one in the estimate. ColBERTv2's residual compression cut footprints 6–10 times; PLAID's centroid pruning cut search latency up to 7 times on GPU and 45 times on CPU, to tens of milliseconds at 140 million passages.

## Part 5: Choosing and combining

### When to use which

The choice follows from where each spends its cost.

- **Cross-encoder** when the candidate list is short, accuracy at the top matters most, and the latency of a forward pass per candidate is affordable: the last stage before an LLM sees the context, or the final ordering of a search results page. It needs no index, so it can be added to any existing retrieval without re-indexing.
- **Late interaction** when there are many candidates to score, when you want to retrieve end-to-end with token-level precision, or when documents are long or cover several topics. It needs an index built with the model, which costs storage and a re-index whenever the model changes.
- **Bi-encoder** for first-stage retrieval at the largest scale and lowest cost, accepting the single-vector compression.

### Stacking them

They are not alternatives so much as stages. A common cascade retrieves a few hundred or thousand candidates with a bi-encoder, BM25 or both; re-ranks them with late interaction to a shortlist of tens; and re-ranks the shortlist with a cross-encoder. Each stage is more accurate per document and sees fewer documents. The cross-encoder's quality ceiling is set by the shortlist, so the stage before it should optimize recall at the shortlist's size, not precision at the top.

### Tuning the cut-offs

Two numbers control the cascade: how many candidates each stage passes on. Passing more raises the chance that relevant documents survive to the expensive stage and raises its cost linearly. A simple way to set them is to measure, on labelled queries, recall at each cut-off for each stage, and choose the smallest cut-off where recall stops improving meaningfully. For a RAG system, the final number is how many passages fit usefully in the prompt, and the question is whether those are the right ones.

### Measuring a reranker properly

Evaluate a reranker on the candidate lists it will actually receive, not on a fixed benchmark list from a different first stage, because its job is to fix the errors of the stage before it. Report quality at the cut-off that matters, such as recall@5 for a RAG prompt that takes five passages, and latency at the 95th percentile with realistic candidate counts and lengths, since cross-encoder cost grows with document length. And check behaviour out of domain: models fine-tuned on MS MARCO-style web passages may rank differently on code, legal text or support tickets.

```mermaid
flowchart LR
    F["First stage: BM25 and bi-encoder"] -->|"maximize recall at 200 to 1,000"| L["Late interaction"]
    L -->|"maximize recall at 20 to 50"| X["Cross-encoder"]
    X -->|"maximize precision at 5 to 10"| P["Prompt or results page"]
```

*Each stage is tuned for a different goal: early stages must not lose relevant documents, and only the last stage optimizes the order at the top.*

> **What to remember:** Use cross-encoders on short lists where top accuracy matters and no index is wanted; late interaction for many candidates, end-to-end retrieval and long documents; bi-encoders for cheap first-stage recall. Stack them, tune each stage's cut-off by measured recall, and evaluate rerankers on the lists they will actually receive.

## Part 6: Making each one work in practice

### Cross-encoders and long documents

Transformer cross-encoders have a maximum input length, 512 tokens for BERT-style models, and the query and document share it. A document longer than the remaining space is truncated, and anything relevant past the cut-off is invisible to the reranker. Two common remedies are to split documents into passages, score each passage with the query, and take the best passage score as the document's score; or to keep retrieval at the passage level throughout, so the reranker never sees a whole long document. Either way, the unit the reranker scores should be the unit that will be put in front of the user or the language model.

Length also drives cost. A cross-encoder's work grows with the combined length of query and document, so re-ranking 50 long passages costs much more than 50 short ones. Budgets should be set with realistic passage lengths, not benchmark averages.

### Batching and caching

Cross-encoder candidates for one query are independent, so they are scored as one batch on the accelerator; batching, not just a faster model, is most of what makes cross-encoders usable online. Results can be cached by the pair of query and document when the same queries recur, as with popular searches or repeated questions in a support system, but not across different queries. Late interaction's equivalent cache is the index itself.

### Scores are for ordering, not thresholds

A reranker's output orders candidates for one query. It is tempting to also use it as a filter, dropping passages below a score so the language model sees only relevant ones. That works only if scores mean the same thing across queries, which they often do not: a score that indicates a strong match for one query can be typical of weak matches for another. If a threshold is needed, calibrate it on labelled data from the actual workload and check it per query type, or use a fixed number of passages and let the language model ignore irrelevant ones.

### Distillation connects the two

The two families are not only alternatives; one can teach the other. ColBERTv2's "denoised supervision" is a combination of distillation from a cross-encoder and hard-negative mining. For each training query, it retrieves the top passages with the current index, scores each query–passage pair with a 22-million-parameter MiniLM cross-encoder, and trains ColBERTv2 to reproduce those scores, then refreshes the index and repeats once. The accurate but slow model labels data for the fast one.

The result on MS MARCO's dev set was an MRR@10 of 39.7 and recall@1000 of 98.4 for end-to-end ColBERTv2, against 36.0 and 96.8 for the original ColBERT. The improvement over ColBERT came largely from better supervision rather than a different architecture, and the paper's comparisons include single-vector models trained with distillation, which also gained substantially. Training method matters as much as the choice between bi-encoder, late interaction and cross-encoder.

### LLMs as rerankers

Using a large language model to judge or reorder candidates is a cross-encoder with a much bigger model: the query and the candidates are read together, nothing can be precomputed, and cost grows with the number and length of candidates. The same reasoning applies at larger scale. It belongs at the end of a cascade, on a short list, where its judgement is worth its latency, and its scores need the same calibration care before they are used as thresholds.

> **What to remember:** Score the unit you will show, and mind the 512-token limit of BERT-style cross-encoders; batch candidates, and cache only exact query–document pairs; calibrate before using scores as thresholds. Cross-encoders can train faster models: ColBERTv2's distillation from a MiniLM cross-encoder lifted MS MARCO MRR@10 from 36.0 to 39.7.

## Part 7: A worked decision

### The setting

Suppose a team runs a RAG assistant over two million passages of product documentation and support articles. The language model takes the top five passages. The retrieval stage has a budget of about 300 ms at the 95th percentile, and today it uses a single bi-encoder retrieving the top five directly. Users report answers that miss information the documentation does contain. The following reasoning applies the earlier parts; the specific budgets are illustrative.

### Step one: find which stage is failing

The first measurement is recall of the current bi-encoder at several cut-offs on a few hundred labelled questions: is the right passage in its top 5, top 50, top 200? If it is often in the top 200 but not the top 5, the first stage is finding it and ranking it poorly, which is a reranking problem. If it is often missing even from the top 200, no reranker will help, and the fix is in the first stage: adding BM25 alongside the bi-encoder, which catches exact terms like error codes and product names that embeddings blur, improving how passages are split, or switching to late-interaction retrieval.

### Step two: add a reranker sized to the budget

Suppose the right passage is usually in the top 100 but often below the top 5. A cross-encoder over 100 candidates is the most accurate option, and whether it fits depends on the model and hardware: in the ColBERT paper's 2020 setting, a BERT-base cross-encoder took about a second for 100 candidates, far over budget, while a small modern cross-encoder with batching on current hardware may fit. Measure it on realistic passage lengths. If it does not fit, insert a late-interaction stage: re-rank 100 to 200 candidates with ColBERT, which is cheap per candidate, and pass only the top 20 to the cross-encoder.

### Step three: check what changed

The evaluation is recall@5, because five passages reach the model, measured on the same labelled questions, with latency at the 95th percentile. A second check matters for RAG: whether the answers improve, measured by having reviewers or a judge model grade answers before and after. Better passages do not always produce better answers if the model already coped with the old ones, and the reranker's latency is only worth paying if the answers change.

### What the team learns either way

Each step isolates one stage, so whatever the outcome, the team learns where the loss was. The common mistake is to add a reranker first, see little change, and conclude that reranking does not help, when the relevant passages were never retrieved in the first place.

> **What to remember:** Measure first-stage recall at several cut-offs before adding a reranker. If the right passage is retrieved but ranked low, size a reranker to the latency budget, inserting late interaction before a cross-encoder if needed; if it is not retrieved at all, fix the first stage. Judge the change by recall at the number of passages the model receives, and by answer quality.

## Trade-offs and limitations

- **Cross-encoder latency grows with candidates and length.** It is linear in the number of candidates and grows with document length, so long documents or long candidate lists quickly exceed interactive budgets.
- **Late interaction needs a model-specific index.** Changing the encoder means re-indexing the collection, and the index is larger than a single-vector one even with compression.
- **Measured numbers are from 2020 hardware.** The ColBERT paper's latencies use BERT-base on a V100; absolute times are far lower today, though the ratio between approaches is structural.
- **MS MARCO is one domain.** Web passages and short queries do not represent every workload; quality differences between rerankers can shrink or grow on other data.
- **Simulation and storage estimates are illustrative.** The pooling simulation uses random concept vectors, and the index sizes assume 80 tokens per passage.
- **A reranker cannot fix recall.** Any relevant document missing from the candidate list stays missing; the first stage's recall bounds everything after it.

## Common misconceptions or mistakes

- **"A better reranker fixes retrieval."** It reorders candidates; if the relevant document was not retrieved, no reranker can surface it.
- **"Late interaction is just a bi-encoder."** It keeps a vector per token and matches per query token, which avoids compressing a document into one vector before the query is known.
- **"Cross-encoders can be cached like embeddings."** Their document representation depends on the query, so every query–document pair needs its own pass.
- **"ColBERT's index is too big to be practical."** Uncompressed it is large; residual compression made it 6–10 times smaller and PLAID made search fast at 140 million passages.
- **"Re-rank as many candidates as possible."** Cross-encoder cost is linear in the list size; tune the cut-off by measured recall instead.
- **"Benchmark MRR tells you how it will rank your documents."** Rerankers trained on web passages can behave differently on code, legal or support text; measure on your own queries.

## Sources

- Nogueira and Cho, "Passage Re-ranking with BERT" (2019): https://arxiv.org/abs/1901.04085
- Khattab and Zaharia, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT" (SIGIR 2020): https://arxiv.org/abs/2004.12832
- Santhanam, Khattab, Saad-Falcon, Potts and Zaharia, "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction" (2022): https://arxiv.org/abs/2112.01488
- Santhanam, Khattab, Potts and Zaharia, "PLAID: An Efficient Engine for Late Interaction Retrieval" (2022): https://arxiv.org/abs/2205.09707
