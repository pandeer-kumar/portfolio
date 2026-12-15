---
title: "Hybrid search: BM25 plus dense retrieval, and how reciprocal rank fusion and score normalization merge them"
hook: "Keyword search finds 'TS-999' and misses 'get my money back'; embeddings do the opposite. Building both from scratch on a small support corpus shows why combining them works, and why the way you merge the two lists matters as much as running both."
domain: "Retrieval and knowledge"
format: build
tags: [hybrid-search, bm25, dense-retrieval, rank-fusion, rag]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

Retrieval-augmented generation lives or dies on retrieval: if the right passage is not in the top results, the model cannot use it. The two standard retrievers fail in opposite ways. Lexical search, usually BM25, matches the words in the query, so it finds an exact error code or configuration key and misses a paraphrase. Dense retrieval compares embeddings, so it finds a paraphrase and can blur an exact identifier into its neighbours.

Hybrid search runs both and merges the results. It is now a default recommendation: Anthropic's contextual retrieval experiments, for example, reduced top-20 retrieval failures from 5.7% to 2.9% by combining embeddings with BM25, with chunk-level context added to both. The merge is the subtle part. The two retrievers produce scores on unrelated scales, and the common merge methods, reciprocal rank fusion (RRF) and normalized score combination, behave differently in ways that matter.

This article builds a hybrid retriever from scratch in about 120 lines of Python: BM25, a stand-in for a dense retriever, and four ways to fuse them, evaluated on a small labelled set of support-document queries. The corpus is tiny and the numbers are illustrative, but each failure mode it shows is one that appears in real systems.

```mermaid
flowchart LR
    Q["Query"] -->|"tokenize, match terms"| L["BM25: lexical scores"]
    Q -->|"embed, nearest neighbours"| D["Dense: similarity scores"]
    L -->|"top k list"| F["Fusion"]
    D -->|"top k list"| F
    F -->|"rank or normalize, then combine"| R["Merged ranking"]
    R -->|"optional"| X["Reranker on the top results"]
    X -->|"best few passages"| G["Language model prompt"]
```

*Hybrid retrieval runs two retrievers in parallel and merges their lists; a reranker, if used, works on the merged shortlist.*

## Part 1: The corpus and the test

A retrieval system needs a test before it needs a design. The build uses 25 short help-centre articles and 12 queries, each labelled with the one article that answers it.

### The documents

The documents cover a fictional file-sync product: error codes, billing, sign-in, file recovery, API limits and configuration keys. Some are deliberate distractors: three articles about neighbouring error codes (TS-990, TS-997 and TS-998 alongside TS-999), two configuration keys about webhook retries, and articles about pausing a subscription and about store credit that sit close to cancelling and refunds.

```text
d01  Error TS-999 means the license server rejected the activation token. Renew the token in the admin console.
d06  Refunds are issued to the original card within five business days after the return is approved.
d07  You can cancel a subscription at any time from the billing page; access continues until the period ends.
d12  Deleted files stay in the trash for thirty days and can be restored from there.
d20  Config key max_retry_backoff_ms sets the ceiling on webhook retry delay in milliseconds.
d22  Error TS-990 indicates the activation token has expired; sign in again to refresh it.
d25  Pausing a subscription keeps your files but stops billing for up to three months.
```

### The queries

Half the queries contain the exact terms of their answer, the kind a developer pastes from a log: "error TS-999", "TS-998 sync failure", "max_retry_backoff_ms", "HTTP 429 too many requests". The other half are how a customer would phrase it, sharing few or no words with the answer: "how do I get my money back", "stop paying for my plan", "recover a file I removed by accident", "go back to an older draft of my document".

That split is the reason hybrid search exists. A real query log has both kinds mixed, and a retriever tuned for one kind does badly on the other.

### The metrics

Two standard measures:

- **Recall@3**: the fraction of queries whose relevant document appears in the top three results. In RAG this is what matters most: a passage outside the retrieved set cannot help.
- **Mean reciprocal rank (MRR)**: the average of 1/rank of the relevant document. It rewards putting the answer first, not just in the top three.

With 12 queries, one query is 8 points of recall. The results below are useful for seeing mechanisms, not for choosing between methods; that needs hundreds of labelled queries from real traffic.

> **What to remember:** Build the test set first: real queries, each labelled with what should be retrieved, mixing exact-term and paraphrased queries. Recall@k measures whether the answer is retrieved at all; MRR measures how high.

## Part 2: BM25 from scratch

BM25 is the standard lexical ranking function, developed by Robertson and colleagues in the probabilistic relevance framework. It scores a document by the query terms it contains, weighting each by how rare the term is and how often it appears, with two corrections that make it work much better than plain term counting.

### The formula

For each query term *t* that appears in document *D*:

```text
score(D, Q) = Σ over t in Q   IDF(t) · tf(t, D) · (k1 + 1) / ( tf(t, D) + k1 · (1 − b + b · |D| / avgdl) )

IDF(t) = log( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )
```

The three parts each do one job:

- **IDF, inverse document frequency.** A term in few documents is informative; a term in every document is not. With *N* documents and *n(t)* containing the term, "TS-999", in one document, gets a large weight; "the" gets almost none.
- **Term frequency saturation, k1.** The second mention of a term is evidence; the twentieth adds little. The fraction rises with *tf* but levels off, approaching *k1* + 1. Robertson and Zaragoza's review gives 1.2 < *k1* < 2 as reasonably good in many settings.
- **Length normalization, b.** A long document contains more words by chance. The *b* term scales the saturation point by the document's length relative to the average, so long documents need more mentions for the same score. The same review suggests 0.5 < *b* < 0.8; 0.75 is a common default, and *b* = 0 turns length normalization off.

### The implementation

```python
# Hybrid search from scratch: BM25, a stand-in dense retriever, and three ways to fuse them.
import math, re, statistics
from collections import Counter

tok = lambda s: re.findall(r"[a-z0-9_]+(?:-[0-9]+)?", s.lower())

K1, B = 1.2, 0.75
doc_toks = {d: tok(t) for d, t in DOCS.items()}
N = len(DOCS); avgdl = sum(map(len, doc_toks.values())) / N
df = Counter(w for ts in doc_toks.values() for w in set(ts))
idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
def bm25(q):
    qs = tok(q); out = {}
    for d, ts in doc_toks.items():
        tf = Counter(ts); s = 0.0
        for w in qs:
            if w in tf:
                s += idf[w] * tf[w] * (K1 + 1) / (tf[w] + K1 * (1 - B + B * len(ts) / avgdl))
        out[d] = s
    return out
```

The tokenizer matters as much as the formula. This one lowercases, keeps underscores inside words so `max_retry_backoff_ms` stays one token, and keeps a hyphen followed by digits so `TS-999` stays one token instead of splitting into `ts` and `999`. A tokenizer that splits identifiers turns an exact match into a weak partial one. Production search engines add stemming, so "refunds" matches "refund", and per-field analyzers for things like code and product names.

### Where it succeeds and fails

```text
system                       recall@3    MRR   missed (relevant doc not in top 3)
BM25 only                         75%   0.62   how do I get my money back; stop paying for my plan; recover a file I removed by accident
```

BM25 gets every exact-term query: "TS-999" appears in one document, so its IDF is high and d01 ranks first, ahead of the neighbouring codes. It misses three paraphrases. "How do I get my money back" shares no meaningful word with "Refunds are issued to the original card". "Recover a file I removed by accident" shares only "file" with "Deleted files stay in the trash", and the tokenizer does not stem "files" to "file". For "stop paying for my plan", it ranks the audit log article first because both contain "for", a reminder that without a stop-word list, common words can produce spurious matches whose IDF is not quite zero.

These failures are well understood, and BM25 remains strong anyway. The BEIR benchmark (Thakur and colleagues, 2021) evaluated ten retrieval systems zero-shot on 18 datasets from different domains and found BM25 a robust baseline: dense retrievers were efficient but often underperformed it on datasets unlike those they were trained on.

```mermaid
flowchart TD
    Q["Query terms"] -->|"look up each term"| I["Inverted index"]
    I -->|"documents containing the term"| P["Candidate documents"]
    P -->|"rare terms weigh more"| W["IDF weight"]
    P -->|"repeated terms saturate"| T["TF with k1"]
    P -->|"long documents discounted"| N["Length norm with b"]
    W -->|"multiply and sum per term"| S["BM25 score"]
    T -->|"multiply and sum per term"| S
    N -->|"multiply and sum per term"| S
```

*BM25 only ever scores documents that contain a query term, which is why it is fast and exact, and why it cannot find a paraphrase.*

> **What to remember:** BM25 weights each matching term by rarity (IDF), with diminishing returns for repeats (k1) and a discount for long documents (b). It finds exact identifiers reliably and misses paraphrases; BEIR found it a robust zero-shot baseline that dense models often failed to beat out of domain.

## Part 3: Dense retrieval, and a stand-in for it

Dense retrieval embeds the query and each document as vectors with a neural encoder and ranks documents by vector similarity, usually cosine or dot product. Encoders such as DPR (Karpukhin and colleagues, 2020) are trained on question–passage pairs so that a question lands near the passages that answer it, even when they share no words.

### How dense retrievers learn, and why they generalize unevenly

DPR uses two encoders, one for questions and one for passages, trained so that a question's vector has a high dot product with the vector of a passage that answers it and a low one with other passages in the batch. Its authors showed this could be done with a relatively small number of question–passage pairs, and on open-domain question answering datasets their dense retriever beat a strong Lucene BM25 system by 9 to 19 points of top-20 passage retrieval accuracy.

That result and BEIR's are both true, and the difference between them is the important part. DPR was evaluated on the kind of data it was trained on: general-knowledge questions over Wikipedia. BEIR evaluated retrievers zero-shot on domains they had not seen, such as biomedical papers, financial questions and argument retrieval, where BM25 was the more robust choice. A dense retriever learns which words and phrasings count as similar from its training data. On a new domain, with its own vocabulary, product names and codes, those learned similarities may not apply, while BM25's rule that a rare matching term is evidence applies everywhere.

For a team choosing retrieval for its own documents, this means neither published result predicts its own numbers. An embedding model trained on web text may handle a consumer help centre well and an internal engineering wiki poorly. The only reliable guide is the team's own labelled queries, which is why the test set comes first.

### The stand-in

This build runs without downloading a model, so it uses a hand-built stand-in that has the two properties that matter for hybrid search:

```python
# Real embedding models map paraphrases close together but blur rare identifiers.
# This stand-in does both on purpose: synonyms share a concept, ordinary words stand for
# themselves, and identifier-like tokens (with digits or underscores) all collapse into one shared 'identifier' slot.
def embed(text):
    v = Counter()
    for w in tok(text):
        if w in STOP: continue
        if w in CONCEPTS: v[CONCEPTS[w]] += 1
        elif re.search(r"[0-9_]", w): v["identifier"] += 1
        else: v[w] += 1
    n = math.sqrt(sum(x * x for x in v.values())); return {k: x / n for k, x in v.items()}
```

A small table maps related words to shared concepts: "money", "back" and "refund" to one; "stop" and "cancel" to another; "removed", "deleted" and "trash" to a third. Every token containing a digit or underscore becomes the same "identifier" dimension, so the stand-in knows a query mentions some code but not which one. That is an exaggeration of real behaviour, but the direction is right. Embedding models tokenize rare strings like `TS-999` into sub-word pieces and learn little about any specific code, so nearby codes end up with similar vectors. Anthropic's contextual retrieval post gives exactly this example: for the query "Error code TS-999", an embedding model may find content about error codes in general and miss the exact match, while BM25 finds the specific string.

The stand-in is far better at synonyms than its size suggests, because its concept table was written with the test queries in view. A real embedding model is less perfect on paraphrases and less helpless on identifiers. Treat its scores as a caricature that makes the two failure modes visible.

### Results

```text
system                       recall@3    MRR   missed (relevant doc not in top 3)
BM25 only                         75%   0.62   how do I get my money back; stop paying for my plan; recover a file I removed by accident
dense only                        92%   0.84   error TS-999
```

The stand-in finds every paraphrase and fails the identifier query that BM25 got right: for "error TS-999" it sees "error" plus "some identifier", and the four error-code articles look nearly the same. d01 lands fifth, behind TS-990, TS-997 and TS-998.

The errors are complementary: each retriever's misses are queries the other gets right. That is the condition under which combining them helps. If both missed the same queries, fusion could not recover them.

> **What to remember:** Dense retrieval ranks by embedding similarity, so it handles paraphrases but blurs rare identifiers into their neighbours. Hybrid search pays off when the two retrievers' failures are complementary, as they are for paraphrases versus exact codes.

## Part 4: Four ways to merge two lists

With two ranked lists, the question is how to produce one. The obvious approach is wrong, and the two standard approaches differ in what they throw away.

### Adding raw scores: the scale problem

```text
score scales for the query 'error TS-999':
  BM25 top 4.36, median 0.00   dense top 0.50, median 0.00
```

BM25 scores are unbounded and depend on the query: more and rarer terms give larger scores. Cosine similarities lie between −1 and 1. Adding them lets BM25 dominate whenever it matches anything, and lets dense retrieval decide only when BM25 is silent. The result is in between and pleasing neither:

```text
raw scores added                  83%   0.77   stop paying for my plan; recover a file I removed by accident
```

### Reciprocal rank fusion

RRF, from Cormack, Clarke and Büttcher (2009), ignores scores and uses only ranks. Each document gets, from each list it appears in, 1/(*k* + rank), and the contributions are summed:

```python
def rrf(*runs, k=60, depth=10):
    """Each system contributes only the documents it actually retrieved: top `depth` with a non-zero score."""
    out = Counter({d: 0.0 for d in runs[0]})
    for s in runs:
        for d, r in ranks(s).items():
            if r <= depth and s[d] > 0: out[d] += 1 / (k + r)
    return out
```

The constant *k* = 60 comes from the original paper, where it was fixed in a pilot study; the authors found 60 near-optimal but the choice not critical. Their reasoning for the form: highly ranked documents matter more, but the importance of lower-ranked documents should not vanish as it would with an exponential decay, and *k* limits the influence of one system ranking a document very high. In TREC experiments RRF beat the individual systems, the Condorcet voting method, and more sophisticated learned methods. Its appeal for hybrid search is that it needs no knowledge of either system's score scale and no training data.

The build shows a detail that is easy to get wrong:

```text
RRF k=60, ranks every doc         83%   0.68   stop paying for my plan; recover a file I removed by accident
RRF k=60, top 10 retrieved        92%   0.81   recover a file I removed by accident
```

The first version gives every document a rank from both retrievers, including documents BM25 scored zero, which are ranked by arbitrary tie order. Those meaningless ranks earn real RRF credit. The second version fuses only what each retriever actually returned, its top 10 with a non-zero score, which is what a production system does when each retriever returns a fixed-size candidate list. That alone added a query and raised MRR from 0.68 to 0.81.

Even done properly, RRF misses "recover a file I removed by accident", which dense retrieval alone ranked in the top three. The reason is visible in a case it got right:

```text
'stop paying for my plan': relevant d07 is BM25 rank 12, dense rank 1, RRF rank 2
   RRF top: d25 (BM25 2, dense 2)  Pausing a subscription keeps your files but stops billing fo
   RRF top: d07 (BM25 12, dense 1)  You can cancel a subscription at any time from the billing p
```

The pausing article, second in both lists, beats the right answer, first in one list and absent from the other's top 10. RRF rewards agreement between retrievers. When one retriever is confidently right and the other has nothing useful to say, which is exactly the hybrid case, RRF dilutes the confident one. Its use of ranks alone also discards how confident each retriever was: a dense score of 0.9 for the top result and 0.2 for the next is treated the same as 0.51 and 0.50.

```mermaid
flowchart LR
    B["BM25 list"] -->|"rank r, adds 1 over k plus r"| S["Sum per document"]
    D["Dense list"] -->|"rank r, adds 1 over k plus r"| S
    S -->|"documents in both lists rise"| A["Agreement rewarded"]
    S -->|"score gaps ignored"| C["Confidence discarded"]
    A -->|"sorted"| O["Fused ranking"]
    C -->|"sorted"| O
```

*RRF needs no score calibration, at the price of ignoring how far apart scores are and favouring documents both retrievers like.*

### Normalized convex combination

The alternative keeps scores but puts them on a common scale first, then takes a weighted average:

```python
def minmax(s):
    lo, hi = min(s.values()), max(s.values()); return {d: (x - lo) / (hi - lo or 1) for d, x in s.items()}
def zscore(s):
    m, sd = statistics.mean(s.values()), statistics.pstdev(s.values()) or 1; return {d: (x - m) / sd for d, x in s.items()}
def convex(a, b, alpha, norm):
    a, b = norm(a), norm(b); return {d: alpha * a[d] + (1 - alpha) * b[d] for d in a}
```

Min-max normalization maps each list's scores to 0–1 for this query; z-score normalization subtracts the mean and divides by the standard deviation. Either way, each retriever's best result for the query scores high, and the gaps between results are kept.

```text
convex 0.5, min-max              100%   0.92   -
convex 0.5, z-score              100%   0.88   -
```

Both found every relevant document in the top three. For "error TS-999", BM25's normalized score for d01 is 1.0 and far above the neighbouring codes, and that margin survives the average; for paraphrases, the dense score's margin does the same.

This matches the one systematic study of the question. Bruch and colleagues ("An Analysis of Fusion Functions for Hybrid Retrieval", 2022) compared convex combination with RRF and found, contrary to earlier studies, that RRF is sensitive to its parameters; that convex combination outperformed RRF both in and out of domain; that the choice of normalization mattered little once the weight was tuned; and that convex combination is sample-efficient, needing only a small set of labelled examples to tune its single weight for a new domain.

> **What to remember:** Never add raw BM25 and cosine scores: their scales differ. RRF fuses by rank, needs no calibration, rewards agreement and discards confidence, and should fuse only each retriever's real top-k. Normalized convex combination keeps score margins and outperformed RRF in a systematic study.

### The analyzer decides what BM25 can match

Before tuning the fusion, it is worth checking how much of BM25's behaviour comes from tokenization. The build reruns BM25 with a slightly better analyzer, removing common stop words and stripping a plural "s", and breaks recall down by query type:

```text
recall@3 by query type (exact-term queries vs paraphrases):
  BM25, plain tokens                 exact 4/4  paraphrase 5/8
  BM25, stop words + stemming        exact 4/4  paraphrase 4/8
  dense stand-in                     exact 3/4  paraphrase 8/8
  RRF k=60 top 10 (better BM25)      exact 4/4  paraphrase 8/8
  convex 0.3 min-max (better BM25)   exact 4/4  paraphrase 8/8
```

The better analyzer looks worse on paraphrases, 4 of 8 instead of 5. The per-query ranks show why:

```text
  'recover a file I removed by accident'           plain rank 20, better rank  1
  'stop paying for my plan'                        plain rank 12, better rank  8
  'program shuts down immediately when opened'     plain rank  3, better rank 11
  'transfers are very sluggish'                    plain rank  3, better rank  9
```

Stemming fixed a real miss: "file" now matches "files", and the trash article jumps from rank 20 to 1. The two losses were never real matches. Plain BM25 ranked the crash article third for "program shuts down immediately when opened" because both contain "when", and the slow-upload article third for "transfers are very sluggish" because both contain "are". Those were lucky stop-word hits, and the better analyzer removed them. On real traffic, luck of that kind does not repeat, while stemming's gains do.

This is a general warning about small evaluations: a change can lower a score by removing accidental successes. Looking at which queries changed, and why, is the only way to tell an improvement from a regression.

With the better analyzer, both fusion methods reach every relevant document in the top three. Each retriever's errors are now cleanly complementary: BM25 owns the exact-term queries and dense retrieval owns the paraphrases, and either fusion method can combine them.

```mermaid
flowchart TD
    T["Raw text"] -->|"lowercase, split"| A["Tokens"]
    A -->|"keep identifiers whole"| I["TS-999, max_retry_backoff_ms"]
    A -->|"drop stop words"| S["Removes accidental matches on when, are, for"]
    A -->|"stem"| M["files matches file, refunds matches refund"]
    I -->|"index"| X["Inverted index"]
    S -->|"index"| X
    M -->|"index"| X
```

*The analyzer decides which matches BM25 can ever make; identifier handling, stop words and stemming each change the result more than most fusion settings.*

### Why per-type evaluation matters for hybrid search

Breaking recall down by query type turns a single score into a diagnosis. A hybrid system's overall recall can look fine while one query type is badly served, if that type is rare in the test set. In this build, the four exact-term queries are a third of the set; in a developer-facing support search they might be most of the traffic, and in a consumer help centre almost none of it.

So the test set should reflect real traffic proportions, and the report should show each type separately. When a change is proposed, such as a new embedding model, a different fusion weight or a new analyzer, the per-type view shows which queries it helps and which it hurts. A fusion weight chosen on a set dominated by paraphrases will lean towards the dense side and can quietly degrade exact-identifier lookups, which are often the queries where a wrong answer is most costly: a support engineer searching for a specific error code wants that error, not its neighbour.

## Part 5: Tuning and deploying it

The fusion method is a few lines; getting it right for a corpus is the work.

### Tune the weight on labelled queries

The convex combination has one parameter, the weight on BM25. The sweep shows how sensitive it is:

```text
convex weight on BM25 (min-max): recall@3 / MRR
  0.0: 92%/0.84  0.2: 100%/0.96  0.4: 100%/0.96  0.6: 83%/0.83  0.8: 83%/0.81  1.0: 75%/0.62
RRF constant k: recall@3 / MRR
  1: 100%/0.86  10: 92%/0.81  60: 92%/0.81  200: 92%/0.81
```

The weight has a wide good range here, 0.2 to 0.4, and falls off sharply above it, because this stand-in dense retriever is unusually strong. A real system's best weight depends on the embedding model, the corpus and the query mix, and is found the same way: a sweep on a few hundred labelled queries from real traffic, which Bruch and colleagues found is enough.

RRF's *k* also changes the result. A small *k* makes the top ranks dominate, which here rescues the confident dense result; larger values flatten the curve. The default of 60 is a reasonable starting point, not a guarantee.

### Which method to start with

For a first deployment without labelled data, RRF is a reasonable default: it needs no calibration and is built into many search engines. Once a few hundred labelled queries exist, compare it against a normalized convex combination with a tuned weight, and keep whichever does better on the per-type breakdown, not only on the overall score. Re-run that comparison whenever the embedding model or the analyzer changes, since either shifts the best weight.

### Normalize over the candidate list, not the corpus

In a real system each retriever returns a candidate list, say its top 50, not a score for every document. Min-max and z-score normalization are then computed over that list, so a document's normalized score depends on which other documents were retrieved alongside it. This is usually fine, but it means a query where BM25 matches nothing well still produces a top BM25 score of 1.0 after min-max scaling. Two defences are common: use z-scores, which keep a weak list's scores close together, or set a floor so a retriever whose best raw score is below a threshold contributes little.

### Latency and cost

Hybrid search costs more than either retriever alone, but less than it first appears. The two retrievers run in parallel, so query latency is roughly the slower of the two plus the fusion, which is negligible: sorting two lists of a few dozen entries. BM25 over an inverted index is typically fast because it only touches documents containing a query term. The dense side's cost is embedding the query, one model call, plus an approximate nearest-neighbour search in the vector index.

The larger costs are elsewhere. Indexing every document twice doubles the indexing pipeline and storage, and the two indexes have to stay in step as documents change. A reranker, if added, is usually the most expensive step per query, since it runs a model over every shortlisted passage together with the query; this is why it is applied only to the fused top 20 or so, not to every candidate. Fusion itself is the cheapest part of the system, which is a good reason to choose its method by retrieval quality alone.

### Deployment shape

Most search engines and vector databases now offer hybrid search directly, with RRF as a common built-in and weighted score combination as an option. The architecture is the same either way:

1. Index documents twice: an inverted index for BM25 and a vector index for embeddings. Both must be updated together, or a document can be findable by one route and not the other.
2. At query time, run both retrievers in parallel, each returning a candidate list of a few dozen to a few hundred.
3. Fuse, and keep the fused top results.
4. Optionally rerank the fused shortlist with a cross-encoder, a model that reads the query and each passage together. Anthropic's contextual retrieval experiments cut retrieval failures by 67% when reranking was added on top of hybrid retrieval, compared with 49% without it.

```mermaid
sequenceDiagram
    participant U as Query
    participant L as BM25 index
    participant V as Vector index
    participant F as Fusion
    participant R as Reranker
    U->>L: terms
    U->>V: embedding
    L-->>F: top 50 with scores
    V-->>F: top 50 with scores
    F->>F: normalize per list, weighted sum
    F->>R: top 20 fused
    R-->>U: top 5 for the prompt
```

*In production, both retrievers return candidate lists in parallel, fusion merges them, and an optional reranker reads only the shortlist.*

### Improve the inputs, not only the merge

Fusion cannot fix what neither retriever finds, so the inputs deserve as much attention as the merge. The analyzer experiment above showed how much the tokenizer alone moves BM25. Anthropic's contextual retrieval adds a short generated description of each chunk's place in its document before indexing it for both BM25 and embeddings, which on its own reduced top-20 failures by 35% for embeddings. Better chunks, better tokenization and better embeddings raise both inputs; fusion then has more to work with.

> **What to remember:** Tune the BM25 weight on a few hundred labelled real queries; normalize within each candidate list and guard against a retriever that matched nothing; index both ways in step; and rerank the fused shortlist. Fixing tokenization and chunk context improves both retrievers before fusion.

## Trade-offs and limitations

- The test set has 25 documents and 12 queries; one query is 8 points of recall. The numbers show mechanisms, not which method is better in general.
- The dense retriever is a hand-built stand-in whose synonym table was written with the test queries in mind. Real embedding models are less perfect on paraphrases and less helpless on identifiers, so real dense-only results would be worse than shown, and real BM25-versus-dense gaps would be smaller.
- Hybrid search doubles indexing and adds query latency for the second retriever and the fusion. For corpora that fit in the model's context, Anthropic's post notes that including everything in the prompt can be simpler than any retrieval.
- Score normalization within a candidate list makes scores depend on the other retrieved documents, so fused scores are not comparable across queries and should not be used as absolute relevance thresholds.
- Learned sparse retrievers and late-interaction models offer other ways to get lexical precision and semantic matching together; they are not covered here.

## Common misconceptions or mistakes

- **"Add the BM25 score and the cosine similarity."** Their scales differ by an order of magnitude and vary per query; normalize first or fuse by rank.
- **"RRF is parameter-free."** It has *k* and the depth of each candidate list, and both change results; giving ranks to documents a retriever did not match adds noise.
- **"Dense retrieval replaces BM25."** BEIR found BM25 a robust baseline that dense models often failed to beat out of domain, and exact identifiers remain a weak spot for embeddings.
- **"Fusion fixes retrieval."** It can only choose among what the retrievers return; tokenization, chunking and chunk context decide that.

## Sources

- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond" (2009): https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- Cormack, Clarke and Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" (SIGIR 2009): https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (2020): https://arxiv.org/abs/2004.04906
- Thakur et al., "BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models" (2021): https://arxiv.org/abs/2104.08663
- Bruch, Gai and Ingber, "An Analysis of Fusion Functions for Hybrid Retrieval" (2022): https://arxiv.org/abs/2210.11934
- Anthropic, "Introducing Contextual Retrieval" (2024): https://www.anthropic.com/news/contextual-retrieval
