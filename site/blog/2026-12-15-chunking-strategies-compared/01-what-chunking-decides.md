---
title: "What chunking decides, and how to measure it"
series: "chunking-strategies-compared"
order: 1
readTime: "11 min"
aiGenerated: true
---

A retrieval system never searches documents. It searches chunks: pieces of documents, each embedded into one vector and indexed on its own. Every decision about where a chunk starts and stops is made once, at indexing time, before anyone has asked a question. This chapter explains what that decision controls, why the same choice is good for one query and bad for the next, and how to measure it so that "chunk size 512 with 50 overlap" stops being folklore.

## The unit of retrieval is the chunk

Start with the pipeline every retrieval-augmented generation (RAG) system shares. RAG means: retrieve some text relevant to the user's question, paste it into the model's prompt, and let the model answer from it.

1. **Indexing.** Each document is split into chunks. Each chunk is passed through an embedding model, which turns a piece of text into a fixed-length vector (for example 1,024 or 3,072 numbers) such that texts with similar meaning get vectors pointing in similar directions. The vectors go into an index.
2. **Querying.** The question is embedded with the same model. The index returns the *k* chunks whose vectors are most similar to the question's vector, usually by cosine similarity (the cosine of the angle between two vectors: 1 means same direction, 0 means unrelated).
3. **Generation.** The *k* chunks are pasted into the prompt.

The diagram shows where the chunker sits.

```mermaid
flowchart LR
    D["Source documents"] -->|"raw text"| C["Chunker"]
    C -->|"chunks with boundaries fixed"| E["Embedding model"]
    E -->|"one vector per chunk"| I["Vector index"]
    Q["User question"] -->|"query vector"| I
    I -->|"top k chunks"| L["Language model prompt"]
```

*The chunker runs once, before any question exists; everything downstream can only return the pieces it produced.*

Read the diagram from left to right. The chunker is the only component that sees the documents as wholes. After it runs, the rest of the system only knows about pieces. If the answer to a question is split across two chunks, retrieval has to find both. If a chunk mixes the answer with unrelated text, its vector is an average of both topics, and it matches the question less well.

That last point is the mechanical core of the whole topic, so it is worth making precise. Most embedding models produce one vector per input by pooling: they compute a vector for every token, then average them (mean pooling) or take a special token's vector. Either way, one chunk becomes one point in space. A chunk that is 90% about quarterly revenue and 10% about the CEO's resignation lands near "quarterly revenue". A question about the resignation may not retrieve it, even though the answer is in there.

> **What to remember:** Each chunk becomes one vector, so a chunk can only be found for roughly one thing. Chunk boundaries decide what that one thing is.

## The basic trade-off: big chunks find more, small chunks waste less

Suppose the answer to a question is a 60-token passage inside a 1,200-token document. Compare two chunk sizes.

**Large chunks (800 tokens).** The 60-token answer sits inside a chunk with 740 tokens of other material. Its vector is mostly about the other material. When it is retrieved, it is likely to contain the whole answer, because the answer is rarely cut by a boundary. But it costs 800 tokens of prompt to deliver 60 tokens of value.

**Small chunks (100 tokens).** The answer fills most of one chunk, so that chunk's vector is close to the answer's meaning and it ranks highly. But the chance that a boundary falls inside the 60-token passage is now high. Roughly speaking, a boundary falls somewhere in a random 60-token window with probability 60/100 when boundaries are every 100 tokens. If the answer is split, each half is a weaker match than the whole.

So there are two quantities pulling in opposite directions:

- **Recall**: of the tokens that are actually needed, what fraction ended up in the retrieved chunks? Large chunks push this up.
- **Precision**: of the tokens retrieved, what fraction are actually needed? Small chunks push this up.

Precision matters for more than cost. The prompt has a fixed budget, so every irrelevant token retrieved displaces a token that could have been relevant, and the model has to pick the answer out of whatever surrounds it.

> **What to remember:** Chunk size trades recall (did you get the whole answer?) against precision (how much else did you pay for?). No single size wins both.

## Measuring it: token-level metrics

The usual retrieval metrics are document-level. Recall@k asks "is the relevant document among the top k?" and nDCG (normalised discounted cumulative gain) rewards relevant results more when they appear higher in the ranking. Both treat a chunk as a hit if it belongs to a relevant document. That hides exactly the thing chunking changes: how much of the chunk was relevant.

Chroma's 2024 chunking study uses token-level metrics instead. Here is the setup, step by step:

1. An LLM reads a corpus and writes a question plus the **exact excerpts** from the corpus that answer it. Excerpts must match the corpus text character for character, so they can be located precisely.
2. Each chunking strategy splits the corpus. For each question, the top *n* chunks are retrieved.
3. The retrieved chunks and the excerpts are compared token by token.

With *E* the set of excerpt tokens and *R* the set of retrieved tokens, the three metrics are:

- **Recall** = |E ∩ R| / |E| — the share of needed tokens that were retrieved.
- **Precision** = |E ∩ R| / |R| — the share of retrieved tokens that were needed.
- **IoU** (intersection over union, the Jaccard index) = |E ∩ R| / |E ∪ R|.

Chroma's version of IoU adds one deliberate twist: in the denominator, every retrieved token is counted, including the same token retrieved twice through two overlapping chunks. That penalises overlap, which is the point: two overlapping chunks pay twice for their shared tokens. (The study's exact formulas appear only as images; the description here follows its text.)

### A worked example

Take the 1,200-token document again, with the answer at tokens 610–669 (60 tokens). Use fixed 400-token chunks with 200 tokens of overlap, so chunks start every 200 tokens:

| Chunk | Tokens | Contains answer tokens |
| --- | --- | --- |
| 1 | 0–399 | none |
| 2 | 200–599 | none |
| 3 | 400–799 | 610–669 (all 60) |
| 4 | 600–999 | 610–669 (all 60) |
| 5 | 800–1,199 | none |

Five chunks cover a 1,200-token document, storing 2,000 tokens: overlap costs 67% extra storage here.

Now retrieve the top 2 chunks, and suppose they are chunks 3 and 4.

- Recall = 60 / 60 = 100%.
- Precision = 60 / 800 = 7.5%, counting retrieved tokens with duplicates as Chroma's denominator does (chunk 3 and chunk 4 share tokens 600–799).
- IoU = 60 / 800 = 7.5% under the same counting.

Now the same question against 100-token chunks with no overlap. The answer spans tokens 610–669, inside chunk 7 (600–699). If chunk 7 is the top result and you retrieve 2 chunks, recall is 100% and precision is 60 / 200 = 30%. If the boundary had fallen at 640 instead, the answer would be split 30/30 between two chunks, and each half would be a weaker match for the question.

The numbers in this example are constructed for illustration. The order of magnitude is not. In Chroma's results with OpenAI's `text-embedding-3-large` and five retrieved chunks, token-level precision ranged from about 1.4% to 8.0% across strategies, while recall sat between about 84% and 92%. Retrieval with typical settings delivers most of what is needed, buried in 12 to 70 times as much text.

> **What to remember:** Measure chunking with token-level recall, precision and IoU against exact answer excerpts. Document-level recall cannot see the difference between a precise chunk and a bloated one.

## Fixed-size chunking and overlap, mechanically

The simplest chunker cuts every *N* tokens (or characters). LangChain's `TokenTextSplitter` is this: encode the text with a tokenizer, slice the token list into windows of `chunk_size`, step by `chunk_size − chunk_overlap`, and decode each window back to text.

**Overlap** exists to protect against the split-answer problem. With 400-token windows and 200 tokens of overlap, any passage of up to 200 tokens is guaranteed to sit entirely inside at least one chunk, because every 200-token stretch of the document is fully contained in some window. Without overlap, nothing is guaranteed: a 10-token passage can straddle a boundary.

The cost is the storage and the duplication arithmetic from the example above: with overlap *o* and size *s*, the index stores roughly *s / (s − o)* times the document's tokens. At 400/200 that is 2×. And because neighbouring chunks share content, they tend to be retrieved together, filling the top-*k* with near-duplicates.

Chroma's numbers show both sides. With `text-embedding-3-large`, the token splitter at 400 tokens scored recall 88.6% with 200 overlap and 89.2% with none, while IoU was 2.7% in both cases. Overlap bought nothing in recall there. With the much smaller `all-MiniLM-L6-v2` model, the token splitter at 250 tokens dropped from 82.4% recall with 125 overlap to 77.1% with none. The late-chunking paper ran a similar ablation with 256-token chunks and 16 tokens of overlap on four BEIR datasets and found no clear advantage either way.

So overlap helps when the embedding model is weak or chunks are small enough that boundaries frequently cut answers. With a strong model and moderate sizes, it mostly duplicates tokens.

### What fixed-size chunking does to tables and code

Fixed windows know nothing about structure. Applied to a markdown table, a window can end in the middle of a row, so the next chunk begins with cells but no header row. A chunk that reads `| 2023 | 14.2 | 3.1 |` has lost the information that the columns are year, revenue and margin. Its vector is close to "some numbers", and no question about margin will find it.

Code fares similarly. A window that starts halfway through a function body contains statements that refer to parameters defined in a chunk the model will never see. This is this series' analysis of the mechanism, not a measured result, but it follows directly from one-vector-per-chunk: a chunk's vector can only reflect the text inside it.

```mermaid
flowchart TD
    T["Table with header row"] -->|"window boundary falls mid table"| A["Chunk A: header and first rows"]
    T -->|"remaining rows"| B["Chunk B: rows without header"]
    B -->|"embedded alone"| V["Vector means 'some numbers'"]
    Q["Question about margin in 2023"] -->|"low similarity"| V
```

*The rows a question needs end up in a chunk whose text no longer says what the columns mean, so its vector cannot match the question.*

Walk through it: the table is split, chunk A gets the header, chunk B gets the rows the question needs, and chunk B's vector carries no notion of "margin" because the word only appears in the header. The question about margin in 2023 retrieves chunk A (which mentions margin but not 2023's value) or nothing useful. Chapter 2 covers chunkers that respect structure. Chapter 3 covers techniques that put the lost context back into each chunk.

> **What to remember:** Overlap guarantees that short passages fit in one chunk, at the price of storage and near-duplicate results. Fixed windows break the structure that gives tables and code their meaning.

## What the evaluation tells you, and what it does not

Two studies give the clearest comparative numbers, and they disagree in an instructive way.

Chroma's study, across five corpora (a State of the Union address, Wikipedia text, chat logs, financial reports and PubMed articles; 472 questions over about 328,000 tokens), reported that the choice of chunker changed recall by up to 9 points. It found that LangChain's `RecursiveCharacterTextSplitter` at about 200 tokens with no overlap performed consistently well across metrics, and that some popular default settings, such as 800-token chunks with 400 overlap, gave poor recall-efficiency trade-offs.

Vectara's 2024 study, "Is Semantic Chunking Worth the Computational Cost?", compared fixed-size chunking with two semantic chunkers on document retrieval, evidence retrieval and answer generation. Semantic chunking won clearly only on artificially "stitched" documents, built by concatenating short unrelated documents so that topic boundaries were sharp. On real documents, fixed-size chunking was as good or better.

Read together, the studies say that how you measure decides what wins. Chapter 2 goes through both in detail. Two caveats apply to everything in this series:

- **Both evaluations use synthetic questions or synthetic documents.** Chroma's questions are LLM-written, which the authors flag as having a specific style. Vectara's strongest semantic-chunking wins come from stitched documents with artificially high topic diversity, which the authors also flag.
- **Retrieval metrics are not answer quality.** In Vectara's answer-generation experiment, the three chunkers produced BERTScores within 0.01 of each other on every dataset. Better chunks do not automatically produce better answers, because the model can often recover from imperfect context.

> **What to remember:** Published chunking comparisons are small, synthetic and metric-dependent. Use them to know which knobs matter, then measure on your own documents and questions.

## Trade-offs and limitations

**Token-level metrics need exact excerpts.** Building them requires either a human or an LLM to mark the exact spans that answer each question. LLM-generated excerpts are cheap but share the generator's blind spots. For a production evaluation, a few hundred human-checked questions from real user logs are worth more than thousands of synthetic ones.

**Precision is not everything.** A chunker that maximises token precision produces tiny chunks that may each be too small to be understood without their neighbours. The model reading the retrieved text needs enough surrounding context to use it. Some systems retrieve small chunks for matching and then expand each hit to its parent section before generation; that is a different trade-off from picking one chunk size.

**Chunk size interacts with the embedding model.** The overlap results above flip between a large and a small embedding model. A chunking configuration tuned with one model is not portable to another.

**Re-chunking means re-embedding.** Changing the chunker invalidates every vector in the index. For a large corpus, that is a real cost to keep in mind before experimenting in production.

## Common misconceptions or mistakes

1. **Evaluating chunking with document-level recall.** If any chunk from the right document counts as a hit, 800-token and 200-token chunks can look identical while delivering four times different amounts of irrelevant text.

2. **Copying a default chunk size and overlap.** Defaults such as 1,000 characters with 200 overlap, or 800 tokens with 400, were chosen for convenience. Chroma found some popular defaults among the worst recall-efficiency trade-offs it measured.

3. **Mixing characters and tokens.** LangChain's text splitters measure length with Python's `len` by default, which counts characters, not tokens. A "1,000" chunk is roughly 250 tokens of English, and far fewer for code or non-Latin scripts.

4. **Adding overlap reflexively.** With a strong embedding model and moderate chunk sizes, overlap mostly doubles storage and fills the top-*k* with near-duplicates. Measure it before paying for it.

## Sources

- Chroma Research, "Evaluating Chunking Strategies for Retrieval" (token-level recall, precision, IoU; corpora; results tables; limitations): https://research.trychroma.com/evaluating-chunking
- Qu, Bao and Tu, "Is Semantic Chunking Worth the Computational Cost?" (arXiv 2410.13070; stitched vs real documents; answer-generation BERTScores): https://arxiv.org/abs/2410.13070
- Günther et al., "Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models" (arXiv 2409.04701; overlap ablation, Appendix A.2): https://arxiv.org/abs/2409.04701
- LangChain text splitters source (`TextSplitter` defaults: `chunk_size=4000`, `chunk_overlap=200`, `length_function=len`): https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/base.py
- LangChain docs, "Chunk documents for retrieval" (`RecursiveCharacterTextSplitter` as the recommended default): https://docs.langchain.com/oss/python/langchain/chunking
