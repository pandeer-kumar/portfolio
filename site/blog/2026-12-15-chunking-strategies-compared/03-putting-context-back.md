---
title: "Putting context back: late chunking and contextual retrieval"
series: "chunking-strategies-compared"
order: 3
readTime: "12 min"
aiGenerated: true
---

However well a chunker picks its boundaries, each chunk is embedded alone, so anything it refers to outside itself is invisible to its vector. "Its more than 3.85 million inhabitants make it the European Union's most populous city" does not contain the word Berlin, and its vector does not know it is about Berlin. This chapter covers two techniques that give each chunk back the context its boundaries removed: late chunking, which changes how chunk vectors are computed, and contextual retrieval, which changes the chunk text before it is indexed. They solve the same problem at very different costs.

## The lost-referent problem, measured

The late-chunking paper opens with a three-sentence Wikipedia-style passage about Berlin, chunked by sentence, and measures each chunk's cosine similarity to the query "Berlin" using `jina-embeddings-v2-small-en`:

| Chunk | Embedded alone | Embedded with the document's context |
| --- | --- | --- |
| "Berlin is the capital and largest city of Germany…" | 0.849 | 0.850 |
| "Its more than 3.85 million inhabitants make it…" | 0.708 | 0.825 |
| "The city is also one of the states of Germany…" | 0.754 | 0.850 |

The first sentence names Berlin, so it scores well either way. The second and third refer to it only as "its" and "the city". Embedded alone, they drop to 0.71 and 0.75. Embedded with access to the whole passage, they rise to 0.82 and 0.85, nearly level with the sentence that names Berlin.

This is the **lost-referent problem**: pronouns, definite descriptions ("the company", "this method") and section-level facts (which product, which year, which customer) live outside the chunk. Smaller chunks, which chapter 1 showed are better for precision, make it worse, because more chunks lose their referents.

> **What to remember:** A chunk embedded alone cannot know what "it", "the city" or "the company" refer to. The smaller the chunks, the more of them have this problem.

## Late chunking: embed first, split second

Late chunking, from Jina AI (Günther et al., 2024), reverses the usual order. The usual order, which the paper calls naive chunking, is: split the text into chunks, then run the embedding model on each chunk separately. Late chunking runs the model once over the whole document, then splits.

To see why order matters, recall how a transformer embedding model works. It turns the input into one vector per token, then passes those vectors through layers of **attention**, in which every token's vector is updated using a weighted mix of every other token's vector in the input. After the last layer, each token's vector reflects its whole input. A final **pooling** step turns the token vectors into one vector for the text, often by averaging them (mean pooling).

Naive chunking feeds the model one chunk at a time, so attention can only mix within the chunk. The token "Its" never sees "Berlin".

Late chunking feeds the whole document, so after attention, the vector for "Its" in sentence 2 already carries information from "Berlin" in sentence 1. The chunk boundaries are then applied to the sequence of token vectors, and each chunk's vector is the mean of the token vectors inside its span:

**c**<sub>j</sub> = (1 / |S<sub>j</sub>|) · Σ<sub>t ∈ S<sub>j</sub></sub> **h**<sub>t</sub>

- **c**<sub>j</sub> is the embedding of chunk *j*.
- S<sub>j</sub> is the set of token positions that fall inside chunk *j*, found by mapping the chunker's character offsets onto token offsets.
- |S<sub>j</sub>| is the number of those tokens.
- **h**<sub>t</sub> is the final-layer vector for token *t*, computed with the **whole document** as input.

The formula is the same mean pooling the model always uses. The only change is which input produced **h**<sub>t</sub>. In naive chunking, **h**<sub>t</sub> comes from running the model on chunk *j* alone. If you change S<sub>j</sub> (move a boundary), you only re-average vectors that already exist, so trying different chunkings costs no extra model calls.

```mermaid
flowchart LR
    D["Whole document"] -->|"one forward pass"| M["Long-context embedding model"]
    M -->|"token vectors that saw every other token"| T["Token vector sequence"]
    B["Chunker boundaries"] -->|"character offsets mapped to token spans"| P["Mean pool each span"]
    T -->|"vectors inside each span"| P
    P -->|"one context-aware vector per chunk"| I["Vector index"]
```

*The boundaries are applied after attention has already mixed context into every token, which is the whole difference from naive chunking.*

Read the diagram as two inputs meeting at the pooling step. The model runs once over the document and produces token vectors. The chunker, any chunker, produces boundaries. Pooling averages the token vectors within each boundary. The chunk texts stored alongside the vectors are unchanged, so what the language model eventually reads is identical to naive chunking. Only the vectors used for matching differ.

The code below shows the pooling step on its own, with random numbers standing in for a model's token vectors, so the shapes are explicit.

```python
import numpy as np

rng = np.random.default_rng(0)
n_tokens, dim = 1_000, 512
# Stand-in for a model's final-layer output on the WHOLE document: (tokens, dim)
token_vectors = rng.normal(size=(n_tokens, dim))

# Chunk boundaries as token spans [start, end), e.g. from any chunker
spans = [(0, 180), (180, 420), (420, 700), (700, 1_000)]

def late_chunk(token_vectors: np.ndarray, spans) -> np.ndarray:
    pooled = np.stack([token_vectors[s:e].mean(axis=0) for s, e in spans])
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)  # unit length for cosine

chunk_vectors = late_chunk(token_vectors, spans)
print(chunk_vectors.shape)  # (4, 512): one vector per chunk, from one forward pass
```

### Requirements and the long-document case

Late chunking has two hard requirements, both stated in the paper.

- **A mean-pooling embedding model.** Pooling over spans only makes sense if the model's own pooling is an average over tokens. Models that use a single special token's vector as the embedding do not have a natural per-span equivalent.
- **A long context window.** The document has to fit. The paper's main model, `jina-embeddings-v2-small`, accepts 8,192 tokens, about ten pages.

For documents longer than the window, the paper's "long late chunking" splits the token sequence into **macro chunks** that each fit the window, adds a stretch of overlap tokens from the neighbouring region to each one for context, runs the model on each macro chunk, and keeps only the non-overlapping token vectors. Context then flows within each macro chunk but not across them.

### What it measured

The paper evaluated four small BEIR retrieval datasets (SciFact, NFCorpus, FiQA and TREC-COVID) with three mean-pooling models and three chunkers, scoring nDCG@10 (a ranking metric from 0 to 100 where higher means relevant documents appear earlier). Chunk results were mapped back to documents by keeping each document's best chunk. Averaged over models and datasets:

| Chunker | Naive chunking | Late chunking |
| --- | --- | --- |
| Fixed 256 tokens | 52.2 | 54.0 |
| 5 sentences | 52.4 | 54.3 |
| Semantic boundaries | 52.4 | 53.8 |

The gains are 1.5 to 1.9 points absolute, or roughly 3% relative. They are not uniform. With `jina-embeddings-v2-small` on NFCorpus and fixed 256-token chunks, late chunking moved nDCG@10 from 23.5 to 30.0. With `nomic-embed-text-v1` on SciFact it moved from 70.7 to 70.6, a slight loss. The paper also reports that late chunking does not help on synthetic needle-in-a-haystack tasks where the surrounding text is irrelevant, and that for some reading-comprehension datasets naive chunking wins at large chunk sizes. Larger chunks already contain more of their own context, so there is less to gain.

> **What to remember:** Late chunking computes chunk vectors from token vectors that already saw the whole document. It costs one long forward pass instead of many short ones, and gains a few points of nDCG, mostly for small chunks.

## Contextual retrieval: rewrite the chunk before indexing

Anthropic's contextual retrieval, published in September 2024, attacks the same problem from the text side. Before indexing, an LLM writes a short piece of context for each chunk, and that context is prepended to the chunk.

The prompt the post describes gives the model the whole document and the chunk, and asks for a short, succinct context that situates the chunk within the document for search retrieval, answering with nothing else. The generated context is usually 50 to 100 tokens. The post's example turns "The company's revenue grew by 3% over the previous quarter." into a chunk that first states it comes from ACME Corp's SEC filing for Q2 2023, then gives the original sentence.

The contextualised text is used twice:

- **Contextual embeddings**: the context-plus-chunk text is embedded.
- **Contextual BM25**: the same text is indexed for BM25, a lexical ranking function that scores documents by how many query words they contain, weighted by how rare each word is across the corpus. Prepended context adds exact terms such as "ACME" and "Q2 2023" that lexical search can then match.

The two result lists are merged with rank fusion, and optionally the top 150 merged results are reranked by a separate model that scores each query-chunk pair directly, keeping the top 20.

```mermaid
flowchart TD
    D["Whole document"] -->|"document plus one chunk per call"| L["LLM writes 50 to 100 tokens of context"]
    L -->|"context prepended to chunk"| C["Contextualised chunk"]
    C -->|"text to embed"| E["Vector index"]
    C -->|"text to tokenize"| B["BM25 index"]
    E -->|"top results"| F["Rank fusion"]
    B -->|"top results"| F
    F -->|"top 150 candidates"| R["Reranker keeps top 20"]
```

*The context is generated once per chunk at indexing time and then helps both the semantic and the lexical search paths.*

Walk through the diagram. For every chunk, one LLM call reads the document and the chunk and writes the context. The contextualised chunk goes into both indexes. At query time, both indexes return candidates, rank fusion merges them, and the reranker picks the final 20.

### What it measured, and what it cost

The post reports retrieval failure rates, defined as 1 minus recall@20: the share of questions whose relevant chunk was not in the top 20. Averaged across its evaluation domains (codebases, fiction, arXiv papers and science papers), with Gemini's text-embedding model:

| Configuration | Failure rate | Reduction vs baseline |
| --- | --- | --- |
| Baseline embeddings | 5.7% | |
| Contextual embeddings | 3.7% | 35% |
| Contextual embeddings + contextual BM25 | 2.9% | 49% |
| The above + reranking | 1.9% | 67% |

These are vendor-reported numbers on the vendor's own evaluation sets, and the per-domain breakdowns are only in the post's figures and appendix. The direction is consistent with the mechanism; the magnitudes should be checked on your own data.

On cost, the post estimates a one-time indexing cost of $1.02 per million document tokens using Claude 3 Haiku with prompt caching, assuming 800-token chunks, 8,000-token documents, 50 tokens of instructions and 100 tokens of generated context per chunk. Prompt caching matters here because every chunk's call includes the same whole document. With caching, the document is processed once and reused across that document's chunk calls.

The arithmetic behind the assumption is worth tracing. An 8,000-token document with 800-token chunks has 10 chunks. Without caching, the model reads the 8,000-token document 10 times: 80,000 input tokens to index 8,000 tokens of content. With caching, it reads it once in full, and nine more times at the cached rate. The generated context, 100 tokens per chunk, adds 1,000 output tokens per document. Indexing cost scales with document length times number of chunks, which is why long documents with small chunks are where caching matters most.

> **What to remember:** Contextual retrieval spends one LLM call per chunk at indexing time to write the missing context into the chunk text, which helps both embeddings and keyword search. Its reported gains are large but vendor-measured.

## Choosing between them

The two techniques are not mutually exclusive, but they have different costs and different reach. The comparison below is this series' synthesis of the two sources.

| | Late chunking | Contextual retrieval |
| --- | --- | --- |
| What changes | How chunk vectors are computed | The chunk text itself |
| Cost at indexing | One long forward pass per document | One LLM call per chunk (cached document) |
| Helps keyword search (BM25) | No: text is unchanged | Yes: context adds searchable terms |
| Needs | Long-context, mean-pooling embedding model | Any embedding model, plus an LLM |
| Visible to the answering model | No: the stored chunk text is unchanged | Yes: the context travels with the chunk |
| Reported effect | +1.5 to +1.9 nDCG@10 on 4 BEIR sets | 35% to 67% fewer failed retrievals (vendor eval) |
| Re-index when the document changes | Re-run the document | Re-run every chunk of the document |

The late-chunking paper ran a direct comparison on one fictional SEC-filing example, using the contextual-retrieval prompt with Claude 3 Haiku. For the query about ACME's Q2 2023 revenue growth, the relevant chunk scored 0.634 with naive chunking, 0.852 with late chunking and 0.859 with contextual retrieval. That is one example, which the authors call small-scale, but it shows that the two techniques recover similar similarity on the lost-referent case, and that late chunking does it without an LLM.

A cheaper third option sits between them and needs no model at all: prepend the document title and section heading path to each chunk before embedding ("Annual report 2023 > Financial results > Q2"). This is this series' suggestion, not something either study measured. It recovers document-level and section-level referents (which company, which section) but not sentence-level ones (what "it" refers to). If your documents have good titles and headings, it is the first thing to try, and `MarkdownHeaderTextSplitter` from chapter 2 already produces the headings as metadata.

```mermaid
flowchart TD
    Q["Chunks lose their referents"] -->|"documents have titles and headings"| H["Prepend heading path, measure"]
    H -->|"still missing sentence-level context"| K["Need keyword search to benefit too?"]
    K -->|"yes, and LLM indexing cost is acceptable"| C["Contextual retrieval"]
    K -->|"no, or cost matters"| L["Late chunking with a long-context model"]
```

*Start with the free fix, and pay for an LLM per chunk only when lexical search also needs the missing terms.*

The decision diagram reads top to bottom. Headings are free and often enough. If measurement still shows misses caused by missing context, the deciding question is whether BM25 also needs to see the recovered terms. If it does, only contextual retrieval puts them in the text. If not, late chunking recovers similar embedding quality with one forward pass per document.

> **What to remember:** Prepend headings first. Use late chunking for cheap, embedding-only context. Use contextual retrieval when keyword search, or the answering model, also needs the context.

## Trade-offs and limitations

**Late chunking locks you into a model family.** It only works with long-context, mean-pooling embedding models, and its benefit varied across the three models tested, from clear gains to none.

**Contextual retrieval's cost scales with chunks, not documents.** Halving chunk size doubles the number of LLM calls. Prompt caching reduces the cost of re-reading the document, but not the per-chunk output generation.

**Generated context can be wrong.** An LLM summarising where a chunk fits can misattribute it, and that error is then indexed and shown to the answering model as if it were source text. Keep the generated context visibly separate from the original chunk text so it can be audited.

**Neither replaces a good evaluation.** Both papers report averages over a handful of datasets; both note cases where their method did not help. The only reliable way to choose is the token-level evaluation from chapter 1, run on your own documents and real questions.

## Common misconceptions or mistakes

1. **Thinking late chunking changes what the model reads.** The stored chunk text is identical to naive chunking. Only the vector used for matching changes, so the answering model still sees "Its more than 3.85 million inhabitants…" without "Berlin".

2. **Applying late chunking with a CLS-pooling model.** The span-averaging step assumes the model's embedding is a mean over tokens. With a model that uses one special token's output, pooled spans are not what the model was trained to produce.

3. **Quoting the 67% figure without its conditions.** It combines contextual embeddings, contextual BM25 and a reranker, is measured as failure rate at top-20, and comes from the vendor's own evaluation.

4. **Generating context without caching the document.** Without prompt caching, each chunk call re-reads the full document, multiplying input cost by the number of chunks per document.

## Sources

- Günther et al., "Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models" (arXiv 2409.04701; Berlin example, mechanism, long late chunking, BEIR results, limitations, SEC-filing comparison): https://arxiv.org/abs/2409.04701
- Anthropic, "Introducing Contextual Retrieval" (prompt, contextual BM25, failure-rate results, reranking setup, cost estimate): https://www.anthropic.com/news/contextual-retrieval
- Chroma Research, "Evaluating Chunking Strategies for Retrieval" (token-level evaluation referenced from chapter 1): https://research.trychroma.com/evaluating-chunking
- LangChain `MarkdownHeaderTextSplitter` source (headers attached as chunk metadata): https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/markdown.py
