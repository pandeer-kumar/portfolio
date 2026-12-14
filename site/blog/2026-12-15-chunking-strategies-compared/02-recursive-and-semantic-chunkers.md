---
title: "Recursive and semantic chunkers, mechanically"
series: "chunking-strategies-compared"
order: 2
readTime: "12 min"
aiGenerated: true
---

Fixed-size windows cut text wherever the count runs out, which breaks sentences, tables and functions. Two families of chunkers try to cut in better places. Recursive splitters use the document's own punctuation and structure as a hierarchy of preferred cut points. Semantic chunkers embed the text and cut where the meaning shifts. This chapter shows how each works line by line, what the published evaluations found when they were compared, and why the more expensive family often loses.

## The recursive splitter: a hierarchy of cut points

LangChain's `RecursiveCharacterTextSplitter` is the default recommended in LangChain's chunking guide, and it is the one most RAG systems start with. Its idea fits in one sentence: try to split on the strongest boundary available, and fall back to weaker boundaries only for pieces that are still too big.

The boundaries are a list of separators, strongest first. The default list is:

1. `"\n\n"` — a blank line, usually a paragraph break.
2. `"\n"` — a line break.
3. `" "` — a space, a word break.
4. `""` — nothing, meaning split between individual characters.

The algorithm, as implemented in LangChain's source, works on one piece of text at a time:

1. **Choose a separator.** Walk the list and take the first separator that actually occurs in the text. Remember the separators after it as the fallback list.
2. **Split.** Cut the text on that separator. By default the recursive splitter keeps the separator attached to the pieces, so no text is lost.
3. **Merge small pieces back up.** Walk the pieces in order and pack consecutive ones into a chunk until adding the next would exceed `chunk_size`. Emit the chunk.
4. **Apply overlap.** Before starting the next chunk, drop pieces from the *front* of the one just emitted until what remains is no longer than `chunk_overlap`. Those remaining pieces become the start of the next chunk.
5. **Recurse on oversized pieces.** Any single piece longer than `chunk_size` on its own is split again with the fallback separators: a giant paragraph is split on line breaks, a giant line on spaces.

Step 4 has a consequence that is easy to miss. Overlap is made of whole pieces, not exact character counts. If the pieces are paragraphs of 300 characters and the overlap is 200, no whole paragraph fits, so the next chunk starts with no overlap at all. The overlap setting is a ceiling, not a target.

```mermaid
flowchart TD
    T["Text longer than chunk size"] -->|"first separator present, e.g. blank line"| S["Split into paragraphs"]
    S -->|"paragraphs in order"| M["Greedy merge up to chunk size"]
    M -->|"chunk full"| O["Emit chunk, keep trailing pieces up to overlap"]
    O -->|"next paragraphs"| M
    S -->|"a single paragraph over chunk size"| R["Recurse with weaker separators"]
    R -->|"lines, then words, then characters"| M
```

*The splitter only falls back to weaker boundaries for the pieces that need it, so most chunks end at paragraph breaks.*

Follow the diagram with a concrete input. Take a 1,000-character document made of three paragraphs: 350, 500 and 150 characters. Set `chunk_size=600` and `chunk_overlap=100`, measured in characters (LangChain's default length function is Python's `len`).

1. The text contains `"\n\n"`, so it is split into the three paragraphs.
2. Merge: paragraph 1 (350) fits. Adding paragraph 2 would make 850, which exceeds 600, so chunk 1 is paragraph 1 alone.
3. Overlap: paragraph 1 is 350 characters, more than the 100 allowed, so it is dropped. Chunk 2 starts empty.
4. Paragraph 2 (500) fits. Adding paragraph 3 would make 650, too big. Chunk 2 is paragraph 2.
5. Paragraph 2 is longer than the overlap, so it is dropped. Chunk 3 is paragraph 3.

Result: three chunks of 350, 500 and 150 characters, no overlap at all despite asking for 100. Every chunk ends on a paragraph boundary.

The code below is a compact reimplementation of the same logic, simplified (it drops separators instead of keeping them) so the mechanism is visible.

```python
def recursive_split(text: str, size: int, overlap: int,
                    seps=("\n\n", "\n", " ", "")) -> list[str]:
    # 1. strongest separator that occurs in the text
    i = next(i for i, s in enumerate(seps) if s == "" or s in text)
    sep, weaker = seps[i], seps[i + 1:]
    pieces = list(text) if sep == "" else [p for p in text.split(sep) if p]

    chunks, current = [], []
    def length(parts):  # length of the parts once joined back together
        return sum(map(len, parts)) + len(sep) * max(len(parts) - 1, 0)

    for p in pieces:
        if len(p) > size:                       # 5. oversized piece: recurse
            if current:
                chunks.append(sep.join(current)); current = []
            chunks += recursive_split(p, size, overlap, weaker)
            continue
        if current and length(current + [p]) > size:
            chunks.append(sep.join(current))    # 3. emit the full chunk
            while current and length(current) > overlap:
                current = current[1:]           # 4. keep only a short tail
        current.append(p)
    if current:
        chunks.append(sep.join(current))
    return chunks

doc = "A" * 350 + "\n\n" + "B" * 500 + "\n\n" + "C" * 150
print([len(c) for c in recursive_split(doc, size=600, overlap=100)])  # [350, 500, 150]
```

### Making the hierarchy structure-aware

The separator list is the whole policy, so changing the list changes what the splitter respects. LangChain ships language-specific lists. For Python, the strongest separators are `"\nclass "` and `"\ndef "`, then blank lines, lines, spaces. For Markdown, the strongest is a heading (`"\n#{1,6} "`), then the end of a fenced code block, then horizontal rules, then paragraphs. Chroma's study did something similar for prose: it added `"."`, `"?"` and `"!"` after the line break, so that oversized paragraphs are split at sentence ends before falling back to spaces.

A separate tool, `MarkdownHeaderTextSplitter`, splits on chosen header levels and attaches the headers as metadata to each chunk. That keeps "which section is this from?" available for filtering or for prepending to the chunk text.

None of these protects a table. A Markdown table is a block of lines with no blank lines inside, so the recursive splitter treats it as one paragraph. If it fits, it stays whole, which is good. If it is larger than `chunk_size`, the fallback splits it on line breaks, and every row after the cut loses its header. Protecting tables takes an extra step, such as repeating the header row in each piece or keeping tables as single oversized chunks. That is this series' practical recommendation; neither study evaluated it.

> **What to remember:** The recursive splitter cuts at the strongest boundary that fits, merges greedily, and builds overlap from whole pieces, so the overlap you get can be less than you asked for. Its separator list is its entire policy.

## Breakpoint semantic chunking: cut where the meaning jumps

Semantic chunkers aim to put each topic in its own chunk, using the embedding model itself to detect topic changes. The most widely used version is the breakpoint method popularised by Greg Kamradt and implemented in LangChain and LlamaIndex. Mechanically:

1. **Split into sentences.**
2. **Embed each sentence**, often together with a sentence or two on either side to smooth out noise.
3. **Measure the jump** between consecutive sentences: the cosine distance (1 minus the cosine similarity) between sentence *i* and sentence *i+1*.
4. **Pick a threshold.** The default uses a percentile of all the distances in the document: by default the 95th percentile.
5. **Cut** wherever a distance exceeds the threshold.

Here is a worked example with 12 sentences and their 11 consecutive distances:

| Gap after sentence | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cosine distance | 0.12 | 0.09 | 0.15 | 0.41 | 0.11 | 0.08 | 0.13 | 0.10 | 0.38 | 0.14 | 0.09 |

Sorted, the two largest distances are 0.41 and 0.38. Within these 11 values, the 95th percentile falls just under the maximum, around 0.40, so only the gap after sentence 4 is cut. The result is two chunks: sentences 1–4 and 5–12. At the 80th percentile (about 0.15), the gaps after sentences 4 and 9 are both above it, giving three chunks: 1–4, 5–9 and 10–12. Most people would read that version as the "right" topic split.

```mermaid
flowchart LR
    S["Sentences"] -->|"each sentence with neighbours"| E["Embedding model"]
    E -->|"one vector per sentence"| D["Distance between neighbours"]
    D -->|"all distances in the document"| P["Percentile threshold"]
    P -->|"gaps above threshold"| C["Cut points"]
    C -->|"sentence groups"| K["Chunks of any length"]
```

*The threshold is relative to the document's own distances, so every document gets cut a fixed fraction of the time, whatever its actual structure.*

The diagram highlights two consequences of this design.

**The number of cuts is fixed by the percentile, not by the content.** A 95th-percentile threshold cuts at roughly 5% of sentence gaps in every document. A one-topic memo and a ten-topic report of the same length get the same number of chunks. The percentile is a proxy for "how often topics change", tuned once for a whole corpus.

**Chunk length is unbounded.** Nothing limits how many sentences sit between two cuts. In Chroma's study, the default Kamradt chunker produced chunks averaging about 660 tokens, with a wide spread. The authors' modified version searched for the threshold that kept chunks under a maximum length, which brought the average to about 400 tokens and improved recall.

There is also a cost. Every sentence is embedded at indexing time, in addition to the chunks themselves. For a large corpus that can multiply embedding calls several times over.

> **What to remember:** Breakpoint chunking cuts at the largest jumps between neighbouring sentence embeddings, with a threshold set as a percentile of the document's own jumps. It controls neither chunk length nor the number of real topics.

## Clustering and LLM chunkers

Two more expensive designs try to fix the breakpoint method's local view, where each decision looks only at one gap.

**Clustering chunkers** group sentences globally. Chroma's `ClusterSemanticChunker` splits the text into pieces of at most 50 tokens, embeds them all, and uses dynamic programming to choose the segmentation that maximises the total similarity among the pieces within each chunk, subject to a maximum chunk length. Vectara's study used a clustering variant whose distance mixes position and meaning: *d* = λ·*d*<sub>pos</sub> + (1 − λ)·*d*<sub>cos</sub>, where *d*<sub>pos</sub> is how far apart two sentences are in the document (normalised by document length), *d*<sub>cos</sub> is their cosine distance, and λ between 0 and 1 sets how much physical proximity matters. With λ = 1 it degenerates into fixed-size chunking. With λ = 0 it groups sentences purely by meaning, even if they are far apart.

**LLM chunkers** ask a language model where to cut. Chroma's version splits the text into 50-token pieces, labels them, and asks the model to return the labels after which a new chunk should begin.

Both are slower. Chroma reports chunker run times from almost instantaneous for the simple splitters to tens of minutes for the LLM chunker on its corpora. The clustering chunker also has a less obvious cost the authors point out: because it optimises globally, adding text to a document can change chunk boundaries that were already indexed.

## What the evaluations found

Here are the main rows of Chroma's results for OpenAI `text-embedding-3-large`, retrieving five chunks. Sizes are targets; the average actual size in tokens is in parentheses.

| Chunker | Size (actual) | Overlap | Recall | Precision | IoU |
| --- | --- | --- | --- | --- | --- |
| Recursive | 800 (~661) | 400 | 85.4 | 1.5 | 1.5 |
| Token (fixed) | 800 | 400 | 87.9 | 1.4 | 1.4 |
| Recursive | 400 (~276) | 0 | 89.5 | 3.6 | 3.6 |
| Recursive | 200 (~137) | 0 | 88.1 | 7.0 | 6.9 |
| Kamradt semantic (default) | n/a (~660) | 0 | 83.6 | 1.5 | 1.5 |
| Kamradt, length-capped | 300 (~397) | 0 | 87.1 | 2.1 | 2.1 |
| Cluster | 200 (~103) | 0 | 87.3 | 8.0 | 8.0 |
| LLM (GPT-4o) | n/a (~240) | 0 | 91.9 | 3.9 | 3.9 |

Three readings follow from the table, and the authors draw the same ones.

- **The default semantic chunker was the worst on recall** (83.6), because it produced large, uneven chunks. Capping its length helped.
- **The best precision and IoU came from small chunks**, whether recursive at ~137 tokens or cluster at ~103 tokens. Smallness, not semantics, drove most of the precision.
- **The LLM chunker had the best recall** (91.9), but at a cost no other row approaches.

The standard deviations, not shown here, are large: recall varies by around ±30 points across questions for every chunker. The differences between rows are smaller than the variation across questions, so these rankings should be read as tendencies, not certainties.

Vectara's study adds an important dimension: what kind of document is being chunked. On document retrieval (F1@5, with stella-1.5B embeddings), the breakpoint chunker beat fixed-size chunking by large margins on **stitched** datasets, where unrelated short documents were concatenated: 81.9 vs 69.5 on Miracl and 63.9 vs 43.8 on Natural Questions. On **real** documents, fixed-size chunking won: 90.6 vs 87.4 on HotpotQA and 68.1 vs 64.4 on ConditionalQA. On evidence retrieval, the three chunkers were within about two points of each other on every dataset, and on answer generation their BERTScores were essentially identical.

The explanation, and the authors make it, is that semantic chunking detects sharp topic boundaries. Stitched documents are full of them, by construction. Real documents change topic gradually, so the detector mostly fires on noise. The authors conclude that fixed-size chunking remains the more efficient and reliable choice for practical RAG, and list limitations including sentence embeddings that ignore context and the artificial topic diversity of stitched documents.

> **What to remember:** In both evaluations, chunk size explained more than chunk "intelligence". Semantic chunkers win when documents are collections of unrelated topics, and lose or tie on ordinary documents.

## Trade-offs and limitations

**Recursive splitting is cheap and predictable,** and its separator list can encode a lot of structure for free. Its weakness is anything that has structure without separators, such as long tables or deeply nested code.

**Semantic chunkers cost embedding calls and indexing time,** and the breakpoint version needs a length cap to avoid giant chunks. They are worth trying when your documents really are concatenations of unrelated topics: chat transcripts that switch subjects, scraped pages with many unrelated sections, email threads.

**LLM chunkers buy recall with latency and money.** For a corpus that is indexed once and queried heavily, that can be worth it. For a corpus that changes constantly, re-chunking with an LLM on every update rarely is.

**Neither family repairs lost context.** A good boundary still leaves a chunk that says "the company's revenue grew by 3%" without saying which company. Chapter 3 covers the techniques that address that directly.

## Common misconceptions or mistakes

1. **Assuming semantic chunking is an upgrade.** On real, non-stitched documents, Vectara's study found fixed-size chunking as good or better, at a fraction of the cost.

2. **Expecting the overlap you configured.** The recursive splitter builds overlap from whole pieces. With paragraph-sized pieces larger than the overlap, you get none.

3. **Leaving breakpoint chunking uncapped.** The percentile threshold does not limit chunk length. Chroma's default semantic chunker averaged around 660 tokens and had the lowest recall in its table.

4. **Splitting code with prose separators.** The default separators cut a Python file on blank lines, which can separate a decorator or docstring from its function. Use the language-specific separator list.

## Sources

- LangChain text splitters source (`RecursiveCharacterTextSplitter` default separators, keep-separator default, merge and overlap logic, language-specific separators for Python and Markdown): https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/character.py
- LangChain text splitters base class (`_merge_splits`, default `len` length function): https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/base.py
- LangChain `MarkdownHeaderTextSplitter` source: https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/markdown.py
- LangChain docs, "Chunk documents for retrieval" (recursive splitter as the recommended default): https://docs.langchain.com/oss/python/langchain/chunking
- Chroma Research, "Evaluating Chunking Strategies for Retrieval" (chunkers compared, modified separators, results table, run times, cluster chunker re-computation, Kamradt default threshold): https://research.trychroma.com/evaluating-chunking
- Qu, Bao and Tu, "Is Semantic Chunking Worth the Computational Cost?" (breakpoint and clustering chunkers, λ distance, stitched vs real datasets, F1@5 results, conclusions and limitations): https://arxiv.org/abs/2410.13070
