---
title: "Chunking for retrieval: what each strategy cuts, and what it costs"
hook: "Two published evaluations found chunk size mattered more than chunk intelligence; here is the mechanism behind each strategy and the numbers."
domain: "Retrieval and knowledge"
format: landscape
tags: [rag, chunking, embeddings, retrieval]
readTime: "35 min"
date: 2026-12-15
aiGenerated: true
---


Every retrieval system searches chunks, not documents, and the boundaries between chunks are fixed before any question is asked. Each chunk becomes one vector, so a chunk can only be found for roughly one thing, and anything it refers to outside itself is invisible to search. Chunking decides what can be found.

This article compares the competing approaches mechanically: fixed-size windows and overlap, recursive splitters that follow the document's own structure, semantic chunkers that cut where embeddings jump, and two techniques that put lost context back into each chunk, late chunking and contextual retrieval. It walks through each algorithm with worked examples, then reads the published evaluations closely: what they measured, on what data, and where they disagree.

The short version is less exciting than the marketing: in both independent evaluations, chunk size explained more than chunk sophistication, and semantic chunking won mainly on artificially stitched documents. The useful version is in the details: which knobs matter, which defaults are bad, and when paying for an LLM per chunk is worth it.

```mermaid
flowchart LR
    D["Document"] -->|"where to cut"| B["Boundaries: fixed, recursive, semantic"]
    B -->|"chunk text"| X["Context repair: headings, late chunking, contextual retrieval"]
    X -->|"one vector per chunk"| I["Index"]
    I -->|"token-level recall and precision"| M["Measure on your own questions"]
```

*The article follows this pipeline: first how to measure, then where to cut, then how to restore what the cut removed.*

## Part 1: What chunking decides, and how to measure it

A retrieval system never searches documents. It searches chunks: pieces of documents, each embedded into one vector and indexed on its own. Every decision about where a chunk starts and stops is made once, at indexing time, before anyone has asked a question. This part explains what that decision controls, why the same choice is good for one query and bad for the next, and how to measure it so that "chunk size 512 with 50 overlap" stops being folklore.

### The unit of retrieval is the chunk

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

### The basic trade-off: big chunks find more, small chunks waste less

Suppose the answer to a question is a 60-token passage inside a 1,200-token document. Compare two chunk sizes.

**Large chunks (800 tokens).** The 60-token answer sits inside a chunk with 740 tokens of other material. Its vector is mostly about the other material. When it is retrieved, it is likely to contain the whole answer, because the answer is rarely cut by a boundary. But it costs 800 tokens of prompt to deliver 60 tokens of value.

**Small chunks (100 tokens).** The answer fills most of one chunk, so that chunk's vector is close to the answer's meaning and it ranks highly. But the chance that a boundary falls inside the 60-token passage is now high. Roughly speaking, a boundary falls somewhere in a random 60-token window with probability 60/100 when boundaries are every 100 tokens. If the answer is split, each half is a weaker match than the whole.

So there are two quantities pulling in opposite directions:

- **Recall**: of the tokens that are actually needed, what fraction ended up in the retrieved chunks? Large chunks push this up.
- **Precision**: of the tokens retrieved, what fraction are actually needed? Small chunks push this up.

Precision matters for more than cost. The prompt has a fixed budget, so every irrelevant token retrieved displaces a token that could have been relevant, and the model has to pick the answer out of whatever surrounds it.

> **What to remember:** Chunk size trades recall (did you get the whole answer?) against precision (how much else did you pay for?). No single size wins both.

### Measuring it: token-level metrics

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

#### A worked example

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

### Fixed-size chunking and overlap, mechanically

The simplest chunker cuts every *N* tokens (or characters). LangChain's `TokenTextSplitter` is this: encode the text with a tokenizer, slice the token list into windows of `chunk_size`, step by `chunk_size − chunk_overlap`, and decode each window back to text.

**Overlap** exists to protect against the split-answer problem. With 400-token windows and 200 tokens of overlap, any passage of up to 200 tokens is guaranteed to sit entirely inside at least one chunk, because every 200-token stretch of the document is fully contained in some window. Without overlap, nothing is guaranteed: a 10-token passage can straddle a boundary.

The cost is the storage and the duplication arithmetic from the example above: with overlap *o* and size *s*, the index stores roughly *s / (s − o)* times the document's tokens. At 400/200 that is 2×. And because neighbouring chunks share content, they tend to be retrieved together, filling the top-*k* with near-duplicates.

Chroma's numbers show both sides. With `text-embedding-3-large`, the token splitter at 400 tokens scored recall 88.6% with 200 overlap and 89.2% with none, while IoU was 2.7% in both cases. Overlap bought nothing in recall there. With the much smaller `all-MiniLM-L6-v2` model, the token splitter at 250 tokens dropped from 82.4% recall with 125 overlap to 77.1% with none. The late-chunking paper ran a similar ablation with 256-token chunks and 16 tokens of overlap on four BEIR datasets and found no clear advantage either way.

So overlap helps when the embedding model is weak or chunks are small enough that boundaries frequently cut answers. With a strong model and moderate sizes, it mostly duplicates tokens.

#### What fixed-size chunking does to tables and code

Fixed windows know nothing about structure. Applied to a markdown table, a window can end in the middle of a row, so the next chunk begins with cells but no header row. A chunk that reads `| 2023 | 14.2 | 3.1 |` has lost the information that the columns are year, revenue and margin. Its vector is close to "some numbers", and no question about margin will find it.

Code fares similarly. A window that starts halfway through a function body contains statements that refer to parameters defined in a chunk the model will never see. This is this article' analysis of the mechanism, not a measured result, but it follows directly from one-vector-per-chunk: a chunk's vector can only reflect the text inside it.

```mermaid
flowchart TD
    T["Table with header row"] -->|"window boundary falls mid table"| A["Chunk A: header and first rows"]
    T -->|"remaining rows"| B["Chunk B: rows without header"]
    B -->|"embedded alone"| V["Vector means 'some numbers'"]
    Q["Question about margin in 2023"] -->|"low similarity"| V
```

*The rows a question needs end up in a chunk whose text no longer says what the columns mean, so its vector cannot match the question.*

Walk through it: the table is split, chunk A gets the header, chunk B gets the rows the question needs, and chunk B's vector carries no notion of "margin" because the word only appears in the header. The question about margin in 2023 retrieves chunk A (which mentions margin but not 2023's value) or nothing useful. Part 2 covers chunkers that respect structure. Part 3 covers techniques that put the lost context back into each chunk.

> **What to remember:** Overlap guarantees that short passages fit in one chunk, at the price of storage and near-duplicate results. Fixed windows break the structure that gives tables and code their meaning.

### What the evaluation tells you, and what it does not

Two studies give the clearest comparative numbers, and they disagree in an instructive way.

Chroma's study, across five corpora (a State of the Union address, Wikipedia text, chat logs, financial reports and PubMed articles; 472 questions over about 328,000 tokens), reported that the choice of chunker changed recall by up to 9 points. It found that LangChain's `RecursiveCharacterTextSplitter` at about 200 tokens with no overlap performed consistently well across metrics, and that some popular default settings, such as 800-token chunks with 400 overlap, gave poor recall-efficiency trade-offs.

Vectara's 2024 study, "Is Semantic Chunking Worth the Computational Cost?", compared fixed-size chunking with two semantic chunkers on document retrieval, evidence retrieval and answer generation. Semantic chunking won clearly only on artificially "stitched" documents, built by concatenating short unrelated documents so that topic boundaries were sharp. On real documents, fixed-size chunking was as good or better.

Read together, the studies say that how you measure decides what wins. Part 2 goes through both in detail. Two caveats apply to everything in this article:

- **Both evaluations use synthetic questions or synthetic documents.** Chroma's questions are LLM-written, which the authors flag as having a specific style. Vectara's strongest semantic-chunking wins come from stitched documents with artificially high topic diversity, which the authors also flag.
- **Retrieval metrics are not answer quality.** In Vectara's answer-generation experiment, the three chunkers produced BERTScores within 0.01 of each other on every dataset. Better chunks do not automatically produce better answers, because the model can often recover from imperfect context.

> **What to remember:** Published chunking comparisons are small, synthetic and metric-dependent. Use them to know which knobs matter, then measure on your own documents and questions.

## Part 2: Recursive and semantic chunkers, mechanically

Fixed-size windows cut text wherever the count runs out, which breaks sentences, tables and functions. Two families of chunkers try to cut in better places. Recursive splitters use the document's own punctuation and structure as a hierarchy of preferred cut points. Semantic chunkers embed the text and cut where the meaning shifts. This part shows how each works line by line, what the published evaluations found when they were compared, and why the more expensive family often loses.

### The recursive splitter: a hierarchy of cut points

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

#### Making the hierarchy structure-aware

The separator list is the whole policy, so changing the list changes what the splitter respects. LangChain ships language-specific lists. For Python, the strongest separators are `"\nclass "` and `"\ndef "`, then blank lines, lines, spaces. For Markdown, the strongest is a heading (`"\n#{1,6} "`), then the end of a fenced code block, then horizontal rules, then paragraphs. Chroma's study did something similar for prose: it added `"."`, `"?"` and `"!"` after the line break, so that oversized paragraphs are split at sentence ends before falling back to spaces.

A separate tool, `MarkdownHeaderTextSplitter`, splits on chosen header levels and attaches the headers as metadata to each chunk. That keeps "which section is this from?" available for filtering or for prepending to the chunk text.

None of these protects a table. A Markdown table is a block of lines with no blank lines inside, so the recursive splitter treats it as one paragraph. If it fits, it stays whole, which is good. If it is larger than `chunk_size`, the fallback splits it on line breaks, and every row after the cut loses its header. Protecting tables takes an extra step, such as repeating the header row in each piece or keeping tables as single oversized chunks. That is this article' practical recommendation; neither study evaluated it.

> **What to remember:** The recursive splitter cuts at the strongest boundary that fits, merges greedily, and builds overlap from whole pieces, so the overlap you get can be less than you asked for. Its separator list is its entire policy.

### Breakpoint semantic chunking: cut where the meaning jumps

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

### Clustering and LLM chunkers

Two more expensive designs try to fix the breakpoint method's local view, where each decision looks only at one gap.

**Clustering chunkers** group sentences globally. Chroma's `ClusterSemanticChunker` splits the text into pieces of at most 50 tokens, embeds them all, and uses dynamic programming to choose the segmentation that maximises the total similarity among the pieces within each chunk, subject to a maximum chunk length. Vectara's study used a clustering variant whose distance mixes position and meaning: *d* = λ·*d*<sub>pos</sub> + (1 − λ)·*d*<sub>cos</sub>, where *d*<sub>pos</sub> is how far apart two sentences are in the document (normalised by document length), *d*<sub>cos</sub> is their cosine distance, and λ between 0 and 1 sets how much physical proximity matters. With λ = 1 it degenerates into fixed-size chunking. With λ = 0 it groups sentences purely by meaning, even if they are far apart.

**LLM chunkers** ask a language model where to cut. Chroma's version splits the text into 50-token pieces, labels them, and asks the model to return the labels after which a new chunk should begin.

Both are slower. Chroma reports chunker run times from almost instantaneous for the simple splitters to tens of minutes for the LLM chunker on its corpora. The clustering chunker also has a less obvious cost the authors point out: because it optimises globally, adding text to a document can change chunk boundaries that were already indexed.

### What the evaluations found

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

## Part 3: Putting context back: late chunking and contextual retrieval

However well a chunker picks its boundaries, each chunk is embedded alone, so anything it refers to outside itself is invisible to its vector. "Its more than 3.85 million inhabitants make it the European Union's most populous city" does not contain the word Berlin, and its vector does not know it is about Berlin. This part covers two techniques that give each chunk back the context its boundaries removed: late chunking, which changes how chunk vectors are computed, and contextual retrieval, which changes the chunk text before it is indexed. They solve the same problem at very different costs.

### The lost-referent problem, measured

The late-chunking paper opens with a three-sentence Wikipedia-style passage about Berlin, chunked by sentence, and measures each chunk's cosine similarity to the query "Berlin" using `jina-embeddings-v2-small-en`:

| Chunk | Embedded alone | Embedded with the document's context |
| --- | --- | --- |
| "Berlin is the capital and largest city of Germany…" | 0.849 | 0.850 |
| "Its more than 3.85 million inhabitants make it…" | 0.708 | 0.825 |
| "The city is also one of the states of Germany…" | 0.754 | 0.850 |

The first sentence names Berlin, so it scores well either way. The second and third refer to it only as "its" and "the city". Embedded alone, they drop to 0.71 and 0.75. Embedded with access to the whole passage, they rise to 0.82 and 0.85, nearly level with the sentence that names Berlin.

This is the **lost-referent problem**: pronouns, definite descriptions ("the company", "this method") and section-level facts (which product, which year, which customer) live outside the chunk. Smaller chunks, which part 1 showed are better for precision, make it worse, because more chunks lose their referents.

> **What to remember:** A chunk embedded alone cannot know what "it", "the city" or "the company" refer to. The smaller the chunks, the more of them have this problem.

### Late chunking: embed first, split second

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

#### Requirements and the long-document case

Late chunking has two hard requirements, both stated in the paper.

- **A mean-pooling embedding model.** Pooling over spans only makes sense if the model's own pooling is an average over tokens. Models that use a single special token's vector as the embedding do not have a natural per-span equivalent.
- **A long context window.** The document has to fit. The paper's main model, `jina-embeddings-v2-small`, accepts 8,192 tokens, about ten pages.

For documents longer than the window, the paper's "long late chunking" splits the token sequence into **macro chunks** that each fit the window, adds a stretch of overlap tokens from the neighbouring region to each one for context, runs the model on each macro chunk, and keeps only the non-overlapping token vectors. Context then flows within each macro chunk but not across them.

#### What it measured

The paper evaluated four small BEIR retrieval datasets (SciFact, NFCorpus, FiQA and TREC-COVID) with three mean-pooling models and three chunkers, scoring nDCG@10 (a ranking metric from 0 to 100 where higher means relevant documents appear earlier). Chunk results were mapped back to documents by keeping each document's best chunk. Averaged over models and datasets:

| Chunker | Naive chunking | Late chunking |
| --- | --- | --- |
| Fixed 256 tokens | 52.2 | 54.0 |
| 5 sentences | 52.4 | 54.3 |
| Semantic boundaries | 52.4 | 53.8 |

The gains are 1.5 to 1.9 points absolute, or roughly 3% relative. They are not uniform. With `jina-embeddings-v2-small` on NFCorpus and fixed 256-token chunks, late chunking moved nDCG@10 from 23.5 to 30.0. With `nomic-embed-text-v1` on SciFact it moved from 70.7 to 70.6, a slight loss. The paper also reports that late chunking does not help on synthetic needle-in-a-haystack tasks where the surrounding text is irrelevant, and that for some reading-comprehension datasets naive chunking wins at large chunk sizes. Larger chunks already contain more of their own context, so there is less to gain.

> **What to remember:** Late chunking computes chunk vectors from token vectors that already saw the whole document. It costs one long forward pass instead of many short ones, and gains a few points of nDCG, mostly for small chunks.

### Contextual retrieval: rewrite the chunk before indexing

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

#### What it measured, and what it cost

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

### Choosing between them

The two techniques are not mutually exclusive, but they have different costs and different reach. The comparison below is this article' synthesis of the two sources.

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

A cheaper third option sits between them and needs no model at all: prepend the document title and section heading path to each chunk before embedding ("Annual report 2023 > Financial results > Q2"). This is this article' suggestion, not something either study measured. It recovers document-level and section-level referents (which company, which section) but not sentence-level ones (what "it" refers to). If your documents have good titles and headings, it is the first thing to try, and `MarkdownHeaderTextSplitter` from part 2 already produces the headings as metadata.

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

**Token-level metrics need exact excerpts.** Building them requires either a human or an LLM to mark the exact spans that answer each question. LLM-generated excerpts are cheap but share the generator's blind spots. For a production evaluation, a few hundred human-checked questions from real user logs are worth more than thousands of synthetic ones.

**Precision is not everything.** A chunker that maximises token precision produces tiny chunks that may each be too small to be understood without their neighbours. The model reading the retrieved text needs enough surrounding context to use it. Some systems retrieve small chunks for matching and then expand each hit to its parent section before generation; that is a different trade-off from picking one chunk size.

**Chunk size interacts with the embedding model.** The overlap results above flip between a large and a small embedding model. A chunking configuration tuned with one model is not portable to another.

**Re-chunking means re-embedding.** Changing the chunker invalidates every vector in the index. For a large corpus, that is a real cost to keep in mind before experimenting in production.
**Recursive splitting is cheap and predictable,** and its separator list can encode a lot of structure for free. Its weakness is anything that has structure without separators, such as long tables or deeply nested code.

**Semantic chunkers cost embedding calls and indexing time,** and the breakpoint version needs a length cap to avoid giant chunks. They are worth trying when your documents really are concatenations of unrelated topics: chat transcripts that switch subjects, scraped pages with many unrelated sections, email threads.

**LLM chunkers buy recall with latency and money.** For a corpus that is indexed once and queried heavily, that can be worth it. For a corpus that changes constantly, re-chunking with an LLM on every update rarely is.

**Neither family repairs lost context.** A good boundary still leaves a chunk that says "the company's revenue grew by 3%" without saying which company. Part 3 covers the techniques that address that directly.
**Late chunking locks you into a model family.** It only works with long-context, mean-pooling embedding models, and its benefit varied across the three models tested, from clear gains to none.

**Contextual retrieval's cost scales with chunks, not documents.** Halving chunk size doubles the number of LLM calls. Prompt caching reduces the cost of re-reading the document, but not the per-chunk output generation.

**Generated context can be wrong.** An LLM summarising where a chunk fits can misattribute it, and that error is then indexed and shown to the answering model as if it were source text. Keep the generated context visibly separate from the original chunk text so it can be audited.

**Neither replaces a good evaluation.** Both papers report averages over a handful of datasets; both note cases where their method did not help. The only reliable way to choose is the token-level evaluation from part 1, run on your own documents and real questions.

## Common misconceptions or mistakes

1. **Evaluating chunking with document-level recall.** If any chunk from the right document counts as a hit, 800-token and 200-token chunks can look identical while delivering four times different amounts of irrelevant text.

2. **Copying a default chunk size and overlap.** Defaults such as 1,000 characters with 200 overlap, or 800 tokens with 400, were chosen for convenience. Chroma found some popular defaults among the worst recall-efficiency trade-offs it measured.

3. **Mixing characters and tokens.** LangChain's text splitters measure length with Python's `len` by default, which counts characters, not tokens. A "1,000" chunk is roughly 250 tokens of English, and far fewer for code or non-Latin scripts.

4. **Adding overlap reflexively.** With a strong embedding model and moderate chunk sizes, overlap mostly doubles storage and fills the top-*k* with near-duplicates. Measure it before paying for it.
1. **Assuming semantic chunking is an upgrade.** On real, non-stitched documents, Vectara's study found fixed-size chunking as good or better, at a fraction of the cost.

2. **Expecting the overlap you configured.** The recursive splitter builds overlap from whole pieces. With paragraph-sized pieces larger than the overlap, you get none.

3. **Leaving breakpoint chunking uncapped.** The percentile threshold does not limit chunk length. Chroma's default semantic chunker averaged around 660 tokens and had the lowest recall in its table.

4. **Splitting code with prose separators.** The default separators cut a Python file on blank lines, which can separate a decorator or docstring from its function. Use the language-specific separator list.
1. **Thinking late chunking changes what the model reads.** The stored chunk text is identical to naive chunking. Only the vector used for matching changes, so the answering model still sees "Its more than 3.85 million inhabitants…" without "Berlin".

2. **Applying late chunking with a CLS-pooling model.** The span-averaging step assumes the model's embedding is a mean over tokens. With a model that uses one special token's output, pooled spans are not what the model was trained to produce.

3. **Quoting the 67% figure without its conditions.** It combines contextual embeddings, contextual BM25 and a reranker, is measured as failure rate at top-20, and comes from the vendor's own evaluation.

4. **Generating context without caching the document.** Without prompt caching, each chunk call re-reads the full document, multiplying input cost by the number of chunks per document.

## Sources

- Chroma Research, "Evaluating Chunking Strategies for Retrieval" (token-level recall, precision, IoU; corpora; results tables; limitations): https://research.trychroma.com/evaluating-chunking
- Qu, Bao and Tu, "Is Semantic Chunking Worth the Computational Cost?" (arXiv 2410.13070; stitched vs real documents; answer-generation BERTScores): https://arxiv.org/abs/2410.13070
- Günther et al., "Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models" (arXiv 2409.04701; overlap ablation, Appendix A.2): https://arxiv.org/abs/2409.04701
- LangChain text splitters source (`TextSplitter` defaults: `chunk_size=4000`, `chunk_overlap=200`, `length_function=len`): https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/base.py
- LangChain docs, "Chunk documents for retrieval" (`RecursiveCharacterTextSplitter` as the recommended default): https://docs.langchain.com/oss/python/langchain/chunking
- LangChain text splitters source (`RecursiveCharacterTextSplitter` default separators, keep-separator default, merge and overlap logic, language-specific separators for Python and Markdown): https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/character.py
- LangChain `MarkdownHeaderTextSplitter` source: https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/markdown.py
- Anthropic, "Introducing Contextual Retrieval" (prompt, contextual BM25, failure-rate results, reranking setup, cost estimate): https://www.anthropic.com/news/contextual-retrieval