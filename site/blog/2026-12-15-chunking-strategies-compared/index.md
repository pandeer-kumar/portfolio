---
title: "Chunking for retrieval: what each strategy cuts, and what it costs"
hook: "Two published evaluations found chunk size mattered more than chunk intelligence; here is the mechanism behind each strategy and the numbers."
domain: "Retrieval and knowledge"
format: landscape
tags: [rag, chunking, embeddings, retrieval]
chapters: 3
readTime: "35 min"
date: 2026-12-15
aiGenerated: true
---

Every retrieval system searches chunks, not documents, and the boundaries between chunks are fixed before any question is asked. Each chunk becomes one vector, so a chunk can only be found for roughly one thing, and anything it refers to outside itself is invisible to search. Chunking decides what can be found.

This series compares the competing approaches mechanically: fixed-size windows and overlap, recursive splitters that follow the document's own structure, semantic chunkers that cut where embeddings jump, and two techniques that put lost context back into each chunk, late chunking and contextual retrieval. It walks through each algorithm with worked examples, then reads the published evaluations closely: what they measured, on what data, and where they disagree.

The short version is less exciting than the marketing: in both independent evaluations, chunk size explained more than chunk sophistication, and semantic chunking won mainly on artificially stitched documents. The useful version is in the details: which knobs matter, which defaults are bad, and when paying for an LLM per chunk is worth it.

```mermaid
flowchart LR
    D["Document"] -->|"where to cut"| B["Boundaries: fixed, recursive, semantic"]
    B -->|"chunk text"| X["Context repair: headings, late chunking, contextual retrieval"]
    X -->|"one vector per chunk"| I["Index"]
    I -->|"token-level recall and precision"| M["Measure on your own questions"]
```

*The series follows this pipeline: first how to measure, then where to cut, then how to restore what the cut removed.*

## Chapters

1. [What chunking decides, and how to measure it](01-what-chunking-decides.md): one vector per chunk, the recall–precision trade-off, token-level metrics, overlap arithmetic, and what fixed windows do to tables.
2. [Recursive and semantic chunkers, mechanically](02-recursive-and-semantic-chunkers.md): the recursive splitter line by line, breakpoint and clustering chunkers, and what Chroma's and Vectara's evaluations found.
3. [Putting context back: late chunking and contextual retrieval](03-putting-context-back.md): the lost-referent problem, pooling token vectors after attention, LLM-written chunk context, and how to choose.
