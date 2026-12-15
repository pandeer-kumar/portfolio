---
title: "Document understanding: OCR pipelines vs end-to-end VLMs for PDFs, tables and forms"
hook: "Classic OCR pipelines read every character but lose the structure; vision-language models recover the structure but can invent text that is not on the page. The best current systems combine them, and the right choice depends on whether a wrong digit or a scrambled table costs you more."
domain: "Multimodal"
format: landscape
tags: [ocr, document-ai, vlm, pdf, tables]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

A large share of the information organizations care about lives in documents designed for people to look at, not for programs to read: PDFs of contracts and papers, scanned invoices, forms filled in by hand, statements with tables that span pages. Getting that information into a form a language model or a database can use is document understanding, and it has become a central part of retrieval-augmented generation, data extraction and agent workflows.

There are two broad families of approach. Pipelines run optical character recognition (OCR) to get the text and its positions, then use further models for layout, tables and fields. End-to-end vision-language models (VLMs) look at the page image and produce the desired output, plain text, markdown, or structured fields, directly. Between them sit hybrids that give a VLM both the image and whatever text the PDF itself contains.

This article surveys the landscape: how pipelines work and where they break; the line of OCR-free models from Donut and Nougat to general VLMs and specialized ones like olmOCR; what the published cost figures say; and the failure mode that matters most when choosing, the difference between an OCR error and a VLM hallucination. A small example shows how a VLM's output can be checked against the PDF's own text layer.

```mermaid
flowchart LR
    D["PDF or scan"] -->|"text layer, if born-digital"| TL["Embedded text"]
    D -->|"render page image"| IMG["Page image"]
    IMG -->|"OCR, layout, table models"| PIPE["Pipeline output"]
    IMG -->|"vision-language model"| VLM["End-to-end output"]
    TL -->|"anchor the VLM"| HYB["Hybrid output"]
    IMG -->|"image plus text"| HYB
    PIPE -->|"text, tables, fields"| OUT["Structured result"]
    VLM -->|"text, tables, fields"| OUT
    HYB -->|"text, tables, fields"| OUT
```

*Three routes from a document to structured output: a pipeline of OCR and layout models, a single VLM, or a hybrid that gives the VLM the PDF's text as well as its image.*

## Part 1: What makes documents hard

### Born-digital versus scanned

The first distinction is whether a PDF contains text at all. A born-digital PDF, exported from a word processor or typesetting system, contains the characters and their positions; extracting them needs no recognition. A scanned PDF is a picture of a page and contains no text until something recognizes it. Many real collections mix both, and some born-digital PDFs contain text that is wrong or useless: fonts with broken character mappings, text drawn as vector shapes, or invisible OCR layers added by a scanner years ago.

Even a clean text layer is not the document. The olmOCR authors, describing what the pypdf library extracts from a PDF's internals, call it highly noisy: reading order is not preserved, and main content is interwoven with boilerplate and rendering artifacts. A two-column paper may come out line by line across both columns; a table becomes a stream of numbers; headers, footers and page numbers land in the middle of sentences.

### Structure is the hard part

Recognizing characters is largely solved for clean printed text. What remains hard is structure:

- **Reading order.** Columns, sidebars, footnotes, captions and floating figures must be put in the order a person would read them.
- **Tables.** Cells must be assigned to rows and columns, including merged cells, multi-line cells, tables without ruling lines, and tables that continue across pages.
- **Forms.** Field labels must be paired with their values, checkboxes read, and handwriting recognized.
- **Equations and special content.** Mathematics, chemical formulas, charts and diagrams need their own representations.
- **Quality.** Skewed scans, low resolution, stamps, handwriting over print, and old typefaces all degrade recognition.

DocVQA (Mathew et al., 2020), a benchmark of 50,000 questions on more than 12,000 document images, made the point early: existing models did reasonably on some question types but fell far short of human accuracy of 94.36%, and needed to improve specifically on questions where understanding the document's structure is crucial.

### Handwriting and forms

Forms add their own difficulties. Printed labels are easy to read, but the values next to them are often handwritten, in boxes too small for the writing, over printed guide lines, or with corrections crossed out. Checkboxes and radio buttons must be read as marks rather than text, and their meaning depends on which label they sit next to. A form may also be partly born-digital, a fillable PDF whose field values sit in the file's form data rather than in its page text, in which case the cleanest extraction reads those fields directly and recognition is unnecessary. Telling these cases apart is the first step of any form pipeline, because the right method differs completely between a filled-in digital form, a printed form completed by hand and a photographed one.

> **What to remember:** Born-digital PDFs contain text but in a noisy order mixed with boilerplate; scans contain none until recognized. Character recognition on clean print is largely solved; the hard parts are reading order, tables, forms, equations and degraded scans, which is where approaches differ.

## Part 2: OCR pipelines

### The stages

A classic pipeline breaks the problem into stages, each handled by a dedicated tool or model:

1. **Pre-processing.** Detect orientation, deskew, denoise and binarize scanned pages.
2. **Layout analysis.** Detect regions, text blocks, titles, tables, figures, headers and footers, and determine reading order.
3. **Text recognition.** Run OCR on text regions to get words with positions and confidence scores. For born-digital pages, take text from the PDF instead.
4. **Table structure recognition.** Find rows, columns and cells within table regions and assign recognized text to cells.
5. **Specialized recognizers.** Handle equations, handwriting or checkboxes where needed.
6. **Assembly.** Combine everything into the output format, markdown, HTML or JSON.

The olmOCR paper describes current pipeline systems such as MinerU and Marker as composed of multiple ML components, for example section segmentation and table parsing, chained together, with others such as Grobid tailored to scientific papers.

### Layout-aware models on top of OCR

For understanding rather than transcription, extracting fields from an invoice, classifying a form, answering questions, a family of models takes OCR output as input along with layout and image information. LayoutLMv3 (Huang et al., 2022) is a representative: a multimodal Transformer pre-trained on text, layout and image with unified masking objectives and a word-patch alignment objective. It reached state-of-the-art results on text-centric tasks such as form understanding, receipt understanding and document visual question answering, and on image-centric tasks such as document classification and layout analysis. Models in this family depend on OCR for their text input.

### Strengths and weaknesses

Pipelines have properties that matter in production. Each stage can be measured, tuned and replaced separately. OCR engines report per-word confidence and bounding boxes, so every extracted value can be traced to a location on the page and low-confidence values can be routed to a person. Errors are of a recognizable kind: a misread character, a merged word, a missed region. And on CPU-friendly engines, they can be cheap.

Their weakness is that errors compound. A layout model that misses a table region sends its contents to the text stream; a reading-order mistake scrambles a paragraph; an OCR error in a field label breaks the pairing with its value. Donut's authors list the problems of relying on OCR: high computational cost of the OCR step, inflexibility of OCR models across languages and document types, and propagation of OCR errors to later stages. Each new document type tends to need new rules or fine-tuning somewhere in the chain.

```mermaid
flowchart LR
    P["Page image"] -->|"deskew, denoise"| L["Layout detection"]
    L -->|"text regions"| O["OCR with confidence and boxes"]
    L -->|"table regions"| T["Table structure model"]
    L -->|"reading order"| A["Assembly"]
    O -->|"words"| A
    T -->|"cells"| A
    A -->|"markdown or JSON"| R["Result traceable to page positions"]
```

*An OCR pipeline: separate stages for layout, text, tables and assembly, with confidence scores and positions that make every value traceable.*

> **What to remember:** Pipelines chain pre-processing, layout analysis, OCR, table structure and assembly; layout-aware models like LayoutLMv3 build understanding on OCR output. They give confidences and bounding boxes for every value and fail in recognizable ways, but errors compound across stages and new document types need new tuning.

## Part 3: End-to-end models

### Donut: OCR-free document understanding

Donut (Kim et al., 2021) was an early demonstration that the OCR stage could be removed. It is a Transformer that reads the document image and generates the desired output, such as a JSON of extracted fields, directly, trained with a simple cross-entropy objective. Its authors reported state-of-the-art speed and accuracy on several document understanding tasks, and provided a synthetic data generator so the model could be pre-trained for different languages and domains. Removing OCR removed its cost, its language limitations and its error propagation, at the price of needing training data for the end-to-end task.

### Nougat: papers to markup

Nougat (Blecher et al., 2023), from Meta AI, applied the same idea to scientific documents, converting page images into a markup language that preserves mathematics, which PDF text extraction loses. It also documented a failure mode that all generative document models share. The model sometimes falls into a repetition loop, repeating the last sentence or paragraph over and over, and cannot recover by itself. The authors observed this on 1.5% of test pages, with the frequency increasing for out-of-domain documents, and noted that non-Latin scripts caused immediate repetition. They added a detector based on the variance of the logits to stop such generations.

### General VLMs

Large general-purpose vision-language models can read documents without any document-specific training: given a page image and a prompt, they produce markdown, answer questions or fill a schema. They handle a wide range of layouts and languages, follow instructions about output format, and can reason about content, for example checking that line items sum to a total. OCRBench (Liu et al., 2023), which evaluated large multimodal models across 29 datasets of text recognition, scene text, document question answering, key information extraction and handwritten mathematics, found real strengths alongside weaknesses with multilingual text, handwriting, non-semantic text such as random character strings, and mathematical expressions.

### Specialized VLMs: GOT and olmOCR

A newer line fine-tunes vision-language models specifically for document conversion. GOT (Wei et al., 2024) is a 580M-parameter end-to-end model that treats plain text, formulas, tables, charts, sheet music and geometric shapes all as characters to recognize, and can output plain or formatted text such as markdown or TikZ, with region-level recognition guided by coordinates.

olmOCR (Poznanski et al., 2025), from the Allen Institute for AI, fine-tuned Qwen2-VL-7B-Instruct on 260,000 pages from over 100,000 crawled PDFs, including graphics, handwriting and poor scans, to produce clean plain text in natural reading order with structure such as sections, tables, lists and equations preserved. On their benchmark, it outperformed general VLMs including GPT-4o, Gemini Flash 2 and Qwen-2.5-VL. Its approach is a hybrid, discussed in Part 5.

```mermaid
flowchart TD
    I["Page image"] -->|"task-specific training"| DO["Donut: image to JSON"]
    I -->|"scientific papers"| NO["Nougat: image to markup"]
    I -->|"prompt, no document training"| GV["General VLM"]
    I -->|"fine-tuned for conversion"| SV["GOT, olmOCR"]
    NO -->|"failure mode"| REP["Repetition loops"]
    GV -->|"failure mode"| HAL["Plausible invented text"]
```

*End-to-end models from task-specific (Donut, Nougat) to general VLMs and specialized fine-tuned VLMs, with their characteristic failure modes.*

> **What to remember:** Donut showed OCR could be dropped; Nougat converted papers to markup but looped on 1.5% of pages, more out of domain. General VLMs read documents from a prompt but OCRBench found weaknesses on multilingual text, handwriting, non-semantic text and maths. Specialized fine-tuned VLMs like GOT and olmOCR now lead on conversion benchmarks.

## Part 4: Cost

### Published figures

The olmOCR paper includes a cost comparison for converting a million PDF pages, measured on samples of their data with prices as of early to mid 2025: L40S GPUs at an estimated $0.79 per hour and H100s at $2.69 per hour, and API list prices.

| Method | Cost per million pages |
|---|---|
| GPT-4o, API | $12,480 |
| GPT-4o, batch API | $6,240 |
| Marker v1.7.5 (force OCR), H100 | $1,484 |
| Mistral OCR API | $1,000 |
| MinerU, L40S | $596 |
| Gemini Flash 2, API | $499 |
| Gemini Flash 2, batch | $249 |
| olmOCR, L40S | $176 |
| olmOCR, H100 | $178 |

The spread is about 70 times between the most and least expensive. For a collection of a few thousand documents the differences hardly matter; for corpus-scale conversion, such as the trillions of tokens olmOCR was built to unlock for language model training, they decide what is feasible. The olmOCR figure includes a measured 12% retry rate. Prices change quickly, and these numbers describe a particular date and setup; the relative ordering is more durable than the absolute figures.

### What drives cost

For VLM approaches, cost scales with tokens: image tokens in, text tokens out. Rendering pages at higher resolution helps small text but multiplies input tokens; olmOCR renders pages to a maximum of 1,024 pixels on the long edge. Output length depends on how much text the page holds. For pipelines, cost depends on how many models run per page and whether they need GPUs. A practical system often mixes: use the cheap path for pages where it works, such as clean born-digital text, and the expensive path only for pages that need it.

### Data residency

Cost is not the only constraint. The olmOCR authors point out that the best proprietary VLMs may be infeasible when PDFs cannot be sent to external APIs. Contracts, medical records and financial statements often fall in that category, which favours pipelines or open models that run on infrastructure the organization controls.

> **What to remember:** Published costs for a million pages ranged from $12,480 for GPT-4o's API to $176 for olmOCR on an L40S, about 70 times, as of early to mid 2025. VLM cost scales with image and output tokens. Documents that cannot leave your infrastructure rule out external APIs regardless of price.

## Part 5: Hallucination and the hybrid answer

### Two kinds of error

The deepest difference between the approaches is how they fail. An OCR engine that misreads a character produces a substitution, an `8` for a `3`, usually with low confidence and at a known position on the page. The error is local, detectable, and of the kind a reviewer expects. A generative model that misreads a page can produce text that is fluent, plausible and absent from the document: a completed sentence where the page was cut off, a corrected number, a caption for an image, or a paragraph invented to fill an illegible region. Nothing in the output marks it as invented.

The olmOCR authors describe exactly this. Prompting GPT-4o with only the page image, they found it prone to omitting content, rewriting or completing content in a manner unfaithful to the original, and captioning images when not asked; with the image alone, models tended to complete unfinished sentences or invent larger texts when the image was ambiguous.

### Document anchoring

Their solution, which they call document anchoring, combines the two sources. For born-digital PDFs, the text blocks and their positions extracted by pypdf, noisy as they are, are added to the VLM's prompt alongside the page image. The text layer is reliable about which characters are on the page but wrong about their order; the image shows the order and structure. Given both, the model can use the text layer to read accurately and the image to arrange correctly. They found prompts built this way produced significantly fewer hallucinations, and the pipeline still performs well on scans with no text layer. They used anchored GPT-4o outputs to create the training data for olmOCR's own model.

### Checking output against the text layer

The same idea can be used after the fact, as a check. If a page has a text layer, every word and number in a VLM's transcription should appear in it, and every word in it should appear in the transcription, even if the order differs. The script compares two hand-made transcriptions of an invoice, one faithful and one with three errors, against a jumbled text layer, counting tokens in each without regard to order:

```text
vlm_good: 36 tokens | invented ['Item'] | missing [] | numbers not on page []
vlm_bad : 37 tokens | invented ['20981', 'Item', '744.50', 'correspondence'] | missing ['20931', '744.40'] | numbers not on page ['20981', '744.50']
  row qty 12 x 45.00 = 540.00 vs stated 540.00: ok
  row qty 8 x 93.05 = 744.40 vs stated 744.50: MISMATCH
```

The faithful transcription adds only a table header, `Item`, which the model inferred for a column that has no label on the page; that is a structural addition, easy to allow. The faulty one changed the invoice number, changed an amount by ten cents, and completed a sentence that was cut off on the page. All three are caught by the bag-of-tokens comparison, two of them as numbers not on the page. A second check uses the structure that only the VLM output has: the table rows can be parsed and their arithmetic verified, which catches the wrong amount independently of the text layer.

### Checks for scans

Scanned pages have no text layer to compare against. Other checks help: run a conventional OCR engine as well and compare numbers and key fields; verify arithmetic and internal consistency, such as totals, dates and identifiers with check digits; ask the VLM for bounding boxes and crop the page to verify specific values; and route low-agreement pages to human review. None is as strong as a text layer, which is why scanned, high-stakes documents remain the hardest case.

```mermaid
flowchart LR
    PDF["Born-digital PDF"] -->|"extract"| TL["Text layer: right characters, wrong order"]
    PDF -->|"render"| IM["Image: right order, no characters"]
    TL -->|"anchor prompt"| V["VLM"]
    IM -->|"input"| V
    V -->|"transcription"| C["Check against text layer"]
    C -->|"invented or missing tokens"| H["Flag for review"]
    C -->|"all tokens accounted for"| OK["Accept"]
```

*Document anchoring and its after-the-fact counterpart: the text layer supplies the characters, the image supplies the structure, and each checks the other.*

### Tables deserve their own checks

Tables concentrate both the value and the risk of document understanding. They are where pipelines most often fail, because cell boundaries without ruling lines and merged cells defeat structure recognition, and where VLMs most often help, because a model that sees the whole table can infer its structure as a person does. They are also where a single invented or shifted value does the most damage, since a number in the wrong column is still a plausible number. Useful checks are structural: every row has the same number of cells as the header; totals and subtotals add up; numeric columns contain numbers; and, for born-digital pages, the multiset of numbers in the extracted table matches the multiset of numbers in the text layer's table region. A table that passes these is not guaranteed correct, but one that fails them is certainly wrong.

> **What to remember:** OCR errors are local substitutions with confidence scores; VLM errors can be fluent text that is not on the page. olmOCR's document anchoring feeds the PDF's text layer to the VLM with the image and markedly reduced hallucinations. The same text layer can check a transcription afterwards: in the example, a bag-of-tokens comparison caught all three injected errors.

## Part 6: Choosing an approach

### By document type

| Documents | Suggested approach | Reason |
|---|---|---|
| Clean born-digital text, simple layout | Text-layer extraction with layout heuristics | Cheapest and exact; no recognition needed |
| Born-digital with complex layout, tables, equations | Hybrid VLM with text-layer anchoring, or a specialized VLM | Needs structure; text layer allows checking |
| Scans for search or RAG | Specialized VLM or modern pipeline | Good reading order matters; occasional errors tolerable |
| Scans where each value matters (invoices, claims, forms) | Pipeline with confidences, or VLM plus OCR cross-check and human review | Errors must be detectable and traceable to the page |
| Very large corpora | Open specialized VLM on own GPUs | Cost per page dominates |
| Documents that cannot leave the organization | Pipeline or open models self-hosted | Rules out external APIs |

### By what errors cost

The most useful question is what a wrong output costs. For search and retrieval, a slightly wrong word in one chunk rarely matters, and a VLM's better reading order and table handling improve retrieval more than its occasional invention hurts it. For extraction into systems of record, one wrong digit in an account number or an amount can be expensive, and the deciding factors are whether errors can be detected and whether values can be traced to a location on the page. Pipelines provide that by construction; VLM approaches need checks added around them.

### Evaluate on your documents

Public benchmarks cover particular document mixes. Before choosing, assemble a few hundred pages that represent your collection, including the worst scans and the most complex tables, and measure what matters: field-level accuracy for extraction, reading-order and table fidelity for conversion, and above all the rate of invented content, which character error rates can hide. olmOCR-Bench's approach, simple pass-or-fail checks like unit tests on specific facts of each page rather than fuzzy matching or a model judge, is a practical template for building such a test set.

### Combine

Most mature systems combine approaches rather than choosing one. A router sends born-digital pages with simple layouts to text extraction, complex pages to a VLM anchored on the text layer, and scans to a VLM checked by OCR. Pages that fail checks go to a stronger model or a person. The decision is made per page, not per system.

### A per-page router

A router needs only a few cheap signals per page: whether a usable text layer exists, which can be tested by extracting it and checking that it contains real words in sensible proportions; how complex the layout is, which a lightweight layout detector or simple heuristics on the text layer's block positions can estimate; and how much the downstream use depends on exact values. With those, each page takes the cheapest path that meets its needs, and the checks from Part 5 decide whether its output is accepted or escalated.

```mermaid
flowchart TD
    P["Page"] -->|"usable text layer, simple layout"| T["Text-layer extraction"]
    P -->|"text layer, complex layout"| A["VLM anchored on text layer"]
    P -->|"no text layer"| S["VLM plus OCR cross-check"]
    T -->|"output"| C{"Checks pass?"}
    A -->|"output"| C
    S -->|"output"| C
    C -->|"yes"| OK["Accept"]
    C -->|"no"| H["Stronger model or human review"]
```

*Routing per page: cheap extraction where it suffices, anchored or cross-checked VLMs where needed, and escalation when checks fail.*

### Output formats for retrieval

When the destination is a retrieval system rather than a database, the output format matters as much as the accuracy. Markdown preserves headings, lists and simple tables in a form that both chunkers and language models handle well, and is the common target of conversion tools. Tables are the awkward case: a large table split across chunks loses its header row, so a retrieved chunk of numbers has no column names. Repeating the header in each chunk, or converting each row into a short sentence that names its columns, keeps chunks interpretable on their own. Page numbers and section titles carried as metadata on each chunk let answers cite where they came from, which matters for users checking an answer against the original document.

> **What to remember:** Choose by document type and by the cost of an error: VLMs for structure-heavy conversion where occasional errors are tolerable, pipelines or checked VLMs where every value matters. Evaluate on your own pages with unit-test style checks that catch invented content, and route per page rather than picking one approach for everything.

## Trade-offs and limitations

- **Pipelines are brittle across document types.** Each stage can fail, and new layouts often need new tuning.
- **VLMs can invent text.** Fluent additions and corrections are hard to detect without a reference such as a text layer or a second engine.
- **Repetition and truncation.** Generative models can loop or stop early; Nougat saw loops on 1.5% of pages, more out of domain.
- **Cost and residency.** Proprietary VLM APIs are the most expensive option in published comparisons and may be ruled out for sensitive documents.
- **Benchmarks are dated quickly.** Model quality and prices change fast; the cost table reflects early to mid 2025.
- **The grounding example is hand-made.** It shows the method on a constructed invoice, not a measured detection rate on real outputs; reworded or reordered numbers and scans without text layers need other checks.

## Common misconceptions or mistakes

- **"Born-digital PDFs don't need OCR, so extraction is solved."** The text layer has the characters but often scrambles reading order, interleaves boilerplate and loses table structure.
- **"VLMs have made OCR obsolete."** They lead on structure and conversion quality, but pipelines still offer per-value confidence and traceability that high-stakes extraction needs.
- **"Character error rate measures quality."** A low error rate can hide an invented sentence or a changed number; measure invented content and field accuracy directly.
- **"A VLM error looks like an OCR error."** OCR errors are local substitutions; VLM errors can be fluent text that was never on the page.
- **"The most expensive model is the most accurate."** On olmOCR's benchmark a fine-tuned 7B model outperformed GPT-4o, at a small fraction of the cost.
- **"Pick one approach for the whole collection."** Routing per page, by text layer, layout complexity and stakes, works better than any single method.

## Sources

- Mathew, Karatzas and Jawahar, "DocVQA: A Dataset for VQA on Document Images" (2020): https://arxiv.org/abs/2007.00398
- Huang et al., "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking" (2022): https://arxiv.org/abs/2204.08387
- Kim et al., "OCR-free Document Understanding Transformer" (Donut, 2021): https://arxiv.org/abs/2111.15664
- Blecher et al., "Nougat: Neural Optical Understanding for Academic Documents" (2023): https://arxiv.org/abs/2308.13418
- Liu et al., "OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models" (2023): https://arxiv.org/abs/2305.07895
- Wei et al., "General OCR Theory: Towards OCR-2.0 via a Unified End-to-end Model" (GOT, 2024): https://arxiv.org/abs/2409.01704
- Poznanski et al., "olmOCR: Unlocking Trillions of Tokens in PDFs with Vision Language Models" (2025): https://arxiv.org/abs/2502.18443
