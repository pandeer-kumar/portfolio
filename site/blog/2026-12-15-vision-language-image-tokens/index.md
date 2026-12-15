---
title: "How vision-language models turn an image into tokens: patches, projectors, resamplers and dynamic resolution"
hook: "A 1920×1080 screenshot can become 64 tokens, 576, or 2,691, depending on the design. That choice decides whether the model can read the small text in it and what the image costs. A walk through the pipeline from pixels to the language model."
domain: "Multimodal"
format: deep-dive
tags: [vision-language, multimodal, vit, image-tokens, clip]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

A language model reads a sequence of vectors, one per token. To let it see an image, the image has to become vectors of the same width as the language model's word vectors, placed in the same sequence as the text. Every vision-language model (VLM) solves this the same way at a high level: cut the image into patches, encode the patches with a vision transformer, and convert the result into a sequence the language model can attend to.

The details differ, and they matter more than they look. The number of vectors an image becomes ranges from 32 to more than ten thousand depending on the design. That number sets how much fine detail survives: whether the model can read 10-point text in a screenshot or count the rows of a table. It also sets cost: every image vector is a token the language model must process, charged and computed like text.

This article follows an image through the pipeline: patching and the vision encoder, the connector that maps visual features into the language model, how resolution is handled, and what the token count costs. A small script computes token counts for the main designs on the same four images.

```mermaid
flowchart LR
    I["Image pixels"] -->|"resize or tile"| R["Model-sized image"]
    R -->|"cut into 14 px patches"| P["Patch grid"]
    P -->|"vision transformer"| F["One feature vector per patch"]
    F -->|"connector: project, merge or resample"| V["Visual tokens"]
    V -->|"placed in the text sequence"| L["Language model"]
    L -->|"generates"| T["Text answer"]
```

*Every VLM follows this path; the designs differ mainly in the resize step and the connector, which together decide how many visual tokens reach the language model.*

## Part 1: From pixels to patch features

The first half of the pipeline is a vision transformer, and its design was settled early.

### Patches are the image's words

The Vision Transformer (ViT), from Dosovitskiy and colleagues at Google (2020), showed that a standard transformer could classify images well without convolutions, if it was given the image as a sequence of patches. Its title states the idea: an image is worth 16×16 words. The image is cut into a grid of square patches, each patch's pixels are flattened and multiplied by a learned matrix to give one vector, and a position embedding is added to each so the transformer knows where the patch came from. From then on the transformer treats patches the way a language model treats tokens: every patch attends to every other.

The patch size fixes the trade-off between detail and sequence length. Most current vision encoders use 14-pixel patches. A 224×224 image becomes a 16×16 grid of 256 patches; a 336×336 image becomes 24×24, which is 576. Halving the patch size quadruples the number of patches, and since attention cost grows with the square of sequence length, encoders are trained at a fixed, modest resolution.

### What the patch vectors mean: contrastive pretraining

A ViT trained to classify ImageNet learns features useful for 1,000 object categories. VLMs need features that line up with language. Most open VLMs therefore use a vision encoder trained the way CLIP was. CLIP, from Radford and colleagues at OpenAI (2021), trained an image encoder and a text encoder together on 400 million image–caption pairs collected from the internet. The objective was to predict which caption goes with which image within a batch: the image's vector and its own caption's vector should be similar, and dissimilar to the other captions. After training, the image encoder's features describe what is in the image in terms that text can name, and CLIP matched the original ResNet-50's ImageNet accuracy zero-shot, without using any of its 1.28 million labelled training examples.

Contrastive training has a known gap, and it matters later. A caption describes the main content of an image. It rarely transcribes small text, gives exact counts or describes precise positions. Features learned this way are good at "a bar chart of quarterly revenue" and weaker at "the third bar is 4.2". VLMs that need to read documents and screenshots add training on such data later, and often fine-tune the encoder itself.

### Which layer's output is used

The encoder's last layer is shaped by its pretraining objective: for CLIP, by matching a whole-image summary to a caption. Designs differ in which layer they read, and some take an earlier layer's output to keep more patch-level detail, but in every case the output is a grid of vectors, one per patch, typically 1,024 or more dimensions wide. BLIP-2's paper gives the shape for a standard CLIP ViT-L/14 on a 224-pixel image: 257 vectors of 1,024 dimensions, the 256 patches plus one summary token.

```mermaid
flowchart TD
    A["336 x 336 image"] -->|"cut into 14 px squares"| B["24 x 24 grid, 576 patches"]
    B -->|"flatten and project each patch"| C["576 patch vectors"]
    C -->|"add 2D position embeddings"| D["Positioned patch vectors"]
    D -->|"24 transformer layers, all patches attend to all"| E["576 contextual features"]
    E -->|"read a late layer's output"| F["Features passed to the connector"]
```

*The vision encoder turns a fixed-size image into one feature vector per patch; the patch grid, not the pixel count, is what the rest of the model sees.*

> **What to remember:** A vision transformer cuts the image into patches, usually 14 pixels square, and produces one feature vector per patch: 576 for a 336-pixel image. Encoders trained CLIP-style on captions learn what is in an image well and fine text, counts and positions less well.

## Part 2: Connecting vision features to the language model

The vision features have the wrong width and the wrong meaning for the language model. The connector fixes both, and connector designs split into three families.

### Projection: one token per patch

The simplest connector maps each patch feature to the language model's embedding width with a small neural network, and inserts all of them into the sequence where the image appears. LLaVA-1.5 (Liu and colleagues, 2023) does this with a CLIP ViT-L encoder at 336 pixels and a two-layer MLP projection, replacing the original LLaVA's single linear layer, so every image becomes 576 tokens. The authors' note says the fully connected connector is "surprisingly powerful and data-efficient": their 13B model reached state-of-the-art results across 11 benchmarks using 1.2 million public training examples, trained in about a day on one 8-GPU server.

Projection keeps all the spatial information the encoder produced, which helps with detail. Its cost is that the token count is the patch count: double the resolution and the language model reads four times as many image tokens.

A common refinement merges neighbouring patches before projecting. Qwen2-VL compresses each 2×2 block of adjacent patch features into one token with an MLP after the vision encoder, a fourfold reduction. Its paper gives the result: a 224×224 image with 14-pixel patches becomes 66 tokens entering the language model, the 64 merged tokens plus markers for the start and end of the image.

### Resampling: a fixed number of learned queries

The second family produces a fixed number of tokens whatever the image size. A small set of learned query vectors cross-attends to the patch features: each query asks the patch grid for whatever information it was trained to find, and its answer becomes one visual token.

Flamingo (Alayrac and colleagues at DeepMind, 2022) introduced this as the Perceiver Resampler, which maps a large and variable number of visual features to 64 visual outputs. BLIP-2 (Li and colleagues at Salesforce, 2023) uses a Querying Transformer, or Q-Former, with 32 learned queries of 768 dimensions, which the paper contrasts with the 257 × 1,024 features of the frozen encoder. The Q-Former is pretrained so that the queries extract the visual information most relevant to text. BLIP-2 kept both the image encoder and the language model frozen and trained only this bridge; it outperformed the much larger Flamingo-80B by 8.7 points on zero-shot VQAv2 with 54 times fewer trainable parameters.

Resampling makes images cheap and their cost predictable. The cost is a bottleneck: 32 or 64 vectors must summarize everything, and what the queries learned to keep is what survives. A query trained mostly on captioning data keeps the gist and drops the fine print.

### Cross-attention: images outside the sequence

The third family does not put the image into the language model's token sequence at all. Flamingo inserts new cross-attention layers between the frozen language model's layers, through which text tokens attend to the resampled visual features. To avoid disturbing the pretrained language model at the start of training, each new layer's output is multiplied by tanh(α) with α initialized to 0, so the model begins exactly as the original language model and lets visual information in gradually as α is learned.

This keeps image tokens out of the self-attention sequence, so they do not take up context length, and allows any number of interleaved images. Most recent open VLMs have nonetheless moved to the projection approach, putting visual tokens directly into the sequence: it is simpler, lets every language model layer use the image through its ordinary attention, and has scaled well with more data.

```mermaid
flowchart TD
    F["Patch features from the encoder"] -->|"MLP per patch"| P["Projection: one token per patch"]
    F -->|"merge 2 x 2 then MLP"| M["Merged projection: one token per 4 patches"]
    F -->|"learned queries cross-attend"| R["Resampler: fixed 32 or 64 tokens"]
    P -->|"tokens in the sequence"| L["Language model self-attention"]
    M -->|"tokens in the sequence"| L
    R -->|"tokens in the sequence or via cross-attention"| L
```

*The connector decides the exchange rate between patches and tokens: one for one, four for one, or any number for a fixed handful.*

### How the language model learns to read them

Connectors are usually trained in stages. First the connector alone is trained on image–caption pairs, with the vision encoder and language model frozen, so that projected visual tokens land where the language model can interpret them. Then the connector and the language model, and sometimes the encoder, are trained on instruction data: questions about images with answers, including documents, charts and screenshots. Qwen2-VL describes a three-stage recipe of this shape, starting by training the vision encoder alone on image–text pairs.

The language model never sees pixels. What it learns is to treat certain positions in its input as visual evidence and to attend to them when the question requires it. How well it learns this depends on how much of the image survived the earlier steps.

> **What to remember:** Projection turns each patch (or each 2×2 group) into a token and keeps spatial detail; resamplers compress any image to a fixed 32 or 64 tokens; cross-attention keeps images out of the sequence entirely. Most recent open models project visual tokens into the sequence.

## Part 3: Resolution, the hard part

The encoder expects a fixed size, usually 224 or 336 pixels. Real images are a 1024×768 photo, a 1920×1080 screenshot or a 2480×3508 page scan. How a model bridges that gap decides what it can see.

### Squash to one square

Early designs resized every image to the encoder's square size, padding or stretching to fit. That works for photos of objects and fails for anything with fine detail. The script below computes how tall 12-pixel text, a typical size for interface text in a screenshot, becomes after resizing the whole image to 336 pixels on its long side:

```python
# What survives a fixed 336px resize: effective pixels per character of text.
print("\nheight of 12 px text after resizing the whole image to 336 px on its long side:")
for name, w, h in images[1:]:
    scale = 336 / max(w, h)
    print(f"  {name:<22} scale {scale:.2f}  ->  text {12*scale:4.1f} px tall, patch is 14 px")
```

```text
height of 12 px text after resizing the whole image to 336 px on its long side:
  photo 1024x768         scale 0.33  ->  text  3.9 px tall, patch is 14 px
  screenshot 1920x1080   scale 0.17  ->  text  2.1 px tall, patch is 14 px
  A4 scan 2480x3508      scale 0.10  ->  text  1.1 px tall, patch is 14 px
```

Text 2 pixels tall cannot be read by anything: the information is destroyed by the resize, before the model sees it. A 14-pixel patch would contain several lines of it. Qwen2-VL's paper names this as the motivation for its design: fixed input sizes limit the model's ability to capture information at different scales.

### Tiling: crops at native resolution

The first widely used fix was tiling. The LLaVA-1.5 paper describes a high-resolution variant, LLaVA-1.5-HD, built this way. The image is cut into crops of the encoder's native size, each crop is encoded separately, and a downscaled copy of the whole image is encoded too, so the model has both an overview and full-resolution detail. With a 336-pixel encoder and a limit of four crops, an image becomes five encodings of 576 tokens, 2,880 in all.

In LLaVA-1.5-HD, the crop features are merged back into one large feature map before being flattened, so the language model sees them in their spatial arrangement, and the overview features are concatenated alongside. Tiling reuses an encoder trained at one resolution, which is its appeal. Its weaknesses come from the crop boundaries: an object or a line of text split across two crops is seen in halves, and the number of crops is capped, so very large images are still downscaled before tiling.

### Dynamic resolution: native size, variable tokens

The cleaner fix is to let the encoder take the image at roughly its own size. Qwen2-VL's "Naive Dynamic Resolution" does this: the image is resized only to a multiple of 28 pixels (14-pixel patches, merged 2×2), and the number of visual tokens follows the image. Position information is handled with 2D rotary position embeddings instead of a fixed table of positions, so the encoder is not tied to one grid size. Images of different sizes are packed into one sequence for training, with the total length limited to control GPU memory.

Replacing a learned table of absolute positions with 2D rotary embeddings is the key enabling change. A learned table has one entry per grid position seen in training, so it cannot describe a grid larger than the training size without interpolation. Rotary embeddings encode position as a rotation that can be computed for any row and column, so the encoder can be applied to any grid and learns relative relationships between patches that hold at every size.

The image's aspect ratio is kept, nothing is split at an arbitrary boundary, and a small icon costs few tokens. The cost is that large images become very many tokens, so every such system has a cap: Qwen2-VL limited the tokens per video to 16,384 during training by lowering frame resolution, and production APIs scale large images down to a maximum.

### Four designs on four images

The script computes the token count of the same four images under each design:

```python
# How many tokens does an image become? Four designs, same images.
import math

def fixed_resize(w, h, side=336, patch=14):
    """LLaVA-1.5 style: squash or pad to one square, one token per patch."""
    return (side // patch) ** 2

def dynamic(w, h, patch=14, merge=2, max_tokens=None):
    """Qwen2-VL style: keep native size (rounded to 28 px), merge 2x2 patches into one token."""
    unit = patch * merge
    gw, gh = math.ceil(w / unit), math.ceil(h / unit)
    if max_tokens and gw * gh > max_tokens:
        s = math.sqrt(max_tokens / (gw * gh))
        gw, gh = max(1, math.floor(gw * s)), max(1, math.floor(gh * s))
    return gw * gh

def resampler(w, h, queries=64):
    """Flamingo / Q-Former style: a fixed set of learned queries, whatever the image."""
    return queries

def tiles(w, h, tile=336, patch=14, max_tiles=4):
    """Tiling: a downscaled overview plus up to max_tiles full-resolution crops."""
    per = (tile // patch) ** 2
    n = min(max_tiles, math.ceil(w / tile) * math.ceil(h / tile))
    return per * (1 + n)
```

```text
image                  fixed 336px  resampler  tiles<=4  dynamic  dynamic, cap 1600
icon 200x200                   576         64      1152       64                 64
photo 1024x768                 576         64      2880     1036               1036
screenshot 1920x1080           576         64      2880     2691               1590
A4 scan 2480x3508              576         64      2880    11214               1551
```

The columns show each design's character. Fixed resize and resamplers cost the same for every image, which wastes tokens on the icon and starves the page scan. Tiling spends a lot even on the icon, because it always adds the overview, and is capped for the scan. Dynamic resolution scales with the image: 64 tokens for the icon, 11,214 for the uncapped page scan, and a cap brings large images back to about 1,600 at the cost of downscaling them.

The dynamic column also matches a production system's published numbers. Anthropic's vision documentation lists the visual-token cost of several image sizes. On its high-resolution tier a 1920×1080 image costs 2,691 tokens, and a 1000×1000 image 1,296. Those are the counts a grid of 28-pixel cells gives: 69 × 39 and 36 × 36. The standard tier downsizes the 1920×1080 image to 1456×819 and charges 1,560 tokens.

```mermaid
flowchart LR
    S["1920 x 1080 screenshot"] -->|"squash to 336 px"| A["576 tokens, text 2 px tall"]
    S -->|"resampler"| B["64 tokens, gist only"]
    S -->|"overview plus 4 crops"| C["2,880 tokens, crops split lines"]
    S -->|"native size, 28 px cells"| D["2,691 tokens, text legible"]
    S -->|"native, capped near 1,600"| E["1,590 tokens, downscaled"]
```

*The same screenshot under five policies; only the ones that keep most of its pixels leave small text readable.*

> **What to remember:** Squashing to the encoder's fixed size destroys small text: 12-pixel text in a 1080p screenshot becomes 2 pixels tall. Tiling and dynamic resolution keep detail at the cost of thousands of tokens; dynamic resolution with 28-pixel cells turns a 1920×1080 image into 2,691 tokens.

## Part 4: What visual tokens cost

Once visual tokens enter the language model, they are processed like any other tokens, and they are usually the majority of the prompt.

### Prefill cost

Every token in the prompt passes through every layer of the language model during prefill, the phase that processes the input before generating. The matrix multiplications grow linearly with the number of tokens, and attention among them grows with its square:

```text
image prefill cost relative to a 576-token image:
      64 tokens: weights and MLPs   0.1x, attention among image tokens    0.0x
     576 tokens: weights and MLPs   1.0x, attention among image tokens    1.0x
   2691 tokens: weights and MLPs   4.7x, attention among image tokens   21.8x
  11214 tokens: weights and MLPs  19.5x, attention among image tokens  379.0x
```

For a few thousand tokens the linear term dominates in absolute terms, because the per-token matrix work of a large model is much bigger than attention at short lengths. For a page scan at native resolution, attention becomes significant too. Either way, one high-resolution screenshot costs as much compute as several pages of text, and a request with ten screenshots can spend most of its time on images.

### Context and memory

Visual tokens occupy context and key-value cache like text. An agent that takes a screenshot after every action and keeps them all in its history fills a 200,000-token context after about 75 screenshots at 2,691 tokens each, and each one stays in the cache for every later step. This is why computer-use agents commonly keep only the most recent few screenshots, and why production APIs cap the number and size of images per request; Anthropic's documentation lists limits on images per request and a maximum of 8,000 × 8,000 pixels per image.

### Price

APIs charge for visual tokens as input tokens. Anthropic's documentation works the arithmetic for a 1000×1000 image at 1,296 tokens: about $1.30 per thousand images at $1 per million input tokens, and about $5.18 per thousand at $4 per million. It also notes that the high-resolution tier can use up to roughly three times the visual tokens of the standard tier for the same image, and suggests the higher fidelity is worth it for computer use, screenshot understanding and dense documents. For a photo of an object, the extra tokens buy nothing.

### Not all visual tokens are used

A natural question is whether all those tokens are needed. Chen and colleagues ("An Image is Worth 1/2 Tokens After Layer 2", 2024) examined attention in LLaVA-1.5, QwenVL-Chat and Video-LLaVA and found that attention over visual tokens in the deeper layers is extremely inefficient: the model attends to them much less than their number suggests. Their method, FastV, uses the attention in an early layer to rank visual tokens and drops the lower-ranked ones from later layers. It reduced the computation of LLaVA-1.5-13B by 45% without measurable loss across a range of image and video tasks.

This suggests much of an image's information is gathered into a few positions early in the network, and that visual token counts are set more by what the encoder must preserve than by what the language model ultimately uses. It also shows the limit: pruning is decided by attention patterns learned for the training tasks, and a question about a small detail can need a token the pruning rule discards.

```mermaid
sequenceDiagram
    participant U as User request
    participant E as Vision encoder
    participant L as Language model
    participant C as KV cache
    U->>E: image at chosen resolution
    E->>L: N visual tokens
    L->>C: store keys and values for all N
    Note over L: prefill cost grows with N, attention with N squared
    L->>L: early layers gather image information
    Note over L: deeper layers attend to few visual tokens
    L-->>U: answer tokens, each reading the whole cache
```

*Visual tokens are paid for at every stage: encoding, prefill, cache memory and every generated token's attention.*

> **What to remember:** Visual tokens cost prefill compute, context, cache memory and money exactly like text, and one high-resolution screenshot is thousands of them. Deeper layers attend to few of them: FastV cut LLaVA-1.5-13B's computation by 45% by pruning visual tokens after layer 2.

## Part 5: Position, layout and practical choices

Two more design points explain behaviours users notice: how the model knows where things are, and how to choose an image's resolution when calling a model.

### Where things are: 2D positions in a 1D sequence

A language model's position encoding gives each token one number, its place in the sequence. Flattening a patch grid row by row gives each visual token a number, but loses the fact that the token below a given token is 24 or 69 positions later, depending on the image's width. Models then struggle with layout questions: which column a value is in, what is above what.

Qwen2-VL's Multimodal Rotary Position Embedding (M-RoPE) addresses this by giving each visual token separate position components for its row, its column and, for video, its time, while text tokens get the same value in all three and continue the ordinary sequence. Spatial relationships are then encoded directly in the attention computation rather than having to be inferred from distances in a flattened list.

This matters for documents and interfaces. A table is a grid of cells whose meaning depends on row and column alignment; a form pairs labels with fields by position; a screenshot of an application places buttons relative to each other. A model that recovers layout only from distances in a flattened sequence must learn a different distance for every image width, which is exactly the generalization that dynamic resolution makes harder.

Even with better position encoding, spatial reasoning and exact counting remain among the weaker abilities of VLMs, partly because the vision encoder's pretraining on captions rarely required them and partly because merged or resampled tokens blur positions within each merged cell.

### Video is many images

Video is handled as a sequence of frames, each turned into visual tokens, usually at reduced resolution and a low frame rate. Qwen2-VL samples video at two frames per second and encodes it with 3D convolutions of depth two, so each patch covers the same square in two consecutive frames, halving the sequence length; a still image is treated as two identical frames. It also caps the tokens per video, lowering frame resolution to fit. At those rates a ten-minute video is 1,200 frames, or 600 frame pairs, which even at 64 tokens each is 38,400 tokens, so video understanding depends heavily on how aggressively frames are sampled and compressed.

### Choosing the resolution you send

When calling a VLM, the resolution of the image is the main control over both quality and cost. A short procedure:

1. **Decide what must be legible.** For a photo of an object, the model's default downscaled size is enough. For text, find the smallest text that matters and keep it at least as tall as a patch cell after any resizing the API applies, which means sending close to native resolution.
2. **Crop instead of scaling down.** If only part of a screenshot matters, crop to it. A cropped region at full resolution costs fewer tokens and keeps more detail than the whole screen downscaled.
3. **Know the cap.** Every API has a maximum size beyond which it downscales. Sending a larger image only costs upload time. Anthropic documents a long-edge maximum of 1,568 pixels on its standard tier and 2,576 on its high-resolution tier.
4. **Prune history.** In multi-turn and agent use, drop or downscale old images once they have been acted on.
5. **Check, don't assume.** If the model misreads a number, check whether the number was legible at the resolution the model received before blaming its reasoning.

```mermaid
flowchart TD
    Q["Image to send"] -->|"photo, scene, object"| A["Default size is enough"]
    Q -->|"contains text or fine detail"| B["Is the detail in a known region?"]
    B -->|"yes"| C["Crop to it, send at native resolution"]
    B -->|"no"| D["Send near native, up to the API cap"]
    D -->|"agent history"| E["Keep recent screenshots, drop old ones"]
    C -->|"verify"| F["Is the detail legible after API resizing?"]
    D -->|"verify"| F
```

*Resolution is the main quality and cost control a VLM user has; cropping usually beats downscaling.*

> **What to remember:** Flattening a patch grid loses layout, which 2D position encodings like M-RoPE restore in part; counting and spatial reasoning remain weak spots. When sending images, keep the smallest important detail at least a patch tall, crop rather than downscale, and prune old screenshots.

## Trade-offs and limitations

- The token counts in the script are simplified models of each design. Real models add markers, thumbnails, padding and resize rules that change the exact numbers; the matching figures for the 28-pixel grid come from the published table, but the exact resizing rule of any given model should be checked in its documentation.
- The 12-pixel text example assumes the whole image is resized uniformly; real interface text varies in size, and some encoders cope with slightly sub-patch text better than others.
- The prefill comparison ignores the vision encoder's own cost, which also grows with resolution and can be significant for large images.
- Architectural descriptions come from published papers on open models. Closed production models publish their token costs and limits but generally not their architectures, so the mechanisms described here should not be assumed to apply to them in detail.
- Token pruning results such as FastV's are measured on benchmark tasks; tasks that depend on small details in an image are the ones most at risk from pruning.

## Common misconceptions or mistakes

- **"The model sees the image I sent."** It sees a resized version, cut into patches. If the API downscaled the image below the size of the text, the text is gone before the model starts.
- **"More tokens per image always helps."** Detail helps only when the question needs it; for photos of objects, extra tokens add cost and little else, and deeper layers attend to few of them.
- **"A misread number means the model reasons badly."** Often the number was not legible at the received resolution. Check the resolution before changing the prompt.
- **"Images are cheap because they are one item."** A high-resolution screenshot is thousands of tokens, charged and cached like text, and agents that keep every screenshot fill their context quickly.

## Sources

- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (2020): https://arxiv.org/abs/2010.11929
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP, 2021): https://arxiv.org/abs/2103.00020
- Alayrac et al., "Flamingo: a Visual Language Model for Few-Shot Learning" (2022): https://arxiv.org/abs/2204.14198
- Li et al., "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models" (2023): https://arxiv.org/abs/2301.12597
- Liu et al., "Improved Baselines with Visual Instruction Tuning" (LLaVA-1.5, 2023): https://arxiv.org/abs/2310.03744
- Wang et al., "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution" (2024): https://arxiv.org/abs/2409.12191
- Chen et al., "An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models" (FastV, 2024): https://arxiv.org/abs/2403.06764
- Anthropic, "Vision" documentation, image limits and visual-token costs: https://platform.claude.com/docs/en/build-with-claude/vision
