---
title: "Rotary position embeddings, and how PI, NTK scaling and YaRN stretch them"
hook: "A 4k-context model has 18 rotary channels that never completed a turn in training, and that is where long contexts break; each extension method is a different rule for slowing down which channels."
domain: "Model architecture"
format: deep-dive
tags: [rope, positional-encoding, long-context, yarn, attention]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

Most open language models, including the Llama, Mistral and Qwen families, encode word order with rotary position embeddings (RoPE). RoPE rotates each query and key vector by an angle proportional to its position, so the attention score between two tokens depends on how far apart they are. It works well up to the length the model was trained on. Beyond that length, quality collapses: perplexity shoots up and the model loses track of the text.

A series of methods published in 2023 made it cheap to extend a trained model's context: position interpolation (PI) from Meta, the "NTK-aware" base change first posted by a community researcher, and YaRN, which combines and refines the two. They are often presented as formulas to copy into a config file. This article explains them as one idea applied differently: RoPE's channels rotate at very different speeds, some have seen every possible angle during training and some have not, and each method chooses which channels to slow down and by how much.

The article first derives RoPE and why it encodes relative position. It then shows exactly which channels break beyond the trained length and why, with a small script that computes this for a 4,096-token model. Then it goes through PI, NTK-aware scaling, NTK-by-parts and YaRN, comparing what each does to every channel, and ends with how to choose and what each costs.

```mermaid
flowchart LR
    Q["Query at position m"] -->|"rotate each pair by m times its speed"| RQ["Rotated query"]
    K["Key at position n"] -->|"rotate each pair by n times its speed"| RK["Rotated key"]
    RQ -->|"dot product"| S["Score depends only on m minus n"]
    RK -->|"dot product"| S
```

*RoPE adds no position vector; it turns queries and keys by position-dependent angles, and the dot product of two turned vectors depends only on the difference of the angles.*

## Part 1: How rotary position embeddings work

Attention has no built-in sense of order: shuffling the input tokens shuffles the outputs, nothing more. A position encoding has to put order back in. RoPE, introduced by Su and colleagues in RoFormer (2021), does it by rotation.

### Rotating pairs of dimensions

Take a query vector with *D* dimensions; *D* = 128 per attention head is typical. RoPE splits it into *D*/2 = 64 pairs of adjacent dimensions and treats each pair as a point in a plane. For a token at position *m*, pair *i* is rotated by the angle *m* · θ_i, where θ_i is that pair's rotation speed in radians per token. Keys get the same treatment. Nothing is added to the vectors; their lengths are unchanged.

The speeds follow a geometric sequence set by a constant called the base, *b*, which is 10,000 in the original design and in Llama 2:

```text
θ_i = b^(−2i/D)        for i = 0, 1, ..., D/2 − 1
```

Pair 0 rotates at 1 radian per token. Each later pair is slower by a constant factor, and the last pair rotates at about 1/10,000 radian per token. It is often clearer to think in wavelengths, the number of tokens for one full turn, 2π/θ_i. The script below computes them.

### Why the score depends only on distance

Rotations have a convenient property: rotating one vector by angle *a* and another by angle *c* and taking their dot product gives the same result as rotating only the second by *c* − *a*. So the score between a query at position *m* and a key at position *n* is the dot product of the original query with the key rotated by (*n* − *m*) · θ_i in every pair. The absolute positions cancel; only the distance remains.

The first part of the script checks this. It rotates a random query and key and computes their score at three different pairs of positions, all 7 apart:

```python
# Rotary position embeddings and three ways to stretch them, checked numerically.
import math, random
random.seed(0)

D, BASE, L = 128, 10_000, 4_096          # head dimension, RoPE base, trained context
pairs = D // 2
theta = [BASE ** (-2 * i / D) for i in range(pairs)]   # rotation speed of pair i, radians per token

def rotate(vec, pos, freqs):
    out = []
    for i, f in enumerate(freqs):
        x, y = vec[2 * i], vec[2 * i + 1]
        a = pos * f
        out += [x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)]
    return out

dot = lambda u, v: sum(a * b for a, b in zip(u, v))
q = [random.gauss(0, 1) for _ in range(D)]
k = [random.gauss(0, 1) for _ in range(D)]

# 1. The score depends only on the distance between positions, not on where they are.
for m, n in ((10, 3), (1010, 1003), (4000, 3993)):
    print(f"q at {m:>4}, k at {n:>4} (distance {m-n}): score {dot(rotate(q, m, theta), rotate(k, n, theta)):.6f}")
```

```text
q at   10, k at    3 (distance 7): score -2.880805
q at 1010, k at 1003 (distance 7): score -2.880805
q at 4000, k at 3993 (distance 7): score -2.880805
```

The score is identical to six decimal places. This relative-position property is RoPE's main attraction: a pattern the model learns between neighbouring words at the start of a document applies unchanged at position 4,000.

### Why rotate instead of adding a position vector

The original transformer added a fixed sinusoidal vector to each token's embedding at the input, so position was mixed into the content once and carried through the layers. RoPE differs in three ways that matter for what follows.

First, it is applied inside every attention layer, to the queries and keys only, just before the scores are computed. Values are not rotated, so position shapes which tokens are attended to without being mixed into what is passed along.

Second, it encodes relative position exactly, as shown above, rather than leaving the model to learn how to subtract absolute positions from each other. A model with added absolute positions has to learn the same pattern separately for every pair of positions it sees; a RoPE model learns it once per distance.

Third, it keeps vector lengths unchanged, so position changes only the angle between a query and a key, never their magnitudes. This makes position a clean, separable signal, and it is why context-extension methods can work by changing only the rotation speeds: they edit how angles map to positions and leave everything else the model learned untouched.

The RoFormer authors also argue that RoPE gives attention a long-term decay: with the speeds spread geometrically, the contributions of different pairs add up coherently at short distances and tend to cancel at long ones, so distant tokens interact more weakly on average. Context extension changes the distance scale of that decay, which is one reason extended models need fine-tuning to recalibrate.

### Fast pairs and slow pairs

The second part of the script prints the range of wavelengths for this configuration:

```text
fastest pair turns every 6.3 tokens; slowest every 54,410 tokens
pairs that complete at least one full turn within 4096 tokens: 46 of 64
```

The pairs do different jobs. Fast pairs turn many times within a sentence, so their angle distinguishes positions 1, 2 and 3 apart precisely but wraps around and becomes ambiguous over longer distances. Slow pairs barely move within a sentence but change steadily across thousands of tokens, so they carry coarse, long-range position. Together they work like the hands of a clock: the second hand gives precision, the hour hand gives range.

```mermaid
flowchart TD
    P["64 rotating pairs per head"] -->|"pairs 0 to about 30"| F["Fast: many turns in the context"]
    P -->|"pairs about 30 to 45"| M["Medium: a few turns"]
    P -->|"pairs 46 to 63"| S["Slow: less than one turn"]
    F -->|"encode"| F2["Fine local order"]
    M -->|"encode"| M2["Mid-range distance"]
    S -->|"encode"| S2["Coarse long-range position"]
```

*In a 4,096-token model with base 10,000, the last 18 pairs never complete a full turn during training; that detail decides how each extension method behaves.*

> **What to remember:** RoPE rotates each pair of query and key dimensions by position times a fixed speed, so attention scores depend only on distance. Speeds span four orders of magnitude: fast pairs encode fine local order, slow pairs coarse long-range position.

## Part 2: Why a model breaks past its trained length

If scores depend only on distance, why should position 5,000 be any harder than position 500? Because the model has only ever seen the distances, and therefore the angles, that fit in its training context.

### Fast pairs have seen everything, slow pairs have not

Consider pair 0, which turns every 6.3 tokens. In a 4,096-token training context it completes about 650 turns, so the model has seen every angle it can produce, many times, at every possible distance. Position 10,000 produces an angle the model has seen: angles repeat every turn.

Now consider pair 63, which turns every 54,410 tokens. In training it covers only 4,096/54,410 of a turn, about 27 degrees. Its angle has only ever been between 0 and about 27 degrees. At position 32,768 it reaches about 217 degrees, territory the model's weights were never trained to interpret. The same holds for every pair whose wavelength exceeds the training context: in this configuration, the 18 slowest pairs.

The pairs in between are a grey zone. A pair that completes two turns in training has seen every angle, but only at a handful of distances, so its combination with other pairs at a new distance can still be unfamiliar.

### What goes wrong in the attention scores

Chen and colleagues, who introduced position interpolation, describe what extrapolation does: it can produce catastrophically high attention scores that ruin the self-attention mechanism. Their theoretical analysis bounds how far the scores can move. The bound for interpolating, staying within trained angles, is at least about 600 times smaller than the bound for extrapolating. In plain terms, the score functions the model learned are smooth and well-behaved over the angles it saw, and can take almost any value outside them.

The symptom is not a gentle decline. Perplexity stays flat up to the trained length and then rises sharply, because the slow pairs move into unseen angles and corrupt the scores for every query, not only for distant keys.

```mermaid
flowchart LR
    T["Trained on 4,096 tokens"] -->|"position 32,768"| A["Slow pairs reach unseen angles"]
    A -->|"learned score function undefined there"| B["Attention scores out of range"]
    B -->|"softmax dominated by a few keys"| C["Attention focuses on the wrong tokens"]
    C -->|"every layer, every head"| D["Perplexity jumps past the trained length"]
```

*The failure starts in a few slow channels and spreads because every attention score sums over all channels.*

### Why not train at the long length from the start

The obvious alternative to extension is to pre-train at the target length. Two costs make that unattractive. Attention's compute grows with the square of the sequence length, so a training step at 32,768 tokens costs far more than eight steps at 4,096 for the attention part, and memory for activations grows too. And most text is short: a pre-training corpus has relatively few documents long enough to fill 32,768 tokens, so long training sequences are mostly short documents packed together, which teach little about long-range dependencies.

So models are pre-trained mostly at a moderate length and extended afterwards, with a short phase on long documents. Context-extension methods are what make that short phase short: they start the model from position encodings it can already interpret, so fine-tuning only has to adjust, not relearn. The YaRN paper's 400 steps are a measure of how small that adjustment can be when the encoding is stretched well.

### The two goals of an extension method

That diagnosis sets two goals that pull in different directions:

1. **Keep slow pairs within trained angles.** At the new length, no pair should reach an angle it never saw. Slowing a pair by the extension factor *s* guarantees this.
2. **Keep fast pairs' resolution.** Fast pairs distinguish neighbouring tokens. Slowing them makes adjacent tokens look closer together than anything in training, blurring local order. They have already seen every angle, so they need no slowing.

The methods below differ in how they trade these off, and the script's third part shows each one's choice per pair.

> **What to remember:** Past the trained length, slow pairs rotate into angles never seen in training, and attention scores built from them become unreliable. Fast pairs have seen every angle and are safe. A good extension slows the slow pairs and leaves the fast ones alone.

## Part 3: PI, NTK-aware scaling and YaRN

All of the methods leave the model architecture alone and change only the rotation speeds, sometimes plus one scale factor. The extension factor *s* is the new context length divided by the trained one; below, *s* = 8, extending 4,096 to 32,768 tokens.

### Position interpolation: slow every pair equally

Position interpolation, from Chen and colleagues at Meta (2023) and discovered at the same time by the developer kaiokendev, divides every position by *s* before rotating. Position 32,768 is rotated as if it were 4,096. Equivalently, every pair's speed is divided by *s*.

This meets the first goal completely: no pair ever sees an angle beyond its trained maximum. It fails the second: the fastest pair now advances 1/8 radian per token instead of 1, so neighbouring tokens are eight times closer in angle than anything the model learned. Fine-tuning repairs much of that. With PI and fewer than 1,000 fine-tuning steps, the authors extended LLaMA models from 7B to 65B parameters to contexts of up to 32,768 tokens, with good results on passkey retrieval, language modelling and long-document summarization, and kept quality relatively well within the original window.

### NTK-aware scaling: change the base

Shortly after PI, a researcher posting as bloc97 on Reddit, whose unpublished methods the YaRN paper documents, proposed changing the base instead of the positions. Raising the base slows the later pairs more than the earlier ones, because the speed of pair *i* is the base raised to a power that grows with *i*. The new base is chosen so that the slowest pair is slowed by exactly *s*:

```text
b' = b · s^(D/(D−2))
```

The fastest pair is unchanged and the slowest is slowed by *s*, with a smooth progression between. The name comes from neural tangent kernel theory, which motivated preserving high-frequency information. Without any fine-tuning, this extended context far better than PI, which is why it spread quickly through open-source models. The YaRN paper notes that Code Llama uses NTK-aware scaling, which matches its base of 1,000,000 instead of 10,000, and that Qwen 7B uses the dynamic variant described below.

The script's third part shows the weakness. Here is how much each method slows a selection of pairs:

```python
# 3. Extend to 8x the length three ways and see what each does per pair.
s = 8
pi_freqs  = [t / s for t in theta]                                  # position interpolation
b_ntk     = BASE * s ** (D / (D - 2))                               # NTK-aware: change the base
ntk_freqs = [b_ntk ** (-2 * i / D) for i in range(pairs)]
def ramp(r, a=1, b=32):
    return 0 if r < a else 1 if r > b else (r - a) / (b - a)
yarn_freqs = []
for t in theta:
    g = ramp(L / (2 * math.pi / t))                                 # r = turns within the trained context
    yarn_freqs.append((1 - g) * t / s + g * t)                      # NTK-by-parts
```

```text
pair  wavelength  turns in L   PI slows by  NTK slows by  YaRN slows by
   0           6      651.90         8.00          1.00           1.00
   8          20      206.15         8.00          1.30           1.00
  16          63       65.19         8.00          1.70           1.00
  24         199       20.61         8.00          2.21           1.47
  32         628        6.52         8.00          2.88           3.56
  40       1,987        2.06         8.00          3.74           6.45
  48       6,283        0.65         8.00          4.88           8.00
  56      19,869        0.21         8.00          6.35           8.00
  63      54,410        0.08         8.00          8.00           8.00

pairs with angles never seen in training at 32768 tokens: no change 18, PI 0, NTK 17, YaRN 0
```

Read pair 48. It completes only 0.65 of a turn in training, so it needs slowing by the full factor of 8 to stay within trained angles. NTK-aware scaling slows it by 4.88, so at 32,768 tokens it rotates past anything it saw. The last line counts such pairs: 17 of the 18 slow pairs still extrapolate under NTK-aware scaling. Only the very last pair is slowed enough. The YaRN authors make the same point: NTK-aware scaling extrapolates some dimensions to out-of-bound values, which they give as the reason it fine-tunes worse than PI despite working better without fine-tuning. It also slows fast pairs a little (pair 8 by 1.3), giving up some local resolution it did not need to.

### A worked example: two neighbouring tokens

The cost of PI's uniform slowing is easiest to see on the two pairs at the ends of the range, for tokens one position apart.

In pair 0, adjacent tokens differ by 1 radian, about 57 degrees, a large and unmistakable difference. The model has learned to use it to tell "the token right before me" from "two tokens back". Under PI with *s* = 8, adjacent tokens differ by 0.125 radians, about 7 degrees, which in the original model meant tokens a fraction of a position apart. No such distance existed in training. The model must relearn fine-grained order during fine-tuning, and the resolution it learns is coarser because the pair now turns only about 650 times across the 32,768-token context instead of 5,200 times.

In pair 63, adjacent tokens differ by about 0.0001 radians either way. Slowing it by 8 changes nothing visible locally; what matters is that at position 32,768 it reaches the same 27-degree angle it reached at 4,096 in training. Here PI's slowing is exactly what is needed.

A method that treats the two pairs differently keeps the first at 57 degrees per token and slows only the second. That is the whole idea of the next method.

### NTK-by-parts: decide per pair by how many turns it made

The fix, also from bloc97 and formalized in the YaRN paper, decides each pair's treatment by one number: *r*, how many full turns it makes within the trained context. Pairs that turn many times, more than β, are left alone. Pairs that turn less than α times are slowed by the full factor *s*, as in PI. Pairs in between are blended linearly with a ramp. For the Llama family the authors found α = 1 and β = 32 worked well, and say the values should be tuned per model.

The YaRN column in the table shows the result. Pairs 0 to 16, which turn 65 or more times, are untouched: full local resolution. Pairs 48 and beyond, under one turn, are slowed by exactly 8: no unseen angles. The middle pairs are blended. The last line confirms that no pair extrapolates.

```mermaid
flowchart TD
    R["Pair's turns within trained context, r"] -->|"r above 32"| N["Leave speed unchanged"]
    R -->|"r below 1"| I["Slow by full factor s, like PI"]
    R -->|"between 1 and 32"| B["Blend the two linearly"]
    N -->|"keeps"| N2["Local resolution"]
    I -->|"guarantees"| I2["No unseen angles"]
    B -->|"smooth transition"| B2["No sudden change between pairs"]
```

*NTK-by-parts treats each pair according to whether it has seen every angle in training, which is the property Part 2 identified as the source of failure.*

### YaRN: by-parts plus an attention temperature

YaRN ("Yet another RoPE extensioN method", Peng and colleagues, 2023) is NTK-by-parts plus one more change. The authors observed that over a longer context, attention spreads over more keys and its distribution becomes flatter, its entropy higher. They counter this by sharpening the attention softmax with a temperature. For LLaMA and Llama 2 they fitted the scale against perplexity and recommend multiplying queries and keys each by 0.1 · ln(*s*) + 1, which multiplies the attention logits by its square. For *s* = 8 that is 1.208 per vector and 1.459 on the logits. Because it can be folded into the precomputed rotation tables, it costs nothing at inference.

The reported efficiency is the headline result: YaRN reached state-of-the-art context extension while needing 10× fewer tokens and 2.5× fewer training steps than previous methods, after fine-tuning on under 0.1% of the original pre-training data. The authors extended Llama 2 7B and 13B to 64k and 128k contexts (*s* = 16 and 32) with 400 fine-tuning steps for *s* = 16 and 200 further steps for *s* = 32, and showed the models extrapolating somewhat beyond the fine-tuning length.

### Dynamic scaling: no fine-tuning at all

The dynamic variant, first proposed by emozilla for NTK-aware scaling, sets *s* at inference time from the current sequence length: *s* = 1 while the sequence fits the trained context, rising as it grows past it. Short inputs then run with the model's original speeds, exactly as trained, and long inputs get progressively more scaling. The YaRN authors report that dynamic YaRN gives more than a 2× context extension with no fine-tuning.

There is one implementation trap, which the YaRN paper points out. Since the speeds change as the sequence grows, keys rotated earlier with a smaller *s* are wrong for the current one. Implementations must cache keys before rotation and rotate them at attention time, or recompute; caching already-rotated keys silently mixes scales.

> **What to remember:** PI slows every pair by s and blurs local order. NTK-aware raises the base, keeping fast pairs but leaving most slow pairs extrapolating. NTK-by-parts slows each pair according to how many turns it made in training. YaRN adds an attention temperature and extends Llama 2 to 128k with a few hundred fine-tuning steps.

## Part 4: Choosing a method, and what extension does not fix

The mechanics make the choice fairly direct, but extending the position encoding is only one of the things a long-context model needs.

### Which method when

| Situation | Method | Why |
|---|---|---|
| No fine-tuning possible, modest extension | Dynamic NTK or dynamic YaRN | Original behaviour on short inputs; graceful scaling up to about 2× |
| Fine-tuning budget of a few hundred steps | YaRN | Best results per training step in its paper; no pair extrapolates |
| Training a new model for long context | Large RoPE base from the start, plus staged long-context training | No retrofitting; Code Llama raised the base to 1,000,000 |
| Very large factor, such as 32× | YaRN, fine-tuned in stages | The YaRN authors extended *s* = 16 to *s* = 32 by continuing from the *s* = 16 checkpoint |

Model releases now often ship with such scaling in their configuration. Llama 3.1, for example, uses a base of 500,000 and extends an 8,192-token original context by a factor of 8 to 128k using a per-frequency rule in the same spirit as NTK-by-parts: high-frequency components unchanged, low-frequency components divided by the factor, and a smooth blend between, controlled by settings in its published configuration.

### Checking an extended model

Because extension targets a narrow property, the evaluation should check that property and the ones it does not cover. A reasonable sequence:

1. **Perplexity across lengths.** Sliding-window perplexity on long documents at increasing lengths, as in the YaRN paper. It should stay flat or fall up to the new length; a jump marks where positions stop being usable.
2. **Retrieval at varied depths.** Passkey or needle-in-a-haystack tests with the fact placed at the start, middle and end, at several lengths. These catch positions that are representable but not attended to.
3. **Multi-fact tasks.** Benchmarks such as RULER (Hsieh and colleagues, 2024) add tasks that require tracing variables, aggregating counts or answering with several facts spread across the context. Testing 17 long-context models, its authors found nearly perfect scores on the plain needle test but large drops as length grew; although every model claimed 32k tokens or more, only half kept satisfactory performance at 32k. That is the gap between representable and usable.
4. **Short-context regression.** The model's original benchmarks at its original length, to confirm that scaling did not degrade short inputs.

### What extension does not give you

Context extension makes long positions representable. It does not by itself make the model use long contexts well:

- **Retrieval is not reasoning.** Passkey retrieval, finding one planted number in a long document, is the standard check in these papers, and it is easy compared with tasks that need information from many places. A model can pass it at 128k and still degrade on tasks that combine facts spread across the context.
- **The model needs long training data.** Fine-tuning teaches the model to use the stretched positions, and that requires documents that are actually long. PG19 books and Proof-pile mathematics, used in the YaRN experiments, contain long-range dependencies; padding short documents does not teach anything.
- **Compute and memory grow with length.** Attention compute grows with the square of the sequence length and the key-value cache grows linearly. A position encoding that supports 128k does not make 128k affordable to serve.
- **Short-context quality can move.** PI's authors report that the extended models preserve quality within the original window relatively well, not perfectly. Static scaling changes every pair's speed even for short inputs, which is one reason dynamic scaling and per-frequency methods that leave fast pairs untouched are preferred.

```mermaid
flowchart TD
    G["Goal: longer context"] -->|"positions must be representable"| E["Context extension method"]
    G -->|"model must learn to use them"| T["Fine-tune on genuinely long documents"]
    G -->|"must be affordable"| S["Attention and KV cache budget"]
    E -->|"checked by"| P["Passkey and perplexity"]
    T -->|"checked by"| R["Multi-hop long-context tasks"]
```

*Extension methods solve the first requirement; the other two decide whether a long context is useful in practice.*

> **What to remember:** Without fine-tuning, use a dynamic method; with a small budget, YaRN; for new models, a large base from the start. Extension makes positions representable, but using a long context well needs long training data and the compute to serve it.

## Trade-offs and limitations

- The script's "unseen angle" count is a simplification. It treats a pair as safe if it is slowed enough to stay within its trained range, but the model also learned combinations of angles across pairs, and new combinations can be unfamiliar even when each angle is familiar. That is part of why fine-tuning helps even for methods with no extrapolating pairs.
- The α, β and temperature values in YaRN were fitted for the LLaMA family. The authors say they should be tuned per model, and the temperature formula was fitted on perplexity, not downstream tasks.
- Most comparisons in these papers use perplexity and passkey retrieval, which measure whether the model can read long inputs, not whether it reasons over them well. Benchmarks that test multi-hop use of long contexts generally show lower effective lengths than the advertised window.
- The NTK-aware analysis here uses the formula as published. Implementations sometimes apply extra factors, such as a larger effective *s*, to compensate for its extrapolation, which changes the per-pair table.
- RoPE is not the only position encoding. Methods like ALiBi bias attention by distance instead of rotating, and extend differently; this article covers RoPE only.

## Common misconceptions or mistakes

- **"Position interpolation just squeezes the context and loses detail everywhere."** It slows every pair equally, which hurts local resolution in fast pairs; the slow pairs it was designed for lose nothing. Per-pair methods keep the benefit and avoid the cost.
- **"NTK-aware scaling never extrapolates."** It slows only the slowest pair by the full factor. Most slow pairs still reach unseen angles, which is why it fine-tunes worse than PI.
- **"Changing the rope scaling setting gives a long-context model."** It makes positions representable. Without fine-tuning on long documents, or with only a static change, long-range quality is limited, and short-input behaviour can shift.
- **"A passkey test at 128k proves the model handles 128k."** It shows the model can find one fact. Tasks that combine many facts across the context are harder, and are where extended models usually fall short.

## Sources

- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021): https://arxiv.org/abs/2104.09864
- Chen et al., "Extending Context Window of Large Language Models via Positional Interpolation" (2023): https://arxiv.org/abs/2306.15595
- Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models" (2023): https://arxiv.org/abs/2309.00071
- Rozière et al., "Code Llama: Open Foundation Models for Code" (2023): https://arxiv.org/abs/2308.12950
- Hugging Face Transformers, RoPE scaling implementations including `yarn`, `dynamic` and `llama3`: https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
- Hsieh et al., "RULER: What's the Real Context Size of Your Long-Context Language Models?" (2024): https://arxiv.org/abs/2404.06654
