---
title: "State-space and hybrid models: how Mamba-style selective scans work, and why hybrids keep some attention layers"
hook: "Mamba replaces attention with a recurrence whose memory does not grow with the context, and trains it in parallel with a scan. The catch is that a fixed-size state cannot hold everything, so the models that work best at scale keep a few attention layers for exact recall."
domain: "Model architecture"
format: paper
tags: [mamba, state-space-models, architecture, attention, long-context]
readTime: "19 min"
date: 2026-12-15
aiGenerated: true
---

Attention is expensive in two ways that grow with context. Training and prefill cost grows with the square of the sequence length, because every token attends to every earlier token. And at inference, the model must keep a key and a value for every previous token in every layer, the KV cache, so memory per sequence grows linearly with the context and each generated token has to read all of it.

Recurrent models avoid both: they carry a fixed-size state forward, updating it once per token, so generating a token costs the same at position one million as at position ten. Their historical problems were that they trained slowly, one step at a time, and that they did not match attention's quality on language. State-space models (SSMs) are a family of recurrent models that addressed the first problem, and Mamba (Gu and Dao, 2023) made progress on the second by letting the recurrence depend on the input. Its 3B model matched Transformers twice its size on language modelling.

What followed is the more interesting story for anyone choosing an architecture. Larger controlled studies found that pure SSMs lag Transformers on tasks that require copying from context or learning from examples in the prompt, and that hybrids, mostly SSM layers with a small fraction of attention layers, beat both. This article explains how a selective SSM works, with a small implementation; why a fixed-size state struggles with recall, with an experiment; and what Jamba, Samba and NVIDIA's empirical study found about mixing the two.

```mermaid
flowchart LR
    X["Token embeddings"] -->|"most layers"| M["Selective SSM: fixed-size state"]
    X -->|"a few layers"| A["Attention: full KV cache"]
    M -->|"cheap long-range summary"| H["Hybrid model"]
    A -->|"exact lookup and copying"| H
    H -->|"next-token prediction"| Y["Output"]
```

*A hybrid model: most layers are state-space layers with constant memory, and a few attention layers supply exact recall from the context.*

## Part 1: State-space models before Mamba

### The continuous system

A state-space model comes from control theory. A continuous input signal u(t) drives a hidden state x(t) through a linear differential equation, x'(t) = A x(t) + B u(t), and the output is a linear read-out, y(t) = C x(t) + D u(t). The matrix A determines how the state evolves and forgets, B how the input enters it, and C how it is read.

To use this on a sequence of tokens, the system is discretized with a step size Δ: the continuous A and B become discrete versions, often written Ā and B̄, and the model becomes a linear recurrence, h_t = Ā h_{t-1} + B̄ x_t, with output y_t = C h_t. That is an RNN, but a linear one, with no nonlinearity inside the recurrence.

### Why linearity matters: two ways to compute the same thing

Because the recurrence is linear and, in early SSMs, its parameters were the same at every step, the output can be written as a convolution of the input with a fixed kernel built from powers of Ā. That gives two ways to compute the same model. In training, where the whole sequence is known, the convolution can be computed in parallel with fast Fourier transforms. In generation, where tokens arrive one at a time, the recurrence is used, with constant memory and constant time per step.

S4 (Gu, Goel and Ré, 2021) made this practical. Naively computing the kernel was prohibitively expensive; S4 parameterized A with a structure, a diagonal matrix plus a low-rank correction, that made it efficient. It achieved state-of-the-art results on every task in the Long Range Arena benchmark, including the Path-X task of length 16,000 that all prior models had failed, and generated 60 times faster than Transformers on its benchmarks.

### Where linear time-invariant SSMs fell short

On language, these models trailed attention. Hungry Hungry Hippos (Fu et al., 2022) used synthetic tasks to locate the gap: existing SSMs struggled to recall earlier tokens in the sequence and to compare tokens across the sequence. Their H3 layer was designed for these abilities and came within 0.4 perplexity of Transformers on OpenWebText. Tellingly, a 125M-parameter hybrid that kept two attention layers outperformed Transformers by 1.0 perplexity. The idea that a little attention goes a long way appeared well before Mamba.

```mermaid
flowchart TD
    C["Continuous SSM: x' = Ax + Bu"] -->|"discretize with step size"| R["Linear recurrence"]
    R -->|"fixed parameters"| K["Convolution kernel"]
    K -->|"training: parallel via FFT"| T["Fast training"]
    R -->|"generation: one step at a time"| G["Constant memory per token"]
    R -->|"weakness on language"| W["Poor recall and comparison"]
```

*Time-invariant SSMs could train as convolutions and generate as recurrences, but struggled with recall-heavy language tasks.*

> **What to remember:** An SSM is a linear recurrence derived from a continuous system. With fixed parameters it can train in parallel as a convolution and generate step by step with constant memory. S4 made it efficient; H3 showed the remaining gap on language was recall and comparison, and that a hybrid with two attention layers closed it.

## Part 2: Mamba's selective scan

### Making the parameters depend on the input

Mamba's diagnosis was that the key weakness of these models was their inability to do content-based reasoning. A time-invariant SSM treats every token the same way: it cannot decide to remember this token strongly and ignore that one, because Δ, B and C are fixed. Mamba's fix was to make them functions of the input. At each step, the current token determines the step size Δ_t, how much of the old state to keep and how much of the new token to write, and B_t and C_t, what to write and what to read.

The paper calls this selectivity: it allows the model to selectively propagate or forget information along the sequence depending on the current token. A large Δ_t resets the state toward the current input, a small one carries the state forward nearly unchanged, so the model can learn to skip filler and hold on to important tokens.

### The price: no more convolution

Selectivity breaks the convolution trick. With parameters that change at every step, there is no single kernel; the model is a time-varying recurrence. Computed naively, it would have to run one step at a time in training as well, which is what made RNNs slow.

Mamba's answer was a hardware-aware parallel algorithm for the recurrent mode. The recurrence h_t = Ā_t h_{t-1} + B̄_t x_t has a property that makes this possible: composing two steps of it gives another step of the same form, so the operation is associative, and associative operations can be computed for a whole sequence with a parallel scan in a logarithmic number of rounds. The implementation uses a work-efficient parallel scan and kernel fusion: it loads the SSM parameters from the GPU's high-bandwidth memory into fast on-chip SRAM, performs the discretization and recurrence there, and writes only the final outputs back, so the large expanded state is never materialized in main memory.

### A selective scan in numpy

The script below implements a small selective SSM: Δ, B and C are computed from the input at each step, and the state decays according to A scaled by Δ. It computes the output twice, once with the step-by-step recurrence and once with a parallel scan built on the associative combine rule:

```python
delta = softplus(x @ W_delta)            # (L, D) step size, depends on the input: "selective"
B, C = x @ W_B, x @ W_C                  # (L, N) input and output projections, also input-dependent
Abar = np.exp(delta[:, :, None] * A)     # (L, D, N) per-step decay
Bx = delta[:, :, None] * B[:, None, :] * x[:, :, None]   # (L, D, N) what each step writes

# parallel mode: h_t = a_t*h_{t-1} + b_t is associative under (a1,b1)o(a2,b2) = (a1*a2, a2*b1 + b2)
def combine(l, r): return (l[0] * r[0], r[0] * l[1] + r[1])
```

```text
max |recurrent - parallel| = 1.42e-14  (4 parallel rounds for 16 steps)
```

The two agree to floating-point precision. The recurrence takes 16 sequential steps; the scan takes 4 rounds, each of which can process every position at once. On a sequence of a million tokens, that is 20 rounds instead of a million steps, which is what lets a selective SSM train efficiently on GPUs.

### The architecture and results

Mamba wraps the selective SSM in a simple block, without separate attention or MLP blocks, and stacks it. The paper reports 5 times higher inference throughput than Transformers, linear scaling in sequence length, and performance that keeps improving on real data up to sequences of a million tokens. On language modelling, the Mamba-3B model outperformed Transformers of the same size and matched Transformers twice its size, in pretraining and downstream evaluation. It also reported state-of-the-art results on audio and genomics.

### Mamba-2 and structured state-space duality

Mamba-2 (Dao and Gu, 2024) connected SSMs and attention more formally. Their state space duality framework shows that a selective SSM and a variant of attention are two ways of computing with the same kind of structured matrix, a semiseparable matrix, one through a recurrence and one through a matrix multiplication. That connection let them design a layer that uses matrix-multiply hardware more effectively: Mamba-2's core layer, a refinement of Mamba's selective SSM, is 2 to 8 times faster while remaining competitive with Transformers on language modelling.

```mermaid
flowchart LR
    T["Token x_t"] -->|"compute"| P["Step size, B_t, C_t"]
    P -->|"decay and write"| S["State h_t = A_t h_t-1 + B_t x_t"]
    S -->|"read with C_t"| Y["Output y_t"]
    S -->|"carried to next token"| N["Next step"]
    SC["Training: associative scan"] -->|"log rounds, parallel"| S
```

*A selective SSM step: the token sets how much to forget, what to write and what to read; training computes all steps with a parallel scan.*

> **What to remember:** Mamba makes the SSM's step size and projections depend on the current token, so it can choose what to keep and what to forget. That breaks the convolution trick, but the recurrence is associative, so a parallel scan computes it in logarithmic rounds. Mamba-3B matched Transformers twice its size; Mamba-2 is 2–8 times faster.

## Part 3: What a fixed state cannot do

### The recall problem

A selective SSM compresses everything it has read into a state of fixed size. Attention does not compress at all: the KV cache keeps every token, and each new token can look up any of them exactly. For most of language modelling, compression is fine; a summary of what came before is enough to predict the next word. For some tasks it is not: retrieving a specific fact from a long document, copying a passage, or following the format of examples given in the prompt all require looking up a particular earlier token, not a summary.

### A toy experiment

The script below stores K random key-value pairs and then looks one up. The state model is the best case for a linear recurrent memory: it folds every pair into a fixed d×d matrix by summing outer products, with no decay, and reads it by multiplying with the query key. Attention keeps every key and value and does a softmax lookup. Recall counts as correct if the retrieved vector is closest to the right value. The state has 64×64 = 4,096 numbers whatever K is:

```text
state holds 64x64 = 4096 numbers whatever K is; attention keeps 2*K*64
 pairs K  state recall  attention recall  attention memory
      16          100%              100%              2048
      64          100%              100%              8192
     128           94%              100%             16384
     256           67%              100%             32768
    1024           10%              100%            131072
```

Up to K = 64, as many pairs as the state's dimension, the state recalls perfectly. Beyond that, the stored pairs interfere: 94% at 128, 67% at 256, 10% at 1,024. Attention stays at 100% throughout, because its memory grows with K. This is a toy, a linear associative memory rather than Mamba itself, and a selective SSM can do better by choosing what to store. But the underlying constraint applies to any fixed-size state: past some amount of content, something must be lost.

### The theory and the evidence

Jelassi et al. (2024) made the constraint formal. They called models with a fixed-size latent state that does not depend on sequence length generalized state-space models, and proved that a two-layer Transformer can copy strings of length exponential in its size while such models are fundamentally limited by their state. Empirically, Transformers outperformed these models in efficiency and generalization on synthetic copying tasks, and pretrained Transformers dramatically outperformed pretrained SSMs at copying and retrieving information from context.

### In-context learning and format

The Jamba paper found a related, practical symptom. On some few-shot classification datasets, a pure Mamba model performed poorly, and looking closer, the authors found it often did not follow the answer format: on IMDB, where answers should be "Positive" or "Negative", it produced answers like "Very Good", "Funny" or "3/10". The attention and hybrid models followed the format. The authors linked this to in-context learning's dependence on induction heads, attention patterns that perform approximate copying, and conjectured that without attention the pure Mamba model found in-context learning difficult.

```mermaid
flowchart TD
    C["Long context"] -->|"compressed into"| S["Fixed-size state"]
    C -->|"kept in full"| K["KV cache"]
    S -->|"enough for"| G["General language modelling"]
    S -->|"loses detail for"| R["Exact recall, copying, few-shot format"]
    K -->|"exact lookup"| R
    K -->|"cost"| M["Memory grows with context"]
```

*A fixed state is enough for predicting most text but loses the detail needed for exact recall; the KV cache keeps it at a memory cost.*

### What selectivity buys back

The toy's state model stores everything with equal weight, which is the worst case for interference. A selective SSM can do better in two ways. It can decline to write unimportant tokens, through a small step size, so that the state's capacity goes to what matters. And it can decay old content it no longer needs, freeing capacity for new content. Both help when the important information in a context is sparse, which is common in natural text and is why a passkey hidden in a long document can be recalled.

Neither changes the arithmetic of capacity. If a task requires holding many independent facts at once, such as a long list of names and phone numbers, any of which might be asked about, a fixed state of a given size can hold only so many before they interfere, and choosing well cannot help when everything is equally likely to be needed. The model also has to decide what to keep before it knows the question, unless the question comes first. Attention, by contrast, defers that decision: it keeps everything and decides what to look at when the query arrives.

### Prompt order matters more

That last point has a practical consequence. For a pure SSM, a question placed before a long document lets the model know what to keep while reading; a question placed after it forces the model to have kept the right things without knowing what would be asked. Attention-based models should in principle be less sensitive to this ordering, because they can look back. This follows from the architecture rather than from a measurement cited here, so teams evaluating SSM-based models for document tasks should test both orders; they may find that putting instructions and questions first recovers much of the gap.

> **What to remember:** A fixed-size state must eventually lose information. In the toy, recall falls from 100% to 10% as stored pairs grow past the state's dimension, while attention stays at 100%. Theory (Jelassi et al.) and practice (Jamba's format failures) agree: pure SSMs are weaker at copying, retrieval and in-context learning.

## Part 4: Hybrids

### Jamba

Jamba (Lieber et al., 2024) interleaves Transformer and Mamba layers and adds mixture-of-experts to some of them. The released model has 12B active and 52B total parameters and fits on a single 80GB GPU. In ablations with 1.3B-parameter models trained on 250B tokens, a hybrid outperformed both pure attention and pure Mamba, with no substantial difference between one attention layer for every three Mamba layers and one for every seven; the released model uses the 1:7 ratio. The hybrid followed few-shot formats as well as the pure attention model. Jamba also found that, with Mamba layers present, explicit positional encodings such as RoPE were unnecessary.

The memory benefit is large. The paper compares KV cache sizes for a 256K-token context in 16-bit precision: 128GB for Llama-2 7B, 32GB for Mistral 7B and for Mixtral, and 4GB for Jamba. It reports strong results up to 256K tokens of context.

### Samba

Samba (Ren et al., 2024), from Microsoft, combines Mamba layers with sliding-window attention, attention that looks only at a recent window of tokens, so that its cost does not grow with the full context either. The design gives each mechanism a role: Mamba compresses the long history into its state, and sliding-window attention gives precise recall of recent tokens. Scaled to 3.8B parameters and 3.2T training tokens, it outperformed the strong models it was compared with. Pretrained on 4K-token sequences, it showed improved perplexity at contexts up to 1M tokens zero-shot, and after fine-tuning on 4K sequences it extrapolated to 256K tokens with perfect recall on a passkey retrieval task. It reported 3.73 times the throughput of grouped-query attention Transformers on 128K-token prompts.

Samba's passkey result is worth reading carefully. Passkey retrieval asks for one specific item hidden in a long context, the kind of exact recall Part 3 says a fixed state finds hard. Samba's sliding window only sees recent tokens, so the passkey must be carried in the Mamba state across the gap; that it works shows selective state can hold a small amount of important information over very long distances. What it cannot do is hold a large amount, as the phonebook-style results in the next section show.

### NVIDIA's controlled comparison

Most comparisons between architectures differ in data, size and training budget, which makes them hard to interpret. Waleffe et al. (2024), at NVIDIA, trained 8B-parameter Mamba, Mamba-2 and Transformer models on the same datasets of up to 3.5T tokens, and a hybrid of 43% Mamba-2 layers, 7% attention layers and 50% MLP layers.

The pure SSMs matched or exceeded the Transformer on many tasks, but lagged on tasks requiring strong copying or in-context learning, such as 5-shot MMLU and Phonebook, a task of looking up a number in a long list, and on long-context reasoning. The hybrid exceeded the Transformer on all 12 standard tasks they evaluated, by 2.65 points on average, and was predicted to be up to 8 times faster at generating tokens. On 23 further long-context tasks, with variants extended to 16K, 32K and 128K tokens, it closely matched or exceeded the Transformer on average.

```mermaid
flowchart LR
    J["Jamba: 1 attention per 7 Mamba, plus MoE"] -->|"KV cache at 256K"| J2["4GB vs 32GB for Mixtral"]
    S["Samba: Mamba plus sliding-window attention"] -->|"128K prompts"| S2["3.73x throughput"]
    N["NVIDIA 8B: 43% Mamba-2, 7% attention"] -->|"12 standard tasks"| N2["+2.65 points over Transformer"]
    J2 -->|"common pattern"| P["Few attention layers, mostly SSM"]
    S2 -->|"common pattern"| P
    N2 -->|"common pattern"| P
```

*Three hybrids with different recipes converge on the same pattern: mostly state-space layers, with a small share of attention.*

> **What to remember:** Jamba (1 attention layer per 7 Mamba, with MoE) cut the 256K-token KV cache to 4GB versus 32GB for Mixtral. Samba paired Mamba with sliding-window attention and extrapolated to 256K tokens. NVIDIA's controlled 8B study found a hybrid with 7% attention layers beat the Transformer on all 12 standard tasks while pure SSMs lagged on copying and in-context learning.

## Part 5: Why a few attention layers are enough

### Division of labour

The hybrids suggest a division of labour. Most of what a language model does at each layer, building up representations of meaning, syntax and local context, does not need exact access to every earlier token, and a selective SSM does it well with constant memory. A small number of operations do need exact access: retrieving a specific earlier token, copying a span, matching the format of a few-shot example. A handful of attention layers can supply those, and the rest of the network can use what they retrieve.

H3's result in 2022, two attention layers in a 125M model, Jamba's finding that one in four and one in eight performed similarly, and NVIDIA's 7% are consistent with this: the benefit of attention for recall seems to saturate at a small fraction of layers.

### Memory arithmetic

The memory saving follows directly. The script below compares per-sequence inference memory for an assumed 32-layer model: attention layers with grouped-query attention, 8 KV heads of 128 dimensions in bf16, need 4 KiB per token per layer; SSM layers, in an assumed Mamba-2-style configuration, hold a fixed 2 MiB state each.

```text
  context   32 attention    32 SSM   hybrid 4 attn + 28 SSM
     4096       0.50 GiB  0.06 GiB                 0.12 GiB
    32768       4.00 GiB  0.06 GiB                 0.55 GiB
   131072      16.00 GiB  0.06 GiB                 2.05 GiB
  1048576     128.00 GiB  0.06 GiB                16.05 GiB
```

The pure SSM's memory does not grow at all. The hybrid with 4 attention layers out of 32 grows at an eighth of the full Transformer's rate, 2 GiB instead of 16 GiB at 128K tokens. That is the same order of reduction Jamba reported, and it translates directly into larger batches, longer contexts or smaller GPUs at serving time.

### Generation speed

Decoding is memory-bound: each new token's cost is dominated by reading weights and the KV cache. Replacing most attention layers with SSM layers removes most of the KV cache reads, so the cost per token stops growing with context in those layers. That is the source of the large generation speedups reported for hybrids, such as NVIDIA's predicted 8 times and Samba's 3.64 times when generating 64K tokens. The gain is largest at long contexts, where the KV cache dominates, and small at short ones, where weight reads dominate.

### Where to place the attention layers

The papers differ on placement. H3's hybrid put attention in the second layer and the middle; Jamba spreads attention evenly, one layer in every block of eight. No single placement has been shown to be best across settings, and it is a design choice that published ablations cover only partially.

```mermaid
flowchart TD
    L["Layer stack"] -->|"most layers"| S["SSM: representations, local context, summary"]
    L -->|"few layers"| A["Attention: exact lookup"]
    S -->|"constant memory"| M1["Small inference state"]
    A -->|"KV cache for few layers"| M2["Memory grows slowly"]
    A -->|"supplies retrieved tokens"| S
```

*The division of labour in a hybrid: SSM layers carry most of the computation with constant memory; a few attention layers retrieve exact tokens for the rest of the network to use.*

> **What to remember:** Hybrids work because exact recall is needed in only a few places in the network. With 4 attention layers out of 32, KV memory grows at an eighth of a Transformer's rate, 2 GiB instead of 16 GiB at 128K tokens, which turns into faster long-context decoding and larger batches.

## Part 6: Choosing an architecture

### When an SSM or hybrid is attractive

- **Long contexts at serving time.** When prompts or generations run to hundreds of thousands of tokens, the KV cache dominates memory and decode cost; hybrids reduce both by roughly the ratio of attention layers removed.
- **High-throughput generation.** Constant or slowly growing per-sequence memory allows larger batches on the same hardware.
- **Streaming and on-device use.** A pure SSM's fixed state suits applications that process an unbounded stream with fixed memory, where the recall limits are acceptable.
- **Non-language sequences.** Mamba reported strong results on audio and genomics, where long sequences and less dependence on exact copying favour SSMs.

### When attention-heavy models remain safer

- **Retrieval-heavy workloads.** Retrieval-augmented generation, long-document question answering and tasks that copy from context lean on exactly what fixed states do worst; a hybrid needs evaluation on these specifically.
- **Few-shot prompting.** If the application relies on in-context examples to set format or behaviour, check format adherence; Jamba's pure Mamba model failed at it.
- **Ecosystem maturity.** Transformer serving stacks, kernels, quantization and fine-tuning tools are more mature; SSM layers need their own kernels and support in the serving engine.

### Evaluating a hybrid

Standard benchmarks can hide the weakness. NVIDIA's study needed tasks like Phonebook and 5-shot MMLU to see the pure SSMs' gap. An evaluation for a candidate model should include synthetic recall at the context lengths you will use, such as passkey or key-value lookup with many keys, few-shot tasks that check format adherence, and long-context tasks from your own domain. Measure serving memory and throughput at your real context lengths, since that is where the benefit appears.

> **What to remember:** Prefer hybrids for long contexts, high-throughput generation and streaming; be careful with retrieval-heavy and few-shot workloads, and with tooling maturity. Evaluate with recall tasks at your real context lengths and few-shot format checks, not only standard benchmarks.

## Trade-offs and limitations

- **Fixed state means lossy memory.** Pure SSMs must compress; exact recall of many items degrades, and no amount of selectivity removes this for large enough content.
- **Hybrids reintroduce some KV cache.** Memory still grows with context, at a reduced rate set by the share of attention layers.
- **Kernel and serving support.** Selective scans need specialized kernels; serving engines, quantization and parallelism strategies for SSM layers are less mature than for attention.
- **Evidence is from a handful of studies.** The strongest controlled comparison is at 8B parameters; results at much larger scale are less documented publicly.
- **Design choices are under-explored.** The ratio and placement of attention layers, and the interaction with mixture-of-experts, have been ablated only partially.
- **The toy experiments simplify.** The recall experiment uses a linear associative memory, not a trained Mamba model; the memory table uses an assumed configuration.

## Common misconceptions or mistakes

- **"SSMs are just RNNs, and RNNs were abandoned."** SSMs are linear recurrences that can be trained in parallel by a scan, which removes the training bottleneck that held RNNs back.
- **"Selectivity means Mamba can remember anything it chooses."** It chooses what to keep, but the state's size still bounds how much can be kept.
- **"Linear time means no downside."** The constant memory comes from compression, which costs exact recall and in-context learning.
- **"Benchmarks show Mamba matches Transformers, so they are interchangeable."** Matching on standard benchmarks hid gaps on copying, Phonebook and 5-shot MMLU in the controlled study.
- **"A hybrid needs about half attention layers."** Results suggest a small share, one in four to one in eight, or 7% of layers, is enough.
- **"The memory saving is the same at every context length."** It scales with context; at short contexts weights dominate and the gain is small.

## Sources

- Gu and Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (2023): https://arxiv.org/abs/2312.00752
- Dao and Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality" (Mamba-2, 2024): https://arxiv.org/abs/2405.21060
- Gu, Goel and Ré, "Efficiently Modeling Long Sequences with Structured State Spaces" (S4, 2021): https://arxiv.org/abs/2111.00396
- Fu et al., "Hungry Hungry Hippos: Towards Language Modeling with State Space Models" (2022): https://arxiv.org/abs/2212.14052
- Jelassi et al., "Repeat After Me: Transformers are Better than State Space Models at Copying" (2024): https://arxiv.org/abs/2402.01032
- Lieber et al., "Jamba: A Hybrid Transformer-Mamba Language Model" (2024): https://arxiv.org/abs/2403.19887
- Ren et al., "Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling" (2024): https://arxiv.org/abs/2406.07522
- Waleffe et al., "An Empirical Study of Mamba-based Language Models" (2024): https://arxiv.org/abs/2406.07887
