---
title: "GPU memory math for serving: weights, KV cache and activations, worked through for Llama 3.1 8B and 70B"
hook: "Llama 3.1 70B needs 141 GB just for bf16 weights, so two 80 GB H100s look like enough. They are not, once the utilization cap and runtime overhead are counted. A calculator built from config.json shows where every gigabyte goes and how many users fit."
domain: "AI infrastructure"
format: build
tags: [gpu-memory, kv-cache, llm-serving, capacity-planning, vllm]
readTime: "19 min"
date: 2026-12-15
aiGenerated: true
---

Whether a model fits on a GPU is the first question in serving it, and the usual answer is wrong in an instructive way. People multiply the parameter count by two bytes, compare the result with the card's memory, and stop. That number is necessary, but it decides only whether the server starts. How many users it can serve, at what context length, and how fast, is decided by what is left after the weights, and nearly all of that goes to the KV cache.

This article builds a small calculator that reads the numbers in a model's `config.json` and produces a memory budget, then works it through for two real models, Llama 3.1 8B and Llama 3.1 70B, on NVIDIA H100 GPUs. Along the way it covers how to count parameters from the config, why the KV cache per token is a fixed number you can compute in one line, how tensor parallelism and quantization change the picture, why memory capacity also sets decode speed, and why the way KV memory is allocated matters as much as how much there is.

All sizes are in decimal gigabytes (10⁹ bytes), the unit GPU spec sheets use. The H100 SXM has 80 GB of memory and 3.35 TB/s of memory bandwidth, per NVIDIA's specification page.

```mermaid
flowchart LR
    C["config.json"] -->|"count matrices"| W["Weights"]
    C -->|"layers x KV heads x head dim"| K["KV bytes per token"]
    G["GPU memory x utilization cap"] -->|"subtract"| P["KV pool"]
    W -->|"subtract"| P
    A["Activations, CUDA graphs, runtime"] -->|"subtract"| P
    P -->|"divide"| T["Tokens of context that fit"]
    K -->|"divide by"| T
    T -->|"split across users"| U["Concurrency at a given context length"]
```

*The serving budget in one picture: weights and fixed overheads come off the top, the rest is KV pool, and the pool divided by bytes per token is the number of tokens the server can hold.*

## Part 1: What occupies GPU memory while serving

### The four consumers

A GPU running an inference server holds four kinds of data.

- **Weights.** Every parameter, at the precision being served. Static: loaded once, read on every forward pass.
- **KV cache.** For every token of every active sequence, the key and value vectors from every attention layer. It grows by a fixed amount per token and is freed when a sequence finishes.
- **Activations.** The temporary tensors of one forward pass: the hidden states, the MLP's intermediate tensors, attention scratch space, and the logits for sampled positions. They are freed after each step but must fit at their peak.
- **Runtime overhead.** The CUDA context, kernels' workspaces, memory captured by CUDA graphs, communication buffers for multi-GPU serving, and slack lost to the allocator.

The vLLM paper gives a reference point. For a 13B-parameter model on an NVIDIA A100 with 40 GB, about 65% of memory held the weights and close to 30% held the KV cache. The weights are static; the KV cache is the dynamic part that determines how many requests can be batched together.

### How a serving engine divides it up

Engines like vLLM do not let memory be allocated freely during serving. At startup they take a fixed fraction of the GPU's memory, load the weights, run a profiling pass at the largest batch they will accept to measure peak activation memory, and hand whatever remains to a preallocated KV pool. vLLM's `--gpu-memory-utilization` sets that fraction; its current documentation gives a default of 0.92, or 1.0 when the KV cache is sized from measured memory. The calculator below uses 0.90 as a conservative round number.

The practical consequence is that the KV pool's size is decided by subtraction. Anything that takes more memory, whether larger weights, a bigger batched-token budget during profiling, or more CUDA graphs, comes out of the KV pool.

```mermaid
flowchart TD
    M["80 GB H100"] -->|"utilization cap 0.90"| U["72 GB usable"]
    U -->|"load weights"| W["16.1 GB: 8B in bf16"]
    U -->|"profile peak forward pass"| A["about 1.1 GB activations"]
    U -->|"CUDA context, graphs, buffers"| O["about 2 GB, assumed"]
    U -->|"whatever is left"| K["52.8 GB KV pool"]
    K -->|"128 KiB per token"| T["about 403,000 tokens"]
```

*For Llama 3.1 8B on one H100, three quarters of usable memory ends up as KV pool; the weights are less than a quarter.*

> **What to remember:** Serving memory holds weights, KV cache, activations and runtime overhead. The engine reserves a fixed fraction of the GPU, subtracts weights, peak activations and overhead, and gives the rest to the KV pool. The KV pool's size, not whether the weights fit, sets capacity.

## Part 2: Weights, counted from the config

### Reading the config

The Llama 3.1 configs give everything needed. The 8B model has a hidden size of 4,096, 32 layers, 32 attention heads, 8 key-value heads, an MLP intermediate size of 14,336 and a vocabulary of 128,256 tokens. The 70B model has a hidden size of 8,192, 80 layers, 64 attention heads, 8 key-value heads, an intermediate size of 28,672 and the same vocabulary. Both have untied input and output embeddings and are stored in bf16.

The head dimension is the hidden size divided by the number of attention heads: 128 for both models. Because there are fewer key-value heads than query heads, the models use grouped-query attention: several query heads share each key and value head, which shrinks the key and value projections and, as Part 3 shows, the KV cache.

### Counting parameters

Each transformer layer has:

- **Attention:** a query projection and an output projection, each hidden × hidden, and key and value projections, each hidden × (KV heads × head dim).
- **MLP:** Llama's gated MLP has three matrices, gate, up and down, each hidden × intermediate.
- **Norms:** two RMSNorm weight vectors of hidden size.

On top of the layers sit the input embedding and the output projection (the LM head), each vocab × hidden, and a final norm.

```python
GB = 1e9
CONFIGS = {   # copied from the Llama 3.1 Instruct config.json files
    "Llama-3.1-8B":  dict(h=4096, layers=32, heads=32, kv_heads=8, inter=14336, vocab=128256),
    "Llama-3.1-70B": dict(h=8192, layers=80, heads=64, kv_heads=8, inter=28672, vocab=128256),
}

def params(c):
    hd = c["h"] // c["heads"]
    attn = 2 * c["h"] * c["h"] + 2 * c["h"] * c["kv_heads"] * hd   # q, o full; k, v grouped
    mlp = 3 * c["h"] * c["inter"]                                    # gate, up, down
    per_layer = attn + mlp + 2 * c["h"]                              # two RMSNorm weights
    return c["layers"] * per_layer + 2 * c["vocab"] * c["h"] + c["h"]  # untied embed + lm_head, final norm

def kv_bytes_per_token(c, bytes_per=2):
    hd = c["h"] // c["heads"]
    return 2 * c["layers"] * c["kv_heads"] * hd * bytes_per        # K and V, every layer
```

```text
Llama-3.1-8B: 8.03B parameters, KV cache 128 KiB/token in bf16, 64 KiB in fp8
Llama-3.1-70B: 70.55B parameters, KV cache 320 KiB/token in bf16, 160 KiB in fp8
```

The counts match the models' names. In bf16, at two bytes per parameter, the 8B model's weights take 16.1 GB and the 70B model's take 141.1 GB.

### Where the parameters are

The breakdown explains which optimizations matter. In the 8B model, each layer's MLP holds 176 million parameters and its attention 42 million, so the MLP is about four fifths of each layer. The two embedding matrices together hold 1.05 billion parameters, 13% of the model, because the vocabulary is large. In the 70B model, embeddings are only 3% of the total. For a small model with a large vocabulary, the embedding and LM head are a significant share of memory; for a large model they are not.

### Quantization changes the bytes per parameter

Serving in FP8 halves the bytes per weight: the 70B model's weights drop from 141.1 GB to 70.6 GB, and 4-bit formats roughly halve that again, plus a small amount for scales. Quantizing weights is usually the largest single lever on whether a model fits, and it frees memory for the KV pool. Whether the quality loss is acceptable is a separate measurement that the memory arithmetic does not answer.

> **What to remember:** Parameters can be counted from config.json: per layer, 2h² + 2h·(KV heads·head dim) for attention, 3h·intermediate for the MLP, plus two vocab × hidden embedding matrices. Llama 3.1 8B is 8.03 billion parameters (16.1 GB in bf16), 70B is 70.55 billion (141.1 GB). FP8 halves those.

## Part 3: The KV cache, one token at a time

### The formula

For every token in every sequence, each attention layer stores one key vector and one value vector per key-value head. The bytes per token are:

2 (key and value) × layers × KV heads × head dim × bytes per element

For Llama 3.1 8B in bf16, that is 2 × 32 × 8 × 128 × 2 = 131,072 bytes, exactly 128 KiB per token. For 70B, 2 × 80 × 8 × 128 × 2 = 327,680 bytes, 320 KiB per token. A single 128,000-token conversation therefore needs about 16.8 GB of KV cache on the 8B model, more than the model's own weights, and about 41.9 GB on the 70B model.

The vLLM paper makes the same calculation for OPT-13B, which uses full multi-head attention: 2 × 5,120 hidden × 40 layers × 2 bytes = 800 KB per token, so one 2,048-token request can need 1.6 GB.

### Why grouped-query attention matters so much

If Llama 3.1 70B had used full multi-head attention, with 64 key-value heads instead of 8, its KV cache would be eight times larger: 2.5 MiB per token. Grouped-query attention is first of all a memory optimization for serving. The same server that holds about 400,000 tokens of context would hold about 50,000. The parameter count barely notices the difference; the KV cache is dominated by it.

### KV cache precision

The KV cache can be stored at a different precision from the weights. vLLM's `--kv-cache-dtype` accepts FP8 among many other formats. FP8 halves the bytes per token: 64 KiB for 8B and 160 KiB for 70B, doubling the number of tokens the same pool holds. As with weight quantization, the cost is a possible loss of accuracy, especially on long contexts where small errors in many keys add up, and it has to be measured on the workload.

### When the cache outgrows the weights

Dividing the weights' size by the KV bytes per token gives the total context, summed over all sequences in a batch, at which the KV cache becomes larger than the model:

```text
Tokens of context (summed over the batch) at which the KV cache outgrows the weights:
  Llama-3.1-8B: 122,532 tokens
  Llama-3.1-70B: 430,626 tokens
```

For the 8B model, 30 users each with 4,000 tokens of context already need more KV memory than the weights. A serving deployment of a small model is mostly a KV cache with a model attached.

```mermaid
flowchart LR
    L["Layers: 32 or 80"] -->|"multiply"| X["Bytes per token"]
    H["KV heads: 8, not 32 or 64"] -->|"multiply"| X
    D["Head dim: 128"] -->|"multiply"| X
    B["Bytes per element: 2 bf16, 1 fp8"] -->|"multiply"| X
    X -->|"times 2 for K and V"| R["128 KiB for 8B, 320 KiB for 70B"]
    R -->|"times total context"| T["KV cache size"]
```

*The KV cache per token depends only on layers, key-value heads, head dimension and precision; hidden size and MLP width do not enter it.*

> **What to remember:** KV bytes per token = 2 × layers × KV heads × head dim × bytes. Llama 3.1 8B needs 128 KiB per token and 70B 320 KiB in bf16. Grouped-query attention cut that eightfold for 70B; FP8 KV halves it again. For the 8B model, about 120,000 tokens of total context outweigh the weights.

## Part 4: The full budget, on real setups

### The calculator

The budget subtracts weights, peak activations and runtime overhead from the usable memory, and divides what remains by the KV bytes per token. Two inputs are estimates, and the code says so:

- **Activations.** The peak of one forward pass over the batched-token budget (8,192 tokens here), estimated from the MLP's gate, up and activated tensors and a few hidden-size buffers in bf16, plus fp32 logits for up to 256 sampled positions. Real engines measure this by profiling. The estimate comes out at 1–2 GB.
- **Overhead.** 2 GB per GPU for the CUDA context, CUDA graphs, communication buffers and allocator slack. This is an assumed round number, not a measurement; vLLM's documentation notes that CUDA graphs take extra memory and can be reduced or disabled.

```python
def activations(c, tokens, seqs):
    return tokens * (3 * c["inter"] + 4 * c["h"]) * 2 + seqs * c["vocab"] * 4

def budget(name, gpus=1, gpu_gb=80, util=0.90, wbytes=2, kvbytes=2,
           batched_tokens=8192, max_seqs=256, overhead_gb=2.0):
    c = CONFIGS[name]
    usable = gpus * gpu_gb * GB * util
    w = params(c) * wbytes
    act_total = activations(c, batched_tokens, max_seqs)  # tensor parallelism splits it, total ~unchanged
    ovh = gpus * overhead_gb * GB                        # CUDA context, graphs, allocator slack (assumed)
    kv = usable - w - act_total - ovh
    per_tok = kv_bytes_per_token(c, kvbytes)
    return dict(usable=usable, weights=w, act=act_total, overhead=ovh, kv=kv,
                per_tok=per_tok, tokens=max(0, kv) / per_tok)
```

```text
setup                         usable  weights  activ.  overhd  KV pool   KV tokens
8B, 1x H100, bf16               72.0     16.1     1.1     2.0     52.8     403,100
8B, 1x H100, bf16, fp8 KV       72.0     16.1     1.1     2.0     52.8     806,199
70B, 1x H100, fp8 weights       72.0     70.6     2.1     2.0     -2.6           0
70B, 2x H100, bf16             144.0    141.1     2.1     4.0     -3.2           0
70B, 2x H100, fp8 weights      144.0     70.6     2.1     4.0     67.4     205,593
70B, 4x H100, bf16             288.0    141.1     2.1     8.0    136.8     417,527
70B, 8x H100, bf16             576.0    141.1     2.1    16.0    416.8   1,272,019
```

### Reading the table

**Llama 3.1 8B on one H100** is comfortable. The weights take 16 GB, and the KV pool holds about 403,000 tokens, or 806,000 with an FP8 KV cache.

**Llama 3.1 70B on two H100s in bf16 does not fit.** The 141 GB of weights are smaller than the 160 GB of two cards, which is where the naive calculation stops. But with a 0.90 cap, only 144 GB is usable, and after activations and overhead the pool is negative. Raising the cap to 0.95 would give about 5 GB of pool, enough for roughly 15,000 tokens, which is a server that starts but cannot do much. The configuration that looks like it fits is the one to avoid.

**Llama 3.1 70B on one H100 with FP8 weights** also fails: 70.6 GB of weights leave nothing for a KV cache inside 72 GB. FP8 weights on **two** H100s works, with about 206,000 tokens of pool.

**Llama 3.1 70B in bf16 on four H100s** has a pool of 137 GB, about 418,000 tokens, roughly the same token capacity as the 8B model on one GPU. On eight H100s, the pool triples, because the weights are a fixed cost: doubling the GPUs from four to eight adds 288 GB of usable memory, all of which, less overhead, goes to the KV pool.

### What tensor parallelism does to the KV cache

With tensor parallelism, each GPU holds a slice of every layer, including a share of the key-value heads, so the KV cache is split across GPUs the same way. Llama 3.1 has 8 KV heads; at a tensor-parallel degree of 8, each GPU holds one. Past that degree, the KV heads cannot be split further and are replicated, so adding GPUs beyond the number of KV heads stops shrinking the per-GPU KV cache. The calculator's totals assume the degree is no larger than the KV head count.

```mermaid
flowchart TD
    Q["Does the model fit?"] -->|"weights under usable memory"| F["Server starts"]
    F -->|"pool / bytes per token"| C["Token capacity"]
    C -->|"too small for the workload"| O{"Options"}
    O -->|"more GPUs: pool grows, weights fixed"| G["Tensor parallel"]
    O -->|"halve bytes per weight"| W["FP8 or 4-bit weights"]
    O -->|"halve bytes per token"| K["FP8 KV cache"]
    O -->|"cap context per request"| M["Lower max_model_len"]
```

*Once the server starts, every capacity lever either grows the pool or shrinks the bytes per token; which to pull depends on what each costs in quality and money.*

> **What to remember:** Llama 3.1 8B on one H100 holds about 400,000 tokens of KV. Llama 3.1 70B in bf16 does not fit on two H100s once the utilization cap and overhead are counted; it needs four (about 420,000 tokens) or FP8 weights on two (about 206,000). Extra GPUs go almost entirely to the KV pool.

## Part 5: From tokens to users

### Concurrency at a given context length

A pool of tokens is shared among sequences. If every sequence used its full context, the number that fit is the pool divided by the context length:

```text
Concurrent sequences that fit, if every sequence holds the full context:
                          ctx 2048    ctx 8192   ctx 32768  ctx 131072
8B, 1x H100                    196          49          12           3
8B, 1x H100, fp8 KV            393          98          24           6
70B, 2x H100, fp8 w            100          25           6           1
70B, 4x H100                   203          50          12           3
```

Long contexts are expensive. The same 8B server that holds 196 two-thousand-token conversations holds 3 at the full 131,072-token context. A product that advertises a 128K context and expects many concurrent users at that length needs either a very large pool, a smaller KV per token, or prefix caching, where sequences sharing a long common prefix, such as a system prompt or a document, store it once.

### Real requests are shorter than their limits

The table is a worst case. Real requests vary widely in length, and most use a fraction of the maximum, which is why the allocation strategy in Part 7 matters. A server sized for the average request but forced to reserve for the maximum serves a small fraction of the users it could.

### Prefill needs room too

New requests arrive with prompts. Processing a prompt, the prefill, writes its keys and values into the cache in one pass and needs activation memory proportional to the number of tokens processed at once. Engines bound this with a batched-token budget per step (vLLM's `--max-num-batched-tokens`) and use it in the profiling pass at startup, so a larger budget means faster prefill of long prompts and a slightly smaller KV pool.

> **What to remember:** Capacity in users is the pool divided by context per user. Llama 3.1 8B on one H100 holds about 196 sequences at 2K tokens but only 3 at 128K. Long-context products need prefix sharing, a smaller KV per token or a much larger pool.

## Part 6: Memory capacity also sets speed

### Decode is a memory-bandwidth problem

Generating one token for each sequence in a batch, a decode step, reads all the weights once and each sequence's KV cache once. With small batches, the arithmetic is tiny compared with the data moved, so the time per step is bounded below by the bytes read divided by memory bandwidth. This gives a lower bound on decode time from the same numbers as the budget.

```text
Decode lower bound on one H100 (3.35 TB/s), 8B bf16, every sequence at 4,096 tokens of context:
  batch  GB read/step  KV share   ms/step  tok/s total  tok/s per seq
      1          16.6        3%      4.95          202            202
      8          20.4       21%      6.08        1,317            165
     32          33.2       52%      9.92        3,225            101
     64          50.4       68%     15.05        4,252             66
     96          67.6       76%     20.18        4,757             50
```

The batch stops at 96 because at 4,096 tokens per sequence the pool holds about 98 sequences.

### What the numbers mean

**Batching amortizes the weights.** A batch of one reads 16 GB of weights to produce one token: about 200 tokens per second at best. A batch of 32 reads the same weights once for 32 tokens. Total throughput rises sixteenfold from batch 1 to batch 32.

**The KV cache then takes over.** At batch 32, half the bytes read are KV cache; at batch 96, three quarters. Each extra sequence adds its own KV reads, so throughput rises more slowly and per-sequence speed falls: from about 200 tokens per second alone to about 50 at batch 96.

**More memory buys throughput, not latency.** A larger KV pool allows larger batches, which raises total tokens per second, but each user's tokens come more slowly. Serving is a choice of where to sit on this curve, and the memory budget sets how far along it you can go.

These are lower bounds from bandwidth alone. Real kernels reach a fraction of peak bandwidth, and at large batches the computation itself becomes significant.

```mermaid
flowchart LR
    B1["Batch 1: weights dominate"] -->|"add sequences"| B32["Batch 32: half weights, half KV"]
    B32 -->|"add more"| B96["Batch 96: KV dominates"]
    B1 -->|"about 200 tok/s total"| T["Throughput"]
    B32 -->|"about 3,200 tok/s"| T
    B96 -->|"about 4,800 tok/s, 50 per user"| T
```

*Batching spreads the cost of reading the weights; past a point, each sequence's own KV reads dominate, and throughput gains flatten while per-user speed keeps falling.*

> **What to remember:** A decode step reads all weights plus every sequence's KV cache, so its time is bounded by bytes / bandwidth. For 8B on an H100 at 4K context, throughput rises from about 200 to 4,800 tokens per second as batch grows to 96, while per-sequence speed falls from 200 to 50.

## Part 7: How KV memory is allocated

### The fragmentation problem

The pool's size matters only if the memory in it holds tokens. The vLLM paper found that in existing systems only 20.4% to 38.2% of KV cache memory stored actual token states. The cause was allocation: systems reserved a contiguous chunk per request sized for the maximum length it might reach, and the unused part of that chunk, plus gaps between chunks of different sizes, was wasted.

The script simulates 2,000 requests with log-normally distributed prompt and output lengths: a mean of 1,308 tokens, a median of 976, and a 99th percentile of 6,085, under a maximum model length of 8,192.

```text
KV memory actually holding tokens, 2,000 requests, max_model_len 8,192:
  reserve max_model_len per request     16.0% of reserved memory holds tokens
  reserve prompt + max_tokens=2048      43.9% of reserved memory holds tokens
  paged, 16-token blocks                99.4% of reserved memory holds tokens
  paged, 128-token blocks               95.5% of reserved memory holds tokens
  (mean request 1308 tokens, median 976, p99 6085)
```

Reserving the maximum length wastes 84% of the pool. Reserving the prompt plus a generous output limit is better but still wastes more than half. The specific percentages depend on the simulated length distribution; the gap between strategies does not.

### Paging

vLLM's PagedAttention borrows from operating-system virtual memory. The KV cache of each sequence is split into fixed-size blocks of tokens, and blocks are allocated on demand as the sequence grows, anywhere in the pool, tracked by a block table. Waste is limited to the unfilled part of each sequence's last block. With 16-token blocks, 99.4% of reserved memory holds tokens in the simulation. The paper reports near-zero KV cache waste and throughput improvements of 2–4× over the systems it compared with, at the same latency.

Paging also enables sharing. Sequences with a common prefix, or parallel samples from one prompt, can point at the same blocks instead of copying them, which reduces memory further for those workloads.

For capacity planning, the lesson is to multiply the pool by the fraction that holds tokens. A 400,000-token pool behind an allocator that reserves maximum lengths serves like a 64,000-token pool.

```mermaid
flowchart TD
    R["Request arrives"] -->|"contiguous allocator"| S["Reserve max length up front"]
    S -->|"most of it never used"| W["16% of memory holds tokens"]
    R -->|"paged allocator"| P["Allocate a block per 16 tokens as it grows"]
    P -->|"waste only in last block"| E["99% of memory holds tokens"]
    E -->|"common prefixes"| SH["Share blocks across sequences"]
```

*Allocating KV memory in small blocks on demand turns a pool that is mostly reservations into one that is almost all tokens.*

> **What to remember:** Reserving the maximum length per request wasted 84% of KV memory in the simulation; vLLM measured only 20–38% utilization in earlier systems. Paged allocation in 16-token blocks keeps waste to the last block, about 1%, and lets sequences share common prefixes.

## Part 8: Sizing a deployment, step by step

### The procedure

Putting the parts together gives a procedure that takes a few minutes with the calculator and replaces guesswork about how many GPUs a model needs.

1. **Count weights** from the config at the precision you will serve.
2. **Compute KV bytes per token** from layers, KV heads, head dimension and the KV cache precision.
3. **Estimate the workload's resident tokens:** the number of concurrent sequences you need times their typical context length, not the maximum, multiplied by a small factor for allocator waste (about 1% with paging, far more without it).
4. **Compute the KV pool** for each candidate setup: usable memory minus weights, activations and overhead.
5. **Check the pool covers the resident tokens**, with headroom for bursts, and then check the decode lower bound at that batch size meets your latency target.

### A worked example

Suppose the target is Llama 3.1 70B serving 64 concurrent conversations with a typical context of 6,000 tokens. The resident tokens are 64 × 6,000 = 384,000; at 320 KiB each with 1% paging waste, that is 127 GB of KV cache in bf16, or 64 GB in FP8.

```text
setup                          KV pool   tokens     users at 6,000 tokens
4x H100, bf16                   136.8 GB  417,526    68
2x H100, fp8 weights            67.4 GB   205,593    33
2x H100, fp8 weights, fp8 KV    67.4 GB   411,186    67
```

Four H100s in bf16 meet the target with a few users of headroom. Two H100s with FP8 weights serve only half the users, because their KV pool is half the size. Adding an FP8 KV cache to that setup brings it to 67 users on half the hardware. The two viable options are therefore four GPUs at full precision, or two GPUs with both weights and cache in FP8, and the decision between them is a quality measurement and a price comparison, not a memory question.

The example also shows where the headroom is thin. Four users of slack on the four-GPU setup is little room for a burst of long conversations; a deployment expecting spikes needs either more GPUs, a lower maximum context per request, or admission control that queues new sequences when the pool is nearly full, which serving engines do by preempting or delaying requests.

> **What to remember:** Size a deployment from resident tokens, concurrent sequences times typical context, not from parameter count. For 64 users at 6,000 tokens on Llama 3.1 70B, the options are four H100s in bf16 or two with FP8 weights and FP8 KV; two with FP8 weights alone serve only half.

## Trade-offs and limitations

- **The activation and overhead figures are estimates.** Activations are approximated from the MLP's shape, and 2 GB per GPU of overhead is an assumption. Engines measure both at startup; the real KV pool will differ by a few gigabytes.
- **Decimal versus binary units.** Spec sheets use decimal gigabytes; tools often report GiB, which are 7% larger. Mixing them causes off-by-several-gigabytes errors.
- **Quantization trades memory for accuracy.** FP8 or 4-bit weights and FP8 KV caches change the budget dramatically, and their quality cost must be measured on the actual workload, especially for long contexts.
- **Utilization cap headroom.** A higher cap gives a larger pool but leaves less room for memory the engine did not anticipate; out-of-memory errors in production usually come from that margin.
- **Bandwidth bounds are optimistic.** Real kernels do not reach peak bandwidth, and attention over long contexts and large batches adds compute that the lower bound ignores.
- **Architecture details change the formula.** Sliding-window attention, multi-head latent attention, mixture-of-experts layers and state-space layers each change the weight count, the KV bytes per token, or both. The calculator covers standard dense transformers with grouped-query attention.
- **Tensor parallelism beyond the KV head count replicates the cache.** Llama 3.1's 8 KV heads limit how far the per-GPU KV cache can be split.

## Common misconceptions or mistakes

- **"Parameters × 2 bytes under GPU memory means it fits."** It means the weights fit. Llama 3.1 70B's 141 GB fits in two 80 GB cards on paper and leaves no KV pool in practice.
- **"The KV cache is a small add-on."** For an 8B model, 120,000 tokens of total context already exceed the weights; the KV pool is most of a serving GPU's memory.
- **"KV size scales with hidden size."** It scales with layers × KV heads × head dimension. Grouped-query attention makes it eight times smaller for Llama 3.1 70B than full multi-head attention would.
- **"Adding GPUs mostly makes it faster."** For memory-bound serving, extra GPUs mostly add KV pool, which allows bigger batches; per-user decode speed can still fall as batches grow.
- **"Max context length tells you capacity."** Capacity depends on how many sequences share the pool at their actual lengths, and on how much of the pool the allocator wastes.
- **"Bigger batches are free throughput."** Each sequence adds KV reads to every step, so per-user tokens per second falls as the batch grows.

## Sources

- Meta Llama 3.1 8B and 70B Instruct model configurations (config.json), as mirrored on Hugging Face: https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct and https://huggingface.co/unsloth/Meta-Llama-3.1-70B-Instruct
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023): https://arxiv.org/abs/2309.06180
- vLLM documentation, engine arguments (`--gpu-memory-utilization`, `--kv-cache-dtype`, `--max-num-batched-tokens`): https://docs.vllm.ai/en/latest/configuration/engine_args/
- vLLM documentation, conserving memory (tensor parallelism, context length, CUDA graphs): https://docs.vllm.ai/en/latest/configuration/conserving_memory/
- NVIDIA H100 specifications (80 GB, 3.35 TB/s for H100 SXM): https://www.nvidia.com/en-us/data-center/h100/
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (2023): https://arxiv.org/abs/2305.13245
