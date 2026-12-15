---
title: "What limits LLM training throughput: data, tensor, pipeline and expert parallelism, and what each costs in communication"
hook: "Llama 3 405B ran at 38–43% of its GPUs' peak; the rest went to moving bytes and waiting. Each kind of parallelism trades memory for a specific communication pattern, and the network decides which ones fit where."
domain: "AI infrastructure"
format: deep-dive
tags: [distributed-training, parallelism, gpu, communication, mfu]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

Training a large language model means doing about 6 floating-point operations per parameter per token. A 70-billion-parameter model trained on 15 trillion tokens needs about 6 × 10^24 operations. At a realistic 400 trillion operations per second per GPU, one GPU would take about 500 years, so training is spread across thousands of GPUs. The question is how to split the work, and every way of splitting it makes GPUs exchange data.

The measure of how well that goes is model FLOPs utilization (MFU): the fraction of the GPUs' peak arithmetic that goes into the model's actual computation. Meta reports 38–43% MFU for Llama 3 405B on up to 16,384 H100 GPUs; Megatron-LM's 2021 work reached 52% of peak on 3,072 A100 GPUs. The rest of the time goes to communication that is not hidden behind computation, idle time waiting for other GPUs, memory traffic, and recovering from failures.

This article explains the four main kinds of parallelism (data, tensor, pipeline and expert) by what each one splits, what it saves in memory, and exactly what it must communicate. A small cost model puts numbers on each, and the last part shows how real training runs combine them and why the network's shape decides the combination.

```mermaid
flowchart TD
    M["Model too big and too slow for one GPU"] -->|"split the batch"| D["Data parallel: copies of the model"]
    M -->|"split each layer's matrices"| T["Tensor parallel: shards of every layer"]
    M -->|"split the stack of layers"| P["Pipeline parallel: groups of layers"]
    M -->|"split the experts of a MoE layer"| E["Expert parallel: different experts per GPU"]
    D -->|"communicates"| D2["Gradients, once per step"]
    T -->|"communicates"| T2["Activations, several times per layer"]
    P -->|"communicates"| P2["Activations between stages, and waits"]
    E -->|"communicates"| E2["Tokens to and from experts, every MoE layer"]
```

*Each kind of parallelism splits something different and pays for it with a different communication pattern; the patterns differ in volume and frequency by orders of magnitude.*

## Part 1: The budget, memory and arithmetic

Two constraints shape everything: whether the training state fits in GPU memory, and whether the arithmetic finishes in reasonable time. Parallelism exists to satisfy both.

### What has to be stored

Mixed-precision training with the Adam optimizer, the standard setup, keeps several copies of every parameter. The ZeRO paper's accounting is 16 bytes per parameter: 2 bytes for the 16-bit weights used in computation, 2 bytes for their 16-bit gradients, and 12 bytes of optimizer state, a 32-bit master copy of the weights and Adam's two 32-bit moment estimates. For a 70B model that is 1,120 GB, before counting activations, the intermediate values saved during the forward pass for use in the backward pass. An H100 has 80 GB. The model state alone needs fourteen of them just to exist.

Activations add more, and grow with batch size and sequence length. For long sequences they can exceed the model state. Techniques like activation recomputation (discarding activations and recomputing them during the backward pass) trade arithmetic for memory, which reduces MFU-relevant throughput by the recomputed work.

### What has to be computed

Each training token costs about 6 × *P* operations for a model with *P* parameters: 2*P* in the forward pass and 4*P* in the backward pass. Throughput, in tokens per second, is the cluster's achieved arithmetic rate divided by 6*P*. Communication only hurts throughput when it cannot run at the same time as computation; the aim of every parallel scheme below is to communicate less, or to hide communication behind computation.

### Measuring the result

MFU, introduced for PaLM by Chowdhery and colleagues, divides the model's useful operations per second (6*P* times tokens per second) by the hardware's peak. Recomputation does not count as useful, so MFU is honest about it. A good large run today reaches 35–55%. The gap to 100% is the subject of this article.

```mermaid
flowchart LR
    G["GPU peak FLOP/s"] -->|"kernels below peak efficiency"| A["Achievable arithmetic"]
    A -->|"exposed communication"| B["Minus waiting on the network"]
    B -->|"pipeline bubbles, stragglers"| C["Minus idle time"]
    C -->|"recomputation not counted"| U["Model FLOPs utilization, 38 to 52 percent"]
```

*Each arrow is a separate loss; parallelism choices mostly move the middle two.*

> **What to remember:** Mixed-precision Adam needs 16 bytes per parameter, 1,120 GB for a 70B model, plus activations. Each token costs about 6P operations. MFU measures how much of the hardware's peak goes into that work; large runs reach roughly 38–52%.

## Part 2: Data parallelism and sharding its memory

Data parallelism is the simplest scheme and the outermost layer of almost every large run.

### Copies of the model, shards of the batch

Every GPU holds a full copy of the model and processes a different slice of the batch. After the backward pass, each GPU has gradients computed from its own slice. Before the optimizer step, the gradients must be averaged across all GPUs, so that every copy takes the same step and the copies stay identical. That averaging is an all-reduce: every GPU contributes its gradients and every GPU receives the sum.

The standard algorithm, ring all-reduce, sends and receives about 2(*N* − 1)/*N* times the data size per GPU, nearly twice the gradient size regardless of how many GPUs participate. The volume is fixed by the model, not by the batch: a 70B model has 140 GB of 16-bit gradients to reduce every step whether the step processed one million tokens or sixteen million.

### When the all-reduce dominates

The script below compares one step's computation with its gradient all-reduce for a 70B model on 1,024 GPUs, assuming 400 TFLOP/s achieved per GPU and 50 GB/s per GPU across nodes (400 Gb/s InfiniBand):

```python
# Back-of-envelope costs of each kind of parallelism for a 70B dense model.
P = 70e9                 # parameters
H = 8192                 # hidden size
LAYERS = 80
FLOPS = 400e12           # achieved bf16 FLOP/s per GPU (about 40% of an H100's dense peak)
NVLINK = 450e9           # bytes/s per GPU inside a node (one direction)
IB = 50e9                # bytes/s per GPU across nodes (400 Gb/s)

def ring_allreduce_seconds(nbytes, n, bw):
    return 2 * (n - 1) / n * nbytes / bw
grad_bytes = 2 * P
for tokens in (1e6, 4e6, 16e6):
    compute = 6 * P * tokens / (1024 * FLOPS)
    comm = ring_allreduce_seconds(grad_bytes, 1024, IB)
```

```text
data parallel on 1,024 GPUs, gradient all-reduce over the cross-node network:
     1M tokens per step: compute   1.0 s, all-reduce  5.6 s, comm/compute 5.46
     4M tokens per step: compute   4.1 s, all-reduce  5.6 s, comm/compute 1.36
    16M tokens per step: compute  16.4 s, all-reduce  5.6 s, comm/compute 0.34
```

The all-reduce takes 5.6 seconds no matter what. With a million tokens per step, compute takes one second, and pure data parallelism would spend most of its time communicating. With sixteen million tokens per step, the all-reduce is a third of the compute and can largely be hidden by starting it layer by layer as gradients become ready during the backward pass.

This exposes data parallelism's basic limit. Adding GPUs shrinks each GPU's compute share of a fixed batch, while the all-reduce stays the same size, so the ratio worsens. The only fix within data parallelism is a larger global batch, and batch size cannot grow without limit: past a critical size, larger batches stop reducing the number of steps needed, so they waste tokens. In practice, the other kinds of parallelism shrink the gradient each data-parallel group must reduce, because each GPU then holds only a fraction of the model.

### Hiding the reduce behind the backward pass

The all-reduce does not have to wait until the backward pass finishes. Gradients for the last layers are ready first, because the backward pass runs from the output back to the input. Frameworks group gradients into buckets of a few tens of megabytes and start reducing each bucket as soon as it is complete, while the backward pass continues on earlier layers. PyTorch's DistributedDataParallel works this way. If the backward pass takes longer than the reduce, nearly all of it is hidden and costs nothing; only the last bucket, for the first layers, is exposed at the end. The comm/compute ratios above are therefore a test of whether hiding is possible at all: below about 0.5, most of the reduce can be overlapped; above 1, it cannot, because there is not enough backward computation to run it behind.

### ZeRO: stop storing copies

Data parallelism also wastes memory: every GPU stores the same optimizer state, gradients and weights. ZeRO (Zero Redundancy Optimizer, Rajbhandari and colleagues, 2020) removes the redundancy in three stages:

```text
memory per GPU for weights, gradients and optimizer state, 64-way data parallel:
  plain data parallel             1120 GB
  ZeRO-1 (shard optimizer)         293 GB
  ZeRO-2 (+ shard gradients)       155 GB
  ZeRO-3 (+ shard weights)          18 GB
```

- **ZeRO-1** splits the 12 bytes per parameter of optimizer state across the GPUs, so each updates only its slice of the parameters.
- **ZeRO-2** also splits gradients: instead of an all-reduce, a reduce-scatter leaves each GPU with the summed gradients only for its slice. Its communication volume is the same as plain data parallelism, since an all-reduce is itself a reduce-scatter followed by an all-gather.
- **ZeRO-3** also splits the weights. Each GPU gathers the full weights of a layer just before using it and discards them afterwards. That adds weight all-gathers in both the forward and backward passes, about 1.5 times plain data parallelism's communication.

PyTorch's Fully Sharded Data Parallel (FSDP) implements the ZeRO-3 idea. Meta's Llama 3 report describes using FSDP-style sharding with one change: model weight shards are not re-sharded after the forward pass, to avoid a second all-gather in the backward pass, trading memory for communication.

```mermaid
sequenceDiagram
    participant G1 as GPU 1
    participant G2 as GPU 2
    participant G3 as GPU 3
    Note over G1,G3: each holds one third of the weights and optimizer state
    G1->>G2: all-gather weights for layer k
    G2->>G3: all-gather weights for layer k
    Note over G1,G3: compute layer k on own data, drop gathered weights
    G1->>G3: reduce-scatter gradients for layer k
    Note over G1,G3: each updates only its third of the parameters
```

*ZeRO-3 trades memory for communication: every layer's weights cross the network on each pass instead of sitting in every GPU's memory.*

> **What to remember:** Data parallelism all-reduces the full gradient every step, a volume fixed by the model size, so it needs large batches to stay efficient. ZeRO shards optimizer state, gradients and weights to cut memory per GPU from 1,120 GB to 18 GB for a 70B model, at up to 1.5 times the communication.

## Part 3: Tensor and pipeline parallelism

When the model's computation itself must be split, there are two directions: across each layer's matrices, or across the stack of layers.

### Tensor parallelism: split every matrix

Tensor parallelism, as introduced in Megatron-LM (Shoeybi and colleagues, 2019), splits each large matrix multiplication across GPUs. In a transformer's feed-forward block, the first matrix is split by columns, so each GPU computes part of the hidden activations independently; the second is split by rows, so each GPU produces a partial result that must be summed. The attention block is split the same way, by heads. Each layer then needs one all-reduce of the activations in the forward pass for attention and one for the feed-forward block, and the same two in the backward pass.

Weights, gradients and optimizer state all shrink by the tensor-parallel degree, and so does the computation per GPU. The cost is four all-reduces of the activations per layer, for every micro-batch. The volume per token per layer is a few times the hidden size in bytes, small per message but very frequent, and these all-reduces sit on the critical path: the next operation needs their result.

The script computes communication time as a share of computation for one layer, using an 8,192-wide hidden layer:

```python
# 3. Tensor parallel: 4 all-reduces of the activations per layer (2 forward, 2 backward).
def tp_ratio(t, bw):
    flops_per_token_layer = 6 * 12 * H * H / t            # this GPU's share of the layer's matmuls
    bytes_per_token_layer = 4 * ring_allreduce_seconds(2 * H, t, 1)   # bytes moved, 2 bytes/value
    return (bytes_per_token_layer / bw) / (flops_per_token_layer / FLOPS)
```

```text
tensor parallel, communication time as a share of compute time:
  2-way inside a node (NVLink):    2%    2-way across nodes (InfiniBand):   22%
  4-way inside a node (NVLink):    7%    4-way across nodes (InfiniBand):   65%
  8-way inside a node (NVLink):   17%    8-way across nodes (InfiniBand):  152%
```

Inside a server, where eight GPUs are linked by NVLink at hundreds of gigabytes per second, 8-way tensor parallelism costs about 17% of compute in communication, much of which can be overlapped. Across servers, over InfiniBand at about a ninth of the bandwidth, the same split spends more time communicating than computing. This is why tensor parallelism is almost always confined to one server: the Megatron-LM team recommends tensor parallelism up to the number of GPUs in a server, and Llama 3 used 8-way tensor parallelism on 8-GPU servers.

The ratio also shows why tensor parallelism works better for wider models: compute per token grows with the square of the hidden size, communication only linearly. A wider model has more arithmetic to hide each byte behind.

### Sequence parallelism: the memory tensor parallelism misses

Tensor parallelism splits the large matrix multiplications, but not everything in a transformer layer is a large matrix multiplication. Layer normalization and dropout operate on the full activation tensor, and under plain tensor parallelism every GPU in the group holds a complete copy of those activations. For large models these replicated activations become a large share of memory, which pushed teams toward activation recomputation and its lost throughput.

Korthikanti and colleagues ("Reducing Activation Recomputation in Large Transformer Models", 2022) fixed this with sequence parallelism: in the regions between the tensor-parallel matrix multiplications, the activations are split along the sequence dimension instead of replicated. The all-reduces at the boundaries become a reduce-scatter on one side and an all-gather on the other, which together move the same amount of data as the all-reduce they replace. So the memory saving comes with no extra communication. Combined with selective recomputation, which recomputes only the cheap-to-recompute but memory-heavy parts of attention, they cut activation memory by 5× and the time overhead of recomputation by over 90%. Training a 530B-parameter model on 2,240 A100 GPUs, MFU rose from 42.1% with full recomputation to 54.2%, 29% faster.

This is a good example of where throughput is actually lost in practice. The extra arithmetic of recomputation does not count toward MFU, so a configuration that fits in memory only by recomputing everything can look healthy on GPU utilization while doing a third less useful work.

### Pipeline parallelism: split the stack

Pipeline parallelism assigns consecutive groups of layers to different GPUs, called stages. Stage 1 runs layers 1–20 and sends its output activations to stage 2, which runs layers 21–40, and so on; the backward pass flows the other way. The communication is small, one activation tensor per micro-batch at each stage boundary, sent point to point, so pipelines work well across servers.

The cost is idle time. A single batch would keep only one stage busy at a time. So the batch is split into *m* micro-batches that flow through the pipeline one after another. The pipeline still has to fill at the start of each step and drain at the end, and during those phases some stages wait. With *p* stages and the common one-forward-one-backward (1F1B) schedule, the idle time, called the bubble, is (*p* − 1)/*m* relative to useful time, which is (*p* − 1)/(*m* + *p* − 1) of the whole step:

```text
pipeline bubble, share of step time idle (1F1B schedule):
   4 stages  m=8: 27.3%  m=32:  8.6%  m=128:  2.3%
  16 stages  m=8: 65.2%  m=32: 31.9%  m=128: 10.5%
  16 stages, interleaved with 4 chunks per GPU, m=32: 10.5%
```

```mermaid
sequenceDiagram
    participant S1 as Stage 1
    participant S2 as Stage 2
    participant S3 as Stage 3
    S1->>S2: micro-batch 1 forward
    Note over S3: idle while the pipeline fills
    S2->>S3: micro-batch 1 forward
    S1->>S2: micro-batch 2 forward
    S3->>S2: micro-batch 1 backward
    Note over S1,S3: steady state: all stages busy
    S2->>S1: last backward
    Note over S2,S3: idle while the pipeline drains
```

*Stages wait while the pipeline fills and drains; the wait is a fixed cost per step, so more micro-batches per step amortize it.*

More micro-batches shrink the bubble, but the number of micro-batches is the global batch divided by the micro-batch size and the data-parallel degree, so it competes with data parallelism for the same batch. Deep pipelines need many micro-batches. Narayanan and colleagues' interleaved schedule assigns each GPU several non-consecutive chunks of layers, which divides the bubble by the number of chunks at the cost of more point-to-point messages; they report over 10% higher throughput. Llama 3 used it, and gives its bubble as (PP − 1)/(V × M) for *V* chunks per GPU.

Pipelines also need balanced stages: the slowest stage sets the pace. Llama 3's report describes removing one transformer layer from the first and last stages, because those also hold the embedding and the output layer.

> **What to remember:** Tensor parallelism needs four activation all-reduces per layer, cheap over NVLink (17% at 8-way) and prohibitive across servers (over 100%), so it stays inside a node. Pipeline parallelism sends little data but idles for (p − 1)/m of the useful time, so it needs many micro-batches.

## Part 4: Expert parallelism and long sequences

Two more dimensions appear in current large runs: experts in mixture-of-experts (MoE) models, and splitting very long sequences.

### Expert parallelism: tokens travel to the experts

An MoE layer replaces one feed-forward block with many expert blocks and a router that sends each token to a few of them. Expert parallelism places different experts on different GPUs. Then each MoE layer needs two all-to-all exchanges per pass: one to dispatch each token to the GPUs holding its chosen experts, and one to bring the results back. Unlike data parallelism's once-per-step all-reduce, this happens in every MoE layer, in both forward and backward passes, and the volume is proportional to the number of tokens times the number of experts each uses.

The MoE trade is attractive because compute per token depends only on the experts used, not the total: DeepSeek-V3 has 671 billion parameters but activates about 37 billion per token. The communication is the price. DeepSeek's technical report states that cross-node expert parallelism gave an inefficient computation-to-communication ratio of about 1:1: as much time moving tokens as computing on them.

Their response illustrates how much engineering goes into hiding communication:

- **Limit how far tokens travel.** Their cluster's NVLink offers about 160 GB/s within a node, roughly 3.2 times InfiniBand's 50 GB/s between nodes. The router restricts each token to experts on at most 4 nodes, so tokens cross InfiniBand once to the target node and then fan out over NVLink.
- **Overlap communication with computation.** Their DualPipe schedule splits forward and backward chunks into parts and interleaves the all-to-all of one micro-batch with the computation of another, so that both the all-to-all and the pipeline communication can be fully hidden.
- **Avoid tensor parallelism entirely.** With memory optimizations, they trained with 16-way pipeline parallelism, 64-way expert parallelism across 8 nodes and ZeRO-1 data parallelism, and no tensor parallelism.

The whole training run took 2.788 million H800 GPU-hours.

```mermaid
flowchart LR
    T["Tokens on GPU A"] -->|"router picks experts"| R["Dispatch all-to-all"]
    R -->|"over IB to at most 4 nodes"| N["Target nodes"]
    N -->|"over NVLink to expert GPUs"| X["Experts compute"]
    X -->|"combine all-to-all, reverse path"| B["Results back on GPU A"]
    B -->|"next MoE layer"| T
```

*Every MoE layer sends tokens out and back; limiting the slow cross-node hop and overlapping the exchange with other work is what keeps it from dominating.*

### Context parallelism: split the sequence

For long sequences, activation memory grows with sequence length, and attention's computation grows with its square. Context parallelism splits a long sequence across GPUs, each holding a segment. Attention needs every query to see every earlier key, so GPUs exchange keys and values, typically passing them around a ring while computing attention block by block. Llama 3's long-context phase used 16-way context parallelism for 131,072-token sequences, and its MFU in that configuration was 38%, against 41–43% for the 8,192-token configurations.

> **What to remember:** Expert parallelism needs two all-to-all exchanges in every MoE layer; DeepSeek-V3 measured a 1:1 compute-to-communication ratio across nodes and hid it by limiting tokens to 4 nodes and overlapping exchanges with computation. Context parallelism splits long sequences at the cost of exchanging keys and values.

## Part 5: Putting them together

Real runs combine all of these, and the combination follows the network's shape.

### Match each pattern to a level of the network

A GPU cluster is a hierarchy. Inside a server, eight GPUs share very fast links. Between servers in a rack or network pod, bandwidth is lower. Across the whole cluster, it is lower still or shared. The communication patterns also form a hierarchy:

| Parallelism | Message pattern | Frequency | Where it goes |
|---|---|---|---|
| Tensor | All-reduce of activations | Every layer, forward and backward | Inside a server (NVLink) |
| Context | Ring exchange of keys and values | Every attention layer | Inside a server or nearby |
| Expert | All-to-all of tokens | Every MoE layer | Within a few servers, overlapped |
| Pipeline | Point-to-point activations | Each stage boundary, per micro-batch | Across servers |
| Data | All-reduce or reduce-scatter of gradients | Once per step | Outermost, across the cluster |

The most frequent, latency-sensitive communication goes on the fastest links; the least frequent, most hideable goes on the slowest. Llama 3 405B's configuration follows this exactly: 8-way tensor parallelism inside each server, 16-way pipeline parallelism across servers, and 64- or 128-way data parallelism outermost, with 16-way context parallelism added for long sequences.

```mermaid
flowchart TD
    C["Cluster of 16,384 GPUs"] -->|"outermost, once per step"| DP["Data parallel groups: 128"]
    DP -->|"across servers, per micro-batch"| PP["Pipeline stages: 16"]
    PP -->|"inside one 8-GPU server, every layer"| TP["Tensor parallel: 8"]
    TP -->|"8 x 16 x 128"| G["16,384 GPUs"]
```

*Llama 3 405B's 16K-GPU layout: the product of the degrees equals the GPU count, and each degree sits at the network level whose bandwidth matches its communication frequency.*

### What Llama 3 405B measured

The report lists three configurations:

| GPUs | Tensor | Context | Pipeline | Data | Sequence | TFLOP/s per GPU | MFU |
|---|---|---|---|---|---|---|---|
| 8,192 | 8 | 1 | 16 | 64 | 8,192 | 430 | 43% |
| 16,384 | 8 | 1 | 16 | 128 | 8,192 | 400 | 41% |
| 16,384 | 8 | 16 | 16 | 8 | 131,072 | 380 | 38% |

The first two rows show data parallelism's limit from Part 2 directly. Doubling the GPUs doubled the data-parallel degree while the global batch stayed at 16 million tokens, so each data-parallel group got half the batch. The report attributes the drop from 43% to 41% to that smaller batch per group: less computation to hide the same communication behind, and fewer micro-batches to fill the pipeline.

### Throughput beyond the step: failures

At this scale, sustained throughput also depends on how often the job stops. During a 54-day period of Llama 3 pre-training there were 466 job interruptions, 419 of them unexpected, about 78% attributed to confirmed or suspected hardware problems, with GPU issues the largest category at 58.7%. Each interruption costs the time to detect it, restart, and redo the work since the last checkpoint. Meta reports effective training time above 90% despite this, through automation and fast checkpointing. A configuration with high MFU but slow restarts can deliver less training per day than a slightly less efficient one that recovers quickly.

### Stragglers: the slowest GPU sets the pace

Every pattern in this article includes a point where GPUs wait for each other: the gradient all-reduce, each tensor-parallel all-reduce, each pipeline hand-off, each all-to-all. Synchronous training therefore runs at the pace of its slowest participant at each of these points. A GPU running slightly hot and throttling its clock, a network link with a degraded cable, or a host busy with a background process slows down every GPU that has to synchronize with it.

At thousands of GPUs, some participant is always a little slow, so the effect is constant, not occasional. Large-scale training teams therefore monitor per-GPU step times and communication times to find stragglers, and remove or replace slow hosts. It is also one reason MFU tends to drift down as clusters grow even when the parallel configuration is sound: more participants means a slower slowest one.

### A procedure for choosing degrees

The common practice, following the Megatron-LM team's guidance, can be written as a sequence:

1. Use tensor parallelism up to the GPUs in one server, only as far as needed to fit each layer's memory and keep per-GPU compute efficient.
2. Add pipeline parallelism across servers until the model state and activations fit, choosing enough micro-batches to keep the bubble small, and use interleaving for deep pipelines.
3. Use data parallelism, with ZeRO-1 or ZeRO-2 sharding, for the rest of the GPUs, and keep the batch per data-parallel group large enough to hide the gradient reduce.
4. For MoE models, place experts so that token exchanges stay within few nodes, and overlap them with computation.
5. Measure MFU and the time breakdown, then adjust; the interactions are too strong for a formula to settle.

> **What to remember:** Put the most frequent communication on the fastest links: tensor parallelism inside servers, pipelines across servers, data parallelism outermost. Llama 3 405B lost MFU from 43% to 41% when doubling GPUs at a fixed batch, and also had to survive 419 unexpected interruptions in 54 days.

## Trade-offs and limitations

- The cost model uses round numbers for bandwidth and achieved FLOP/s and ignores latency, overlap and congestion. Real ratios depend on message sizes, topology and kernel quality; the model shows orders of magnitude and directions, not a configuration recommendation.
- The data-parallel example reduces a full 70B gradient across 1,024 GPUs, which real runs avoid by combining parallelisms, so each data-parallel group reduces only its shard. It illustrates why that combination is needed.
- MFU figures from different reports are not directly comparable: they use different hardware, precision, sequence lengths and definitions of useful work.
- Lower-precision training, such as FP8 as in DeepSeek-V3, changes both the arithmetic rate and the bytes per value, which shifts every ratio here.
- Batch size is not free: larger batches make communication easier to hide but can reduce how much each token contributes to learning beyond a critical batch size, so throughput gains can come at the cost of training efficiency.

## Common misconceptions or mistakes

- **"Adding GPUs adds throughput proportionally."** At a fixed batch, each extra data-parallel group gets less work to hide the same gradient reduce behind; Llama 3 lost two points of MFU from doubling GPUs.
- **"Tensor parallelism scales like data parallelism."** Its communication is per layer and on the critical path; across servers it can cost more than the computation it splits.
- **"Pipeline parallelism is cheap because it sends little data."** Its cost is idle time, not bandwidth: 32% of each step at 16 stages with 32 micro-batches.
- **"MoE models are cheap to train because only a few experts run per token."** Compute per token drops, but every MoE layer exchanges tokens between GPUs; DeepSeek-V3 needed a custom schedule to hide a 1:1 communication ratio.

## Sources

- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (2019): https://arxiv.org/abs/1909.08053
- Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (SC 2021): https://arxiv.org/abs/2104.04473
- Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (SC 2020): https://arxiv.org/abs/1910.02054
- Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models" (2022): https://arxiv.org/abs/2205.05198
- Huang et al., "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism" (2019): https://arxiv.org/abs/1811.06965
- Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways" (2022): https://arxiv.org/abs/2204.02311
- Llama Team, Meta, "The Llama 3 Herd of Models" (2024): https://arxiv.org/abs/2407.21783
- DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024): https://arxiv.org/abs/2412.19437
- Lepikhin et al., "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding" (2020): https://arxiv.org/abs/2006.16668
