---
title: "Prefill/decode disaggregation: why the two phases want different hardware, and the cost of moving the KV cache between them"
hook: "Prefill is compute-bound and decode is memory-bound, so running them on the same GPUs makes each slow the other: one 2,048-token prompt can make a decode step 12 times longer for every user in the batch. Splitting them onto separate GPUs fixes that, at the price of shipping gigabytes of KV cache between machines."
domain: "Inference and serving"
format: deep-dive
tags: [llm-serving, disaggregation, kv-cache, latency, gpu]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

Every request to a language model has two phases. Prefill processes the whole prompt at once and produces the first output token, filling the KV cache with keys and values for every prompt token along the way. Decode then generates the remaining tokens one at a time, each step reading the weights and the growing KV cache. The two phases run the same model on the same data, and for years serving systems ran them on the same GPUs, mixing them in the same batches.

They are, however, very different workloads. Prefill does a great deal of arithmetic per byte of memory it reads; decode does very little. Mixing them means a GPU that is busy with one prompt's long prefill makes every user waiting for their next token wait too. Two lines of work responded. One keeps the phases together but slices prefill into chunks so it never stalls decoding for long. The other separates them: prefill runs on one pool of GPUs, decode on another, and the KV cache built by prefill is shipped from one to the other. That second approach is prefill/decode disaggregation, and it has moved from research papers into production systems.

This article explains why the phases behave so differently, using a roofline model of Llama 3.1 70B on H100 GPUs; shows how they interfere when mixed; covers chunked prefill as the alternative; summarizes what DistServe, Splitwise and Mooncake found by separating them; and works out what moving the KV cache costs, which is the price of disaggregation.

```mermaid
flowchart LR
    R["Request"] -->|"prompt"| P["Prefill pool: compute-heavy"]
    P -->|"first token to user"| U["User"]
    P -->|"ship KV cache"| D["Decode pool: memory-heavy"]
    D -->|"one token per step"| U
    S["Scheduler"] -->|"assigns prefill"| P
    S -->|"assigns decode"| D
```

*Disaggregated serving: prefill and decode run on separate GPU pools, connected by a transfer of the prompt's KV cache.*

## Part 1: Two phases, two bottlenecks

### Arithmetic intensity

Whether a GPU kernel is limited by computation or by memory bandwidth depends on its arithmetic intensity, the number of floating-point operations it does per byte it reads from memory. A GPU can do a certain number of operations per second and move a certain number of bytes per second; the ratio of the two is the ridge point. Below it, a kernel waits on memory; above it, on compute.

For an H100 SXM, NVIDIA lists 3.35 TB/s of memory bandwidth and 1,979 TFLOPS of BF16 tensor throughput with sparsity, about 990 TFLOPS dense. The ridge point is therefore about 296 FLOPs per byte.

A transformer forward pass does roughly 2 FLOPs per parameter per token processed. The weights must be read from memory once per forward pass regardless of how many tokens are processed in it. So the arithmetic intensity of a forward pass rises with the number of tokens it processes together.

### Prefill is compute-bound

Prefill processes all the prompt's tokens in one pass. The script models Llama 3.1 70B in bf16 on a group of four H100s with tensor parallelism, which together hold its 141 GB of weights, assuming 50% of peak compute is achieved. A prompt of a few hundred tokens already passes the ridge point:

```text
ridge point: 296 FLOPs per byte; below it a kernel is memory-bound

Prefill of one prompt (weights read once, 2 FLOPs per parameter per token):
  prompt  FLOPs/byte      time
     128         128      11 ms
     512         511      36 ms
    2048        2038     146 ms
    8192        8039     584 ms
```

Above a few hundred tokens, prefill time grows in proportion to prompt length, because it is limited by compute. More memory bandwidth would not speed it up; more FLOPs would.

### Decode is memory-bound

A decode step generates one token per sequence in the batch, so the number of tokens processed per pass is the batch size. Each step also reads every sequence's KV cache.

```text
One decode step for a batch (every sequence at 2,048 tokens of context):
   batch  FLOPs/byte      time  compute used
       1         1.0    10.6 ms         0.3%
      16        14.9    11.3 ms         5.0%
      64        49.1    13.7 ms        16.6%
     128        79.6    16.9 ms        26.9%
```

Even at a batch of 128, decode stays well below the ridge point and uses about a quarter of the GPUs' compute; a single sequence uses 0.3%. The KV cache reads grow with the batch, so arithmetic intensity rises slowly. Decode time is set by memory bandwidth and capacity, how many sequences' KV caches fit.

Splitwise (Patel et al., 2023), from a characterization of production-style inference, reached the same conclusion: prompt computation is compute-intensive and token generation memory-intensive, with distinct latency, throughput, memory and power characteristics, and even with state-of-the-art batching, token generation underutilizes compute and does not need the compute capability of the latest GPUs.

```mermaid
flowchart TD
    F["Forward pass"] -->|"many tokens at once"| P["Prefill: hundreds of FLOPs per byte"]
    F -->|"one token per sequence"| D["Decode: tens of FLOPs per byte"]
    P -->|"above ridge point"| C["Limited by compute"]
    D -->|"below ridge point"| M["Limited by memory bandwidth and capacity"]
    C -->|"wants"| CH["More FLOPs"]
    M -->|"wants"| MH["More HBM, more bandwidth"]
```

*The two phases fall on opposite sides of the GPU's ridge point, so they are limited by different resources and benefit from different hardware.*

### What each phase would buy

If the phases were bought separately, they would be shopped for differently. Prefill throughput scales with FLOPs, so the figure of merit is dense compute per dollar or per watt; memory capacity matters only enough to hold the weights and the prompts in flight. Decode throughput scales with memory bandwidth and with how many sequences' KV caches fit, so the figures of merit are bandwidth and capacity per dollar, and compute is largely idle. A GPU that offers somewhat less compute but the same memory is, for decode, nearly as good and possibly cheaper. This asymmetry is what Splitwise exploits, and it is invisible in a colocated system, which must buy one type of hardware for both.

> **What to remember:** A forward pass does about 2 FLOPs per parameter per token and reads the weights once, so its arithmetic intensity grows with tokens processed together. Prefill of a few hundred tokens passes the H100's ridge point of about 296 FLOPs/byte and is compute-bound; decode, at one token per sequence, stays far below it and is memory-bound.

## Part 2: What goes wrong when they share GPUs

### Two latency metrics

Users experience the phases as two different latencies. Time to first token (TTFT) is mostly prefill: how long until the reply starts. Time per output token (TPOT) is decode: how fast the reply streams once it has started. DistServe (Zhong et al., 2024) points out that applications weigh them differently. A chatbot needs a fast first token and a reading-speed stream; document summarization cares more about TPOT. Its measure of a serving system is goodput: the highest request rate per GPU at which a target share of requests, such as 90%, meets both the TTFT and TPOT objectives.

### Interference

When prefill and decode share GPUs and batches, each slows the other. DistServe measured this on a 13B model: adding a single prefill job to a batch of decoding requests significantly slowed both, and the slowdown grew with the length of the prefill. Decoding requests must wait for the long prefill to finish before their step completes, which stretches TPOT; the prefill shares the step with the decodes, which stretches TTFT.

The roofline model shows the size of the effect. A batch of 64 decodes takes about 14 ms per step on its own. Adding one new prompt's prefill to that step:

```text
Interference: a decode step that also runs one new prompt's prefill
  64 decodes +   512-token prefill: step     50 ms vs   14 ms alone ( 3.7x slower for every decoding user)
  64 decodes +  2048-token prefill: step    160 ms vs   14 ms alone (11.6x slower for every decoding user)
  64 decodes +  8192-token prefill: step    598 ms vs   14 ms alone (43.5x slower for every decoding user)
```

One new user arriving with a 2,048-token prompt makes the next token for each of the 64 users already streaming take 11.6 times as long. Under a steady stream of arrivals, decode steps are regularly interrupted, and TPOT becomes erratic.

### Coupled resources

DistServe identifies a second problem: colocation couples the two phases' resource allocation and parallelism. Prefill benefits from parallelism that cuts its latency, such as tensor parallelism across many GPUs; decode benefits from configurations that maximize batch size and memory. When both run on the same GPUs, one configuration must serve both. To meet tight objectives for both TTFT and TPOT, systems either prioritize one latency over the other or over-provision GPUs.

```mermaid
flowchart LR
    A["New prompt arrives"] -->|"prefill joins the batch"| B["Long step"]
    B -->|"every decode waits"| T["TPOT spikes for all users"]
    B -->|"prefill shares the step"| F["TTFT grows for the new user"]
    O["Fix A: chunk the prefill"] -->|"bounds each step"| B
    X["Fix B: separate the pools"] -->|"removes the conflict"| B
```

*Interference: a prefill in a decode batch lengthens the step for every user; chunking bounds the damage, disaggregation removes it.*

> **What to remember:** Users feel prefill as time to first token and decode as time per output token. Mixing them in one batch makes each slow the other: in the model, one 2,048-token prefill makes a 64-sequence decode step 11.6 times longer. Colocation also forces one parallelism configuration on two different workloads.

## Part 3: The colocated answer, chunked prefill

### Splitting prefill into pieces

Sarathi-Serve (Agrawal et al., 2024) keeps the phases on the same GPUs and fixes the interference by changing how prefill is scheduled. Its chunked prefill splits a prompt's prefill into near-equal chunks and processes one chunk per iteration, alongside the ongoing decodes. Its stall-free scheduling adds new requests to a batch without pausing ongoing decodes. Each iteration therefore has a bounded amount of prefill work, and decode steps never wait for a whole long prompt.

In the roofline model, with 512-token chunks, every step costs about 50 ms whatever the prompt length, and an 8,192-token prompt is spread over 16 steps:

```text
  chunked prefill, 512-token chunks: each step 50 ms, an 8,192-token prompt spread over 16 steps
```

Decoding users see a steady, moderately slower step instead of occasional very long ones. The long prompt's TTFT grows a little, since its prefill is spread out, but the decode batch keeps streaming.

### What it achieves

Chunking also makes batches more uniform, which Sarathi-Serve notes reduces pipeline bubbles under pipeline parallelism. Against vLLM, the paper reports 2.6 times higher serving capacity for Mistral-7B on one A100, up to 3.7 times for Yi-34B on two A100s, and up to 5.6 times end-to-end for Falcon-180B with pipeline parallelism, all under tail-latency constraints.

### What it does not change

Chunked prefill bounds the interference but does not remove it: every step that includes a chunk is slower than a pure decode step, and the chunk size is a trade-off between TPOT smoothness and prefill throughput. It also keeps the coupling: prefill and decode still share one hardware type and one parallelism configuration. For many deployments that is acceptable, and chunked prefill has become a standard feature of serving engines. Disaggregation goes further.

### Choosing the chunk size

The chunk size sets the trade-off directly. Small chunks keep every step close to a pure decode step, which protects TPOT, but process prompts in many small pieces; each piece reads the weights again, so small chunks lower prefill's arithmetic intensity and with it prefill throughput, raising TTFT. Large chunks do the opposite. A useful rule from the roofline view is to keep chunks large enough that a chunk alone sits above the ridge point, a few hundred tokens for the model here, so prefill stays compute-efficient, and small enough that a step with a chunk stays within the TPOT target. When no chunk size satisfies both, that is a sign the latency objectives are tight enough for disaggregation to be worth its cost.

> **What to remember:** Chunked prefill (Sarathi-Serve) splits prompts into chunks processed alongside decodes, so no step waits for a whole long prefill; it reported 2.6–5.6 times more serving capacity than vLLM under tail-latency limits. It bounds interference but does not remove it, and keeps one hardware and parallelism choice for both phases.

## Part 4: Separating the phases

### DistServe: optimize each phase for its own latency

DistServe assigns prefill and decode to different GPUs, which eliminates interference. Given an application's TTFT and TPOT objectives, it chooses the resource allocation and parallelism for each phase separately, and places the two according to the cluster's network bandwidth to keep the communication from disaggregation low. Across several models, applications and latency requirements, it reports serving 7.4 times more requests, or meeting 12.6 times tighter latency objectives, than state-of-the-art systems, with more than 90% of requests within their latency limits.

### Splitwise: different hardware for each phase

Splitwise starts from the hardware observation in Part 1. Because token generation does not need the compute of the latest GPUs, it can run on cheaper or lower-power hardware, while prompt computation goes on the most capable. Splitwise splits each request across machines, transfers the state over the fast back-plane interconnects available in GPU clusters, and designs clusters with the same or different machine types for each phase. Optimizing for throughput, cost and power, it reports 1.4 times higher throughput at 20% lower cost than current designs, or 2.35 times more throughput at the same cost and power.

### Mooncake: disaggregation in production, built around the KV cache

Mooncake (Qin et al., 2024) is the serving platform for Kimi, Moonshot AI's LLM service. It separates prefill and decode clusters and adds a third element: a disaggregated KV cache that uses the GPU cluster's underused CPU memory, DRAM and SSDs to store KV caches, so that cached prompt prefixes can be reused instead of recomputed. Its scheduler is centred on where KV caches are, balancing throughput against latency objectives. Because the real service is often overloaded, Mooncake adds a prediction-based early rejection policy, refusing requests it predicts it cannot serve within objectives rather than accepting them and missing. It reports up to 525% more throughput in some simulated long-context scenarios, and that the architecture lets Kimi handle 75% more requests under real workloads.

```mermaid
flowchart TD
    Q["Request"] -->|"prefix already cached?"| K["KV cache pool: DRAM and SSD"]
    K -->|"reuse cached prefix"| P["Prefill cluster: compute new tokens only"]
    Q -->|"no cached prefix"| P
    P -->|"transfer KV"| D["Decode cluster"]
    P -->|"store new prefix"| K
    S["Scheduler with early rejection"] -->|"admit or refuse"| Q
```

*Mooncake's KV-centric design: a cache pool outside GPU memory lets prefill skip prefixes it has seen, and the scheduler refuses work it predicts it cannot finish in time.*

### Why separation helps beyond interference

Separating the phases means each pool can be sized for its own load. A workload with long prompts and short answers needs relatively more prefill capacity; one with short prompts and long answers needs more decode. Colocated serving must buy both in the same ratio; disaggregated serving can scale each pool independently, choose its parallelism independently, and even use different hardware generations.

> **What to remember:** DistServe separated the phases and tuned each for its latency objective: 7.4 times more requests or 12.6 times tighter objectives. Splitwise matched hardware to phase: 1.4 times the throughput at 20% lower cost. Mooncake runs disaggregation in production with a KV cache pool in DRAM and SSD, and reports 75% more requests served for Kimi.

## Part 5: The price, moving the KV cache

### How much data

Disaggregation's cost is that the KV cache built by prefill must reach the decode GPUs before decoding can start. For Llama 3.1 70B in bf16, that is 320 KiB per token, about 327,680 bytes. The script compares the transfer time with the prefill time for several prompt lengths, over three kinds of link, assuming each of the four GPUs sends its quarter of the cache over its own link in parallel:

```text
Moving the prompt's KV cache to the decode group (each of 4 GPUs sends its quarter on its own link):
  prompt   KV size   prefill              NVLink, 900 GB/s        400 Gb/s RDMA, 50 GB/s    25 Gb/s Ethernet, 3.1 GB/s
     512    0.17 GB      36 ms                          0 ms                          1 ms                         13 ms
    2048    0.67 GB     146 ms                          0 ms                          3 ms                         54 ms
    8192    2.68 GB     584 ms                          1 ms                         13 ms                        215 ms
   32768   10.74 GB    2335 ms                          3 ms                         54 ms                        859 ms
```

### What the numbers mean

Over NVLink within a node, the transfer is negligible. Over a 400 Gb/s RDMA network between nodes, it is about 2% of the prefill time at every prompt length, because both grow linearly with prompt length. Over a 25 Gb/s network, it is about 37% of prefill time, an added delay before the first decode step that users would notice as a later second token.

Both prefill time and transfer size scale with prompt length, so the ratio between them depends mostly on the model's shape, the hardware's compute and the network. Models with smaller KV caches per token, through grouped-query attention or compression, are cheaper to disaggregate.

### Where the transfer sits in the request's timeline

It helps to be precise about which latency the transfer adds to. The first token is produced at the end of prefill, on the prefill GPUs, and can be sent to the user immediately, so the transfer does not delay the first token. It delays the second: decoding cannot begin until the decode GPUs hold the cache. A user sees a normal time to first token followed by a slightly longer gap before the stream continues. For a chat interface that gap is easy to miss at tens of milliseconds and noticeable at hundreds, which is why the 25 Gb/s case matters and the RDMA case mostly does not.

### How systems hide the transfer

Three techniques keep the transfer off the critical path.

- **Placement.** DistServe's testbed had only 25 Gb/s between nodes, so its placement algorithm kept corresponding prefill and decode stages on the same machine, where NVLink connects them. With that, KV transmission was less than 0.1% of total latency even for OPT-175B, and more than 95% of requests saw a transmission delay under 30 ms.
- **Overlap.** Prefill produces the KV cache layer by layer, so a system can send each layer's keys and values as soon as that layer finishes, overlapping the transfer with the rest of the prefill.
- **Reuse.** If a prompt's prefix was seen before, its KV cache can be fetched from a cache pool rather than recomputed and shipped from scratch. Mooncake's design is built around this.

```mermaid
flowchart LR
    L1["Layer 1 KV ready"] -->|"send while layer 2 computes"| T1["Transfer layer 1"]
    L2["Layer 2 KV ready"] -->|"send while layer 3 computes"| T2["Transfer layer 2"]
    LN["Last layer KV ready"] -->|"send last"| TN["Transfer last layer"]
    T1 -->|"arrives early"| D["Decode starts"]
    T2 -->|"arrives early"| D
    TN -->|"only this is exposed"| D
```

*Sending each layer's KV cache as soon as it is computed overlaps most of the transfer with prefill, leaving only the last layer's transfer exposed.*

> **What to remember:** Llama 3.1 70B produces 320 KiB of KV cache per prompt token, 2.7 GB for an 8,192-token prompt. Shipping it is negligible over NVLink, about 2% of prefill time over 400 Gb/s RDMA, and about 37% over 25 Gb/s. Systems hide it with placement on fast links, layer-by-layer overlap, and prefix reuse.

## Part 6: When to disaggregate

### Signs that it pays

Disaggregation helps most when:

- **Latency objectives are tight on both phases.** If both TTFT and TPOT have strict limits, interference forces over-provisioning in a colocated system, which is the regime where DistServe's gains are largest.
- **Prompts are long relative to outputs, or vary widely.** Long and variable prefills cause the worst interference and make independent scaling of the pools valuable; Mooncake's reported gains are largest in long-context scenarios.
- **The deployment is large.** Separate pools, a transfer layer and a scheduler that coordinates them are a fixed cost. They are justified when there are enough GPUs to make two pools efficient and enough traffic to keep both busy.
- **Fast interconnect is available.** Within a node over NVLink, or across nodes over high-bandwidth RDMA, the transfer is a small fraction of prefill time.
- **Hardware is heterogeneous.** If cheaper or older GPUs are available, Splitwise's result suggests decode can use them.

### Signs that chunked prefill is enough

A single node or a small deployment, latency objectives with slack, short prompts, or a slow network between machines all favour keeping the phases together with chunked prefill. It is simpler to operate, needs no transfer layer, and already removes the worst of the interference.

### Operational costs to plan for

Disaggregation introduces new failure modes. The transfer layer can become congested; a prefill pool and a decode pool can fall out of balance as the traffic mix shifts, leaving one saturated while the other idles; and a failure in either pool affects requests in flight across both. The scheduler must decide, per request, which prefill instance to use, which decode instance to send it to, and whether to admit it at all, which is why Mooncake built an early rejection policy for overload. Monitoring needs to track both pools' utilization and the transfer time distribution, not only end-to-end latency.

```mermaid
flowchart TD
    S["Serving deployment"] -->|"small, slack SLOs, short prompts"| C["Colocate with chunked prefill"]
    S -->|"large, tight TTFT and TPOT"| D{"Fast interconnect?"}
    D -->|"yes"| X["Disaggregate prefill and decode"]
    D -->|"no"| C
    X -->|"long shared prefixes"| K["Add a KV cache pool"]
    X -->|"mixed GPU generations"| H["Put decode on cheaper GPUs"]
```

*Disaggregation pays when deployments are large, objectives are tight and the network is fast; otherwise chunked prefill on shared GPUs captures much of the benefit.*

> **What to remember:** Disaggregate when both latency objectives are tight, prompts are long or variable, the deployment is large and the interconnect is fast; otherwise chunked prefill is simpler and captures much of the gain. Plan for pool rebalancing, transfer congestion and admission control.

## Part 7: Sizing the two pools

### A worked example

Independent scaling is the practical payoff of disaggregation, and the same roofline model can estimate it. Suppose a service receives 20 requests per second for Llama 3.1 70B, with a time-per-output-token target of 30 ms. Each unit of capacity is a 4-GPU H100 group. A prefill group handles requests one prompt at a time at the compute-bound rate from Part 1. A decode group runs the largest batch that both fits its KV pool, with every sequence's full-length cache resident, and keeps each step under 30 ms.

```python
def prefill_s(P): return max(2 * PARAMS * P / (PEAK * MFU), (W + P * KV_TOK) / BW)
def decode_capacity(P, out, tpot_ms):
    ctx = P + out / 2                                # average context during decode
    for B in range(1, 1025):
        if B * (P + out) * KV_TOK > MEM: break       # must hold full-length caches
        step = max(2 * PARAMS * B / (PEAK * MFU), (W + B * ctx * KV_TOK) / BW)
        if step * 1e3 > tpot_ms: break
        best = B / step / out                         # requests per second this group can finish
    return best
```

```text
traffic: 20 requests/s; TPOT target 30 ms; one group = 4x H100
 prompt  output  prefill req/s/group  decode req/s/group  prefill groups  decode groups
   2048     300                  6.9                29.7               3              1
    512     300                 27.4                46.8               1              1
   8192     300                  1.7                 8.0              12              3
   2048    1500                  6.9                 4.2               3              5
    512    1500                 27.4                 8.2               1              3
```

### What it shows

The right ratio between pools swings widely with the traffic mix. With 2,048-token prompts and 300-token answers, prefill needs three groups and decode one. With 8,192-token prompts, prefill needs twelve, because its cost grows with prompt length. With 1,500-token answers, the balance flips: decode needs five groups for three of prefill, because each request occupies a decode slot five times as long.

A colocated deployment has to provision for both phases in every group, so it carries spare capacity of whichever kind the current mix needs less of. A disaggregated deployment can match each pool to its own demand, and re-balance as the mix shifts, for example as users move from short chats to long-document analysis. This is the provisioning argument behind DistServe's per-phase allocation and Splitwise's cost results.

### Caveats on the estimate

The model assumes each prefill group processes one prompt at a time at 50% of peak compute, ignores queueing, which is what turns a capacity estimate into latency in practice, and assumes decode batches are filled perfectly. Real sizing needs measurements of the actual engine on the actual traffic, with headroom for bursts. The shape of the result, that the prefill-to-decode ratio depends strongly on prompt and output lengths, does not depend on those details.

The estimate also ignores time-to-first-token objectives. Prefill groups running near full utilization queue new prompts, which raises TTFT; meeting a tight TTFT target at the 90th percentile requires running prefill groups well below their maximum rate, which increases the number needed. Decode groups face the same issue through the TPOT target, which the model does include. A team sizing pools should set utilization targets for each pool from its latency objective, measure, and adjust.

> **What to remember:** The number of prefill and decode groups needed swings with the traffic mix: for 20 requests per second, from 3 prefill and 1 decode group with 2,048-token prompts and short answers, to 12 and 3 with 8,192-token prompts, to 3 and 5 with long answers. Disaggregation lets each pool follow its own demand; colocation provisions both everywhere.

## Trade-offs and limitations

- **Transfer cost scales with prompt length.** On slow networks it adds a noticeable delay before decoding starts; placement and overlap are needed to hide it.
- **Two pools to balance.** The right ratio of prefill to decode capacity depends on the traffic mix, which changes; a fixed split wastes one pool when the mix shifts.
- **Operational complexity.** A transfer layer, a coordinating scheduler and failure handling across pools are more to run than a single colocated engine.
- **Chunked prefill is a strong baseline.** It removes much of the interference without separation; gains from disaggregation should be measured against it, not against unchunked colocation.
- **The roofline model is a sketch.** It assumes 50% of peak compute, ignores attention FLOPs, tensor-parallel communication and kernel overheads, and uses aggregate bandwidth; real numbers differ, though the contrast between phases is robust.
- **Reported gains depend on the setting.** DistServe's 7.4×, Splitwise's 1.4× and Mooncake's 525% are under specific models, workloads and objectives, and the baselines differ across papers.

## Common misconceptions or mistakes

- **"Prefill and decode are the same computation, so the same hardware suits both."** They use the same weights but sit on opposite sides of the ridge point: one is compute-bound, the other memory-bound.
- **"Bigger batches fix decode's low utilization."** They help, but the KV cache reads grow with the batch, and memory capacity caps it; decode stays well below the ridge point at realistic batches.
- **"Disaggregation is only about using cheaper GPUs."** The main benefit in DistServe is removing interference and choosing parallelism per phase; hardware heterogeneity is an additional option.
- **"Shipping the KV cache makes disaggregation too slow."** Over NVLink or fast RDMA, with placement and layer-wise overlap, it is a small fraction of prefill time; DistServe measured under 0.1% of total latency.
- **"Disaggregation always beats chunked prefill."** For small deployments, slack objectives or slow networks, chunked prefill on shared GPUs can be the better choice.
- **"Throughput is the right metric."** For interactive serving, goodput, the rate served within both TTFT and TPOT objectives, is what matters; a system can raise throughput while missing latency targets.

## Sources

- Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving" (2024): https://arxiv.org/abs/2401.09670
- Patel et al., "Splitwise: Efficient generative LLM inference using phase splitting" (2023): https://arxiv.org/abs/2311.18677
- Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving" (2024): https://arxiv.org/abs/2407.00079
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve" (2024): https://arxiv.org/abs/2403.02310
- NVIDIA H100 specifications (3.35 TB/s, 1,979 BF16 TFLOPS with sparsity, NVLink 900 GB/s): https://www.nvidia.com/en-us/data-center/h100/
