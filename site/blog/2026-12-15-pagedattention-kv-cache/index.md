---
title: "PagedAttention and KV cache memory: fragmentation, block tables, prefix sharing and eviction"
hook: "Before vLLM, serving systems used only 20–38% of their KV cache memory for actual tokens. PagedAttention borrowed virtual memory from operating systems to push that near 100%, and the same block tables made prefix sharing and cache eviction possible."
domain: "Inference and serving"
format: deep-dive
tags: [kv-cache, pagedattention, vllm, inference, memory-management]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

When a language model generates text, each new token attends to every earlier token. Recomputing the keys and values of all earlier tokens at every step would be wasteful, so serving systems store them: the key-value (KV) cache. It is the largest piece of memory that changes during serving, and it decides how many requests a GPU can process at once. Batch size, in turn, decides throughput, because decoding one token for one request uses the GPU's arithmetic poorly, while decoding for a hundred requests at once costs little more.

The problem is that each request's KV cache grows one token at a time to a length nobody knows in advance. The vLLM paper (Kwon and colleagues, 2023) measured existing serving systems and found that only 20.4% to 38.2% of their KV cache memory held actual token states; the rest was reserved and unused, or lost to fragmentation. Its answer, PagedAttention, stores the cache in small fixed-size blocks mapped through a per-request block table, exactly as an operating system maps virtual memory pages. The result was near-zero waste and 2 to 4 times the throughput of the best systems at the same latency.

This article explains why the KV cache fragments, how block tables fix it, how the same mechanism allows prefix sharing and copy-on-write, and what happens when memory runs out. A small simulation puts numbers on each part.

```mermaid
flowchart LR
    R["Request tokens"] -->|"logical blocks 0, 1, 2"| T["Block table"]
    T -->|"block 0 maps to"| P7["Physical block 7"]
    T -->|"block 1 maps to"| P1["Physical block 1"]
    T -->|"block 2 maps to"| P3["Physical block 3"]
    P7 -->|"read by"| K["PagedAttention kernel"]
    P1 -->|"read by"| K
    P3 -->|"read by"| K
```

*A request's KV cache is a list of logical blocks; the block table maps each to any free physical block, and the attention kernel follows the table.*

## Part 1: How big the KV cache is

The case for careful management starts with size.

### Bytes per token

For every token, every layer stores one key vector and one value vector per KV head. The size per token is:

```text
KV bytes per token = 2 (key and value) × layers × KV heads × head dimension × bytes per value
```

The vLLM paper's example is OPT-13B: 2 × 5,120 hidden dimensions × 40 layers × 2 bytes in FP16 is 800 KB per token, so a 2,048-token sequence needs 1.6 GB. The script computes three cases:

```python
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per          # keys and values, every layer
```

```text
KV cache per token:
  OPT-13B (40 layers, 40 heads x 128, no GQA)                 800 KB/token    6.25 GB per 8K-token sequence
  8B-class model with GQA (32 layers, 8 KV heads x 128)       128 KB/token    1.00 GB per 8K-token sequence
  70B-class model with GQA (80 layers, 8 KV heads x 128)      320 KB/token    2.50 GB per 8K-token sequence
```

Grouped-query attention, where several query heads share one key and value head, cuts the cache by the ratio of query heads to KV heads, which is why newer models store far less per token than OPT. Ainslie and colleagues introduced it in 2023 as a middle ground between standard multi-head attention and multi-query attention, which uses a single key-value head: multi-query attention speeds up decoding but can lower quality, while grouped-query attention reached quality close to multi-head attention at speed comparable to multi-query. Even so, a few long requests can take gigabytes each.

### Where GPU memory goes

The vLLM paper gives the budget for a 13B model on a 40 GB A100: about 65% for the model weights, which never change during serving, close to 30% for the KV cache, and a small remainder for temporary activations. The weights are fixed, so every gain in throughput has to come from fitting more requests into that 30%. Wasting two thirds of it, as the measured systems did, means running a third of the possible batch.

### Why the batch matters

During decoding, each step generates one token per request. For a single request, that step reads all of the model's weights from memory to do a small amount of arithmetic, so the GPU waits on memory. With many requests in the batch, the same weight reads serve all of them. Throughput rises almost in proportion to batch size until the GPU becomes limited by computation, and batch size is limited by how many KV caches fit.

### Continuous batching makes the problem visible

Early serving systems batched at the level of requests: a batch started together and finished together, so a request that ended early waited for the longest one, and new requests waited for the whole batch to finish. Orca (Yu and colleagues, 2022) introduced iteration-level scheduling, now usually called continuous batching. The scheduler runs the model for one iteration, one new token per request, and between iterations it can remove finished requests and add new ones. On a 175-billion-parameter GPT-3 model, Orca reported a 36.9× throughput improvement over FasterTransformer at the same latency.

Continuous batching is what makes KV memory management central. With requests joining and leaving at every iteration, the set of live KV caches changes constantly, and the question at each step is whether there is memory for one more request. A memory manager that wastes most of the pool caps the batch no matter how flexible the scheduler is. PagedAttention was built for exactly this setting: vLLM combines iteration-level scheduling with paged memory, so every freed block is immediately available to the next request.

```mermaid
flowchart TD
    G["GPU memory"] -->|"about 65 percent, fixed"| W["Model weights"]
    G -->|"about 30 percent, dynamic"| K["KV cache pool"]
    G -->|"small"| A["Activations"]
    K -->|"divided among requests"| B["Batch size"]
    B -->|"more requests share each weight read"| T["Throughput"]
```

*Weights take a fixed share; the KV pool sets the batch size, and the batch size sets throughput.*

> **What to remember:** The KV cache stores 2 × layers × KV heads × head dimension values per token: 800 KB for OPT-13B, 128 KB for an 8B model with grouped-query attention. It took about 30% of a 40 GB GPU for a 13B model, and how many requests fit in it sets the batch size and the throughput.

## Part 2: Why the KV cache fragments

The trouble comes from storing each request's cache as one contiguous array.

### Contiguous allocation and the unknown length

Most deep learning kernels expect a tensor in one contiguous block of memory. Serving systems before vLLM therefore gave each request a contiguous region for its KV cache. But the region has to be allocated when the request starts, and the final length is unknown: the output might be five tokens or two thousand. The safe choice is to reserve the maximum possible length.

The vLLM paper names three kinds of waste that follow:

- **Reserved slots.** Space for tokens not yet generated sits idle for the request's whole life, even though it will eventually be used, and no other request can use it meanwhile.
- **Internal fragmentation.** If the request ends before the maximum length, the rest of its reservation was never used.
- **External fragmentation.** Requests reserve different amounts, so as they finish and free their regions, free memory breaks into gaps that may be too small for the next request's contiguous reservation.

### Simulating it

The script fills a pool of 200,000 tokens of KV memory with requests whose prompt and output lengths are drawn from skewed distributions (median prompt about 400 tokens, median output about 200), each caught at a random point in its decoding. It compares three policies:

```python
def fill(policy, block=16):
    """Admit requests until the pool is full; return (requests running, share of memory holding real tokens)."""
    used = live = n = 0
    while True:
        p, o, now = make_request()
        if policy == "reserve max length": need = MAX_LEN
        elif policy == "reserve prompt + true output": need = p + o          # an oracle that knows the output length
        else: need = math.ceil(now / block) * block                          # paged: only blocks for tokens that exist
        if used + need > POOL: return n, live / used
        used += need; live += now; n += 1
```

```text
requests that fit in a 200,000-token KV pool (max length 4096):
  reserve max length               48.0 requests running, 17.8% of reserved memory holds real tokens
  reserve prompt + true output    230.8 requests running, 83.7% of reserved memory holds real tokens
  paged, 16-token blocks          272.6 requests running, 99.0% of reserved memory holds real tokens
```

Reserving the maximum length fits 48 requests and uses under 18% of its memory for real tokens, in line with the 20–38% the vLLM paper measured. An oracle that knew every output length exactly still wastes 16%, because it reserves space for tokens not yet generated. Paged allocation, which only holds blocks for tokens that exist, uses 99% and fits more than five times as many requests as maximum reservation.

The simulation ignores external fragmentation entirely, since it never frees memory. In a real system the contiguous policies would do worse still.

> **What to remember:** Contiguous KV allocation must reserve space before the output length is known, wasting it on unused reservations, early endings and gaps between regions. In the simulation, reserving the maximum used under 18% of memory for real tokens; paged allocation used 99% and fit over five times as many requests.

## Part 3: PagedAttention and block tables

PagedAttention applies the idea operating systems use for process memory: let a program see one contiguous address space while its pages sit anywhere in physical memory.

### Blocks and block tables

The KV cache is divided into fixed-size blocks, each holding the keys and values for a fixed number of tokens, the block size. vLLM's default is 16 tokens. A request's cache is a sequence of logical blocks: tokens 0–15 in logical block 0, 16–31 in logical block 1, and so on. A block table per request maps each logical block to a physical block anywhere in the GPU's KV pool, and the pool's free blocks are kept on a list.

Allocation is then simple. When a request starts, the system allocates enough blocks for its prompt. During decoding, tokens are appended to the last block; when it fills, one new block is taken from the free list and added to the table. When the request finishes, its blocks return to the free list. Nothing is reserved for the future, and because all blocks are the same size, any free block fits any request: there is no external fragmentation. The only waste is the unfilled part of each request's last block.

### The attention kernel follows the table

Standard attention kernels read a sequence's keys and values from one contiguous array. The PagedAttention kernel instead reads the block table and fetches each block from wherever it is, computing attention block by block: the query is multiplied with the keys of each block, and the results are combined exactly as if the cache were contiguous. The output is the same; only the memory access pattern changes.

That indirection has a cost. The vLLM paper reports 20–26% higher attention kernel latency than the highly optimized FasterTransformer kernel, and argues the overhead is small because it affects only the attention operator, not the model's other layers, while the larger batch more than pays for it.

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant F as Free block list
    participant T as Block table
    participant K as Attention kernel
    S->>F: request needs 3 blocks for its prompt
    F-->>T: physical blocks 7, 1, 3
    Note over T: decoding appends tokens to block 3
    T->>F: block 3 full, take one more
    F-->>T: physical block 12
    K->>T: look up blocks for this request
    T-->>K: 7, 1, 3, 12
    Note over S,F: request finishes, all four blocks return to the free list
```

*Blocks are taken one at a time as a request grows and all returned when it ends; the kernel reads the table to find them.*

### The operating-system analogy, term by term

The vLLM paper frames its design explicitly as virtual memory for the KV cache, and the correspondence is close enough to be a useful guide to the rest of this article:

| Operating system | vLLM |
|---|---|
| Process | Request, or one sequence within a request |
| Virtual page | Logical KV block |
| Physical page frame | Physical KV block in GPU memory |
| Page table | Block table |
| Byte in a page | Token slot in a block |
| Shared library mapped into many processes | Shared prompt prefix mapped into many requests |
| fork with copy-on-write | Parallel samples sharing a prompt until they diverge |
| Swapping pages to disk | Swapping KV blocks to CPU memory |

The analogy also shows where the two differ. An operating system can evict one page of a process and fault it back in later; a sequence needs all of its KV blocks for every decoding step, so vLLM evicts all of a sequence's blocks or none. And an operating system cannot regenerate a page's contents, while vLLM can, by recomputing the keys and values from the tokens, which is the recomputation option in Part 5. The paper notes both differences.

The analogy also explains why paging solved the problem so completely. Operating systems faced the same situation decades earlier: many programs whose memory needs grow unpredictably, sharing one physical memory, with contiguous allocation wasting most of it. Fixed-size pages and per-process tables were the answer then, and the KV cache had the same shape of problem.

### Choosing the block size

Block size trades fragmentation against efficiency. A small block wastes little in the last partly filled block but gives the kernel small pieces of memory to work on; a large block is efficient to read but wastes more space and, as later sections show, can be shared less often. The script measures the waste side:

```text
block size: memory lost to partly filled last blocks (same requests)
  block   1:  0.0% wasted,  276.7 requests running
  block   8:  0.5% wasted,  273.5 requests running
  block  16:  1.0% wasted,  274.5 requests running
  block  64:  4.2% wasted,  265.0 requests running
  block 256: 14.8% wasted,  233.3 requests running
```

Waste is negligible up to 16 and grows quickly beyond 64. The vLLM paper's experiments found block sizes from 16 to 128 best on one trace with long sequences, and 16 or 32 best on a trace with short sequences, where larger blocks were often bigger than whole sequences. It concludes that 16 is large enough to use the GPU efficiently and small enough to avoid significant fragmentation in most workloads, and made it the default.

> **What to remember:** PagedAttention stores each request's KV cache in fixed-size blocks, 16 tokens by default, mapped by a block table to any free physical block; the kernel follows the table. The only waste is the last partly filled block. The indirection made the attention kernel 20–26% slower, which the larger batch more than repays.

## Part 4: Sharing blocks between sequences

Once a request's cache is a list of block references, two requests can point at the same block. This turns out to be as valuable as the fragmentation fix.

### Parallel sampling and copy-on-write

When a user asks for several samples of one prompt, or beam search keeps several candidates, all the sequences share the same prompt. In vLLM, their block tables point at the same physical blocks for the prompt, and each physical block carries a reference count of how many sequences use it.

When the sequences diverge, each needs its own copy of any block it is about to change. vLLM handles this with copy-on-write at block granularity, as an operating system does when a forked process writes to a shared page: when a sequence writes to a block whose reference count is above one, the block is copied to a fresh physical block, the sequence's table is updated to point at the copy, and the original's count drops by one. Only the block being written is copied; the rest of the shared prompt stays shared.

```mermaid
flowchart TD
    P["Prompt blocks 7 and 1, ref count 2"] -->|"sample A appends"| C["Block 1 has ref count 2"]
    C -->|"copy before writing"| N["New block 3 for sample A"]
    N -->|"A's table now 7, 3"| A["Sample A continues"]
    C -->|"ref count drops to 1"| B["Sample B keeps 7, 1"]
```

*Copy-on-write copies only the block being changed; the rest of the prompt stays shared between samples.*

The script computes the saving for four samples of a 1,000-token prompt with 300-token outputs:

```text
parallel sampling, 4 samples of a 1000-token prompt with 300-token outputs:
  separate copies 328 blocks, shared prompt with copy-on-write 139 blocks (58% less)
```

The vLLM paper measured savings on real traces: 6.1% to 9.8% on parallel sampling and 37.6% to 55.2% on beam search for the Alpaca dataset, and 16.2% to 30.5% and 44.3% to 66.3% respectively on ShareGPT, which has longer prompts. Beam search saves more because candidates share not only the prompt but much of their generated text.

### Prefix caching across requests

The bigger opportunity is across requests. Many requests begin with identical text: the same system prompt, the same few-shot examples, the same document in a retrieval-augmented question, or the growing history of a multi-turn chat. If their KV blocks are kept after a request finishes, the next request with the same prefix can reuse them and skip computing that part of its prompt entirely.

```text
64 requests with the same 2000-token system prompt and 150-token messages:
  no sharing 8,640 blocks, prefix sharing 765 blocks (91% less)
```

Prefix caching saves compute as well as memory: the shared tokens' prefill is done once rather than 64 times, which shortens the time to the first token of every later request. The vLLM documentation describes prefix caching as almost a free lunch that does not change model outputs, and notes it is widely used by public endpoints and most open-source inference frameworks.

### How a cached block is found

vLLM identifies a cached block by hashing it. Each full block's hash combines the hash of its parent block, the token IDs in the block, and extra values that make it unique, such as a LoRA adapter ID, a hash of any image in it, or a cache salt. Because the parent's hash is included, a block's hash identifies the entire prefix up to and including that block, not just its own 16 tokens. When a request arrives, the system hashes its prompt block by block and looks each hash up in a table from hash to physical block, stopping at the first miss. Only full blocks are cached.

SGLang's RadixAttention (Zheng and colleagues, 2023) takes a different route to the same goal: it keeps cached prefixes in a radix tree, so requests that share any prefix share the tree's path, and reuse is found by walking the tree. Its authors report up to 6.4 times higher throughput than other inference systems on workloads such as agent control, few-shot benchmarks, retrieval pipelines and multi-turn chat, where prefix reuse is common.

### Isolation between tenants

Sharing cache between requests creates a side channel. If a cached prefix returns its first token faster than an uncached one, an attacker sending guesses can learn whether someone else recently sent the same text. The vLLM documentation describes a per-request cache salt for this: the salt is mixed into the first block's hash, so only requests with the same salt can reuse each other's blocks, which prevents such timing attacks. It also notes that its default block hash is SHA-256, and warns that faster non-cryptographic hashes raise the risk of collisions, which in a multi-tenant system could leak private information.

> **What to remember:** Block tables let sequences share physical blocks: copy-on-write saves 6–66% for parallel sampling and beam search, and prefix caching lets requests with a common prefix reuse its blocks and skip its prefill. vLLM finds cached blocks by chained hashes of their tokens; per-tenant salts stop the cache from leaking which prompts others sent.

## Part 5: Running out of memory: preemption and eviction

Paged allocation admits requests based on the memory they need now, but every running request keeps growing. Eventually the free list runs dry, and the system has to choose what to give up.

### Preempting running requests

In the simulation, paged allocation fitted 273 requests at one moment, but each of them will keep asking for blocks until it finishes. A system that admits requests greedily will at some point need a block for a running request and find none. vLLM's scheduler then preempts requests: it uses first-come-first-served order, serving the earliest arrivals and preempting the latest, which ensures fairness and prevents starvation. Because all of a sequence's blocks are needed together, it evicts all blocks of the chosen sequence, not some.

The paper describes two ways to bring a preempted request back:

- **Swapping.** Copy the request's blocks to CPU memory and copy them back when space frees up. The CPU swap space needed never exceeds the GPU's KV pool.
- **Recomputation.** Drop the blocks and recompute them when the request resumes. This is cheaper than it sounds: the tokens already generated are appended to the original prompt, and the whole thing is processed in one prefill pass, which is much faster than generating those tokens one at a time.

Which is better depends on block size and hardware: swapping moves many small blocks over the CPU–GPU link, which is inefficient for small blocks, while recomputation costs computation but is independent of block size.

### Evicting cached prefixes

With prefix caching, finished requests leave cached blocks behind. They are free to be reused but also valuable, so the system keeps them until the memory is needed. vLLM's design documentation describes the policy. Free blocks sit in a queue ordered by when they were last used. When a request needs a new block, the block at the head of the queue, the least recently used, is taken; if it holds a cached prefix, its hash is removed from the table at that moment, evicting it. When a request finishes, its blocks are added to the queue in reverse order, so the last block of the request, whose hash covers the most tokens and is least likely to be reused, is evicted first, and the shared beginning of the prompt survives longest.

The "touch" operation keeps active prefixes safe: when a new request reuses a cached block, its reference count rises and it leaves the free queue, so it cannot be evicted while in use.

```mermaid
flowchart LR
    N["New block needed"] -->|"free queue has blocks"| H["Take least recently used block"]
    H -->|"holds a cached prefix"| E["Remove its hash: evicted"]
    H -->|"empty"| U["Use it"]
    E -->|"then"| U
    N -->|"no free blocks"| P["Preempt latest request"]
    P -->|"swap to CPU or drop and recompute later"| N
```

*Cached prefixes are evicted least recently used first, last blocks before first blocks; if no free blocks remain, the newest running request is preempted.*

### Prompt caching from the API side

Prefix caching is visible to API users as prompt caching. Hosted model providers cache the KV blocks of repeated prompt prefixes and typically charge less for cached input tokens than for fresh ones, and the time to the first token drops when a long prefix is already cached. The mechanism underneath is the one described above, which explains the rules users run into. Caching applies to a prefix, so the stable part of a prompt must come first. A cached prefix survives only as long as it stays in memory, so caches expire if a prefix is not reused for a while, and busy shared prefixes stay warm while rarely used ones are evicted. And a change anywhere in the cached part, even one token, means the blocks after it must be recomputed.

For agents and multi-turn chats this matters a great deal. Each turn resends the whole conversation, which is the previous turn's prompt plus a little more. With prefix caching, only the new part needs prefill; without it, the whole history is recomputed every turn. An agent harness that rewrites or reorders earlier messages, for example by editing an old tool result in place, invalidates the cache from that point on and pays for a full recomputation.

### What this means for deployment

Three practical consequences follow for anyone running a serving system:

1. **Put shared text first and keep it identical.** Prefix caching matches tokens exactly from the start of the prompt. A system prompt that includes a timestamp or a user name near the top breaks reuse for everything after it. Stable instructions first, variable content last.
2. **Watch preemption rates, not just memory use.** High KV memory use is the goal; frequent preemption is the warning sign that the system is admitting more than it can finish, and it shows up as latency spikes for the most recent requests.
3. **Enable salting in multi-tenant deployments.** Cross-tenant prefix reuse is a timing side channel; per-tenant salts close it at the cost of reuse across tenants.
4. **Size the pool for the workload's lengths.** Long prompts and long outputs need more blocks per request, so the same GPU runs a smaller batch; measure the distribution of request lengths in real traffic and plan capacity from it rather than from averages, since a few very long requests can hold a large share of the pool.

> **What to remember:** Paged admission is optimistic, so running requests can exhaust the pool; vLLM then preempts the newest requests and either swaps their blocks to CPU or recomputes them in one prefill. Cached prefixes are evicted least recently used first, with each request's final blocks going before its shared beginning.

## Trade-offs and limitations

- The simulation fills a pool once and ignores external fragmentation, request arrival and completion, and preemption. It shows the size of the reservation problem, not a serving system's real throughput.
- The 8B and 70B KV sizes use typical grouped-query attention shapes for illustration, not the published configuration of a specific model.
- Paging adds indirection to every attention read; the vLLM paper measured 20–26% slower attention kernels at the time, and kernel improvements since then change that figure.
- Prefix caching helps only when prefixes repeat exactly at the token level. Workloads with unique prompts gain nothing from it, and cached blocks then just wait to be evicted.
- Other approaches reduce KV memory itself rather than managing it better: quantizing the cache to 8 bits or fewer, multi-query and grouped-query attention, sliding-window attention, and offloading cache to CPU or storage. They combine with paging rather than replacing it.

## Common misconceptions or mistakes

- **"The KV cache is small compared with the weights."** Per token it is, but summed over a batch of long requests it can rival the weights; it took about 30% of a 40 GB GPU in the vLLM paper's 13B example.
- **"PagedAttention makes attention faster."** It made the attention kernel slower; the throughput gain comes from fitting a larger batch.
- **"Prefix caching changes outputs."** It reuses exactly the keys and values that would have been computed, so outputs are unchanged.
- **"Prefix caching works on any shared text."** Only a shared prefix, from the first token, in full blocks; one differing token early in the prompt prevents reuse of everything after it.

## Sources

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023): https://arxiv.org/abs/2309.06180
- vLLM documentation, "Automatic Prefix Caching" design document: https://docs.vllm.ai/en/latest/design/prefix_caching/
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (2023): https://arxiv.org/abs/2312.07104
- Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models" (OSDI 2022): https://www.usenix.org/conference/osdi22/presentation/yu
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (2023): https://arxiv.org/abs/2305.13245
