---
title: "Mixture-of-experts routing: top-k gating, load-balancing losses, expert capacity and dropped tokens"
hook: "With a perfectly balanced router and capacity factor 1.0, a Switch-style layer still drops 1.7% of tokens; a mild skew raises that to 13.7%. How MoE routers pick experts, why they collapse, and the losses, biases and buffers that keep them in line."
domain: "Model architecture"
format: deep-dive
tags: [mixture-of-experts, routing, load-balancing, sparse-models, training-stability]
readTime: "22 min"
date: 2026-12-15
aiGenerated: true
---

A mixture-of-experts (MoE) layer replaces one large feed-forward block with many smaller ones, called experts, and a small router that sends each token to a few of them. The model gets the parameter count of all the experts and pays the compute of only the few it uses. Mixtral 8x7B has 47 billion parameters and uses 13 billion per token. DeepSeek-V3 has 671 billion and uses 37 billion.

The router is where the difficulty lives. It is a learned function trained with everything else, and left alone it tends to send most tokens to a few experts, which wastes the rest and overloads the hardware that hosts the favourites. Experts also run in fixed-size batches on accelerators, so a popular expert either gets a bigger buffer, which wastes memory on all the others, or turns tokens away.

This article explains the mechanisms one at a time. It starts with how a router scores and selects experts. It then covers why routing collapses and the two families of fix: auxiliary losses that push the router toward balance, and the bias adjustment DeepSeek-V3 uses instead. It then covers expert capacity, what happens to tokens that do not fit, and how often that happens, with a small simulation. It ends with the numerical instability specific to routers, the router z-loss that addresses it, and what experts end up specializing in.

```mermaid
flowchart LR
    T["Token hidden state"] -->|"scored by"| R["Router: one score per expert"]
    R -->|"top-k selection"| S["k chosen experts"]
    S -->|"if buffer has room"| E["Expert feed-forward blocks"]
    S -->|"if buffer is full"| D["Dropped: skips the layer"]
    E -->|"weighted by gate values"| O["Layer output"]
    D -->|"residual connection only"| O
```

*Every routing design makes the same three choices: how to score experts, how many to pick, and what to do when a chosen expert is full.*

## Part 1: How a router picks experts

An MoE layer sits where a transformer block's feed-forward network would be. The attention part of the block is unchanged. Each token's hidden state goes to the router, and the router's output decides which experts process it and how their outputs are combined.

### The basic router: a linear layer and a top-k

The router is almost always a single linear layer. For a token with hidden state x and a router weight matrix with one column per expert, the product gives one score, or logit, per expert. The router then keeps the k highest scores and turns them into weights.

Mixtral's paper writes the gate as the softmax over the top-k logits: logits outside the top k are set to minus infinity, so their weights are zero, and the softmax normalizes the remaining k. The layer's output is the sum of the chosen experts' outputs, each multiplied by its gate weight. Mixtral uses eight experts per layer and k equal to 2. Its authors note the consequence that makes MoE attractive: if the number of experts grows while k stays fixed, the parameter count grows while the compute per token stays effectively constant.

The original sparsely gated MoE paper (Shazeer et al., 2017) added two pieces to the plain softmax gate. It added tunable Gaussian noise to the logits before taking the top k, and it kept only the top k values, setting the rest to minus infinity. The sparsity saved computation; the noise had a second role in load balancing, described in part 2. That paper applied MoE layers between stacked LSTM layers, with up to 137 billion parameters, for language modelling and translation.

### Top-1, top-2 and many small experts

How many experts each token uses is a central design choice.

The Switch Transformer (Fedus, Zoph and Shazeer) used k equal to 1: each token goes to exactly one expert. The authors list three benefits: the router computation is smaller, each expert's batch can be at least halved because each token is routed to only one expert, and the routing implementation is simpler with lower communication costs. Built on T5-Base and T5-Large, Switch models reached up to seven times faster pre-training for the same computational resources.

GShard and most later models used k equal to 2, trading some of that simplicity for each token getting two experts' views. The ST-MoE paper (Zoph et al.) compared top-1, top-2 and top-3 directly and found smaller gains from top-(n+1) over top-n at matched capacity, with quality improving but speed falling as more experts are used.

DeepSeek's models went the other way: many small experts and a larger k. Each DeepSeek-V3 MoE layer has 1 shared expert, which every token uses, and 256 routed experts, each with an intermediate hidden dimension of 2,048. Each token activates 8 of the routed experts. All feed-forward layers except the first three are MoE layers. The idea behind fine-grained experts is that with many small experts there are far more possible combinations, so each expert can be narrower in what it does, and the shared expert absorbs knowledge every token needs.

### Softmax or sigmoid scores

How the scores become weights also varies. Switch and Mixtral apply a softmax, so experts compete for probability mass. DeepSeek-V3 computes each expert's affinity with a sigmoid, so each score is independent, then normalizes over only the selected experts to produce the gate values. The difference matters for balancing, because DeepSeek-V3's balancing method, covered in part 2, adds an offset to these scores for selection only.

```mermaid
flowchart TD
    X["Hidden state x"] -->|"x times router weights"| L["Logits, one per expert"]
    L -->|"Switch, Mixtral: softmax"| P["Competing probabilities"]
    L -->|"DeepSeek-V3: sigmoid"| A["Independent affinities"]
    P -->|"keep top k"| G["Gate weights"]
    A -->|"keep top k, normalize those"| G
    G -->|"weight each expert's output"| Y["Sum of chosen experts' outputs"]
```

*The router is a linear layer; designs differ in the squashing function, how many experts are kept, and how the kept scores are normalized.*

### Total parameters and active parameters

Two parameter counts describe an MoE model. Total parameters is everything stored, which sets the memory needed to serve it. Active parameters is what one token uses, which sets the compute per token. Mixtral's ratio is about 3.6 to 1; DeepSeek-V3's is about 18 to 1.

The gap is the whole point, and also the source of the engineering burden. Every expert must be held in memory somewhere, usually spread across many accelerators. Each token's hidden state must travel to the accelerators holding its chosen experts and come back. And because each accelerator processes the tokens sent to its experts as a batch, the routing decision directly sets how much work each accelerator does.

> **What to remember:** A router is a linear layer scoring every expert; it keeps the top k scores as gate weights. Designs differ in k (Switch 1, Mixtral 2, DeepSeek-V3 8 of 256 plus a shared expert) and in whether scores compete through a softmax or are independent sigmoids.

## Part 2: Why routing collapses, and how to stop it

A learned router has a built-in instability, observed from the first modern MoE paper onward. Fixing it is the purpose of most of the machinery around routers.

### The rich-get-richer loop

Shazeer and colleagues observed that the gating network tends to converge to a state where it always produces large weights for the same few experts. They explained why the imbalance is self-reinforcing: the favoured experts are trained more rapidly, so they become better, so the router selects them even more.

```mermaid
flowchart LR
    R["Router favours expert A slightly"] -->|"more tokens to A"| T["A gets more gradient updates"]
    T -->|"A improves faster"| B["A gives lower loss"]
    B -->|"router learns to prefer A"| R
    R -->|"other experts starve"| C["Collapse: few experts do all the work"]
```

*A small initial preference is amplified because the favoured expert trains faster; without a counterweight the loop ends with most experts unused.*

Collapse is bad in two ways. The model has paid for parameters it does not use, so quality suffers. And with experts spread across accelerators, the accelerators holding popular experts become the bottleneck while the others sit idle, so throughput suffers too. The DeepSeek-V3 report puts it in one line: an unbalanced expert load leads to routing collapse and diminishes computational efficiency with expert parallelism.

### The first fix: losses on importance and load

Shazeer's paper added two terms to the training loss. The first used the importance of each expert, defined as the sum of its gate values over a batch. The loss was the square of the coefficient of variation of those importance values, scaled by a hand-tuned factor, which is smallest when all experts have equal importance.

Equal importance does not guarantee equal numbers of tokens, because one expert can receive a few tokens with large weights and another many tokens with small weights. So the paper added a second loss on load, the number of examples each expert receives. A count is discrete and cannot be back-propagated through, so the paper defined a smooth estimator of it using the noise in the gate: the probability that an expert's gate is non-zero, given fresh noise, is a smooth function of the logits. This is the second purpose of the Gaussian noise mentioned in part 1.

### The Switch auxiliary loss

The Switch Transformer simplified this into one auxiliary loss that most later MoE models adopted in some form. For N experts and a batch of T tokens, define for each expert i:

- f_i, the fraction of tokens actually dispatched to expert i;
- P_i, the fraction of router probability allocated to expert i, averaged over the batch.

The loss is α times N times the sum over experts of f_i times P_i. Under perfectly uniform routing both vectors equal 1/N, so the sum is 1/N and the loss equals α; multiplying by N keeps it constant as the number of experts changes. The loss is minimized under a uniform distribution.

The trick is in which part carries the gradient. The fraction dispatched, f, is a count and is not differentiable. The probability, P, is. So the gradient flows only through P, and its effect is to push down the router probability of experts that are receiving many tokens, in proportion to how many they receive. The Switch authors used α equal to 0.01 throughout, after sweeping it from 0.1 down to 0.00001 in powers of ten, and described it as large enough to ensure load balancing while small enough not to overwhelm the main cross-entropy objective.

### The trouble with auxiliary losses

An auxiliary loss works by pulling on the router's gradients. Those pulls are not related to predicting the next token, so they compete with the main objective. The auxiliary-loss-free balancing paper (Wang et al., from DeepSeek) frames this as a dilemma. Varying α among 0.01, 0.001, 0.0001 and 0, the authors show that a small α lets routing collapse, while a large α keeps load balanced but notably degrades model performance. They describe the large auxiliary loss as introducing non-negligible interference gradients.

### Balancing without a loss: the bias update

Their alternative, used in DeepSeek-V3, takes balancing out of the gradient entirely. Each expert gets a bias term that is added to its affinity score for the purpose of choosing the top k, and for nothing else. The gate value that multiplies the expert's output is still computed from the original affinity, so the bias never changes how much each chosen expert contributes, only which experts are chosen.

The bias is not learned by gradient descent. At the end of each training step, the bias of each overloaded expert is decreased by a fixed amount γ, and the bias of each underloaded expert is increased by γ. The paper notes that the biases are updated from the load of previous batches rather than the current sequence, because using the current sequence's load would leak information about future tokens and break the causal constraint of language modelling.

On their 1B and 3B parameter test models, the paper reports both lower validation perplexity and much better balance than the loss-controlled baseline. The balance metric is MaxVio, which measures how far the most-loaded expert exceeds a perfectly balanced load.

| Model | Balancing | Validation perplexity | MaxVio (global) |
|---|---|---|---|
| 1B | Auxiliary loss | 9.56 | 0.72 |
| 1B | Bias update | 9.50 | 0.04 |
| 3B | Auxiliary loss | 7.97 | 0.52 |
| 3B | Bias update | 7.92 | 0.04 |

DeepSeek-V3 used a bias update speed γ of 0.001 for the first 14.3 trillion training tokens and 0 for the remaining 500 billion. It kept a tiny auxiliary loss as well, computed per sequence rather than per batch, with α of 0.0001, described as just enough to avoid extreme imbalance within any single sequence.

### Why batch-level balance allows more specialization

The DeepSeek-V3 report makes a further point about scope. A loss that enforces balance within each sequence forces every sequence, whatever its domain, to spread across all experts. Balancing over a whole batch only requires that the batch as a whole is balanced, which lets a code sequence lean on code-heavy experts while a prose sequence leans on others. Comparing 16B models on different domains of the Pile test set, the auxiliary-loss-free model showed greater expert specialization patterns. The authors also found that a batch-wise auxiliary loss, tuned to the same level of batch-wise balance, could reach similar model performance, so the scope of balancing appears to matter as much as whether it uses a loss.

### A toy version of both fixes

The script below simulates the feedback loop and both fixes. Eight experts, top-1 routing, 2,048 random tokens per step. The router's preference has a content part and a shared offset that grows for experts that receive more than their share, which stands in for the favoured expert training faster. The auxiliary-loss variant subtracts the gradient of α N Σ f_i P_i from that offset; the bias variant leaves the offset alone and adds a per-expert bias to the selection only.

```python
import numpy as np
N, T, D, STEPS = 8, 2048, 16, 400
W = np.random.default_rng(1).standard_normal((D, N)) * 0.5   # content-based preference

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def run(method, alpha=0.0, gamma=0.0, feedback=0.02, seed=2):
    rng = np.random.default_rng(seed)
    s = np.zeros(N)            # router parameter shared by all tokens (what training moves)
    b = np.zeros(N)            # bias: selection only, never in the gate value
    hist = []
    for step in range(STEPS):
        x = rng.standard_normal((T, D))
        p = softmax(x @ W + s)                         # gate probabilities
        pick = np.argmax(np.log(p) + b, axis=1)        # bias shifts the choice, not p
        f = np.bincount(pick, minlength=N) / T         # fraction of tokens per expert
        s += feedback * (f - 1 / N)                    # favoured experts get favoured more
        if method == 'aux':                            # d/ds of alpha * N * sum_i f_i * P_i
            grad = alpha * N * (p * (f - (p * f).sum(1, keepdims=True))).mean(0)
            s -= grad * 5                              # router learning rate
        if method == 'bias':
            b -= gamma * np.sign(f - f.mean())         # overloaded down, underloaded up
        maxvio = (f.max() - 1 / N) * N
        off = (pick != p.argmax(1)).mean()             # tokens not sent to their top-gate expert
        hist.append((maxvio, f, p.max(1).mean(), off))
    return hist
```

```text
method                     MaxVio@50   @200   @400   final load per expert                   top gate off-top
no balancing                    0.54   0.65   0.95   0.11 0.10 0.12 0.08 0.24 0.06 0.19 0.10     0.55      0%
aux loss, alpha=1e-3            0.53   0.62   0.80   0.12 0.11 0.12 0.09 0.23 0.06 0.18 0.10     0.54      0%
aux loss, alpha=1e-2            0.45   0.30   0.20   0.13 0.12 0.12 0.12 0.15 0.11 0.14 0.12     0.53      0%
aux loss, alpha=1e-1            0.18   0.03   0.06   0.13 0.13 0.12 0.13 0.13 0.12 0.12 0.12     0.53      0%
bias update, gamma=1e-3         0.46   0.33   0.19   0.13 0.12 0.12 0.13 0.15 0.11 0.12 0.12     0.54     11%
bias update, gamma=1e-2         0.12   0.03   0.07   0.13 0.13 0.12 0.13 0.13 0.12 0.12 0.12     0.53      9%
```

Without balancing, MaxVio climbs from 0.54 to 0.95 over 400 steps: one expert takes 24% of the tokens against a fair share of 12.5%, and another only 6%. A weak auxiliary loss barely slows this. A strong one, or a large enough bias step, holds MaxVio near zero.

The last column shows where each method pays. The auxiliary loss never sends a token anywhere but its top-scoring expert; it achieves balance by changing the router's scores for every token through its gradient. The bias update leaves the scores alone and instead sends about one token in ten to an expert that was not its top choice. Which cost is smaller in a real model cannot be read off a toy. The perplexity numbers in the table above are the evidence that, at least at 1B and 3B scale, the bias update's cost is smaller.

> **What to remember:** Routers collapse because favoured experts train faster. Auxiliary losses (Switch: α N Σ f_i P_i, α = 0.01) restore balance through the router's gradient, at the cost of interfering with the main objective. DeepSeek-V3's bias update adjusts selection only, outside the gradient, and reported better perplexity with far better balance.

## Part 3: Expert capacity and dropped tokens

Balance in expectation is not enough on real hardware. Accelerators run fixed-size computations, so each expert is given a fixed-size buffer for each batch, and the router's decisions have to fit into those buffers.

### The capacity formula

The Switch paper defines expert capacity as the number of tokens per batch divided by the number of experts, times a capacity factor. With top-k routing, each token occupies k slots, so the total number of slots needed is k times the number of tokens. A capacity factor of 1.0 gives each expert exactly its fair share; a factor above 1.0 adds a buffer for imbalance.

When more tokens choose an expert than its capacity allows, the extra ones are dropped. In the Switch Transformer, a dropped token skips the expert computation entirely, and its representation passes directly to the next layer through the residual connection. It is not lost from the sequence, but at that layer it receives no feed-forward update at all.

```mermaid
sequenceDiagram
    participant R as Router
    participant E1 as Expert 1 buffer (capacity 4)
    participant E2 as Expert 2 buffer (capacity 4)
    participant N as Next layer
    R->>E1: tokens a, b, c, d
    R->>E2: tokens e, f
    R->>E1: token g, buffer full
    E1-->>N: a, b, c, d processed
    E2-->>N: e, f processed, 2 slots empty
    R-->>N: g passes through the residual only
```

*A popular expert fills its buffer and later tokens skip the layer, while a less popular expert runs with empty slots: both waste and loss come from the same imbalance.*

### What the capacity factor trades

A higher capacity factor drops fewer tokens but wastes computation and memory on slots that are usually empty. The Switch paper says so directly, and adds that, empirically, keeping the rate of dropped tokens low was important for scaling sparse models.

Its benchmarks show the trade. Comparing Switch (top-1) and MoE (top-2) layers at capacity factors of 1.0, 1.25 and 2.0, the Switch model with a capacity factor of 1.0 was the fastest in examples per second, and reached the paper's quality threshold sooner than any of the top-2 MoE variants. Larger capacity factors improved quality per step slightly but cost speed.

ST-MoE measured the same trade on TPUs. Raising the training capacity factor from 1.25 to 2.0 increased step time by 7% for ST-MoE-L and by 14% for the 269-billion-parameter ST-MoE-32B, and the authors kept 1.25 for their largest model, citing Pareto efficiency. They also showed that capacity at evaluation can be set separately from training: raising the evaluation capacity factor to 2.0 improved quality in every configuration they tested, which gives a lever to trade compute for quality at inference time.

### How often tokens are dropped

How many tokens a given capacity factor drops depends on two things: how skewed the router is, and how many tokens compete for buffers at once. The second is easy to overlook. Even a router that is perfectly balanced in expectation sends a random number of tokens to each expert in any particular batch, and the smaller the batch, the larger that randomness is relative to the buffer.

The script below routes random tokens to eight experts with a fixed capacity and counts the token-expert assignments that do not fit. Skew 0 is a perfectly balanced router. Skew 0.3 and 0.8 add a fixed preference that rises linearly from the least to the most popular expert. Group is the number of tokens that compete for the same buffers.

```python
import numpy as np, math
rng = np.random.default_rng(0)
N = 8                                     # experts

def drop_rate(T, k, cf, skew, trials=200):
    cap = math.ceil(k * T / N * cf)       # Switch: (tokens / experts) x capacity factor, times k slots
    bias = skew * np.linspace(1, -1, N)   # skew > 0 makes low-numbered experts more popular
    dropped = 0
    for _ in range(trials):
        logits = rng.standard_normal((T, N)) + bias
        choice = np.argsort(-logits, axis=1)[:, :k]          # each token's top-k experts
        load = np.zeros(N, int)
        for slot in range(k):                                # first choices fill buffers first
            for e in choice[:, slot]:
                if load[e] < cap: load[e] += 1
                else: dropped += 1
    return dropped / (trials * T * k)
```

```text
share of token-expert assignments dropped
 group  k  skew | CF 1.0   CF 1.25  CF 2.0 
  4096  1   0.0 |   1.72%    0.00%    0.00%
   256  1   0.0 |   6.68%    0.58%    0.00%
  4096  2   0.0 |   1.08%    0.00%    0.00%
  4096  1   0.3 |  13.70%    4.73%    0.00%
  4096  2   0.3 |  10.99%    2.34%    0.00%
  4096  1   0.8 |  33.16%   23.57%    6.18%
```

Four things stand out. With a perfectly balanced router and a capacity factor of exactly 1.0, 1.7% of tokens are still dropped, purely from random fluctuation; a 25% buffer removes that. With only 256 tokens per group the fluctuation is relatively larger, and 6.7% are dropped at 1.0, still 0.6% at 1.25. A mild skew, of the kind a weakly balanced router can drift into, raises the drop rate at 1.0 to 13.7% and leaves 4.7% even at 1.25. And a strongly skewed router drops tokens at any affordable capacity factor. The buffer handles noise; only balancing handles skew. Top-2 routing drops a slightly smaller share here because second choices are spread more evenly than first choices, but each token then needs twice the slots.

### Expert choice: let experts pick tokens

One way to avoid drops by construction is to reverse the direction of selection. In expert choice routing (Zhou et al.), each expert selects its top-scoring tokens from the batch, up to a fixed bucket size, instead of each token selecting its experts. Every expert is exactly full, so load is perfectly balanced, and each token can be processed by a variable number of experts: some by several, some by none. The authors reported training convergence more than twice as fast as GShard's top-2 gating at the same computational cost.

The method has a limitation the paper states plainly. Selecting each expert's top tokens requires seeing the whole batch, including tokens that come later in a sequence, so it does not directly apply to autoregressive generation, where future tokens are not available. Their suggested workaround is to group tokens from many sequences and route within groups. A token that no expert picks still exists, so it gets the same treatment as a dropped token: the residual connection only.

### Dropless training and inference

The other way is to make the load balanced enough, and the kernels flexible enough, that no capacity limit is needed. DeepSeek-V3 reports that its balancing kept the expert load good enough throughout training that it does not drop any tokens during training, and that specific deployment strategies keep inference balanced so that no tokens are dropped at inference either.

One of those deployment strategies is redundant experts. High-load experts are detected from statistics collected during online serving, duplicated, and deployed redundantly, with the set adjusted periodically, every ten minutes in the example given. The experts are then rearranged among the GPUs within a node to balance load without increasing communication. Serving traffic differs from training data, so the balance achieved in training does not automatically carry over.

> **What to remember:** Capacity = tokens per batch ÷ experts × capacity factor (× k for top-k). Overflowing tokens skip the expert through the residual connection. A 25% buffer absorbs random fluctuation, but only balancing fixes skew. Expert choice routing avoids overflow by construction but needs the whole batch; DeepSeek-V3 avoids drops with tight balancing and redundant experts at inference.

## Part 4: Router stability and the z-loss

MoE models were long known to be harder to train stably than dense models, with loss spikes and divergence. ST-MoE traced part of the problem to numerics in the router and proposed a small fix that is now standard.

### Why routers are sensitive to rounding

Training in bfloat16 halves the memory and communication of float32, but bfloat16 keeps only 8 significant bits. ST-MoE points out that the larger a number is, the larger its rounding error, and that bfloat16 has up to 65,536 times worse roundoff error than float32. MoE models add exponential functions through their routers, which magnifies those errors. The paper notes a specific way this changes behaviour: roundoff does not reorder a softmax's probabilities in general, but it can change whether a token is routed to its second-place expert, which depends on comparing close values.

The Switch Transformer had already found that training MoE models entirely in bfloat16 was unstable, and that casting only the router's computation to float32, which it called selective precision, restored stability without the communication cost of float32 everywhere.

### What large logits do in bfloat16

The script below shows the mechanism. It rounds router logits to bfloat16 and checks how often the top-1 or top-2 choice changes and how often the top two become exactly equal. The logits are standard normal, then either scaled or shifted. A softmax is unchanged by adding a constant to every logit, so in exact arithmetic the shifted rows make exactly the same routing decisions as the unshifted ones.

```python
import numpy as np
rng = np.random.default_rng(3)

def bf16(x):
    """Round float32 to the nearest bfloat16 (8 significant bits), as the hardware does."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)

for v in (1.0, 10.0, 100.0, 1000.0):
    step = 2.0 ** (np.floor(np.log2(v)) - 7)          # 8 significant bits
    print(f"spacing of bfloat16 numbers near {v:6.0f}: {step:g}")

N, T = 8, 100_000
base = rng.standard_normal((T, N))
for scale, shift in [(1, 0), (1, 30), (1, 200), (3, 300)]:
    logits = (base * scale + shift).astype(np.float32)
    r = bf16(logits)
    zl = np.mean((np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) + logits.max(1)) ** 2)
    o32, o16 = np.argsort(-logits, 1), np.argsort(-r, 1, kind='stable')
    s16 = np.sort(-r, 1)
    tie = np.mean(s16[:, 0] == s16[:, 1])
    t1 = np.mean(o32[:, 0] != o16[:, 0])
    t2 = np.mean(o32[:, 1] != o16[:, 1])
```

```text
spacing of bfloat16 numbers near      1: 0.0078125
spacing of bfloat16 numbers near     10: 0.0625
spacing of bfloat16 numbers near    100: 0.5
spacing of bfloat16 numbers near   1000: 4

logit scale    z-loss  top-1 changed  top-2 changed  tied in bf16
     1x + 0       6.4          0.18%          0.40%         0.38%
    1x + 30    1055.8          4.51%         11.09%         8.79%
   1x + 200   41002.6         30.79%         55.10%        50.85%
   3x + 300   92845.3         21.55%         43.69%        37.76%
```

Near 1, bfloat16 can tell apart numbers 0.008 apart; near 100, only numbers 0.5 apart. With logits around zero, rounding changes the top choice for 0.18% of tokens. Shift every logit by 30, which in exact arithmetic changes nothing, and rounding changes the second choice for 11% of tokens. At a shift of 200, more than half of all second choices change and the top two are exactly tied in half the tokens. The routing decision is then decided by rounding rather than by the model. The z-loss column is the penalty ST-MoE adds, and it grows with exactly the quantity that causes the problem.

### The router z-loss

The ST-MoE router z-loss is the mean, over tokens, of the square of the log of the sum of the exponentials of the router logits. That log-sum-exp is roughly the size of the largest logit, so the loss penalizes large logits going into the gating network. The paper adds it to the total loss alongside the cross-entropy and the auxiliary balance loss, with a coefficient of 0.001 chosen by a hyperparameter sweep for the best model quality after pre-training.

In their stability experiments, both update clipping and the z-loss stabilized the model, but update clipping significantly hurt quality, so they used the z-loss. The paper describes it as resolving the instability while slightly improving quality. It works because it changes nothing the model needs: a softmax router does not need large logits, only differences between them, so keeping them small costs almost nothing and keeps them in the range where bfloat16 is precise.

```mermaid
flowchart LR
    G["Router logits drift large"] -->|"bfloat16 spacing grows"| R["Close logits round together"]
    R -->|"second choice flips or ties"| F["Noisy routing decisions"]
    F -->|"loss spikes"| U["Training instability"]
    Z["z-loss on log-sum-exp"] -->|"keeps logits near zero"| G
    P["Router in float32"] -->|"avoids the rounding"| R
```

*Two fixes act on the same chain: the z-loss keeps logits small, and selective precision computes the router in float32 so the rounding never happens.*

> **What to remember:** Routers compare close numbers through exponentials, which bfloat16 rounding disturbs once logits grow. The router z-loss (coefficient 0.001 in ST-MoE) penalizes large logits at almost no cost, and computing the router in float32 avoids the rounding altogether.

## Part 5: What routing costs in a cluster, and what experts learn

### Communication: tokens travel to their experts

In a large MoE model, experts are spread across many accelerators, an arrangement called expert parallelism. After the router decides, each token's hidden state is sent to the accelerators that hold its chosen experts, processed, and sent back to be combined. Both steps are all-to-all exchanges, in which every accelerator sends to every other. The companion article on training parallelism covers this communication in more detail; here the relevant point is that routing decides its volume.

DeepSeek-V3 limits it with node-limited routing. Within a node, GPUs communicate over NVLink at 160 GB/s; between nodes, over InfiniBand at 50 GB/s, roughly 3.2 times slower. So each token is sent to at most 4 nodes, chosen by the sum of the highest affinity scores of the experts on each node, and its top-8 experts are then picked within those nodes. A token reaches its target nodes over InfiniBand and is forwarded to the right GPUs within the node over NVLink. The report says this lets its training framework nearly fully overlap computation and communication.

```mermaid
sequenceDiagram
    participant A as GPU holding the token
    participant R as Router
    participant N1 as Node 1 experts
    participant N2 as Node 2 experts
    A->>R: hidden state
    R-->>A: top-8 experts, within at most 4 nodes
    A->>N1: dispatch over InfiniBand, then NVLink
    A->>N2: dispatch over InfiniBand, then NVLink
    N1-->>A: expert outputs
    N2-->>A: expert outputs
    A->>A: combine with gate weights
```

*Every MoE layer adds a dispatch and a combine across accelerators; limiting how many nodes a token may reach bounds the slow inter-node traffic.*

### The shrinking batch problem

Shazeer's paper identified a second systems cost. If a batch of b examples is routed so that each example uses k of n experts, each expert sees only about k·b/n examples, much smaller than b. Accelerators are efficient only on large batches, so a naive MoE becomes very inefficient as the number of experts grows. The solution is to make the batch that reaches the router as large as possible, which in practice means combining data parallelism and expert parallelism so that each expert receives tokens from many replicas at once. This is also why group size in the capacity simulation matters: the routing groups need to be large for both efficiency and balance.

### What experts actually specialize in

Expert names suggest topic specialists: a biology expert, a code expert. The published analyses mostly find something else.

ST-MoE examined which tokens its encoder experts processed. At every layer, at least one expert specialized in sentinel tokens, the placeholders that mark blanks to fill in. Some encoder experts showed clear specialization in punctuation, verbs, proper names or counting. Decoder experts, by contrast, showed no meaningful semantic or syntactic specialization, which the authors attributed partly to how the training objective distributes tokens.

Mixtral's authors measured expert assignment across domains of the Pile. The distributions were very similar for ArXiv papers, biology abstracts and philosophy papers; only the synthetic DM Mathematics data showed a marginally different distribution. Coloring text by first-choice expert, they found that selection appeared more aligned with syntax than with domain, especially at the first and last layers. They also found positional locality: consecutive tokens were often assigned the same experts, more often than chance at the middle and last layers.

DeepSeek's batch-level balancing result is the counterpoint: with balance enforced per batch rather than per sequence, experts showed stronger domain-specific patterns. So how much experts specialize by topic is partly a product of the balancing method, not only of the data.

> **What to remember:** Routing sets the volume of all-to-all traffic, which DeepSeek-V3 bounds by limiting each token to 4 nodes. Experts see small batches unless routing groups are large. Experts tend to specialize by syntax and token type more than by topic, though batch-level balancing allows more domain specialization.

## Trade-offs and limitations

- **Top-1 versus top-k.** Top-1 halves buffers and simplifies communication; larger k gives each token more capacity and smooths load, at higher compute and traffic per token. ST-MoE found small gains from each extra expert.
- **Capacity factor.** A higher factor drops fewer tokens but runs empty slots on every expert in every batch. ST-MoE measured 7 to 14% slower steps going from 1.25 to 2.0.
- **Auxiliary loss versus bias update.** A loss is simple and well understood but interferes with the main gradient in proportion to its weight. The bias update avoids that interference but sends some tokens to experts that were not their top choice, and introduces its own hyperparameter, the update speed.
- **Expert choice routing.** It balances perfectly by construction but needs the whole group of tokens, so it does not apply directly to autoregressive decoding, and some tokens may receive no expert.
- **Dropless designs.** Avoiding drops requires both tight balancing and kernels that handle variable-sized expert batches, and at inference it may require duplicating popular experts based on live traffic.
- **The simulations here are toys.** The routing and balancing scripts use random tokens and a hand-written feedback rule, not a trained model. They show mechanisms and orders of magnitude, not the quality effect of any method, which comes from the cited papers.

## Common misconceptions or mistakes

- **"An 8x7B model has 56 billion parameters and the compute of a 7B model."** Mixtral's experts share the attention layers, so the total is 47 billion, and with two experts per token the active count is 13 billion, not 7.
- **"Dropped tokens are removed from the sequence."** In Switch-style layers they skip only that layer's expert computation and pass through the residual connection. The harm is a missing update, not a missing token.
- **"A balanced router never drops tokens."** Loads fluctuate from batch to batch, so a capacity factor of exactly 1.0 drops tokens even when the router is balanced in expectation, more so with small routing groups.
- **"Experts are topic specialists."** Published analyses mostly find specialization by token type and syntax: punctuation, sentinels, proper names, and similar distributions across very different domains.
- **"The auxiliary loss is free."** Its gradient competes with the language-modelling objective; too large a weight measurably degrades the model, and too small a weight lets routing collapse.
- **"Router instability is about the learning rate."** A large part of it is numerical: large router logits lose precision in bfloat16, which the z-loss and float32 routers address directly.

## Sources

- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (ICLR 2017): https://arxiv.org/abs/1701.06538
- Fedus, Zoph and Shazeer, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" (JMLR 2022): https://arxiv.org/abs/2101.03961
- Lepikhin et al., "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding" (2020): https://arxiv.org/abs/2006.16668
- Zoph et al., "ST-MoE: Designing Stable and Transferable Sparse Expert Models" (2022): https://arxiv.org/abs/2202.08906
- Zhou et al., "Mixture-of-Experts with Expert Choice Routing" (NeurIPS 2022): https://arxiv.org/abs/2202.09368
- Jiang et al., "Mixtral of Experts" (2024): https://arxiv.org/abs/2401.04088
- Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (2024): https://arxiv.org/abs/2408.15664
- DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024): https://arxiv.org/abs/2412.19437
