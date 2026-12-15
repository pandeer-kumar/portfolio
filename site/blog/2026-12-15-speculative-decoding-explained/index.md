---
title: "Speculative decoding: where the speedup comes from, and when it turns into a slowdown"
hook: "Checking five guessed tokens costs a 70B model about as much as generating one, which is the whole trick; at batch 128 the same trick makes decoding slower."
domain: "Inference and serving"
format: deep-dive
tags: [inference, speculative-decoding, latency, serving, gpu]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

A large language model generates text one token at a time, and each token needs a full pass through the model. Speculative decoding produces several tokens per pass without changing what the model would have produced. A cheap draft guesses the next few tokens, the large model checks all of the guesses in one pass, and every guess it agrees with is kept. The original papers reported 2–3× faster decoding for T5-XXL and Chinchilla 70B with identical output distributions, and later drafting methods report more.

The technique raises three questions, and this article answers each mechanically. Why is checking several tokens nearly as cheap as generating one? How can accepting a draft's guesses leave the output distribution exactly unchanged, even when sampling? And what sets how many guesses are accepted? The answers also explain the failure case: in a busy serving system, speculative decoding can make every request slower, and vLLM measured slowdowns of 1.4–1.8× at high load.

```mermaid
flowchart LR
    D["Draft guesses 4 tokens"] -->|"one pass over all 4"| T["Target model checks them"]
    T -->|"keeps the agreeing prefix"| K["Accepted tokens"]
    T -->|"at the first disagreement"| C["One corrected token from the target"]
    K -->|"append"| O["Output grows by 1 to 5 tokens"]
    C -->|"append"| O
```

*Every pass of the large model yields at least one token, its own, and up to one more than the number of guesses; how many depends on how often the draft agrees.*

## Part 1: Why one more token is almost free

The speedup depends on a property of the hardware, not of the model, so it is the place to start.

### Decoding is limited by memory, not arithmetic

To generate one token, the model multiplies the current token's activations by every weight matrix in the network. For a 70-billion-parameter model in 16-bit precision, that means reading 140 GB of weights from GPU memory for each token. On four GPUs with about 3.35 TB/s of memory bandwidth each, simply streaming the weights takes about 10.4 ms. The arithmetic is small by comparison: about 2 floating-point operations per parameter, 140 billion operations per token, which at a realistic 2 × 10^15 operations per second across four GPUs takes about 0.07 ms.

So when generating one token for one request, the GPUs spend over 99% of the pass waiting for weights to arrive. The Medusa paper puts it in the same terms: each decoding step must move the full model parameters from high-bandwidth memory to the accelerator's cache.

### Checking several tokens shares the weight read

Now suppose there are five candidate tokens to check instead of one. The weights still need to be read once, and each weight, once loaded, is multiplied against all five tokens' activations instead of one. The memory traffic is about the same and the arithmetic is five times larger, still small. A pass over five positions takes about as long as a pass over one.

That is the observation the DeepMind paper on speculative sampling states directly: scoring a short continuation in parallel takes about as long as sampling a single token from the large model. And a transformer naturally produces a next-token distribution at every position in one pass, as it does during training. One pass over "the cat sat on" gives the model's prediction after "the", after "the cat", after "the cat sat" and after "the cat sat on".

```mermaid
flowchart TD
    W["Read 140 GB of weights: about 10 ms"] -->|"multiply 1 token"| A["Plain decoding: 1 token per pass"]
    W -->|"multiply 5 tokens"| B["Verification: 5 predictions per pass"]
    A -->|"compute about 0.07 ms"| T1["Pass time about 10.5 ms"]
    B -->|"compute about 0.35 ms"| T2["Pass time about 10.8 ms"]
```

*When the weight read dominates, extra positions in the same pass cost little; this headroom is what speculative decoding spends.*

### The catch: the tokens must be known in advance

Plain decoding cannot use this headroom for one request, because token 2 depends on token 1, which is not known until the pass that produces it finishes. The idea of speculative decoding, borrowed from speculative execution in processors, is to guess the future tokens cheaply, check the guesses in one pass, and throw away whatever turned out wrong. If the guesses are good, several tokens come out of one expensive pass. If they are bad, the pass still produces one token, the same as plain decoding, and the only loss is the cost of guessing.

> **What to remember:** Decoding one token is limited by reading the weights, not by arithmetic. A pass that checks several positions reads the weights once, so it costs about the same as a pass that produces one token.

## Part 2: The algorithm, and why the output is unchanged

The guessing and checking must not change the output, or the speedup comes at the cost of quality. For greedy decoding this is easy. For sampling it needs a specific accept-and-resample rule, and that rule is the core of the method.

### One iteration, step by step

Call the large model the target, with next-token distribution *p*, and the cheap guesser the draft, with distribution *q*. Each iteration with a draft length of γ (gamma) tokens works like this:

1. The draft generates γ tokens one after another, sampling each from *q*. This is γ cheap passes.
2. The target runs one pass over the context plus all γ draft tokens, producing its own distribution *p* at each of the γ + 1 positions.
3. Going left to right, each draft token *x* is accepted with probability min(1, *p*(*x*) / *q*(*x*)).
4. At the first rejection, the target samples a replacement from a corrected distribution, described below, and the rest of the draft is discarded.
5. If all γ draft tokens are accepted, the target's prediction at the final position gives one extra token for free.

```mermaid
sequenceDiagram
    participant D as Draft model
    participant T as Target model
    D->>D: sample x1, x2, x3, x4 from q, one at a time
    D->>T: context plus x1 to x4
    T->>T: one pass: p at all 5 positions
    T->>T: accept x1, accept x2, reject x3
    T->>T: sample a replacement for x3 from the residual
    T-->>D: output grows by x1, x2 and the replacement
```

*A rejection at position 3 still yields three tokens from one target pass: two accepted guesses and the target's own correction.*

For greedy decoding the rule simplifies: a draft token is accepted if it equals the target's most likely token at that position, and at the first mismatch the target's own choice is used. The output is then token-for-token identical to greedy decoding with the target alone.

### The accept rule and the residual

The rule in step 3 accepts a draft token outright when the target thinks it at least as likely as the draft did, *p*(*x*) ≥ *q*(*x*). When the draft over-proposed it, *p*(*x*) < *q*(*x*), the token is kept only with probability *p*(*x*)/*q*(*x*). Rejection then samples from the residual distribution: max(0, *p* − *q*), normalized. The residual contains exactly the tokens the draft under-proposes, in proportion to how much it under-proposes them.

Here is why the combination reproduces *p* exactly. The probability that the iteration outputs token *x* is the probability the draft proposes it and it is accepted, plus the probability of a rejection times the probability the residual picks *x*:

```text
P(output x) = q(x) · min(1, p(x)/q(x))  +  P(reject) · max(0, p(x) − q(x)) / Z
            = min(p(x), q(x))           +  max(0, p(x) − q(x))
            = p(x)
```

The first term simplifies because *q*(*x*) · min(1, *p*/*q*) = min(*q*, *p*). The second simplifies because the probability of a rejection, 1 − Σ min(*p*, *q*), equals the normalizer *Z* = Σ max(0, *p* − *q*). Both sums measure the same gap between the distributions. Whatever the draft gets wrong, the residual fills in.

### A numerical check

The script below runs the rule 200,000 times on a four-token vocabulary where the draft is deliberately wrong: it puts 0.3 on "the" where the target puts 0.5, and 0.5 on "a" where the target puts 0.3.

```python
# Speculative sampling, checked numerically.
import random
random.seed(0)

# 1. The accept/reject rule reproduces the target distribution exactly.
p = {"the": 0.50, "a": 0.30, "an": 0.15, "this": 0.05}   # target model
q = {"the": 0.30, "a": 0.50, "an": 0.05, "this": 0.15}   # draft model

def sample(dist):
    r, acc = random.random(), 0.0
    for tok, pr in dist.items():
        acc += pr
        if r < acc:
            return tok
    return tok

def speculative_step():
    x = sample(q)                                  # draft proposes x
    if random.random() < min(1, p[x] / q[x]):      # target accepts with prob min(1, p/q)
        return x, True
    resid = {t: max(0.0, p[t] - q[t]) for t in p}  # otherwise resample from what q under-covers
    z = sum(resid.values())
    return sample({t: v / z for t, v in resid.items()}), False

n, counts, accepted = 200_000, {t: 0 for t in p}, 0
for _ in range(n):
    tok, ok = speculative_step()
    counts[tok] += 1
    accepted += ok
print("token  target  produced")
for t in p:
    print(f"{t:>5}  {p[t]:.3f}   {counts[t]/n:.3f}")
alpha = sum(min(p[t], q[t]) for t in p)
print(f"acceptance: predicted sum(min(p,q)) = {alpha:.3f}, measured = {accepted/n:.3f}")
```

```text
token  target  produced
  the  0.500   0.502
    a  0.300   0.300
   an  0.150   0.149
 this  0.050   0.050
acceptance: predicted sum(min(p,q)) = 0.700, measured = 0.699
```

The produced frequencies match the target to within sampling noise, even though the draft's own distribution is quite different. The draft's mistakes cost acceptances (30% of proposals are rejected) but never change the output distribution. The last line previews Part 3: the acceptance rate is exactly Σ min(*p*, *q*).

"Exactly" has one footnote. The DeepMind paper says the scheme preserves the target distribution within hardware numerics: the target's probabilities computed in a batch of several positions can differ in the last bits from those computed one position at a time, because floating-point arithmetic is not associative. The method is exact in arithmetic; implementations are exact up to that noise.

### Why everything after a rejection is thrown away

Step 4 discards the rest of the draft after the first rejection, even draft tokens the target might have liked. The reason is conditioning. The draft's token at position 4 was generated after its own token at position 3. Once position 3 is replaced, position 4 was guessed for a context that no longer exists, and the target's prediction at position 4 was computed for that same discarded context. Neither is valid for the new text, so the next iteration starts again from the corrected token.

The same reasoning explains the free token in step 5. If all γ guesses are accepted, the target's distribution at the last position was computed for exactly the context that now exists, so sampling from it is a legitimate next token. Every pass therefore produces at least one token, the correction or the bonus, and never zero.

Discarding also has a bookkeeping cost. Both models store keys and values for each processed position in their key-value caches. After a rejection, the entries for discarded positions must be removed or overwritten, so serving systems that manage the cache in fixed-size blocks have to support rolling it back. vLLM's write-up lists changes to its memory manager, which handles the cache for both models, among the two main changes needed to support speculation.

; on rejection, sample from the normalized max(0, p − q). The output then has exactly the target's distribution, whatever the draft does. A poor draft costs speed, never quality.

## Part 3: What sets the acceptance rate

How many tokens each target pass yields depends on one number, the acceptance rate, and on how long a draft is attempted.

### The acceptance rate is the overlap of two distributions

For a single position, the probability that the draft's token is accepted is Σ min(*p*, *q*): the overlap between the two distributions. If they are identical, every draft is accepted. If they share no likely tokens, almost none are. In statistics this is one minus the total variation distance between *p* and *q*. Leviathan and colleagues call its average over positions α (alpha) and use it as the single measure of how well a draft fits a target on a workload.

### Expected tokens per pass

If each draft token is accepted independently with probability α, a pass yields the accepted prefix plus one token from the target. The expected count is a truncated geometric series:

```text
expected tokens per target pass = 1 + α + α² + … + α^γ = (1 − α^(γ+1)) / (1 − α)
```

With α = 0.8 and γ = 4, that is 3.36 tokens per pass. A quick simulation of the same process gave 3.365. The series also shows the ceiling. However long the draft, the yield cannot exceed 1/(1 − α): 5 tokens per pass at α = 0.8, 10 at α = 0.9. Each additional draft token is worth α^γ, which shrinks fast.

Drafting is not free. If one draft step costs a fraction *c* of a target pass, an iteration costs γ*c* + 1 target-pass equivalents, and the speedup over plain decoding is the expected yield divided by that cost. This is the walltime improvement factor in Leviathan and colleagues' analysis. The script continues:

```python
def tokens_per_pass(a, g):
    return (1 - a ** (g + 1)) / (1 - a)

def speedup(a, g, c):            # c = cost of one draft step relative to one target step
    return tokens_per_pass(a, g) / (g * c + 1)
```

```text
alpha  g=1   g=2   g=4   g=8   best g (c=0.05)
  0.5  1.43  1.59  1.61  1.43   3 (1.63x)
  0.7  1.62  1.99  2.31  2.28   6 (2.35x)
  0.8  1.71  2.22  2.80  3.09   8 (3.09x)
  0.9  1.81  2.46  3.41  4.38   13 (4.67x)
```

Read across a row. At α = 0.5 the speedup peaks at γ = 3 and falls after: with long drafts, most later guesses are wasted and their drafting cost is not. At α = 0.9, long drafts keep paying up to γ = 13. Read down a column: acceptance matters more than anything else. Going from α = 0.7 to 0.9 at γ = 4 lifts the speedup from 2.3× to 3.4×.

This table assumes the target pass costs the same regardless of γ, which is the memory-bound regime of Part 1. Part 4 removes that assumption.

### A worked example in milliseconds

Put Part 1's numbers into this formula for one request on the four-GPU setup. Plain decoding takes one 10.4 ms target pass per token, about 96 tokens per second. With a draft whose steps each cost 5% of a target pass, a draft length of 4 and α = 0.8, one iteration costs four draft steps at about 0.5 ms each plus one target pass, roughly 12.5 ms in all, and yields 3.36 tokens on average. That is about 269 tokens per second, 2.8 times as fast, matching the table.

The example also shows where the time goes. About a sixth of each iteration is drafting, and that share does not depend on whether the guesses are accepted. If acceptance on a workload fell to 0.5, the same iteration would yield 1.94 tokens in the same 12.5 ms, and the speedup would drop to about 1.6×. The draft's cost is fixed; its benefit depends on the text.

### What moves α

**How closely the draft imitates the target.** A small model from the same family, trained on similar data, agrees with the target more often than an unrelated model. The draft must also share the target's vocabulary, since tokens are compared one by one. vLLM's write-up notes that finding a suitable small draft for Llama 3 was hard for this reason.

**How predictable the text is.** Much of any output is easy: closing brackets, repeated variable names, the rest of a common phrase. Hard positions, such as the start of a new idea, are where drafts fail. Code and structured output tend to be more predictable than open-ended prose; text that copies from the prompt, such as summaries or edits, is most predictable of all.

**The sampling settings.** Acceptance compares the distributions after temperature and other sampling transforms are applied, so changing them changes α. Greedy decoding accepts only when the draft's top choice matches the target's; sampling accepts in proportion to overlap. Which gives the higher rate depends on the models and the workload, so it should be measured rather than assumed.

### Where the draft comes from

The choice of draft is mostly a choice about how to get a high α at a low *c*.

```mermaid
flowchart TD
    S["Need a draft"] -->|"small model, same vocabulary"| M["Separate draft model"]
    S -->|"output copies the prompt"| N["Prompt lookup: n-gram match"]
    S -->|"train extra heads on the target"| H["Medusa heads"]
    S -->|"train a small head on target features"| E["EAGLE family"]
    M -->|"no training, extra model to serve"| R["Moderate alpha"]
    N -->|"no model at all"| R2["High alpha on copying, low elsewhere"]
    H -->|"tree of candidates"| R3["2.2 to 3.6x reported"]
    E -->|"reuses target's internal features"| R4["2.7 to 6.5x reported"]
```

*Drafts range from free and narrow (prompt lookup) to trained on the target itself (Medusa, EAGLE); the trained ones reach higher acceptance because they see what the target is computing.*

- **A separate draft model** is the original design: an off-the-shelf small model, no training. vLLM's example pairs a 68-million-parameter Llama-architecture model with Llama 2 70B.
- **Prompt lookup** (n-gram matching) needs no model. It looks for the last few generated tokens in the prompt and proposes whatever followed them there. vLLM reported up to 2.8× on CNN/DailyMail summarization with Llama 3 70B, where answers copy heavily from the input.
- **Medusa** adds extra decoding heads to the target, each predicting a token further ahead from the target's last hidden state, and verifies a tree of their combinations at once using a tree-shaped attention mask. The paper reports over 2.2× when the heads are trained on a frozen target and 2.3–3.6× when trained jointly with it, though joint training changes the target model itself.
- **EAGLE** trains a small autoregressive head on the target's own internal features rather than on tokens, which gives it far more information about what the target is about to say. EAGLE reported 2.7–3.5× on LLaMA2-Chat 70B; EAGLE-3 reports up to 6.5×.

### Trees: checking several guesses per position

A single draft sequence fails at its first wrong token. If the draft was unsure between two tokens at position 2, a tree of candidates can carry both: two branches at position 2, each continuing with its own guesses. The target checks the whole tree in one pass, using an attention mask that lets each candidate see only its own ancestors, and keeps the longest accepted path. Medusa introduced this tree attention for its heads, and the EAGLE methods use draft trees as well.

Trees raise the expected accepted length without making the draft better, because a miss on one branch can be a hit on another. Their cost is more positions in the verification pass: a tree with 60 nodes asks the target to score 60 positions. In the memory-bound regime that is nearly free, as Part 1 showed. Under load it is the same cost Part 4 describes, multiplied by the size of the tree, which is why tree sizes are usually tuned per deployment.

 Expected tokens per pass is (1 − α^(γ+1))/(1 − α), capped at 1/(1 − α). The best draft length grows with acceptance. Drafts trained on the target's own features reach the highest acceptance.

## Part 4: When speculative decoding makes things slower

Everything in Parts 1–3 assumed the target pass is memory-bound, so extra positions are nearly free. In a busy serving system that assumption fails, and the speedup can become a slowdown.

### Batching uses the same headroom

A serving system does not run one request at a time. It batches many requests into each pass, which uses the same idle arithmetic that speculative decoding uses: one weight read, multiplied against 64 requests' tokens instead of one. Batching and speculation compete for the same resource. Once the batch is large enough that the arithmetic, not the weight read, sets the pass time, every extra position costs real time, and verifying γ + 1 positions per request costs nearly γ + 1 times as much.

The model below extends Part 1's numbers. A pass takes the larger of the weight-read time and the arithmetic time for all tokens in it. Speculation verifies γ + 1 positions per request and pays for drafting. Acceptance is fixed at 0.7.

```python
# Why speculative decoding stops paying at large batch sizes: a roofline model of one target pass.
WEIGHT_BYTES = 140e9      # 70B parameters in 16-bit
BANDWIDTH = 13.4e12       # bytes/s, four GPUs at about 3.35 TB/s each
FLOPS = 2.0e15            # usable FLOP/s across four GPUs (roughly half of peak)
FLOP_PER_TOKEN = 2 * 70e9

def pass_time(tokens):
    # a pass must stream all weights once, and do the matrix work for every token in it
    return max(WEIGHT_BYTES / BANDWIDTH, tokens * FLOP_PER_TOKEN / FLOPS)

def speedup(batch, g, alpha, draft_frac=0.05):
    plain = pass_time(batch)                                  # one token per sequence
    spec = pass_time(batch * (g + 1)) + g * draft_frac * plain  # verify g+1 positions, plus drafting
    tokens = (1 - alpha ** (g + 1)) / (1 - alpha)
    return tokens * plain / spec
```

```text
weights-only pass: 10.4 ms; compute catches up at 149 tokens per pass
batch   g=2    g=4    g=8   (alpha = 0.7)
    1  1.99x  2.31x  2.28x
    8  1.99x  2.31x  2.28x
   32  1.99x  2.18x  1.37x
   64  1.58x  1.18x  0.75x
  128  0.82x  0.62x  0.39x
  256  0.71x  0.53x  0.34x
```

At batch sizes up to 8, speculation gives the full speedup from Part 3. Once batch size times positions per request passes about 149 tokens per pass, the model's crossover for these numbers, speculation starts to cost. At batch 64 with γ = 8, decoding is 25% slower than without speculation; at batch 128, every setting is slower. Longer drafts cross over first, because they add more positions per request. The model ignores the attention's reads of the key-value cache, which grow with batch size and context length and shift the crossover, but the shape is the point: speculation trades spare arithmetic for latency, and a full batch has none to spare.

vLLM's measurements show the same thing on real hardware. With Llama 3 70B on four H100s, speculation gave up to 1.5× faster generation with a draft model on ShareGPT conversations and 2.8× with prompt lookup on summarization, both at one query per second. At high query rates, the same configurations were 1.4× and 1.8× slower. The vLLM team's explanation is the one above: the extra compute for proposing and verifying slows a system that is already compute-bound.

```mermaid
flowchart TD
    Q["Turn on speculative decoding?"] -->|"few concurrent requests"| L["Memory-bound: spare compute"]
    Q -->|"large batches, high load"| H["Compute-bound: no spare compute"]
    L -->|"acceptance high"| Y["Large speedup, long drafts"]
    L -->|"acceptance low"| S["Small speedup, short drafts"]
    H -->|"static draft length"| X["Slower than no speculation"]
    H -->|"adaptive draft length"| A["Shrinks speculation toward zero"]
```

*Load decides whether the hardware has spare compute; acceptance decides how much of it speculation can turn into tokens.*

### Other ways it costs

**Low acceptance with long drafts.** In Part 3's table, at α = 0.5, a draft of 8 gives less than a draft of 4. A workload where the draft rarely agrees, such as creative writing with a small general-purpose draft model, pays the drafting cost on every pass and gets little back.

**Memory.** A separate draft model needs its own weights and its own key-value cache for every active request. That memory comes out of the budget for batching, which can lower throughput even when per-request latency improves.

**Time to first token.** Speculation speeds up the decoding phase only. Processing the prompt is already parallel, and a separate draft model must also process the prompt, which adds a little to the time before the first token.

**Uneven latency.** Tokens arrive in bursts: one to γ + 1 per pass. Average speed rises, but the gap between visible updates becomes irregular, which matters for streaming interfaces that pace text to the reader.

### Adaptive speculation

The fix serving systems are converging on is to make the draft length depend on load and acceptance. vLLM's roadmap describes dynamic speculative decoding that shortens drafts when the system is busy, less so when acceptance is high. TurboSpec, from researchers working on vLLM, profiles the system and uses feedback to choose the amount of speculation that maximizes goodput, the rate of tokens actually accepted, and was implemented in vLLM. Its authors' starting observation is exactly this part's: added naively, speculative decoding can degrade serving performance. EAGLE-3 reports a 1.38× throughput gain at batch 64 in SGLang, which shows that a strong enough draft can still pay at moderate batch sizes; the crossover depends on acceptance as much as on load.

### What to measure before and after enabling it

Because the outcome depends on workload and load, speculation is a configuration to measure, not a switch to flip. Four measurements decide it:

1. **Acceptance rate per workload.** Most serving frameworks report accepted and proposed draft tokens. Compute α separately for each kind of traffic, such as chat, code and summarization, because one average hides a workload where the draft is useless.
2. **Tokens per target pass.** This is the realized yield, and comparing it with (1 − α^(γ+1))/(1 − α) shows whether acceptance is uniform or bursty.
3. **Latency percentiles across load levels.** Measure time per output token at the median and the 99th percentile at low, typical and peak request rates. The useful result is the request rate at which speculation stops helping, the crossover in the table above.
4. **Throughput at peak.** Even when per-request latency improves at peak, the draft's memory can shrink the batch, so check that requests served per second has not fallen.

If the crossover falls below typical load, either shorten the draft, enable a dynamic draft length, or turn speculation on only for latency-sensitive traffic served from a lightly loaded pool.

 At low load it cuts latency 1.5–3×; at high load, with a fixed draft length, it made vLLM 1.4–1.8× slower. Make draft length adapt to load and measured acceptance.

## Trade-offs and limitations

- The speedup models here use one fixed acceptance rate per position. Real acceptance varies token by token, and long runs of easy tokens make long drafts more useful than the independent-acceptance formula predicts, while hard passages make them less useful.
- The roofline model ignores key-value cache reads, kernel launch overhead and communication between GPUs, all of which change the crossover point. It shows the shape of the effect, not where a given deployment crosses over; that needs measurement.
- Reported speedups are not comparable across papers. They differ in hardware, batch size (most are at batch 1), temperature, workload and baseline implementation.
- Methods that train heads together with the target, like Medusa-2, change the target model, so the output is no longer exactly the original model's. Lossless speculation requires that the target used for verification is the unmodified model.
- Exactness holds in arithmetic. In practice, batched verification can change floating-point results slightly, so outputs are not always bit-identical to non-speculative decoding even when the distribution is preserved.

## Common misconceptions or mistakes

- **"Speculative decoding trades quality for speed."** With the accept-and-resample rule, the output distribution is the target's own. A weaker draft makes it slower, not worse.
- **"A longer draft is always faster."** Yield is capped at 1/(1 − α), and each extra draft token costs drafting time. At α = 0.5 the best length was 3.
- **"Speculation always helps throughput."** It helps latency when the GPU has spare compute. Under heavy batching it competes with batching for the same compute and can lower both latency and throughput.
- **"Any small model works as a draft."** It must share the target's vocabulary, and its acceptance rate on the actual workload decides whether it helps; measure α before choosing.

## Sources

- Leviathan, Kalman and Matias, "Fast Inference from Transformers via Speculative Decoding" (ICML 2023): https://arxiv.org/abs/2211.17192
- Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (DeepMind, 2023): https://arxiv.org/abs/2302.01318
- Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads" (2024): https://arxiv.org/abs/2401.10774
- Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" (2024): https://arxiv.org/abs/2401.15077
- Li et al., "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test" (2025): https://arxiv.org/abs/2503.01840
- vLLM team, "How Speculative Decoding Boosts vLLM Performance by up to 2.8x" (October 2024): https://blog.vllm.ai/2024/10/17/spec-decode.html
- Liu et al., "TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput": https://arxiv.org/abs/2406.14066
