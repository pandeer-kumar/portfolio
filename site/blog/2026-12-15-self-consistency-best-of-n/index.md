---
title: "Self-consistency and best-of-n: how much each extra sample buys, and where the curve flattens"
hook: "Majority voting lifted PaLM's GSM8K score by 17.9 points, then flattened; with an automatic checker, 250 samples took one model from 15.9% to 56% on SWE-bench Lite. What decides the curve is how the answer gets picked."
domain: "Reasoning and test-time compute"
format: deep-dive
tags: [test-time-compute, self-consistency, best-of-n, sampling, verifiers]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

The simplest way to spend more compute on a hard question is to ask the model several times and pick one of the answers. If the model is right 40% of the time, ten attempts should surface a right answer often. Two methods turn that idea into a procedure. Self-consistency samples several reasoning paths and takes the majority answer. Best-of-n samples several answers and picks the one a verifier, a reward model or a test suite, scores highest.

Both work, and both have been used to show that inference compute can substitute for model size. But the returns are very different depending on how the answer is picked. With a perfect checker, such as unit tests, the fraction of problems solved keeps rising across thousands of samples. With majority voting or a learned reward model, gains arrive quickly and then stop, and on some questions more samples make the answer worse.

This article explains why, mechanically. It derives what each method can and cannot gain from the probabilities involved, runs a small model of each curve, compares that with published measurements, and ends with how to choose a sample budget and when to spend compute differently.

```mermaid
flowchart LR
    Q["Question"] -->|"sample n times"| S["n candidate answers"]
    S -->|"most common final answer"| V["Self-consistency"]
    S -->|"highest verifier score"| B["Best-of-n"]
    S -->|"any one passes a checker"| C["Coverage, pass at n"]
    V -->|"limited by"| L1["Is the right answer the most common?"]
    B -->|"limited by"| L2["Does the verifier rank correctly?"]
    C -->|"limited by"| L3["Is the right answer ever sampled?"]
```

*The same n samples give three different curves depending on the selection rule; each rule has its own ceiling.*

## Part 1: Three ways to use n samples

The three selection rules answer different questions, so it is worth separating them before looking at curves.

### Self-consistency: vote on the final answer

Self-consistency, from Wang and colleagues at Google (2022), samples several chain-of-thought reasoning paths at a non-zero temperature, extracts each path's final answer, and returns the most frequent answer. The reasoning paths themselves are discarded; only the answers vote. The authors' intuition: a hard problem can usually be reasoned about in several ways that arrive at the same correct answer, while errors tend to scatter across different wrong answers.

It needs nothing besides the model: no verifier, no training. It does need answers that can be compared for equality, such as numbers or multiple-choice letters. Open-ended answers, such as essays or code, have no natural "same answer" to count, which limits self-consistency to tasks with short, canonical answers unless answers are first clustered by meaning.

The original results were large. On GSM8K grade-school math, sampling 40 paths from PaLM-540B and voting lifted accuracy by 17.9 points over greedy chain of thought, from 56.5% to 74.4%. Other benchmarks gained 11.0 points (SVAMP), 12.2 (AQuA), 6.4 (StrategyQA) and 3.9 (ARC-challenge).

### Best-of-n: score each answer, keep the best

Best-of-n, also called rejection sampling, samples *n* complete answers, scores each with a verifier, and returns the highest-scoring one. The verifier can be a learned reward model, a model trained to predict whether a solution is correct, or a language model prompted to grade. Cobbe and colleagues introduced the approach for math in the GSM8K paper (2021): they trained a verifier to judge the correctness of solutions and picked the top-ranked of many candidates, finding that verification improved performance significantly and scaled better with more training data than fine-tuning alone.

Best-of-n works for open-ended outputs, because the verifier scores each answer on its own. Its quality is bounded by the verifier's: it picks what the verifier likes, which is the right answer only as often as the verifier's ranking is right.

### Coverage: is any answer right?

The third quantity is not a selection method but an upper bound on all of them: coverage, the fraction of problems where at least one of the *n* samples is correct. In code generation it is called pass@k. If a perfect checker is available, such as hidden unit tests or a formal proof checker, coverage is the achieved accuracy: run every sample through the checker and keep one that passes. Without one, coverage is the ceiling that voting and verifiers can at best approach.

> **What to remember:** Self-consistency returns the most common final answer, best-of-n returns the answer a verifier scores highest, and coverage counts problems where any sample is right. Coverage is the ceiling; the selection rule decides how much of it is realized.

## Part 2: Coverage and why it keeps growing

Coverage is the easiest curve to reason about, and it shows how much is available to be gained.

### The arithmetic of "at least one"

For a single problem where each sample is right with probability *p*, independently, the chance that at least one of *k* samples is right is

```text
coverage(k) = 1 − (1 − p)^k
```

For *p* = 0.2, five samples give 67%, ten give 89%, twenty give 99%. For *p* = 0.01, a hard problem, ten samples give 10%, a hundred give 63%, a thousand give essentially 100%. Every problem with any non-zero success rate is eventually solved; how many samples that takes is about 1/*p*.

Over a whole benchmark, problems have different success rates, and the coverage curve is the average over them. Easy problems are covered within a few samples, and the remaining growth comes from progressively harder problems, each needing about ten times more samples than the last order of magnitude. That produces a curve that grows roughly linearly in the logarithm of the sample count.

The script below computes it for a benchmark whose per-problem success rates spread from very hard to easy, with a mean of 17%:

```python
# Coverage (pass@k): a problem counts as solved if any of k samples is right.
# Per-problem success rates spread from very hard to easy (Beta(0.3, 1.5), mean 17%).
ps = [random.betavariate(0.3, 1.5) for _ in range(20000)]
print("\nsamples k   coverage (any of k right)   one sample")
for k in (1, 10, 100, 1000, 10000):
    cov = sum(1 - (1 - p) ** k for p in ps) / len(ps)
    print(f"{k:>9}   {cov:>24.1%}   {sum(ps)/len(ps):>10.1%}")
```

```text
samples k   coverage (any of k right)   one sample
        1                      16.6%        16.6%
       10                      49.4%        16.6%
      100                      74.1%        16.6%
     1000                      86.9%        16.6%
    10000                      93.4%        16.6%
```

Each tenfold increase in samples adds a smaller but steady amount: 33 points, then 25, then 13, then 7. The single-sample accuracy never changes; all the gain comes from more chances.

### What was measured

Brown and colleagues ("Large Language Monkeys", 2024) measured coverage across four orders of magnitude of samples, on coding, math and formal proofs. They found the relationship is often log-linear, as the arithmetic predicts, and can be fitted with an exponentiated power law, which they suggest amounts to an inference-time scaling law. Where answers can be checked automatically, coverage is accuracy. On SWE-bench Lite, real GitHub issues checked by the repository's tests, DeepSeek-Coder-V2-Instruct solved 15.9% of issues with one sample and 56% with 250 samples, above the 43% single-sample state of the art at the time.

```mermaid
flowchart TD
    P["Problem with success rate p per sample"] -->|"p around 0.3"| E["Covered within about 3 to 10 samples"]
    P -->|"p around 0.03"| M["Needs about 30 to 100 samples"]
    P -->|"p around 0.003"| H["Needs about 300 to 1,000 samples"]
    P -->|"p equals 0"| N["Never covered, at any budget"]
    E -->|"averaged over a benchmark"| C["Coverage grows with the log of n"]
    M -->|"averaged over a benchmark"| C
    H -->|"averaged over a benchmark"| C
```

*Each extra order of magnitude of samples unlocks the next tier of difficulty; problems the model can never solve cap the curve.*

### Diversity is what samples buy

Every gain in this article depends on samples being different from each other. If every sample were identical, coverage would stay at one sample's accuracy and voting would always agree with itself. Diversity comes from sampling at a non-zero temperature: the self-consistency experiments used a temperature of 0.7 with top-k truncation for PaLM-540B and 0.5 for smaller models, and the authors report results were robust across a range of sampling settings.

The trade-off is that higher temperature also lowers the accuracy of each individual sample, since the model more often takes a less likely and usually worse path. For coverage with a checker, that trade usually favours more diversity: a wild sample that happens to be right is still found. For voting, it favours moderation: too much randomness spreads probability across many wrong answers, and the right answer's lead as the mode shrinks. Varying the prompt, the examples in it, or the model itself is a second source of diversity that does not lower per-sample accuracy as much, and it reduces the correlation between samples that independence assumptions ignore.

Two limits are visible in the arithmetic. Problems where *p* is exactly zero, because the model lacks the knowledge or ability, are never covered. And independence matters: samples from one model at one temperature are correlated, often repeating the same mistake, so real per-problem curves rise more slowly than 1 − (1 − *p*)^*k* suggests. Raising temperature or varying the prompt increases diversity, at some cost to per-sample accuracy.

> **What to remember:** Coverage is 1 − (1 − p)^k per problem, which averages to roughly log-linear growth across a benchmark. With an automatic checker, coverage is accuracy: 250 samples took one model from 15.9% to 56% on SWE-bench Lite.

## Part 3: Majority voting and where it flattens

Self-consistency needs no checker, but it can only realize part of the coverage, and its curve behaves very differently.

### When voting converges to the right answer

Suppose that on one question, each sample gives the right answer with probability 0.45 and spreads the rest over three wrong answers with 0.20, 0.20 and 0.15. The right answer is the single most likely answer, the mode, even though it is a minority. As the number of samples grows, the vote counts approach these probabilities, so the right answer wins with probability approaching 1.

Now suppose the probabilities are 0.30 for the right answer and 0.40 for one particular wrong answer. The wrong answer is the mode. As samples grow, the vote converges, with increasing certainty, on the wrong answer. More samples make the result worse.

That is the whole theory of majority voting: with enough samples, it returns the model's most likely answer. It helps on questions where the right answer is the mode and hurts on questions where a wrong answer is. The script simulates both questions and a task that mixes them, 70% easy and 30% hard:

```python
# How much each extra sample buys: majority voting, coverage, and best-of-n with a verifier.
import math, random
random.seed(11)

def vote_accuracy(probs, n, trials=20000):
    """probs: answer -> probability per sample; answer 'R' is the right one. Ties broken at random."""
    answers, weights = zip(*probs.items())
    right = 0
    for _ in range(trials):
        counts = {}
        for a in random.choices(answers, weights, k=n):
            counts[a] = counts.get(a, 0) + 1
        top = max(counts.values())
        winners = [a for a, c in counts.items() if c == top]
        right += random.choice(winners) == "R"
    return right / trials

easy = {"R": 0.45, "A": 0.20, "B": 0.20, "C": 0.15}       # right answer is the most common one
hard = {"R": 0.30, "A": 0.40, "B": 0.15, "C": 0.15}       # one wrong answer is more common
print("samples   easy question   hard question   task with 70% easy, 30% hard")
for n in (1, 3, 5, 10, 20, 40, 100):
    e, h = vote_accuracy(easy, n, 6000), vote_accuracy(hard, n, 6000)
    print(f"{n:>7}   {e:>13.1%}   {h:>13.1%}   {0.7*e + 0.3*h:>12.1%}")
```

```text
samples   easy question   hard question   task with 70% easy, 30% hard
      1           44.4%           31.3%          40.5%
      3           51.9%           29.5%          45.2%
      5           59.1%           31.4%          50.8%
     10           72.3%           29.8%          59.5%
     20           85.7%           27.2%          68.1%
     40           96.1%           22.1%          73.9%
    100           99.9%           11.2%          73.3%
```

Read the columns. The easy question climbs from 44% to essentially 100%. The hard question falls from 31% to 11%, heading to zero. The mixed task rises fast, peaks around 40 samples at 74%, and then turns down slightly, because the easy questions have nothing left to gain while the hard ones keep losing.

### What was measured

Chen and colleagues ("Are More LLM Calls All You Need?", 2024) found exactly this shape on real tasks: the accuracy of majority voting first increased and then decreased with the number of calls. Their analysis attributes it to the mix of query difficulty: more calls help easy queries and hurt hard ones, and a task with both kinds produces a curve that rises and falls. They show the best number of calls can be estimated from a small number of samples per query.

Brown and colleagues saw the plateau from the other side. On math problems without an automatic checker, majority voting and reward-model selection both stopped improving beyond several hundred samples, even as coverage kept rising. The right answer was present in the samples but not chosen.

### Should votes be weighted?

An obvious refinement is to weight each vote by how confident the model was in that reasoning path, using the probability it assigned to the path. The self-consistency paper tested this on PaLM-540B. Weighting each path by its total probability made results far worse on most tasks, because long paths have tiny total probabilities and short, possibly careless ones dominate. Weighting by the probability normalized for length worked about as well as plain majority voting: 74.1% against 74.4% on GSM8K, and identical or within a fraction of a point on the other tasks.

The lesson is that the model's own probability for a reasoning path carries little information beyond what the vote count already captures. In practice, counting answers already captures most of what the path probabilities would add. Unweighted voting is simpler and was as good, which is why it remains the default.

A verifier is the stronger version of this idea: a separate scorer, trained or prompted to judge correctness, rather than the generating model's own fluency. Part 4 covers how far that goes.

### The ceiling, stated precisely

Majority voting with unlimited samples achieves exactly the fraction of questions on which the model's most likely final answer is right. Call it modal accuracy. Coverage counts questions where the right answer has any probability; modal accuracy counts only those where it has the most. The gap between them is the set of questions the model sometimes gets right but more often gets wrong in one consistent way, and no amount of voting recovers them.

```mermaid
flowchart LR
    Q["Question"] -->|"right answer is the mode"| U["Voting converges to right"]
    Q -->|"a wrong answer is the mode"| D["Voting converges to wrong"]
    Q -->|"right answer never sampled"| Z["Nothing helps"]
    U -->|"gain saturates quickly"| T["Task curve rises then flattens"]
    D -->|"loss grows with n"| T
```

*Voting sharpens the model's existing preference on each question; it adds accuracy only where that preference was already right.*

### Why the first few samples matter most

The easy question's column also shows where voting's value is concentrated. Going from 1 to 10 samples added 28 points; from 10 to 40 added 24; from 40 to 100 added 4. Voting's gains come from converting questions where the right answer is the mode but not a majority into reliable wins, and that conversion is mostly done within a few dozen samples. The original self-consistency paper tested 1, 5, 10, 20 and 40 paths and found accuracy improved consistently up to 40, the largest number it tried; it did not test where its curves stopped rising.

> **What to remember:** With enough samples, majority voting returns the model's most common answer, so it helps where that answer is right and hurts where a wrong answer is more common. Real tasks mix both, so accuracy rises quickly, flattens, and can fall.

## Part 4: Best-of-n and the verifier's limit

Best-of-n can in principle pick a right answer even when it is rare, which voting cannot. Whether it does depends on the verifier.

### A perfect verifier versus a noisy one

The script's last part models answers whose true quality is drawn from a standard normal distribution. A verifier scores each answer as its true quality plus independent noise; best-of-n picks the highest score. With no noise, it picks the truly best answer. It also prints the KL divergence between the best-of-n output distribution and the model's ordinary output, which Gao and colleagues give in closed form as log *n* − (*n* − 1)/*n*: how far, in distribution, selection moves the output from what the model would produce alone.

```python
# Best-of-n with an imperfect verifier: proxy score = true quality + noise.
def best_of_n(n, noise, trials=4000):
    tot = 0.0
    for _ in range(trials):
        cands = [random.gauss(0, 1) for _ in range(n)]
        pick = max(cands, key=lambda q: q + random.gauss(0, noise))
        tot += pick
    return tot / trials
```

```text
    n   KL from base (nats)   true quality: perfect verifier   noisy verifier (noise 1.0)   very noisy (noise 2.0)
    1                  0.00                            -0.00                        -0.01                    -0.01
    4                  0.64                             1.03                         0.73                     0.45
   16                  1.84                             1.77                         1.22                     0.79
   64                  3.17                             2.35                         1.67                     1.05
  256                  4.55                             2.84                         2.00                     1.26
```

Three things are visible. First, even a perfect verifier gives diminishing returns: the expected best of *n* normal draws grows roughly with the square root of log *n*, so going from 64 to 256 samples adds only half a standard deviation. Second, noise scales the whole curve down: with noise equal to the spread of true quality, about 70% of the perfect verifier's gain remains; with twice the noise, about 45%. Third, KL grows like log *n*: best-of-256 moves the output distribution about 4.5 nats from the base model, comparable to what heavy reinforcement learning does.

### When more samples make it worse

In this model, the noisy verifier's choice never gets worse with more samples; it just improves more slowly. That is because the noise is independent of quality. Real verifiers have systematic errors: a reward model that likes confident tone, long answers or a particular wrong method scores those features high regardless of correctness. With more samples, best-of-n finds more extreme examples of whatever the verifier over-rewards.

Gao and colleagues ("Scaling Laws for Reward Model Overoptimization", 2022) measured this with a synthetic setup: a large "gold" reward model stood in for humans and labelled data for a smaller proxy reward model. As best-of-n optimized harder against the proxy, the gold score first rose and then fell, following a functional form whose coefficients scaled smoothly with the proxy reward model's size. Larger proxy models delayed the decline, but did not remove it. This is Goodhart's law in a measurable form: past some point, selecting harder on the proxy selects for the proxy's errors.

```mermaid
sequenceDiagram
    participant M as Model
    participant V as Verifier
    participant T as True quality
    M->>V: n candidates
    V->>V: rank by proxy score
    Note over V: small n: top-ranked is usually genuinely good
    Note over V: large n: top-ranked is often the verifier's blind spot
    V-->>T: chosen answer's true quality rises, then falls
```

*Selection pressure grows with n, and at high pressure it finds whatever the verifier over-rewards rather than what is actually better.*

### Process verifiers and smarter search

A verifier that scores the final answer only can rank a lucky right answer from bad reasoning above a careful one, and it gives no signal until the answer is complete. Process reward models score each reasoning step, which lets a search discard bad partial solutions early and spend samples on promising ones: beam search over steps, or tree search, instead of independent full samples.

Snell and colleagues ("Scaling LLM Test-Time Compute Optimally", 2024) compared such strategies with best-of-n on math. Their central finding is that the best strategy depends on the question's difficulty: easy questions benefit most from revising a single answer, harder ones from broader search against a process verifier. Allocating compute per question by estimated difficulty improved the efficiency of test-time compute by more than 4× over a best-of-n baseline. In a FLOPs-matched comparison, a smaller model using test-time compute this way outperformed a model 14× larger, on questions where the small model already had some non-trivial success rate.

### Which verifier to use

The options differ in how close they come to a checker and in what they cost per sample.

**Execution-based checks** are the best when the task allows them: run the code against tests, substitute the answer back into the equation, check the proof in a proof assistant. They are close to exact and cheap per sample. Their weakness is coverage of the specification: tests that do not exercise a requirement accept answers that violate it, and best-of-n will find those answers.

**Trained outcome or process reward models** score correctness directly and work where nothing can be executed. They need training data with correctness labels, and their errors are systematic, which is the over-optimization risk above.

**A language model prompted as a judge** needs no training and works on anything, but inherits the judge biases of length, style and position, and grades poorly on problems it cannot solve itself. For best-of-n it is the weakest option for correctness and a reasonable one for qualities like tone or clarity.

Combining them is common and sensible: filter with execution where possible, then rank the survivors with a model, so the model's errors only matter among candidates that already pass the hard checks.

> **What to remember:** Even a perfect verifier's gains grow only with about the square root of log n, and noise scales them down. Systematic verifier errors make best-of-n eventually select for the verifier's blind spots. Allocating compute by difficulty beat best-of-n by over 4× in one study.

## Part 5: Choosing a sample budget

The arithmetic and the measurements point to a short decision procedure.

### Match the selection rule to what can be checked

| What is available | Rule | What to expect |
|---|---|---|
| An exact checker: tests, proof checker, simulator | Sample many, return any that passes | Accuracy tracks coverage, roughly log-linear for hundreds to thousands of samples |
| Answers comparable for equality, no checker | Self-consistency | Large gain in the first 5 to 20 samples, flat after a few dozen, possible decline on hard subsets |
| A good learned verifier | Best-of-n | Gains for tens of samples, diminishing, eventually limited by verifier errors |
| A process verifier and a search budget | Step-level search, allocated by difficulty | Better compute efficiency than best-of-n on hard questions |
| None of the above | One careful sample, or a stronger model | Extra samples have nothing to select with |

### Estimate the curve before buying it

The useful quantities can be measured on a few hundred questions before committing a budget:

1. **Per-question success rate.** Sample 20–50 answers per question and count how often each is right. This gives the distribution of *p* that sets the coverage curve.
2. **Modal accuracy.** From the same samples, check how often the most common answer is right. That is self-consistency's ceiling, and the gap to coverage shows how much a verifier could add.
3. **Verifier ranking accuracy.** On questions with mixed right and wrong samples, measure how often the verifier ranks a right answer first. That bounds best-of-n.
4. **The share of questions with a dominant wrong answer.** These are the questions where voting will hurt as the budget grows; if they are a large share, stop voting early or route them differently.

Chen and colleagues show the optimal number of calls for voting can be predicted from such small samples, and the same logic applies to the other rules.

### A worked budget

Suppose a task has 1,000 questions, each sample costs 1,000 output tokens, and voting is the selection rule. A flat budget of 40 samples per question costs 40 million tokens. Now suppose the first five samples agree on at least four answers for 60% of the questions, as is common when most questions are easy for the model. Stopping those at five samples costs 3 million tokens; running the remaining 400 questions to 40 samples costs 16 million. The adaptive budget is under half the flat one, and the accuracy is almost unchanged, because the questions that stopped early were ones where more votes would only have confirmed the answer.

The same arithmetic applies to best-of-n, with the verifier's score spread replacing vote agreement: if the top score is far above the rest after a few samples, more samples rarely change the pick.

### Spend compute where it changes the answer

Every rule above spends the same budget on every question, which wastes most of it: easy questions are settled in a few samples, and questions with *p* = 0 are never settled. Two cheap adaptations recover much of that waste:

- **Early stopping for voting.** Sample in small batches and stop once one answer leads by a margin that more samples are unlikely to overturn. Easy questions stop after a handful; only contested ones use the full budget.
- **Difficulty routing.** Use the first few samples' agreement as a difficulty estimate. High agreement means easy: stop. Scattered answers mean the model is unsure: spend more, or switch to search with a verifier, or escalate to a stronger model.

```mermaid
flowchart TD
    Q["Question"] -->|"sample 5"| A["Agreement among answers"]
    A -->|"4 or 5 agree"| S["Stop, return majority"]
    A -->|"split"| M["Sample more, up to budget"]
    A -->|"all different"| H["Hard: verifier search or stronger model"]
    M -->|"clear leader emerges"| S
    M -->|"still split"| H
```

*Agreement among the first few samples is a free difficulty estimate; it decides whether more samples are likely to change the answer.*

> **What to remember:** With a checker, sample widely; with voting, a few dozen samples capture nearly all the gain; with a learned verifier, expect diminishing returns and eventual over-optimization. Measure per-question success, modal accuracy and verifier ranking first, and spend extra samples only where early answers disagree.

## Trade-offs and limitations

- The simulations assume independent samples. Real samples from one model are correlated, so coverage grows more slowly and votes are less informative than the models predict; diversity has to be bought with temperature or varied prompts, which lowers per-sample accuracy.
- The noisy-verifier model uses noise independent of quality, which cannot produce the decline that systematic verifier errors cause; Gao and colleagues' measurements are the evidence for that decline, not this model.
- Most published self-consistency gains are on math and multiple-choice benchmarks with canonical answers. For open-ended tasks, answers must be clustered by meaning before voting, and the clustering adds its own errors.
- Reported numbers come from specific models and years: PaLM-540B for self-consistency, DeepSeek-Coder-V2 for SWE-bench. Reasoning models trained to think longer before answering capture some of the same gains within one sample, which reduces what extra samples add.
- Compute comparisons in FLOPs ignore latency and serving cost. Sampling 100 answers in parallel can be fast but expensive; long sequential reasoning can be cheap per token but slow.

## Common misconceptions or mistakes

- **"Majority voting can only help."** On questions where one wrong answer is the model's most common output, more votes make it more certain of that wrong answer.
- **"Pass@k is accuracy."** It is accuracy only when a checker can identify the right sample. Without one, it is the ceiling, and voting or a verifier recovers only part of it.
- **"More samples with a reward model keep improving results."** Gains slow with roughly the square root of log n even for a perfect verifier, and with a real reward model they eventually reverse as selection finds its blind spots.
- **"Test-time compute means sampling more."** Revision, step-level search and routing by difficulty used the same compute more efficiently than best-of-n in published comparisons.

## Sources

- Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models" (ICLR 2023): https://arxiv.org/abs/2203.11171
- Cobbe et al., "Training Verifiers to Solve Math Word Problems" (2021): https://arxiv.org/abs/2110.14168
- Brown et al., "Large Language Monkeys: Scaling Inference Compute with Repeated Sampling" (2024): https://arxiv.org/abs/2407.21787
- Chen et al., "Are More LLM Calls All You Need? Towards Scaling Laws of Compound Inference Systems" (2024): https://arxiv.org/abs/2403.02419
- Gao, Schulman and Hilton, "Scaling Laws for Reward Model Overoptimization" (2022): https://arxiv.org/abs/2210.10760
- Snell et al., "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters" (2024): https://arxiv.org/abs/2408.03314
