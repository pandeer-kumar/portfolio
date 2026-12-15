---
title: "Process reward models vs outcome reward models: checking each reasoning step or only the final answer"
hook: "Picking the best of 1,860 solutions, a step-checking verifier solved 78.2% of MATH problems against 72.4% for one that judged only answers. But automatic step labels mark up to half of wrong steps as fine, and best-of-N scoring rewards right answers reached by wrong reasoning."
domain: "Reasoning and test-time compute"
format: paper
tags: [reward-models, process-supervision, verifiers, best-of-n, math-reasoning]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

When a model solves a math problem step by step, there are two things to check: whether the final answer is right, and whether the reasoning that produced it is right. They are not the same. A solution can reach the correct number through an error that happens to cancel out, or through a lucky guess after a broken derivation. A verifier, the model that scores candidate solutions, can be trained to judge either.

An outcome reward model (ORM) is trained to predict whether a solution's final answer is correct. A process reward model (PRM) is trained to judge each step. The difference matters wherever a verifier is used: to pick the best of many sampled solutions, to guide a search through partial solutions, or to provide the reward signal in reinforcement learning.

The core paper is OpenAI's "Let's Verify Step by Step" (Lightman et al., 2023), which collected 800,000 human step labels and found that process supervision beat outcome supervision clearly when selecting among many solutions. DeepMind's earlier comparison (Uesato et al., 2022) found something subtler: on grade-school math, outcome supervision matched process supervision on final answers, but only process signals kept the reasoning correct. Since then, the field has run into the costs. Human step labels are expensive, automatic ones are noisy, and the standard way of evaluating PRMs turns out to reward the wrong thing.

This article goes through what each kind of verifier is, the two foundational comparisons, where step labels come from and how automatic labelling goes wrong, a simulation of best-of-N selection with both kinds of verifier, and why DeepSeek-R1's training abandoned PRMs for reinforcement learning while still finding them useful for reranking.

```mermaid
flowchart LR
    P["Problem"] -->|"sample N solutions"| S["Candidate solutions"]
    S -->|"judge final answer"| O["ORM score"]
    S -->|"judge each step, combine"| R["PRM score"]
    O -->|"pick highest"| A["Selected solution"]
    R -->|"pick highest"| A
    A -->|"check answer"| M1["Answer accuracy"]
    A -->|"check every step"| M2["Sound-reasoning rate"]
```

*Both verifiers rank the same candidates; they differ in what they were trained to notice, and the evaluation must check reasoning, not only answers, to see the difference.*

## Part 1: Two ways to judge a solution

### Outcome reward models

An ORM reads a complete solution and outputs a probability that its final answer is correct. Its training labels are cheap: for problems with known answers, comparing each sampled solution's final answer with the key labels it automatically. In Lightman et al.'s setup, the ORM's prediction at the final token is the solution's score.

The labels have a known flaw, which the paper states: automatic grading by final answer misgrades false positives, solutions that reach the correct answer with incorrect reasoning. An ORM trained on such labels learns that those solutions are good.

### Process reward models

A PRM reads a solution and outputs a judgement after each step. Lightman et al. trained theirs to predict, after the last token of each step, whether that step is correct. To compare whole solutions, the per-step judgements must be combined into one score. Lightman et al. define the PRM score as the probability that every step is correct, computed as the product of the per-step correctness probabilities. Other common choices are the minimum step score, which judges a solution by its weakest step, and the score of the last step.

Their human labellers marked each step positive, negative or neutral: positive meaning correct and reasonable, negative meaning incorrect or unreasonable, and neutral for ambiguity, such as a step that is subtly misleading or a poor suggestion that is technically valid. Labelling stopped at the first incorrect step. The authors note that for a solution without an easy-to-check final answer, determining whether it is correct is the same work as finding its first mistake, so labels up to that point cost about the same as an outcome label would from a human.

```mermaid
flowchart TD
    S["Solution: steps 1 to 6, final answer"] -->|"read whole solution"| O["ORM: one probability, answer correct?"]
    S -->|"read after each step"| P1["PRM: step 1 ok?"]
    P1 -->|"next step"| P2["PRM: step 2 ok?"]
    P2 -->|"through the last step"| P6["PRM: step 6 ok?"]
    P6 -->|"product, minimum or last"| R["PRM solution score"]
```

*An ORM gives one judgement per solution; a PRM gives one per step and needs an aggregation rule to rank whole solutions.*

### What process supervision tells the verifier that outcome supervision does not

The paper's discussion frames the difference as credit assignment. An ORM given a wrong solution learns only that something somewhere went wrong; to generalize, it must work out where. On hard problems, most model-generated solutions contain an error somewhere, so the marginal value of one more negative outcome label is low. Process supervision says how many steps were correct and exactly where the first mistake is.

### Three ways a verifier gets used

- **Reranking.** Sample N complete solutions and keep the one the verifier scores highest, called best-of-N. Both kinds of verifier work here.
- **Search.** Score partial solutions as they are generated and expand the promising ones, as in beam search. Only a PRM can score a partial solution meaningfully, since an ORM is trained on complete ones.
- **Reinforcement learning.** Use the verifier's score as the reward. An ORM gives one reward per solution; a PRM can give dense, per-step rewards.

> **What to remember:** An ORM predicts whether the final answer is right and is trained on automatic answer checks, which count right-for-wrong-reasons solutions as good. A PRM judges each step and combines them, by product, minimum or last step; it can score partial solutions, which makes it usable for search.

## Part 2: The two foundational comparisons

### Uesato et al.: same answers, different reasoning

The DeepMind study compared process- and outcome-based supervision on GSM8K, grade-school word problems with integer answers. It used two metrics. Final-answer error rate counts problems where the answer is wrong. Trace error rate counts, among solutions with the right answer, those that contain at least one incorrect reasoning step, judged by human annotators.

Its first finding is that pure outcome-based supervision produced similar final-answer error rates with less label supervision. If the only goal is the right number on GSM8K, outcome labels suffice. Its second finding is that correct reasoning steps required either process-based supervision or reward models that emulate it. Overall, the best system improved the previous best final-answer error from 16.8% to 12.7% and trace error from 14.0% to 3.4%.

The surprising result concerns what the ORM learned. Although trained only on final-answer correctness, the ORM's predictions agreed more with the human step labels than with its own outcome labels: 85% against 77%, averaged over all steps. The authors suspect it is simpler for the ORM to learn to recognize correct steps than to check the answer by computing it internally. They caution that the effect may be specific to the dataset.

They also measured selective prediction, letting the system abstain on the problems it was least confident about. With an SFT policy and PRM reranking, final-answer error fell from 14.1% to 2.7% when abstaining on 30% of inputs, roughly a fivefold reduction.

### Lightman et al.: process wins on hard problems

The OpenAI study moved to MATH, competition mathematics, where solutions are longer and errors more common. Its large-scale models were fine-tuned from GPT-4. It collected PRM800K: 800,000 step-level labels across 75,000 solutions to 12,000 problems. To have enough training data, it included 4,500 MATH test problems in training and evaluated on the remaining 500.

The headline comparison is best-of-N selection over 1,860 solutions sampled per problem:

| Selection method | Problems solved (best-of-1860) |
|---|---|
| Process-supervised reward model | 78.2% |
| Outcome-supervised reward model | 72.4% |
| Majority voting | 69.6% |

The gap held on fresh questions. On 224 STEM problems from recent AP Calculus, Chemistry and Physics exams and AMC 10/12 competitions, evaluated with 100 samples per problem, the aggregate results were 72.9% for the PRM, 63.8% for the ORM and 61.3% for majority voting.

It also found that active learning, showing labellers the convincing wrong-answer solutions that the current best PRM rated highly, made process supervision 2.6 times more data-efficient.

### The controlled comparison

The authors point out two confounds in their own large-scale result. The PRM's training set was built with active learning, was biased toward wrong-answer solutions and was an order of magnitude smaller than the ORM's, so the two were not trained on comparable data. And final-answer grading gives positive labels to solutions that reach the right answer through wrong reasoning, which could hurt the ORM in a way that may not be fair to attribute to outcome supervision in general.

Human labels were too expensive to ablate these factors, so they used the large PRM as a stand-in labeller for smaller models. For the same sampled solutions, they trained three reward models that differed only in supervision: process labels from the large PRM, outcome labels from the large PRM, and outcome labels from final-answer checking. Judged by best-of-500 selection, process supervision significantly outperformed both forms of outcome supervision at every data scale they tried.

The comparison between the two outcome baselines is instructive too. Outcome labels from the large PRM worked noticeably better than final-answer checking, because the PRM does not reward solutions with correct answers and incorrect reasoning. The authors consider that the more relevant baseline, arguing that MATH over-emphasizes the false-positive problem compared with domains where lucky answers are rarer, and they invite readers to draw their own conclusions.

### Reconciling the two

The two results are consistent once the setting is taken into account. On GSM8K, problems are short, so most solutions with a right answer have right steps, and an ORM that happens to learn step correctness is nearly as good as a PRM at picking answers. On MATH, solutions are long and most contain an error, so an ORM learning from outcomes gets weak, sparse signal, and the PRM's ability to locate errors pays off. Both papers agree that if correct reasoning matters, not only correct answers, process signals are needed.

> **What to remember:** On GSM8K, outcome supervision matched process supervision on final answers, but reasoning stayed correct only with process signals (trace error 14.0% to 3.4%). On MATH, a PRM trained on 800,000 human step labels picked correct solutions from 1,860 candidates 78.2% of the time, against 72.4% for an ORM and 69.6% for majority voting.

## Part 3: Where step labels come from

The obstacle to PRMs is the labels. PRM800K needed human labellers to read and judge every step of 75,000 solutions. Several methods try to produce step labels automatically.

### Monte Carlo estimation: Math-Shepherd

Math-Shepherd (Wang et al.) defines the quality of a step as its potential to lead to the correct final answer. To label a step, a fine-tuned model called the completer continues the solution from that step several times. With hard estimation, the step is labelled good if any continuation reaches the correct answer; with soft estimation, its label is the fraction that do. Their main setup used LLemma-7B as the completer with 8 continuations per step, producing about 170,000 labelled solutions for GSM8K and 270,000 for MATH.

It worked well enough to be used both for reranking and as a reward. Step-by-step PPO with Math-Shepherd improved Mistral-7B from 77.9% to 84.1% on GSM8K and from 28.6% to 33.0% on MATH, and verification with Math-Shepherd raised those to 89.1% and 43.5%.

The paper also reports the method's quality ceiling. Using a strong completer, hard-estimation labels agreed with human judgement 86% of the time with 4 continuations, and accuracy declined as the number of continuations grew, which the authors attribute to false positives.

### Why Monte Carlo labels go wrong

The Qwen team's "Lessons of Developing Process Reward Models in Mathematical Reasoning" (Zhang et al.) explains the mechanism. Monte Carlo estimation relies on a completion model to evaluate the current step, and that model can generate correct answers from incorrect steps or incorrect answers from correct steps. Either way, the label reflects whether the completer recovered, not whether the step was right. In their experiments, Monte Carlo labelling typically produced worse performance and generalization than using a model as a judge or human annotation.

The script's last block measures both error directions. Each simulated solution has six steps with a 12% chance of error per step. A wrong step makes the final answer wrong, except that 15% of the time the answer still comes out right, through errors that cancel or a right guess after a bad step. Hard Monte Carlo labels are computed by continuing from each step with fresh steps.

```text
at a 12% step error rate: 54.6% of answers right, 15.0% of right answers have a wrong step
MC labels with 4 rollouts: 48.2% of steps after an error labelled good, 1.0% of steps on a clean prefix labelled bad
  rollouts= 1: bad steps labelled good 15.0%, good steps labelled bad 25.0%
  rollouts= 4: bad steps labelled good 47.4%, good steps labelled bad  1.0%
  rollouts=16: bad steps labelled good 92.6%, good steps labelled bad  0.0%
```

The two error directions trade off. With one continuation, a quarter of correct steps are labelled bad, because the continuation itself makes a later mistake. With sixteen, almost no correct step is labelled bad, but 92.6% of steps that come after an error are labelled good, because one in sixteen lucky continuations is enough. This reproduces Math-Shepherd's observation that more continuations lead to more false positives, and the Qwen team's point that the label measures recoverability rather than correctness. The number of rollouts does not fix the problem; it only chooses which kind of error dominates.

### Model judges and consensus

The alternative is to ask a strong model to judge each step directly, as a critic. ProcessBench (Zheng et al.), from the same Qwen team, measures how well models can do that. It has 3,400 test cases, mainly competition and Olympiad-level problems, each a step-by-step solution with the location of the earliest error annotated by human experts; a model must find that step or conclude that all steps are correct. Two findings stand out. Existing PRMs typically failed to generalize beyond GSM8K and MATH, underperforming both prompted general models acting as critics and a PRM fine-tuned directly on PRM800K. And among open models, QwQ-32B-Preview's critique ability was competitive with GPT-4o, though behind the reasoning-specialized o1-mini.

The Qwen team's own fix combines the two sources: a consensus filter that keeps a step label only when Monte Carlo estimation and a model judge agree. They report better performance and data efficiency on both best-of-N and step-level error identification, and released the resulting PRMs.

```mermaid
flowchart LR
    S["Step to label"] -->|"continue several times"| MC["Monte Carlo: did any continuation succeed?"]
    S -->|"ask a strong critic"| J["Model judge: is this step correct?"]
    S -->|"expert reads it"| H["Human label"]
    MC -->|"measures recoverability"| F["Consensus filter"]
    J -->|"measures correctness, can err"| F
    F -->|"keep only agreeing labels"| L["Training labels for the PRM"]
    H -->|"most accurate, most expensive"| L
```

*Monte Carlo labels measure whether a continuation recovered, not whether the step was right; combining them with a model judge keeps the labels both sources agree on.*

> **What to remember:** Monte Carlo step labels (Math-Shepherd) are cheap and helped Mistral-7B on GSM8K and MATH, but they measure whether a continuation recovered: more rollouts label more wrong steps as good. Model judges and consensus filtering produce better labels, and ProcessBench shows existing PRMs generalize poorly to harder problems.

## Part 4: Best-of-N, and what it rewards

### A simulation of both verifiers

The script below runs best-of-N selection on 4,000 simulated problems. Each problem has its own step error rate between 2% and 25%, and 64 six-step solutions are sampled per problem. Wrong answers are split: half land on one popular wrong value, the rest spread over eleven others, so majority voting can be misled. Each verifier sees its training signal through noise:

- **ORM, signal 2** and **ORM, signal 1**: score is the answer's correctness times 2 (or 1), plus standard normal noise. The weaker version stands for an ORM that cannot fully check answers it has not computed.
- **PRM**: each step's score is its correctness times 2 plus noise, and the solution's score is the minimum over steps.
- **PRM (MC labels)**: the same, but trained on 4-rollout Monte Carlo labels instead of true step correctness.
- **Majority vote**: the most common answer among the N.

For each selector, the table reports answer accuracy, the share of problems where the chosen solution has the right answer, and the sound rate, the share where it has the right answer and no wrong step.

```python
import numpy as np
rng = np.random.default_rng(0)
K, LUCK, PROBLEMS = 6, 0.15, 4000

def sample(n, e):
    err = rng.random((n, K)) < e                         # which steps are wrong
    flawed = err.any(1)
    right = ~flawed | (rng.random(n) < LUCK)             # right answer, possibly for wrong reasons
    common = rng.random(n) < 0.5                         # half of wrong answers share one popular mistake
    ans = np.where(right, 0, np.where(common, 1, rng.integers(2, 13, n)))
    return err, flawed, right, ans

def mc_labels(err, e, rollouts=4):
    """Math-Shepherd-style hard label: a step is 'good' if any of `rollouts` completions
    from the prefix ending at that step reaches the right answer."""
    n = err.shape[0]
    bad_prefix = np.cumsum(err, 1) > 0
    lab = np.zeros((n, K), bool)
    for s in range(K):
        rest = rng.random((n, rollouts, K - 1 - s)) < e             # fresh steps after s
        ok = ~bad_prefix[:, s, None] & ~rest.any(2)
        ok |= rng.random((n, rollouts)) < LUCK * (bad_prefix[:, s, None] | rest.any(2))
        lab[:, s] = ok.any(1)
    return lab

for _ in range(PROBLEMS):
    e = rng.uniform(0.02, 0.25)
    err, flawed, right, ans = sample(64, e)
    orm = 2.0 * right + rng.standard_normal(64)                          # learned from final answers
    orm_weak = 1.0 * right + rng.standard_normal(64)                     # same, less sure of the answer
    prm = (2.0 * ~err + rng.standard_normal((64, K))).min(1)             # per-step, min over steps
    prm_mc = (2.0 * mc_labels(err, e) + rng.standard_normal((64, K))).min(1)
    # ... pick the argmax of each score among the first N, and the majority answer;
    # count right answers and right answers with no wrong step
```

```text
selector                      N=1             N=4            N=16            N=64
                     answer  sound    answer  sound    answer  sound    answer  sound
ORM, signal 2         54.4%  46.4%     86.7%  71.6%     98.0%  79.8%     99.6%  81.7%
ORM, signal 1         54.4%  46.4%     74.9%  62.2%     86.3%  70.9%     92.5%  75.5%
PRM                   54.4%  46.4%     75.5%  71.8%     88.1%  86.1%     93.0%  91.8%
PRM (MC labels)       54.4%  46.4%     74.2%  69.8%     83.1%  80.0%     85.5%  83.0%
majority vote         54.4%  46.4%     79.2%  66.6%     84.0%  70.5%     87.8%  73.7%
```

### What the numbers say

**The two metrics disagree.** By answer accuracy, the strong ORM is the best selector, at 99.6% with 64 candidates. By sound rate, it is beaten clearly by the PRM, 81.7% against 91.8%. The ORM picks right answers efficiently, and about one in five of those it picks rests on a wrong step, because its training signal cannot tell lucky solutions from sound ones. The PRM gives up some answer accuracy, partly because a noisy minimum over six steps sometimes rejects a sound solution, and in exchange almost every right answer it picks is right for the right reasons.

**How good the ORM is depends on how well it can check answers.** With a weaker signal, the ORM falls behind the PRM on both metrics. The toy cannot say which regime a real ORM is in; Uesato et al.'s finding that their ORM learned to recognize correct steps suggests real ORMs partly behave like PRMs.

**Monte Carlo labels cost the PRM most of its edge.** Trained on 4-rollout labels, the PRM's sound rate at 64 candidates drops from 91.8% to 83.0%, barely above the strong ORM, because the labels call nearly half of the post-error steps good.

**Majority voting is beaten by every verifier at large N**, because the popular wrong answer sometimes outnumbers the right one, the failure that Lightman et al.'s 69.6% baseline reflects.

The simulation is a cartoon: the verifiers' noise levels are chosen, not measured, and real errors are not independent across steps. What it shows reliably is the shape of the disagreement between the two metrics.

### The evaluation trap

That disagreement is the second lesson of the Qwen team's paper. Best-of-N evaluation scores a verifier by whether the selected solution's final answer is correct. Its authors identify three biases this creates for PRMs. Policy models produce responses with correct answers but flawed processes, which best-of-N counts as successes; manual annotation of the Qwen2.5-Math-7B-Instruct policy's correct-answer responses found a substantial share with process errors, more so on harder problems. PRMs that tolerate such responses get inflated best-of-N scores. And in existing PRMs, a significant share of the minimum step scores fall on the final answer step, which the authors read as PRMs optimized for best-of-N shifting from judging the process to judging the outcome, behaving more like ORMs.

```mermaid
flowchart TD
    B["Best-of-N metric: is the answer right?"] -->|"counts lucky solutions as wins"| T["Tolerant verifier scores well"]
    T -->|"developers tune toward the metric"| S["PRM drifts to judging the final step"]
    S -->|"behaves like an ORM"| L["Step-checking ability lost"]
    P["Step-level benchmark, e.g. ProcessBench"] -->|"checks the earliest error"| C["Catches the drift"]
```

*Scoring verifiers only by final answers rewards tolerating flawed reasoning, and tuning against that score pushes PRMs toward outcome judgement; a step-level benchmark exposes it.*

Their recommendation is to complement best-of-N with step-level evaluation, such as ProcessBench, which checks whether a verifier finds the actual first error.

In practice, that means reporting two numbers for any verifier: how often the selected answer is right, and how often its reasoning holds up when a human or a strong critic reads every step. A large gap between them is the warning sign that the verifier is rewarding luck.

> **What to remember:** Judged by answer accuracy, a good ORM can match or beat a PRM at best-of-N; judged by whether the reasoning is sound, the PRM wins clearly. Best-of-N rewards tolerating right-for-wrong-reasons solutions, so PRMs tuned against it drift toward judging outcomes; evaluate them on step-level benchmarks too.

## Part 5: PRMs in training, and when to use which

### Why large-scale RL went outcome-only

DeepSeek-R1's paper lists its attempt to use a PRM as an unsuccessful approach and gives three reasons. It is hard to define a fine-grained step in general reasoning. Determining whether an intermediate step is correct is hard: automated annotation with models may not give satisfactory results, while manual annotation does not scale. And a model-based PRM used as a reward inevitably leads to reward hacking, while retraining the reward model costs resources and complicates training. Its conclusion is specific: a PRM shows a good ability to rerank the top-N responses or assist guided search, but its advantages were limited compared with its computational overhead during large-scale RL in their experiments. R1's reasoning training instead used rule-based outcome rewards.

The three reasons map onto the earlier parts of this article. Step boundaries are fuzzy outside formatted math solutions. Step labels from Monte Carlo estimation are noisy in the ways the simulation showed, and human labels are expensive. And a learned PRM used as a reward is a learned reward model, open to the same exploitation as any other: a policy optimized against it can find step patterns the PRM rates highly without being correct.

### Where PRMs still earn their cost

PRMs remain useful where the policy is not being trained directly against them, or where checking the process is the point.

- **Reranking and search at inference.** Selecting among samples or pruning a search over partial solutions uses the PRM's judgement without the policy adapting to fool it. R1's authors acknowledge this use; Lightman et al.'s 78.2% is a reranking result.
- **Domains where correct reasoning matters for its own sake.** Uesato et al. point to education, where a correct answer with wrong working is a failure. Any setting where the reasoning will be read and relied upon benefits from a verifier that checks it.
- **Problems without a checkable final answer.** For proofs and open-ended derivations there is no answer key, and judging the steps is the only form of verification. Lightman et al. note that labelling such a solution is equivalent to finding its first mistake.
- **Abstention.** Uesato et al.'s fivefold error reduction from abstaining on the least confident 30% relied on PRM reranking.

```mermaid
flowchart TD
    Q["Need a verifier"] -->|"final answer checkable by rule?"| A{"Yes"}
    A -->|"training a policy with RL"| R["Rule-based outcome reward"]
    A -->|"selecting among samples"| B["ORM or PRM reranking; check sound rate"]
    Q -->|"no answer key, e.g. proofs"| P["PRM or step critic"]
    Q -->|"reasoning will be relied on"| P
    P -->|"labels from"| L["Human or model judge, not Monte Carlo alone"]
```

*Use rules where answers can be checked and the policy is being trained; use process verification where reasoning itself must be right or there is nothing else to check.*

> **What to remember:** DeepSeek-R1 dropped PRMs from RL because steps are hard to define, step labels are hard to get right, and a learned reward invites hacking. PRMs remain valuable for reranking and search, for problems without answer keys, and wherever the reasoning itself must be correct.

## Trade-offs and limitations

- **Labels.** Human step labels are accurate and expensive; PRM800K needed 800,000 of them. Monte Carlo labels are cheap and biased toward recoverability. Model-judge labels inherit the judge's blind spots.
- **Step definition.** PRMs need a notion of a step. Formatted math solutions have one; free-form reasoning and long chains of thought do not.
- **Aggregation.** Product, minimum and last-step aggregation rank solutions differently, and a minimum over many noisy step scores rejects some sound solutions by chance.
- **Evaluation.** Best-of-N by final answer rewards verifiers that tolerate flawed reasoning; step-level benchmarks such as ProcessBench are needed alongside it.
- **Use as a reward.** A learned PRM used for RL is a learned reward model, open to exploitation; DeepSeek-R1 found its benefit did not justify its cost at scale.
- **Generalization.** ProcessBench found existing PRMs failed to generalize beyond GSM8K and MATH. Results on one difficulty level do not carry over to harder problems.
- **The simulation is a toy.** Its noise levels are chosen rather than measured and its step errors are independent. It shows how answer accuracy and sound reasoning diverge, not the size of that gap for real verifiers.

## Common misconceptions or mistakes

- **"Process supervision always beats outcome supervision."** On GSM8K, outcome supervision matched it on final-answer error. The advantage appears on hard problems, in reasoning quality, and in search.
- **"A right answer means right reasoning."** Uesato et al.'s trace error measures the gap directly, and the Qwen team found a substantial share of correct-answer responses with process errors, rising with difficulty.
- **"Monte Carlo rollouts give step correctness labels."** They give recoverability labels: whether some continuation reached the answer. More rollouts make wrong steps look right more often.
- **"Best-of-N accuracy measures how good a PRM is."** It measures how often the selected answer is right, which rewards tolerance of lucky solutions and pushes PRMs toward outcome judgement.
- **"An ORM knows nothing about steps."** Uesato et al.'s ORM agreed with step labels 85% of the time, more than with its own outcome labels.
- **"PRMs failed, so they are obsolete."** They failed as a large-scale RL reward in DeepSeek's experiments; for reranking, search, and verifying reasoning without answer keys they remain the main tool.

## Sources

- Lightman et al., "Let's Verify Step by Step" (OpenAI, 2023): https://arxiv.org/abs/2305.20050
- Uesato et al., "Solving math word problems with process- and outcome-based feedback" (DeepMind, 2022): https://arxiv.org/abs/2211.14275
- Wang et al., "Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations" (ACL 2024): https://arxiv.org/abs/2312.08935
- Zhang et al., "The Lessons of Developing Process Reward Models in Mathematical Reasoning" (Qwen Team, 2025): https://arxiv.org/abs/2501.07301
- Zheng et al., "ProcessBench: Identifying Process Errors in Mathematical Reasoning" (ACL 2025): https://arxiv.org/abs/2412.06559
- DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025, v2 2026), unsuccessful attempts section: https://arxiv.org/abs/2501.12948
