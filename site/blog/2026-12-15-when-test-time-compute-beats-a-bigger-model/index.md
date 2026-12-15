---
title: "When test-time compute beats a bigger model: the compute-optimal inference results and their caveats"
hook: "Spending more compute at inference, by sampling many answers, searching with a verifier or letting the model revise, can beat a model 14 times larger at equal FLOPs. It does so on easy and medium questions, when inference volume is low and the verifier is good, and loses on the hardest questions."
domain: "Reasoning and test-time compute"
format: paper
tags: [test-time-compute, inference-scaling, verifiers, reasoning, best-of-n]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

For most of the history of language models, the way to get a better answer was a better model: more parameters, more training data, more pretraining compute. Inference was a single forward pass per token, and its cost was a consequence of the model size, not a lever. Around 2024 that changed. Several papers showed that spending more compute at inference, by sampling many candidate answers and choosing among them, by searching over reasoning steps with a verifier, or by letting the model revise its answer, could improve accuracy substantially, and in some settings more efficiently than using a bigger model.

The central paper for the question in this article's title is "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters" by Snell, Lee, Xu and Kumar (2024). Its headline result is that, in a FLOPs-matched comparison, test-time compute can let a smaller model outperform one about 14 times larger. The conditions attached to that result are as important as the result: it holds on problems where the small model already has a non-trivial success rate, when the volume of inference is small relative to pretraining, and with strategies chosen per question by difficulty. On the hardest questions, a bigger model wins.

This article explains how test-time compute is spent, walks through Snell et al.'s experiments and their FLOPs exchange rule, reproduces the shape of the result in a small simulation, and covers the caveats from other work: verifiers that accept wrong answers, majority voting that cannot find rare correct answers, and the difference between research settings and production inference volumes.

```mermaid
flowchart LR
    Q["Question"] -->|"sample N answers"| P["Parallel: best-of-N, voting"]
    Q -->|"revise previous answer"| S["Sequential: revisions, longer reasoning"]
    Q -->|"step-by-step with verifier"| T["Search: beam search over a PRM"]
    P -->|"select"| A["Final answer"]
    S -->|"select"| A
    T -->|"select"| A
    V["Verifier or reward model"] -->|"scores candidates"| A
```

*The three main ways to spend test-time compute, all of which depend on some way to choose among candidates.*

## Part 1: Ways to spend compute at inference

### Parallel sampling

The simplest strategy is to generate many independent answers and pick one. Majority voting, also called self-consistency, picks the most common final answer and needs no extra model. Best-of-N uses a verifier or reward model to score each candidate and picks the highest. Cobbe et al. (2021), who introduced the GSM8K maths benchmark, showed the second approach early: they trained verifiers to judge the correctness of model completions, generated many candidate solutions at test time, and selected the one ranked highest, which significantly improved performance and scaled better with data than fine-tuning alone.

### Coverage grows with samples

Brown et al. (2024), in "Large Language Monkeys", measured how far repeated sampling can go. Across tasks and models, coverage, the fraction of problems solved by at least one sample, grew with the number of samples over four orders of magnitude, often log-linearly. Where answers can be automatically verified, as in coding with unit tests or formal proofs, coverage translates directly into accuracy. On SWE-bench Lite, DeepSeek-Coder-V2-Instruct went from 15.9% of issues solved with one sample to 56% with 250 samples, beating the single-sample state of the art of 43% at the time. Where no automatic verifier exists, they found that majority voting and reward models plateaued beyond several hundred samples and failed to scale with the sample budget.

### Search with a process verifier

A process reward model (PRM) scores each intermediate step of a solution rather than only the final answer. With one, test-time compute can be spent on search: generate several candidate next steps, keep the ones the PRM scores highest, and continue, as in beam search. Snell et al. tested best-of-N weighted by a PRM, beam search over steps, and lookahead search, which rolls out a few steps ahead to estimate each step's value more accurately.

### Sequential revision and longer reasoning

The other axis is sequential: instead of independent samples, the model revises its own previous attempt, conditioning on what it got wrong. Snell et al. fine-tuned a revision model that takes earlier attempts in context and produces an improved one, and compared spending compute on longer chains of revisions against parallel samples. Reasoning models trained to produce long chains of thought spend test-time compute sequentially within a single answer. The s1 paper (Muennighoff et al., 2025) showed a simple way to control that: its budget forcing either ends the model's thinking early or extends it by appending "Wait" when the model tries to stop, which can lead it to double-check and fix its reasoning. Extending thinking this way raised s1-32B's AIME 2024 score from 50% to 57%.

```mermaid
flowchart TD
    B["Fixed test-time budget"] -->|"many independent samples"| PA["Parallel"]
    B -->|"one chain, revised repeatedly"| SE["Sequential"]
    PA -->|"needs selection"| SEL["Voting or verifier"]
    SE -->|"needs the model to recognize errors"| REV["Self-correction"]
    PA -->|"broad exploration"| E1["Good for hard questions"]
    SE -->|"local refinement"| E2["Good for easier questions"]
```

*Parallel sampling explores widely; sequential revision refines locally. Snell et al. found the best mix depends on question difficulty.*

> **What to remember:** Test-time compute is spent in parallel (many samples, then voting or a verifier), in search (stepwise beam search against a process reward model) or sequentially (revisions, longer reasoning). Coverage grows log-linearly with samples, and with an automatic verifier, as for code, it turns into accuracy: 15.9% to 56% on SWE-bench Lite.

## Part 2: Snell et al.'s setup and compute-optimal scaling

### The question

Snell et al. asked how much a model can improve on a challenging prompt if it is allowed a fixed but non-trivial amount of inference-time compute, and how that compares with spending the same compute on a larger model. They studied two mechanisms: searching against dense, process-based verifier reward models, and updating the model's distribution over a response adaptively at test time, through revisions. Experiments used PaLM 2 models fine-tuned for the purpose on the MATH benchmark.

### Difficulty determines the best strategy

Their key empirical finding was that the effectiveness of each way of spending test-time compute depends critically on how hard the prompt is. They binned questions into five difficulty levels, based on the base model's success rate over 2,048 samples per question. Easier questions benefited from purely sequential compute, chains of revisions: the model's first attempt is often nearly right, and refining it locally helps. Harder questions often did best with some ratio of sequential to parallel compute, since exploring different approaches starts to matter as well as refining one. For search, beam search against a PRM was more effective on harder questions and at lower budgets, consistently beating best-of-N on medium-difficulty questions, while on the easiest questions it showed signs of over-optimizing the verifier at higher budgets, where best-of-N did not.

### Compute-optimal scaling

This motivates a compute-optimal strategy: for each question, estimate its difficulty, then choose the way of spending the budget that works best for that difficulty level. In practice the true difficulty is unknown, so they also tested a model-predicted difficulty, estimated from a learned verifier's scores rather than ground-truth correctness. Selecting the best strategy per difficulty bin improved the efficiency of test-time compute by more than four times over a best-of-N baseline: with revisions, the compute-optimal strategy outperformed parallel best-of-N using up to four times less test-time compute, and with PRM search it nearly did so.

> **What to remember:** Snell et al. used PaLM 2 models on MATH, binned questions into five difficulty levels, and found the best way to spend test-time compute depends on difficulty: purely sequential revisions for easier questions, a mix of sequential and parallel for harder ones. Choosing per difficulty beat best-of-N with up to four times less compute.

## Part 3: The FLOPs-matched comparison

### Exchanging pretraining and inference compute

The headline comparison asks: given a model pretrained with X FLOPs that will serve Y FLOPs of inference, if the total budget grows by a factor M, should the extra go to a bigger model or to more test-time compute? Snell et al. use the standard approximations: pretraining costs about 6 N D_pretrain FLOPs and inference about 2 N D_inference, with N parameters and D tokens. Making the model M times larger multiplies both pretraining and inference FLOPs by M. To match that total with the small model, its inference compute can be multiplied by M + 3 (D_pretrain / D_inference)(M − 1).

The ratio R = D_inference / D_pretrain, total inference tokens over pretraining tokens, therefore decides how much test-time compute the small model gets. When R is small, the small model's saved pretraining FLOPs can fund a lot of extra inference. When R is large, as in a heavily used production model, the saving is spread thin over many queries.

The comparison was against a model with about 14 times more parameters, at three values of R: 0.16, 0.79 and 22. Plugging those into the exchange rule:

```text
R =  0.16: small model may draw  257.8 samples per question
R =  0.79: small model may draw   63.4 samples per question
R =    22: small model may draw   15.8 samples per question
```

At R = 22, the small model gets only about 16 times its normal inference compute, barely more than the 14 times the larger model uses anyway.

### What they found

The paper's figure plots the larger model's single greedy answer against the small model's compute-optimal test-time scaling, per difficulty bin and per R. Their summary: on easy questions or with low inference load, R much less than 1, test-time compute can generally outperform scaling model parameters. On harder questions or with high inference load, R much greater than 1, pretraining is the more effective way to improve. On the most challenging questions, they saw very little benefit from scaling test-time compute at all, and concluded that test-time and pretraining compute are not one-to-one exchangeable.

The abstract compresses this to: on problems where a smaller base model attains somewhat non-trivial success rates, test-time compute can be used to outperform a 14 times larger model. Both qualifications in that sentence, non-trivial success rates and FLOPs-matched at a given R, carry the result.

```mermaid
flowchart TD
    X["Extra FLOPs budget"] -->|"option 1"| BIG["14x larger model, one answer"]
    X -->|"option 2"| TTC["Small model, many samples or revisions"]
    R1["R much less than 1: little inference"] -->|"lots of samples affordable"| TTC
    R2["R much greater than 1: heavy inference"] -->|"few samples affordable"| BIG
    E["Easy and medium questions"] -->|"small model has some success"| TTC
    H["Hardest questions"] -->|"small model rarely right"| BIG
```

*Snell et al.'s conclusion: test-time compute wins at low inference load on questions the small model can sometimes solve; a bigger model wins at high load and on the hardest questions.*

> **What to remember:** Matching FLOPs, a small model can spend M + 3(M − 1)/R times its normal inference compute instead of being 14 times larger: about 258 samples at R = 0.16 but only 16 at R = 22. Test-time compute beat the bigger model on easy questions at low R; on hard questions and at high R, the bigger model won.

## Part 4: Reproducing the shape in a simulation

### Setup

The script below is not a reproduction of Snell et al.'s numbers; it uses assumed success rates for a small and a 14-times-larger model across five difficulty bins, then gives the small model the FLOPs-matched number of samples for each R. Three selection methods are compared: best-of-N with a perfect verifier, best-of-N with a verifier that accepts 5% of wrong answers, and majority voting with no verifier, where wrong answers are spread over five distinct values.

### With a perfect verifier

```text
verifier false-positive rate 0%  (columns: small model at the FLOPs-matched sample count)
     bin  small x1  large x1  R=22, N=16  R=0.79, N=63  R=0.16, N=258
 easiest      0.80      0.92        1.00          1.00           1.00
    easy      0.50      0.75        1.00          1.00           1.00
  medium      0.25      0.55        0.99          1.00           1.00
    hard      0.08      0.30        0.74          0.99           1.00
 hardest      0.01      0.10        0.14          0.48           0.92
```

With a perfect verifier, best-of-N equals coverage: the chance at least one sample is right. The small model wins everywhere except the hardest bin at R = 22, where 16 samples at 1% each give only 14%. This is the Large Language Monkeys regime, with code and unit tests that do not lie: as long as the small model can sometimes solve a problem and enough samples are affordable, sampling finds the solution.

### With a slightly imperfect verifier

```text
verifier false-positive rate 5%  (columns: small model at the FLOPs-matched sample count)
     bin  small x1  large x1  R=22, N=16  R=0.79, N=63  R=0.16, N=258
 easiest      0.80      0.92        0.99          0.99           0.99
    easy      0.50      0.75        0.95          0.95           0.95
  medium      0.25      0.55        0.86          0.87           0.87
    hard      0.08      0.30        0.56          0.65           0.63
 hardest      0.01      0.10        0.10          0.17           0.17
```

A verifier that wrongly accepts 5% of wrong answers changes the picture. More samples stop helping: in the hard bin, accuracy is 0.65 at 63 samples and 0.63 at 258. The ceiling is set by the ratio of correct answers to wrongly accepted ones, p / (p + (1 − p) × 0.05), which for the hardest bin is about 0.17 no matter how many samples are drawn. The small model still beats the large one in this toy, but the margin on hard questions has shrunk sharply.

### Without a verifier

```text
majority voting, no verifier (wrong answers spread over 5 values)
     bin  small x1  large x1  R=22, N=16  R=0.79, N=63  R=0.16, N=258
 easiest      0.80      0.92        1.00          1.00           1.00
    easy      0.50      0.75        0.95          1.00           1.00
  medium      0.25      0.55        0.44          0.73           0.98
    hard      0.08      0.30        0.02          0.00           0.00
 hardest      0.01      0.10        0.00          0.00           0.00
```

Majority voting reproduces Snell et al.'s qualitative finding most clearly. On easy questions, voting amplifies the correct answer to near certainty. On hard and hardest questions, where the correct answer is less common than at least one wrong answer, voting converges confidently on the wrong answer, and more samples make it more confident. The larger model, answering once, wins outright. Test-time compute through voting can only amplify what the model already gets right more often than any particular wrong answer.

```mermaid
flowchart LR
    S["Small model samples"] -->|"perfect verifier"| C["Accuracy = coverage, rises with N"]
    S -->|"verifier with false positives"| CAP["Ceiling: p / (p + (1-p) x FPR)"]
    S -->|"majority vote"| MV["Amplifies the most common answer"]
    MV -->|"correct answer most common"| W["Near certainty"]
    MV -->|"a wrong answer more common"| L["Confidently wrong"]
```

*The selection method sets what extra samples can achieve: coverage with a perfect verifier, a ceiling with an imperfect one, amplification of the plurality with voting.*

> **What to remember:** In the simulation, a perfect verifier lets the small model win almost everywhere; a 5% false-positive verifier caps accuracy at p / (p + 0.05(1 − p)), so extra samples stop helping; majority voting drives hard questions to confident wrong answers. Assumed success rates, but the same shape as Snell et al.'s finding that hard questions need a bigger model.

## Part 5: The caveats

### Imperfect verifiers impose a ceiling

Stroebl, Kapoor and Narayanan (2024) made the verifier ceiling precise. When a verifier has a non-zero false-positive rate, resampling cannot reduce that rate, so it imposes an upper bound on accuracy regardless of compute budget. On HumanEval and MBPP, whose unit tests have limited coverage, they found a strong correlation between a model's single-sample accuracy and its false-positive rate: weaker models produce more wrong solutions that pass the tests. Their conclusion was that no amount of inference scaling lets weaker models match the single-sample accuracy of a sufficiently strong model. Accounting for the cost of false positives, the optimal number of samples was often fewer than 10, bending inference scaling curves downward. They also noted that false positives may have other undesirable qualities, such as poor adherence to coding style.

This caveat applies directly to Snell et al.'s setting, since their search used a learned PRM, an imperfect verifier. Their observation that beam search could over-optimize the verifier on easy questions at high budgets is the same phenomenon: search finds candidates the verifier likes for the wrong reasons.

### Majority voting and reward models plateau

Brown et al.'s observation that majority voting and reward models plateau beyond several hundred samples is the practical form of the same limit. Coverage keeps growing, but the selection method cannot find the correct needle among more and more hay. The gap between coverage and selected accuracy is the value a better verifier would unlock.

### The R ratio in production

The exchange rule's dependence on R matters for anyone running a model at scale. A model served to many users generates far more inference tokens over its lifetime than it was pretrained on, which is R much greater than 1, the regime where Snell et al. found pretraining more effective. Their favourable regime, R much less than 1, matches settings like generating training data or self-improvement loops, where a model runs on a limited set of problems. A product team choosing between a small model with heavy sampling and a larger model for high-volume traffic is usually in the high-R regime.

The analysis also takes the model sizes as given. If the larger model already exists and its pretraining cost is sunk, the relevant comparison is inference cost alone, which changes the trade-off again: then the question is simply whether N samples from the small model cost less than one answer from the large one and do better.

### Difficulty must be estimated

Compute-optimal scaling needs a difficulty estimate before answering. Snell et al.'s model-predicted difficulty used a verifier's average score over 2,048 samples per question, an expensive estimate. Their experiments did not account for this cost, for simplicity, and they describe balancing the compute spent assessing difficulty against the compute spent answering as a crucial avenue for future work. A practical system needs a cheap predictor, and errors in it lead to spending budget in the wrong way.

### Narrow domains

The strongest results come from maths and code, where answers can be checked or at least compared. For open-ended tasks, such as writing, advice or analysis, there is no final answer to vote on and verifiers are judgement calls by other models. Test-time compute helps there too, through reasoning and revision, but the clean scaling curves of the maths results should not be assumed to carry over.

### Other studies agree on the shape

Wu et al. (2024) studied inference scaling laws across model sizes and strategies, including greedy search, majority voting, best-of-N, weighted voting and tree search. They found that scaling inference compute with suitable strategies can be more computationally efficient than scaling parameters, and that smaller models with advanced inference algorithms offer Pareto-optimal cost-performance trade-offs: Llemma-7B with their tree search consistently outperformed Llemma-34B on MATH across all tested inference strategies. This is consistent with Snell et al.'s favourable regime, again on maths with a verifier-based search.

```mermaid
flowchart TD
    C["Test-time compute result"] -->|"verifier false positives"| V["Accuracy ceiling"]
    C -->|"no verifier"| P["Voting plateaus or amplifies errors"]
    C -->|"high inference volume, R much greater than 1"| R["Bigger model more efficient"]
    C -->|"difficulty must be estimated"| D["Estimation cost and errors"]
    C -->|"open-ended tasks"| O["No clean answer to select"]
```

*The conditions under which test-time compute's advantage over a bigger model weakens or reverses.*

> **What to remember:** Imperfect verifiers cap accuracy whatever the budget, and on HumanEval and MBPP weaker models produce more false positives; optimal sample counts were often under 10. Production serving is usually high-R, where bigger models win. Difficulty prediction costs compute, and maths results do not transfer automatically to open-ended tasks.

## Part 6: Practical guidance

### When to spend compute at inference

Test-time compute is most likely to beat a bigger model when:

- **A reliable verifier exists.** Unit tests with good coverage, a proof checker, a database state to compare, an answer that can be checked. The more reliable the verifier, the further sampling can go.
- **The small model sometimes succeeds.** Sampling amplifies existing ability; it does not create it. Questions the small model essentially never solves need a stronger model.
- **Inference volume is low relative to the model's size.** Batch jobs, data generation, offline evaluation, or rare high-value queries, rather than high-traffic serving.
- **Difficulty can be estimated cheaply.** A router that sends easy queries to a single sample and hard ones to more compute, or to a bigger model, uses budget where it pays.

### Combining both

The two options are not exclusive. A common pattern is a cascade: answer with a small model, check the answer with a verifier or a confidence signal, and escalate to more samples or to a larger model only when the check fails. Reasoning models fold sequential test-time compute into a single generation and can be given larger thinking budgets for harder questions, as s1's budget forcing does. The useful question is less "test-time compute or a bigger model?" than "for which queries is each worth its cost?"

### Measure on your own distribution

The crossover between the options depends on the difficulty distribution of your queries, the quality of your verifier, and your inference volume, none of which the papers can know. Measure single-sample accuracy for both models on a sample of real queries, estimate the verifier's false-positive rate, and compute the cost per correct answer for each option at your volume. The table from Part 4 is a template for that comparison.

> **What to remember:** Prefer test-time compute when you have a reliable verifier, the small model sometimes succeeds, and volume is low; route by estimated difficulty and escalate to a bigger model when checks fail. Measure cost per correct answer on your own queries, verifier and volume.

## Part 7: Cost per correct answer

### A different accounting

The FLOPs-matched comparison counts pretraining. A team choosing between two models that already exist pays only for inference, so a simpler question applies: what does each correct answer cost? The script below takes the same assumed success rates, prices a large-model answer at 14 units and a small-model sample at 1, adds an assumed 0.2 units per sample for running the verifier, and uses the 5% false-positive verifier from Part 4. Each cell is cost divided by accuracy:

```text
     bin    large x1     small N=1     small N=4    small N=16    small N=64
 easiest        15.2           1.2           4.9          19.4          77.8
    easy        18.7           2.0           5.3          20.1          80.5
  medium        25.5           4.0           7.4          22.1          89.0
    hard        46.7          12.5          17.6          33.8         121.0
 hardest       140.0         100.0         115.0         174.1         467.6
```

### Reading it

Measured by cost per correct answer, a single small-model sample is cheapest in every bin, because it is 14 times cheaper and, in these assumptions, never 14 times less accurate. Extra samples raise accuracy but cost more per correct answer once N passes a handful, which echoes Stroebl et al.'s finding that the optimal number of samples is often under 10.

Cost per correct answer is the right metric only when wrong answers are cheap, for example when a downstream check catches them and the query can be retried or escalated. When each wrong answer is costly, such as a wrong action taken by an agent or a wrong figure in a report, the relevant comparison is accuracy at an acceptable cost, and there the large model or the small model with sampling may win depending on the bin. In the hardest bin, the small model at N = 64 reaches only 0.17 accuracy at 467.6 units per correct answer, while the large model reaches 0.10 for 140 units; neither is good, and that is a signal to find a stronger model, not to sample more.

### Latency is a separate budget

None of these tables measure time. Parallel samples can run concurrently, so best-of-16 need not take sixteen times as long as one answer, though it occupies sixteen times the serving capacity. Sequential revisions and longer reasoning chains do add wall-clock time, and for interactive use a response that arrives in twenty seconds instead of two may be unacceptable whatever its accuracy. Latency limits should be set first, and the compute trade-off made within them.

### Cascades in this accounting

The table also shows why cascades are attractive. Answer every query with one small-model sample; check it; escalate only failures to more samples or to the large model. Easy queries, the majority in many workloads, are then answered at close to the cheapest cost, and the expensive options are spent only where they change the outcome. The value of the cascade depends on how well the check identifies failures, which brings the argument back to the verifier: almost every way of turning compute into accuracy at inference depends on having a reliable way to tell a right answer from a wrong one.

> **What to remember:** With pretraining already paid, cost per correct answer favours a single small-model sample in every bin of the toy; extra samples pay only when wrong answers are costly. Cascades, cheap first answer plus escalation on failed checks, capture most of the benefit, and their value depends on the verifier.

## Trade-offs and limitations

- **Results are concentrated in maths and code.** Snell et al. used MATH; Brown et al. and Stroebl et al. lean on code with tests. Open-ended tasks lack clean verifiers.
- **FLOPs matching is one accounting.** It ignores latency, memory and the fact that a larger model's pretraining may already be paid for; with sunk pretraining cost, the comparison is inference cost alone.
- **Latency grows with test-time compute.** Many samples can be parallel, but sequential revisions and long reasoning add wall-clock time per answer.
- **Verifiers are themselves models.** Learned PRMs and reward models can be over-optimized by search, and their false positives cap accuracy.
- **Difficulty estimation was costly.** Snell et al.'s estimate used thousands of samples per question and was not counted in the budget.
- **The simulation is illustrative.** Its success rates are assumed and its verifier and voting models are simple; it reproduces the shape of the published findings, not their numbers.

## Common misconceptions or mistakes

- **"Test-time compute always beats a bigger model."** Snell et al. found it wins on easier questions and at low inference load; on the hardest questions and at high load, the bigger model won.
- **"More samples always help."** With an imperfect verifier, accuracy hits a ceiling; with majority voting, more samples can lock in a wrong answer.
- **"Coverage is accuracy."** Coverage counts problems solved by any sample; without a perfect way to pick that sample, accuracy is lower and plateaus.
- **"The 14× result applies to production serving."** Production is usually high-R, where the FLOPs exchange gives the small model little extra inference budget.
- **"A small model with enough sampling can match any larger model."** Stroebl et al. show weaker models' higher false-positive rates prevent this when verifiers are imperfect.
- **"Compute-optimal scaling is free to implement."** It needs a difficulty estimate, which itself costs compute and can be wrong.

## Sources

- Snell, Lee, Xu and Kumar, "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters" (2024): https://arxiv.org/abs/2408.03314
- Brown et al., "Large Language Monkeys: Scaling Inference Compute with Repeated Sampling" (2024): https://arxiv.org/abs/2407.21787
- Wu et al., "Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models" (2024): https://arxiv.org/abs/2408.00724
- Stroebl, Kapoor and Narayanan, "The Limits of Inference Scaling Through Resampling" (2024): https://arxiv.org/abs/2411.17501
- Cobbe et al., "Training Verifiers to Solve Math Word Problems" (2021): https://arxiv.org/abs/2110.14168
- Muennighoff et al., "s1: Simple test-time scaling" (2025): https://arxiv.org/abs/2501.19393
