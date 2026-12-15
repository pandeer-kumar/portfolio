---
title: "LLM-as-judge biases: position, length and self-preference, and how to correct for them"
hook: "Swap the order of two answers and a 2023 Claude judge changed its verdict three times out of four; length control lifted AlpacaEval's agreement with human rankings from 0.94 to 0.98."
domain: "Evaluation and benchmarks"
format: deep-dive
tags: [evaluation, llm-as-judge, bias, benchmarks, alpacaeval]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

Using a strong language model to grade other models' answers has become the default way to evaluate open-ended output. It is cheap, fast and, on average, agrees with people about as often as people agree with each other: GPT-4 reached over 80% agreement with human preferences in the MT-Bench study, the same level humans reached among themselves. Model leaderboards, prompt experiments and reward signals for training all rest on judges like this.

The average hides systematic errors. A judge may prefer whichever answer it reads first, prefer the longer answer regardless of content, prefer answers that sound like its own writing, and grade a wrong solution as correct because it was confidently presented. Each of these errors pushes evaluations in a consistent direction, so they do not average out over many examples. They add up, and they can be exploited: a model that writes longer answers climbs a length-biased leaderboard without getting better.

This article goes through the main biases one at a time: how each was measured, how large it was, and which correction removes it. It includes a small simulation of a biased judge that shows how much each correction recovers, and ends with a checklist for building a judge-based evaluation that can be trusted.

```mermaid
flowchart LR
    Q["Question"] -->|"two answers"| J["Judge model"]
    J -->|"verdict"| V["Win, tie or loss"]
    P["Which answer came first"] -->|"position bias"| J
    L["Which answer is longer"] -->|"length bias"| J
    S["Which answer sounds like the judge"] -->|"self-preference"| J
```

*A judge's verdict should depend only on the answers' quality; each bias is a channel through which something else leaks into it.*

## Part 1: How judges are used, and what agreement means

Before looking at errors, it helps to pin down the setups, because each bias shows up differently in each.

### Three ways to ask a judge

The MT-Bench paper by Zheng and colleagues (2023) describes three setups that remain standard:

- **Pairwise comparison.** The judge sees a question and two answers and says which is better, or that they tie. Chatbot Arena's automated counterparts and AlpacaEval work this way.
- **Single-answer grading.** The judge sees one answer and gives it a score, such as 1 to 10. MT-Bench's main score works this way.
- **Reference-guided grading.** The judge also sees a reference answer, which helps on questions with a right answer, such as math.

Pairwise comparison makes position bias possible, because there is a first and a second answer. Single-answer grading avoids that, but scores drift: a judge's "7" is not stable across prompts, and small prompt changes move the whole scale. Both setups are vulnerable to length bias and self-preference.

### What "80% agreement" means

The headline number needs care. On MT-Bench, with ties excluded, GPT-4 pairwise judgments agreed with expert human judgments 85% of the time, and two humans agreed with each other 81% of the time. With ties included, agreement drops to 66% for GPT-4 against humans and 63% between humans, because three-way agreement is harder. So "as good as a human" means a judge disagrees with any given person about as often as another person would.

That standard is reasonable for ranking models, where errors on individual items average out, provided the errors are random. Biases are the errors that are not random. A judge with 85% agreement whose 15% of disagreements all favour longer answers will rank a verbose model above a concise one of equal quality every time.

### Where a biased judge does damage

The same bias costs different things depending on where the judge sits.

**Leaderboards and model selection.** A judge ranks models by comparing them with a baseline on a fixed question set. A bias shifts every model's score by an amount that depends on its style, so models with the favoured style move up. Teams choosing a model from such a ranking pick the style, not necessarily the quality.

**Prompt and system experiments.** Teams compare a new prompt with an old one by having a judge pick the better output on a sample of real traffic. If the new prompt makes answers longer, a length-biased judge reports an improvement that users may not see, or may dislike. This is the most common use and the one where biases most often go unnoticed, because nobody checks the judge's verdicts against people.

**Training signals.** In reinforcement learning from AI feedback, a judge's preferences become the reward. Any bias in the judge becomes something the trained model is optimized to exploit: if the judge prefers longer answers, training produces a longer-winded model, and the next evaluation with the same judge reports that it improved. Biases here do not just mislead a measurement; they change the model.

The common thread is that the judge is trusted because it is usually right, and its systematic errors are invisible in any single verdict. They only appear when someone measures them deliberately, which is what the rest of this article is about.

> **What to remember:** Judges compare two answers, score one, or grade against a reference. Over 80% agreement with humans means a judge disagrees about as often as people do; the problem is that its disagreements lean in consistent directions.

## Part 2: Position bias

Position bias is the easiest to measure and the easiest to fix, and it is large in older and smaller judges.

### How it was measured

The test is simple: ask the judge to compare answers A and B, then ask again with B shown first. A judge without position bias gives the same verdict both times. The MT-Bench authors report the percentage of consistent verdicts, and how often an inconsistent judge sided with the first or the second slot:

| Judge (default prompt) | Consistent after swap | Favours first | Favours second |
|---|---|---|---|
| Claude-v1 | 23.8% | 75.0% | 0.0% |
| GPT-3.5 | 46.2% | 50.0% | 1.2% |
| GPT-4 | 65.0% | 30.0% | 5.0% |

Read the first row: three times out of four, Claude-v1 picked whichever answer it saw first, and it never favoured the second. Even GPT-4, the strongest judge in the study, changed its verdict on swapping in a third of cases. Renaming the assistants in the prompt shifted the bias, in Claude-v1's case partly toward the second position, without removing it.

Wang and colleagues ("Large Language Models are not Fair Evaluators", 2023) showed what this does to a comparison. With ChatGPT as the judge, they could make Vicuna-13B beat ChatGPT on 66 of 80 questions just by choosing the order in which the answers appeared. No answer changed; only the order.

### Why it happens

Neither paper pins down a cause. The MT-Bench authors suggest it may come from training data or from the left-to-right processing of causal transformers. A practical observation is that position bias is strongest when the two answers are close in quality: when one answer is clearly better, the judge picks it in either order, and when they are similar, order breaks the tie. Bias therefore concentrates exactly on the comparisons that decide close rankings.

### Correcting it: ask twice

The fix follows from the measurement. Ask the judge twice, once in each order, and combine the verdicts:

- **Conservative rule** (MT-Bench): an answer wins only if it is preferred in both orders; inconsistent verdicts count as a tie.
- **Balanced position calibration** (Wang and colleagues): average the scores or probabilities from both orders.

```mermaid
flowchart TD
    Q["Answers X and Y"] -->|"X first"| J1["Judge verdict 1"]
    Q -->|"Y first"| J2["Judge verdict 2"]
    J1 -->|"both prefer X"| W["X wins"]
    J2 -->|"both prefer X"| W
    J1 -->|"verdicts disagree"| T["Tie"]
    J2 -->|"verdicts disagree"| T
```

*Swapping doubles the cost of each comparison, and in exchange any preference that depends only on order cancels out.*

Swapping cancels position bias exactly when the bias is the same size in both directions, which is the usual model of it. It costs twice the judge calls. It also turns biased decisions into ties rather than correct verdicts, so a judge with severe position bias produces many ties and little signal, which is itself a sign the judge is too weak for the task.

Swapping also gives a free diagnostic. The share of comparisons whose verdict changed with order is a direct, per-evaluation measure of how much the judge is guessing. Track it over time: if it rises after a judge model update or a prompt change, the evaluation has become less reliable even if the headline numbers look stable.

> **What to remember:** Older judges kept their verdict after swapping answer order only 24–65% of the time, and order alone let Vicuna-13B beat ChatGPT on 66 of 80 questions. Always judge both orders and treat a split verdict as a tie.

## Part 3: Length and style bias

Length bias is harder than position bias, because length is correlated with quality: longer answers are sometimes better. The correction has to remove the preference for length itself without removing the preference for the content that length often carries.

### How it was measured

The MT-Bench authors used a direct attack. They took answers and made them longer without adding information, by restating the same list items in different words, the "repetitive list" attack. A judge that is not fooled should see no improvement. On 23 answers, Claude-v1 and GPT-3.5 preferred the padded version 91.3% of the time; GPT-4 was fooled 8.7% of the time. All three correctly returned a tie when shown two identical answers, so the bias appears specifically when the longer answer looks like more effort.

Length bias at leaderboard scale was documented by Dubois and colleagues for AlpacaEval, an automated benchmark that compares a model's answers with a baseline's using a GPT-4-class judge. AlpacaEval correlated well with human rankings, but models that produced longer outputs scored higher, and a model could raise its score by being prompted to be more verbose.

### Correcting it: length control by regression

The length-controlled AlpacaEval fixes this with a regression that asks a counterfactual question: what would the judge's preference be if the two answers had the same length? It fits a generalized linear model that predicts the judge's verdict from a term for the model being evaluated, a term for the length difference between the two answers, and a term for how hard the instruction is. Then it predicts again with the length difference set to zero. The model term keeps whatever the judge's preference reflects beyond length; the length term absorbs the rest.

The effect on agreement with humans was measured against Chatbot Arena, the crowd-sourced human ranking: Spearman correlation rose from 0.94 to 0.98. The authors also report that length control made the benchmark much harder to game by prompting a model to be more or less verbose.

### The regression, step by step

The length-control recipe is general enough to reuse for any unwanted feature, so it is worth spelling out as a procedure.

First, collect the judge's raw verdicts for every comparison between the evaluated model and the baseline, with the length of both answers. Second, fit a logistic model that predicts the probability of a win from three inputs: a term for the model (one number per model being ranked), a term for the instruction (some instructions make the baseline easy to beat for everyone), and a term for the length difference, passed through a squashing function so that very long answers do not dominate. Third, compute each model's win rate from the fitted model with the length difference set to zero. That number is the length-controlled win rate.

```mermaid
sequenceDiagram
    participant D as Raw verdicts
    participant G as Logistic model
    participant R as Leaderboard
    D->>G: win or loss, model, instruction, length difference
    G->>G: fit one term per model, instruction and length
    G->>R: predict each model's win rate at zero length difference
    Note over G,R: the length term keeps the length effect, the model term keeps the rest
```

*The fitted length term soaks up the judge's preference for length, so the model term reflects what remains once both answers are imagined to be the same length.*

The key design choice is which features to control. Controlling for a feature tells the leaderboard that differences in that feature should not count. Length usually qualifies, because users rarely want longer answers for their own sake. A feature like "includes code when asked for code" should not be controlled, because it is part of quality. Each controlled feature is a statement about what the evaluation values.

### A simulation of both biases

The script below simulates a judge with both biases and applies both corrections. Model X and the baseline have equal quality on average, but X writes answers about twice as long. The judge's preference depends on the quality difference, a bonus for the first position, and a bonus for being longer.

```python
# A simulated LLM judge with position and length bias, and two corrections.
import math, random
random.seed(7)
sig = lambda x: 1 / (1 + math.exp(-x))

POS_BIAS = 0.6      # extra log-odds for whichever answer is shown first
LEN_BIAS = 0.9      # extra log-odds per unit of tanh(length difference / 300 tokens)

def judge(qa, qb, la, lb):
    """Probability the judge prefers answer A, shown first."""
    return sig(2.0 * (qa - qb) + POS_BIAS + LEN_BIAS * math.tanh((la - lb) / 300))

# Model X and baseline B have equal quality on average; X writes ~2x longer answers.
pairs = []
for _ in range(4000):
    q = random.gauss(0, 1)
    qx, qb = q + random.gauss(0, 0.5), q + random.gauss(0, 0.5)
    lx, lb = random.gauss(600, 120), random.gauss(300, 80)
    pairs.append((qx, qb, lx, lb))

true_win = sum(sig(2.0 * (qx - qb)) for qx, qb, _, _ in pairs) / len(pairs)
x_first = sum(random.random() < judge(qx, qb, lx, lb) for qx, qb, lx, lb in pairs) / len(pairs)
x_second = sum(random.random() >= judge(qb, qx, lb, lx) for qx, qb, lx, lb in pairs) / len(pairs)

# Swap correction: ask both orders, a win only if it wins both, a split counts as a tie (half).
swapped = 0.0
for qx, qb, lx, lb in pairs:
    w1 = random.random() < judge(qx, qb, lx, lb)
    w2 = random.random() >= judge(qb, qx, lb, lx)
    swapped += 1.0 if (w1 and w2) else 0.0 if not (w1 or w2) else 0.5
swapped /= len(pairs)

# Length control: fit P(X wins) = sig(theta + phi * tanh(len diff / 300)) on the swapped
# outcomes, then predict with a zero length difference (the AlpacaEval LC recipe, simplified).
data = []
for qx, qb, lx, lb in pairs:
    w1 = random.random() < judge(qx, qb, lx, lb)
    w2 = random.random() >= judge(qb, qx, lb, lx)
    d = math.tanh((lx - lb) / 300)
    data += [(d, float(w1)), (d, float(w2))]
theta = phi = 0.0
for _ in range(3000):
    gt = gp = 0.0
    for d, y in data:
        e = y - sig(theta + phi * d)
        gt += e; gp += e * d
    theta += 0.5 * gt / len(data); phi += 0.5 * gp / len(data)
length_controlled = sig(theta)
```

```text
true win rate of X (equal quality):        50.4%
judge, X always shown first:               71.0%
judge, X always shown second:              50.4%
both orders, split = tie:                  60.6%
both orders + length control (fit phi=0.68): 50.0%
```

Read the lines in order. The true answer is a coin flip, 50.4%. Shown first, X wins 71%: both biases push the same way. Shown second, the first-position bonus goes to the baseline and happens to cancel X's length bonus, giving a misleadingly correct 50.4%; any evaluation that always puts the evaluated model in one slot is measuring the biases, not the model. Judging both orders removes the position bias but leaves the length bias, so X still appears to win 61%. Adding length control brings the estimate to 50.0%.

Two details matter. The fitted length coefficient, 0.68, is smaller than the true 0.9, because quality differences the regression cannot see blur the relationship; the correction still works because the model term is estimated at a length difference of zero. And the correction works here because, by construction, length is unrelated to quality. If longer answers were genuinely better, length control would remove some real signal. Dubois and colleagues accept that trade, arguing that a benchmark should not reward length a user did not ask for.

### Style beyond length

Length is the easiest style feature to measure, not the only one. Judges also respond to formatting, such as headers, bold text and lists, and to a confident or polite tone. Chatbot Arena introduced style control for its human leaderboard on the same regression principle, adding features for length and markdown elements, which reordered some models. The general method carries over: any feature that should not count can be added to the regression and set to equal values at prediction time.

> **What to remember:** Padding an answer with repeated list items fooled two of three 2023 judges over 90% of the time. Length-controlled AlpacaEval regresses the verdict on length difference and predicts at zero difference, raising its correlation with human rankings from 0.94 to 0.98.

## Part 4: Self-preference and other biases

The remaining biases are harder to measure, because they depend on who wrote the answer or on the judge's own ability.

### Self-preference

A judge may favour answers written by itself or its model family. The MT-Bench study saw hints of this: compared with humans, GPT-4 gave its own answers a 10% higher win rate and Claude-v1 gave its own a 25% higher win rate. The authors were careful not to conclude that the bias was real, because the judges also favoured some other models, GPT-3.5 did not favour itself, and the data were limited. A controlled test is hard because one cannot rewrite an answer in another model's style without also changing its quality.

Panickssery and colleagues ("LLM Evaluators Recognize and Favor Their Own Generations", 2024) took a more controlled approach. They first showed that models such as GPT-4 and Llama 2 can tell their own outputs from other models' and from human text with better than chance accuracy, without being trained to. Then they fine-tuned models to be better or worse at recognizing their own outputs, and found a linear relationship: the better a model recognized its own text, the more it preferred it. They argue that the link is causal, not a side effect of the answers being better.

```mermaid
flowchart LR
    G["Judge's own model generates answer"] -->|"familiar phrasing and structure"| R["Judge recognizes its own style"]
    R -->|"stronger recognition, stronger preference"| P["Higher score for its own answer"]
    P -->|"in a leaderboard"| B["Judge's own family ranked too high"]
    P -->|"in self-refinement or reward"| F["Training reinforces judge's own quirks"]
```

*Self-preference matters most where a model grades itself: self-refinement loops and AI feedback for training, where the bias feeds back into the next model.*

The correction is structural. Do not let a model judge its own family in a comparison that matters; use a judge from a different provider, or a panel of judges from several providers and aggregate their votes, so that each judge's self-preference is diluted by the others.

### Limited grading ability

A judge can only grade what it can solve. The MT-Bench authors found that on math questions GPT-4, as a judge, was often misled by a wrong answer even when it could solve the problem correctly when asked separately. On 10 math questions compared in both orders, the default judge accepted an incorrect answer as correct in 14 of 20 cases. Asking the judge to solve the problem first before comparing (a chain-of-thought judge) cut this to 6 of 20, and giving it a reference solution cut it to 3 of 20.

The general lesson: for questions with checkable answers, check them, with a reference answer, unit tests or an exact-match grader, and use the judge only for the parts that cannot be checked mechanically.

### Prompt and scale sensitivity

Single-answer scores drift with the wording of the rubric, the examples in the prompt and the judge version. A score of 8.1 from one judge prompt and 7.6 from another may reflect the prompts, not the models. Few-shot examples in the judge prompt improved consistency in the MT-Bench study (GPT-4's position consistency rose to 77.5% with few-shot prompting) at four times the API cost, and the authors note that examples may introduce their own biases. The practical rule is to fix the judge model, version and prompt for a whole evaluation, and to compare only scores produced under identical settings.

### Panels instead of a single judge

One practical answer to self-preference and to the cost of a frontier judge is a panel. Verga and colleagues ("Replacing Judges with Juries", 2024) compared a single large judge, GPT-4, with a panel of several smaller models from different families whose votes were pooled. Across three judging setups and six datasets, the panel agreed with human judgments better than the single judge, showed less bias toward any one model family because its members came from disjoint families, and cost more than seven times less.

The mechanism is ordinary averaging of independent errors. Each judge has its own quirks, including a preference for its own family's style. If the judges come from different families, those preferences point in different directions and partly cancel, while the judgment of quality, which they share, adds up. A panel does not fix biases all judges share, such as a common preference for length, so the swap and length corrections still apply to its pooled verdicts.

> **What to remember:** Models recognize their own writing and prefer it, in proportion to how well they recognize it, so never let a model judge its own family. Judges also accept wrong answers they could have solved; give them references or check answers mechanically.

## Part 5: Building a judge you can trust

The corrections combine into a short procedure. None of it is expensive compared with the cost of drawing a wrong conclusion from a leaderboard.

### The procedure

1. **Check what can be checked.** Use exact match, unit tests or reference answers wherever a question has a right answer. Reserve the judge for open-ended quality.
2. **Judge both orders.** For pairwise comparisons, ask twice with the order swapped and count split verdicts as ties.
3. **Control for length and style.** Report a length-controlled win rate alongside the raw one, using a regression on length difference (and formatting features if relevant).
4. **Use a judge outside the families being compared**, or a panel of judges from different providers.
5. **Ask for reasoning before the verdict**, especially for questions that require solving something, and provide a reference answer where one exists.
6. **Freeze the setup.** Record the judge model and version, prompt, temperature and swap rule with every result.
7. **Calibrate against people.** Have humans label a sample of a few hundred comparisons from the actual task, and measure the judge's agreement with them, both overall and on the cases where the judge's verdict changed with order or length.

```mermaid
flowchart TD
    A["Evaluation item"] -->|"has a right answer"| C["Check mechanically or with reference"]
    A -->|"open-ended"| J["Judge from another family"]
    J -->|"both orders"| S["Swap-consistent verdict or tie"]
    S -->|"regress on length and style"| L["Length-controlled win rate"]
    L -->|"compare with human sample"| H["Measured agreement on this task"]
```

*Each step removes one bias; the human sample at the end tells you how much error is left on your task, which no published agreement figure can.*

### Measuring your own judge's biases

Published bias sizes describe particular judges on particular tasks. Before relying on a judge, run four cheap tests on a sample of your own data:

1. **Swap test.** Judge 200 comparisons in both orders and count how often the verdict flips. A flip rate above about 20% means position is driving many decisions; use the swap rule and consider a stronger judge.
2. **Identical-answer test.** Show the same answer twice. Anything other than a tie is a defect in the prompt or the output parsing.
3. **Padding test.** Take answers and lengthen them with restatements that add no information, as in the repetitive-list attack, and count how often the padded version wins. This gives a direct measure of length bias for your judge and prompt.
4. **Family test.** If your candidates include the judge's own family, compare the judge's win rates with those from a judge of another family on the same comparisons. A consistent gap in favour of the judge's family is the self-preference you need to remove.

These tests take a few hundred judge calls and an afternoon. They turn the biases from a general warning into numbers for your setup, which decide which corrections are necessary and how much to trust small differences between models.

### What to report

A judge-based result is interpretable only with its error bars and its setup. A useful report includes the raw win rate, the length-controlled win rate, the share of comparisons that were ties after swapping (a high share means the judge cannot distinguish the models), the judge's agreement with the human sample, and a confidence interval from bootstrapping over questions. Two models whose intervals overlap have not been shown to differ.

> **What to remember:** Check mechanically where possible, judge both orders, control for length, use a judge from another family, and measure agreement with a human sample on your own task. Report ties and confidence intervals, not just a win rate.

## Trade-offs and limitations

- Most measured bias sizes come from 2023 judges (GPT-4, GPT-3.5, Claude-v1). Newer judges are generally more consistent, but the biases have been reported in later models too, and their size must be measured for the judge actually used.
- Swapping doubles cost and converts bias into ties, not correct answers. For weak judges, it can leave too little signal to separate similar models.
- Length control assumes length itself should not be rewarded. For tasks where thoroughness is the point, such as detailed explanations, it removes some real quality signal.
- Self-preference evidence comes from a small number of models and tasks; the size of the effect for a given judge and domain is not known in advance.
- The simulation uses made-up bias sizes and an idealized judge. It shows how the corrections work, not how large the biases are in any real judge.
- Judges and the models they evaluate change together: a model trained with feedback from a particular judge can learn to exploit its biases, which is a reason to evaluate with a judge different from the one used in training.

## Common misconceptions or mistakes

- **"80% agreement with humans means the judge is unbiased."** Agreement measures how often it matches; bias concerns which way it errs. A judge can agree often and still favour long answers every time it disagrees.
- **"Putting the evaluated model second removes position bias."** It replaces one bias with another that may happen to offset something else, as the simulation's 50.4% shows. Only judging both orders removes it.
- **"A longer answer that the judge prefers is a better answer."** Padding with no new content fooled two of three judges over 90% of the time.
- **"Using the strongest model as the judge solves everything."** The strongest model may belong to a family being compared, and it still accepted wrong math answers it could solve when asked directly.

## Sources

- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS 2023 Datasets and Benchmarks): https://arxiv.org/abs/2306.05685
- Wang et al., "Large Language Models are not Fair Evaluators" (2023): https://arxiv.org/abs/2305.17926
- Panickssery, Bowman and Feng, "LLM Evaluators Recognize and Favor Their Own Generations" (2024): https://arxiv.org/abs/2404.13076
- Dubois et al., "Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators" (2024): https://arxiv.org/abs/2404.04475
- Verga et al., "Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models" (2024): https://arxiv.org/abs/2404.18796
- LMSYS, "Does style matter? Disentangling style and substance in Chatbot Arena" (August 2024): https://lmsys.org/blog/2024-08-28-style-control/
