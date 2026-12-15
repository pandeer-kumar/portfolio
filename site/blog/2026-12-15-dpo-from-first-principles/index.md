---
title: "DPO from first principles: deriving it from the RLHF objective, and where it parts ways with PPO"
hook: "DPO is exact algebra on the RLHF objective, yet on CodeContests the same model scored 0.0% after DPO and 22.4% after PPO; the gap is in what the derivation assumes about the data."
domain: "Training and post-training"
format: paper
tags: [dpo, rlhf, ppo, preference-optimization, alignment]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

Direct Preference Optimization (DPO), introduced by Rafailov and colleagues in 2023, replaced a complicated procedure with a short one. Reinforcement learning from human feedback (RLHF) in its classic form trains a reward model on human preferences, then runs a reinforcement learning algorithm, usually Proximal Policy Optimization (PPO), to make the language model score well on that reward without drifting too far from where it started. DPO reaches the same objective with one supervised loss on the preference data: no reward model, no sampling during training, no reinforcement learning loop. Its paper's subtitle summarizes the trick: your language model is secretly a reward model.

The derivation is exact, and DPO became the default preference-tuning method for open models within a year. Yet careful comparisons later found PPO ahead on several tasks, sometimes far ahead, and a series of papers documented specific ways DPO goes wrong. Both facts are true at once because the derivation shows that DPO and RLHF share an optimum, not that they reach it the same way from finite, fixed data.

This article derives DPO step by step from the RLHF objective, explains what its gradient does, checks the derivation numerically on a toy problem, and then goes through where DPO and PPO diverge in practice: out-of-distribution responses, overfitting to deterministic preferences, falling likelihood of the preferred answers, and length exploitation, with the fixes proposed for each.

```mermaid
flowchart LR
    P["Preference pairs"] -->|"classic RLHF"| R["Train reward model"]
    R -->|"PPO with samples from the policy"| M1["Tuned model"]
    P -->|"DPO: one classification loss"| M2["Tuned model"]
    M1 -->|"same objective, same optimum"| O["KL-regularized reward maximum"]
    M2 -->|"same objective, same optimum"| O
```

*Both routes target the same optimal policy; they differ in what data they see on the way, which is where their behaviour diverges.*

## Part 1: The RLHF objective

DPO is defined relative to RLHF, so the starting point is the objective RLHF optimizes and the pipeline that optimizes it.

### Preferences and the Bradley-Terry model

Human feedback arrives as comparisons. For a prompt *x*, a labeller sees two responses and marks one as preferred: *y_w* (the winner) over *y_l* (the loser). To turn comparisons into a reward, RLHF assumes the Bradley-Terry model, a standard model of pairwise comparisons from the 1950s: each response has a hidden score *r*(*x*, *y*), and the probability that one beats another depends only on the difference of their scores,

```text
P(y_w preferred over y_l | x) = σ( r(x, y_w) − r(x, y_l) )
```

where σ is the logistic function, σ(*t*) = 1 / (1 + e^(−*t*)). A response scoring 2 points higher wins about 88% of comparisons; equal scores win half.

A reward model is a neural network, usually initialized from the language model itself, trained to output *r* by maximizing the likelihood of the observed preferences under this formula. That is a binary classification loss on the difference of two scores.

### The objective: reward minus a leash

With a reward model in hand, RLHF tunes the policy π, the language model, to maximize

```text
J(π) = E_x E_{y ~ π(·|x)} [ r(x, y) ]  −  β · KL( π(·|x) ‖ π_ref(·|x) )
```

Read the two terms separately.

- The first term is the expected reward of responses sampled from the policy. Maximizing it alone would drive the model toward whatever the reward model scores highest, including outputs that exploit the reward model's mistakes.
- The second term is the Kullback-Leibler (KL) divergence between the policy and a reference policy π_ref, usually the supervised fine-tuned model that RLHF started from. It measures how far the policy has moved. The coefficient β sets how strongly that movement is penalized.

The KL term is a leash. It keeps the policy in the region where the reward model was trained and where the model still writes fluent text. A small β lets the policy chase reward; a large β keeps it close to the reference.

### How PPO optimizes it

The expectation is over responses the policy itself generates, so optimizing it requires sampling. PPO, as used in InstructGPT and its successors, loops: sample responses from the current policy, score them with the reward model, subtract the KL penalty, estimate how much better each token's choice was than expected (the advantage, using a learned value function), and update the policy with a clipped step that prevents large jumps. Four models are in play: the policy, the reference, the reward model and the value model.

```mermaid
sequenceDiagram
    participant P as Policy
    participant R as Reward model
    participant V as Value model
    participant F as Reference model
    P->>P: sample responses for a batch of prompts
    P->>R: score each response
    P->>F: log probabilities for the KL penalty
    R-->>V: rewards minus KL penalty
    V-->>P: advantages per token
    P->>P: clipped gradient step, then sample again
```

*PPO keeps generating fresh responses from the current policy, so the reward model is always asked about the kind of text the policy currently writes.*

That loop is expensive and has many hyperparameters, and getting it to work is notoriously fiddly. It also has one property that matters later: every update is computed on responses the current policy actually produces.

> **What to remember:** RLHF maximizes expected reward minus β times the KL divergence from a reference model, where the reward comes from a Bradley-Terry model fitted to preferences. PPO optimizes it by repeatedly sampling from the policy, which is costly but keeps training on the policy's own outputs.

## Part 2: Deriving DPO

DPO's insight is that the RLHF objective has a closed-form solution, and that the solution can be inverted to express the reward in terms of the policy. Then the reward model can be eliminated altogether.

### Step 1: the optimal policy in closed form

For a fixed reward *r* and a fixed prompt *x*, the policy that maximizes *J* is

```text
π*(y | x) = π_ref(y | x) · exp( r(x, y) / β ) / Z(x)
```

where *Z*(*x*) = Σ_y π_ref(*y*|*x*) exp(*r*(*x*, *y*)/β) is the normalizing constant that makes the probabilities sum to one.

Why this is the maximum takes three lines. Write the objective for one prompt as a sum over responses and divide by −β, turning maximization into minimization:

```text
−J/β = Σ_y π(y) [ log π(y) − log π_ref(y) − r(y)/β ]
     = Σ_y π(y) [ log π(y) − log( π_ref(y) exp(r(y)/β) / Z ) ] − log Z
     = KL( π ‖ π* ) − log Z
```

The second line adds and subtracts log *Z*; the third recognizes the bracket as a KL divergence to π*. Since *Z* does not depend on π and a KL divergence is zero only when the two distributions are equal, the objective is optimized exactly at π = π*.

The formula has an intuitive reading: start from the reference model's probabilities and tilt them by the exponentiated reward. Responses with reward β higher than average become *e* times as likely. A small β makes the tilt steep; a large β keeps π* close to the reference.

### Step 2: invert it

The formula expresses the policy in terms of the reward. Take logarithms and rearrange to express the reward in terms of the policy:

```text
r(x, y) = β · log( π*(y | x) / π_ref(y | x) )  +  β · log Z(x)
```

Any reward function corresponds to an optimal policy, and this equation reads the reward back off it, up to a term β log *Z*(*x*) that depends on the prompt but not on the response. The reward of a response is β times how much more likely the optimal policy makes it than the reference does.

### Step 3: substitute into Bradley-Terry

The Bradley-Terry model only ever uses a difference of rewards for the same prompt. Substitute the inverted reward for both responses:

```text
r(x, y_w) − r(x, y_l) = β log( π*(y_w|x) / π_ref(y_w|x) ) − β log( π*(y_l|x) / π_ref(y_l|x) )
```

The β log *Z*(*x*) terms cancel, because both responses share the prompt. That cancellation is the crux of the method. *Z* is a sum over every possible response, impossible to compute for a language model, and it has disappeared. The preference probability is now written entirely in terms of the policy and the reference, both of which can be evaluated on any given response.

### Step 4: the loss

Now treat the policy being trained, π_θ, as the candidate optimal policy, and fit it to the preference data by maximum likelihood, exactly as a reward model would be fitted:

```text
L_DPO(θ) = − E_{(x, y_w, y_l)} log σ( β log( π_θ(y_w|x) / π_ref(y_w|x) )  −  β log( π_θ(y_l|x) / π_ref(y_l|x) ) )
```

This is the reward-model loss with the reward model replaced by β log(π_θ / π_ref), the implicit reward. Minimizing it trains a reward model and its optimal policy at once, because by construction they are the same object.

```mermaid
flowchart TD
    A["RLHF objective: reward minus beta KL"] -->|"solve for the maximum"| B["Optimal policy: reference tilted by exp of reward over beta"]
    B -->|"take logs, rearrange"| C["Reward equals beta log policy over reference, plus beta log Z"]
    C -->|"substitute into Bradley-Terry"| D["Z cancels in the reward difference"]
    D -->|"maximum likelihood on preferences"| E["DPO loss: classification on log-ratio differences"]
```

*Each step is exact; the only modelling assumption carried through is the Bradley-Terry form of the preferences, which classic RLHF makes too.*

Computing the loss needs four numbers per example: the log-probabilities of the winning and losing responses under the policy and under the frozen reference. The reference values can be computed once in advance. There is no sampling and no reward model, and training looks like ordinary supervised fine-tuning.

### What β means once the reward is implicit

In classic RLHF, β is a knob on the reinforcement learning step: it decides how much reward the policy will trade for distance from the reference, while the reward model's scale is fixed separately. In DPO the two are fused. The implicit reward is β log(π/π_ref), so β sets the units of reward. A given preference strength corresponds to a log-ratio gap of (reward gap)/β: with a small β, the policy must move far from the reference to express even a modest preference; with a large β, small moves suffice and the policy stays close.

That reading gives practical guidance. Typical values are around 0.1, which lets the policy move substantially. Raising β is the first thing to try if a DPO-trained model drifts in style or fluency, because it shrinks the log-ratio changes needed to fit the data. Lowering it lets the data pull harder, which helps when preferences are clear and the reference is weak.

It also explains a convenient side effect: after training, the implicit reward can be read off any response by computing two log-probabilities, so a DPO model doubles as a reward model for ranking candidate answers. Its accuracy as a reward model is then a useful diagnostic: if it ranks held-out preference pairs no better than chance, the policy has not learned the preferences, whatever the loss says.

> **What to remember:** The RLHF optimum is the reference policy tilted by exp(reward/β). Inverting that expresses reward as β log(π/π_ref) plus a prompt-only term, which cancels in Bradley-Terry's reward difference. Fitting preferences with that implicit reward is the DPO loss.

## Part 3: What the gradient does, checked on a toy problem

The loss's gradient explains both why DPO works and, later, how it fails.

### The gradient, term by term

Write the implicit reward as r̂_θ(*x*, *y*) = β log(π_θ(*y*|*x*) / π_ref(*y*|*x*)). The DPO paper gives the gradient as

```text
∇L_DPO = − β E[ σ( r̂_θ(x, y_l) − r̂_θ(x, y_w) ) · ( ∇ log π_θ(y_w|x) − ∇ log π_θ(y_l|x) ) ]
```

It has two parts:

- **A direction**: increase the log-probability of the preferred response and decrease that of the rejected one.
- **A weight**: σ(r̂_l − r̂_w), which is large when the implicit reward currently ranks the pair the wrong way round and small when it already ranks them correctly by a wide margin.

The weight is what makes DPO more than "push up winners, push down losers". Examples the model already gets right contribute little; examples it gets wrong contribute most. The authors report that a naive version without the weight made the language model degenerate. The weight is also the only place β appears besides scaling: β sets how large a log-ratio gap must be before an example counts as learned.

Notice what the direction does not say: nothing in the gradient keeps the probability of the preferred response from falling, as long as the rejected one falls faster. Part 4 returns to this.

### A numerical check of the derivation

The script below tests the claim that DPO recovers the RLHF optimum. A toy "model" chooses among four responses to one prompt. The reference policy and the true reward are fixed, β is 0.5, and the RLHF optimum π* is computed directly from the closed form. Then 20,000 preference pairs are sampled from the reference policy and labelled by the Bradley-Terry model with the true reward, and DPO is trained on them with one free logit per response.

```python
# DPO on toy problems: it recovers the RLHF optimum, and how it can go wrong.
import math, random
random.seed(3)
sig = lambda x: 1 / (1 + math.exp(-x))
def softmax(z):
    m = max(z); e = [math.exp(v - m) for v in z]; s = sum(e); return [v / s for v in e]

# 1. Four candidate responses, a reference policy, a true reward, beta = 0.5.
ref = [0.40, 0.30, 0.20, 0.10]
reward = [0.0, 1.0, 0.5, 2.0]
beta = 0.5
target = softmax([math.log(p) + r / beta for p, r in zip(ref, reward)])   # pi* = ref * exp(r/beta) / Z

# Preferences sampled from Bradley-Terry with the true reward, on pairs drawn from ref.
def draw():
    r = random.random(); acc = 0
    for i, p in enumerate(ref):
        acc += p
        if r < acc: return i
    return len(ref) - 1
data = []
while len(data) < 20000:
    a, b = draw(), draw()
    if a == b: continue
    w, l = (a, b) if random.random() < sig(reward[a] - reward[b]) else (b, a)
    data.append((w, l))

# DPO with one free logit per response, full-batch gradient descent.
z = [math.log(p) for p in ref]
for step in range(4000):
    g = [0.0] * 4
    for w, l in data:
        margin = beta * ((z[w] - math.log(ref[w])) - (z[l] - math.log(ref[l])))
        c = 1 - sig(margin)                      # weight: how wrong the implicit reward is
        g[w] += beta * c; g[l] -= beta * c
    z = [zi + 2.0 * gi / len(data) for zi, gi in zip(z, g)]
pi = softmax(z)
```

```text
response      ref    reward  RLHF optimum  DPO result
   y1       0.40     0.0      0.046       0.049
   y2       0.30     1.0      0.257       0.281
   y3       0.20     0.5      0.063       0.066
   y4       0.10     2.0      0.633       0.605
```

DPO lands close to the closed-form optimum without ever seeing the reward: the rarest response in the reference, *y*4, becomes the most likely because it has the highest reward, by almost exactly the amount the formula predicts. The remaining gap comes from finite data and incomplete convergence. With every response appearing in the data and the Bradley-Terry assumption true by construction, the derivation holds in practice.

Two conditions made this work, and both fail in real training. Every response the policy can produce appeared in the preference data. And the preferences were noisy, sampled from a logistic model, rather than unanimous.

> **What to remember:** DPO's gradient raises the preferred response and lowers the rejected one, weighted by how badly the implicit reward currently ranks them. On a toy problem where all responses are covered and preferences are stochastic, it recovers the RLHF optimum without a reward model.

## Part 4: Where DPO and PPO part ways

Real language models can produce an essentially unlimited set of responses, and preference datasets cover a tiny, fixed sample of them. The ways DPO diverges from PPO all trace back to that.

### Responses the data never covers

The KL leash in RLHF is enforced on the policy's own samples. PPO generates responses, and if the policy starts producing something strange, those strange responses are scored by the reward model and penalized by the KL term, because they are in the batch. DPO's loss only ever evaluates the responses in the dataset. It says nothing directly about responses outside it, and the model's probability mass can move there freely as a side effect of updates on the data.

Xu and colleagues ("Is DPO Superior to PPO for LLM Alignment?", 2024) formalized this. They proved that the set of policies PPO can reach from a reward model trained on a dataset is a proper subset of the policies that minimize the DPO loss on that dataset. In other words, DPO admits extra solutions that PPO excludes. Their example has three responses where the reference gives the third no probability at all and the data compares only the first two; DPO can reach a minimum that puts 90% of its probability on the third response, which PPO's on-policy KL penalty rules out.

The practical consequence showed up in their experiments, which covered dialogue and code. On CodeContests, competitive programming problems scored by hidden tests, a 34-billion-parameter Code Llama model scored 15.2% on the test set after supervised fine-tuning. After DPO it scored 0.0%. An iterative variant of DPO, which regenerated preference data from the current model, recovered only to 3.2%. PPO reached 22.4%, beating AlphaCode-41B's 16.4%. The authors also found that DPO's results depended heavily on how far the preference data's responses were from the model's own outputs, and that PPO's strong results depended on three implementation details: normalizing advantages, large batches, and updating the reference model as a moving average.

### Overfitting when preferences are unanimous

The second divergence concerns the Bradley-Terry assumption. Azar and colleagues at Google DeepMind ("A General Theoretical Paradigm to Understand Learning from Human Preferences", 2023) pointed out that when a preference is deterministic, the same response always wins, Bradley-Terry implies an infinite reward gap. Classic RLHF rarely hits this in practice, because the reward model is trained with regularization and early stopping and generalizes smoothly across similar responses. DPO has no separate reward model to regularize. The loss keeps falling as the log-ratio gap grows, so with unanimous preferences it can push the rejected response's probability toward zero regardless of β, and the KL leash that β was meant to set stops binding.

Real preference datasets are full of such cases: most pairs are labelled once, so every observed preference looks unanimous. Their proposed alternative, IPO (identity preference optimization), replaces the logistic loss with a squared loss that pulls the log-ratio gap toward a fixed target set by β instead of pushing it toward infinity.

### The preferred response's probability falls

The third divergence is the one the gradient foreshadowed. DPO only needs the gap between the winner's and loser's log-ratios to grow. It can achieve that by lowering both, as long as the loser falls faster. Pal and colleagues ("Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive", 2024) proved that the DPO loss permits this and showed it happens when fine-tuning on common datasets, especially when the winning and losing responses differ by only a few tokens.

Where does the probability go? With a real model, parameters are shared across all responses, so a gradient step that separates two similar responses also moves every response that shares the features involved. The second part of the script shows the mechanism with three responses whose logits are computed from shared features. The chosen and rejected responses differ in one feature; a third response, never in the data, has more of that same feature.

```python
# 2. Shared features: the chosen response's probability can fall while the margin grows.
# Logit of each response = w . features. y_w and y_l differ only slightly; y_3 was never
# compared, but it shares the feature that separates y_w from y_l, more strongly.
feats = {"y_w (chosen)": [1.0, 0.5], "y_l (rejected)": [1.0, 0.0], "y_3 (never seen)": [0.0, 1.2]}
```

```text
step   P(chosen)  P(rejected)  P(never seen)  margin
   0   0.422      0.422        0.155          0.00
  50   0.419      0.235        0.347          0.29
 150   0.235      0.052        0.713          0.75
 300   0.075      0.006        0.919          1.25
 600   0.013      0.000        0.986          1.89
```

Read down the columns. The DPO margin, the thing the loss measures, grows steadily, so by the loss's standard training is going well. Meanwhile the chosen response's probability falls from 0.42 to 0.01, and nearly all the probability flows to a response nobody compared. This toy is deliberately stark, but it is the same mechanism in both earlier subsections: updates on the data move unseen responses, and nothing in the loss holds them in place.

Smaug's fix, DPO-Positive, adds a penalty whenever the chosen response's log-probability falls below the reference's. The authors report it outperformed DPO across datasets and tasks, including ones with large differences between the paired responses.

### Length exploitation

The fourth divergence is a familiar bias with a DPO-specific twist. Human and AI preference labels both favour longer answers. Park and colleagues ("Disentangling Length from Quality in Direct Preference Optimization", 2024) showed that DPO exploits this strongly, producing much longer outputs, and linked the effect to the same out-of-distribution mechanism: the implicit reward extrapolates "longer is better" to lengths beyond those in the data. Classic RLHF can control verbosity through its separate reward model; DPO has none to adjust. Their fix adds a length term to the DPO loss, so that the part of a preference explained by length difference does not train the policy. They report up to 20% higher win rates when controlling for length.

```mermaid
flowchart TD
    D["Fixed preference data"] -->|"loss sees only these responses"| O["Unseen responses move freely"]
    D -->|"each pair labelled once"| U["Preferences look unanimous"]
    D -->|"pairs differ by a few tokens"| S["Shared parameters shift mass"]
    D -->|"labels favour long answers"| L["Implicit reward extrapolates length"]
    O -->|"PPO's on-policy samples would penalize"| F1["Odd outputs, weak code results"]
    U -->|"IPO's squared loss bounds the gap"| F2["Overconfident, KL leash slips"]
    S -->|"DPO-Positive keeps chosen likelihood up"| F3["Preferred answers become less likely"]
    L -->|"length-regularized DPO"| F4["Verbose outputs"]
```

*Every DPO failure starts from the data being fixed and sparse; each fix adds back a constraint that PPO's sampling or reward model provided implicitly.*

> **What to remember:** DPO only constrains responses in its dataset, so probability can drift to unseen responses: on CodeContests, DPO scored 0.0% where PPO reached 22.4%. Unanimous preferences push its margins toward infinity, preferred answers can become less likely, and length bias gets extrapolated.

## Part 5: Choosing between them, and the variants in between

The evidence does not say DPO is a bad method; it says DPO's derivation guarantees less than it appears to. Choosing well depends on how close the data is to the model's own outputs.

### When each fits

| Situation | Better fit | Why |
|---|---|---|
| Preference data generated by the model being tuned, or a close relative | DPO or a variant | The data covers the policy's own outputs, so off-data drift is limited |
| Preference data from other models or humans, far from the policy's style | PPO, or iterative DPO with fresh samples | On-policy samples keep the KL and reward checks on the policy's real outputs |
| Tasks with a checkable reward, such as code or math | PPO or other online RL | Generate, check and update on the model's own attempts; DPO scored 0.0% on CodeContests in one study |
| Limited compute or engineering time | DPO | One model in memory plus a reference, ordinary supervised training loop |

### Making DPO more on-policy

The most effective change narrows DPO's main gap with PPO: generate the preference pairs from the current model, label them (with humans, a reward model or a judge), train, and repeat. Each round, the data covers what the model now writes. The DPO paper's own pipeline samples the pairs from the reference model for this reason, and its toy experiment above worked because the pairs were drawn from the reference. Iterative or online DPO trades back some of the simplicity for that coverage. The Xu study's iterative variant improved on plain DPO but still trailed PPO on code, so iteration narrows the gap without closing it on every task.

### Variants and what each fixes

- **IPO** replaces the logistic loss with a squared loss toward a fixed margin, bounding how far the log-ratio gap is pushed when preferences are unanimous.
- **DPO-Positive** adds a term that penalizes the chosen response's likelihood falling below the reference's.
- **Length-regularized DPO** removes the part of each preference explained by length difference.
- **SimPO** (Meng and colleagues, 2024) drops the reference model and uses the average log-probability per token as the implicit reward, with a target margin between winner and loser. Averaging per token removes the built-in advantage of longer sequences, and dropping the reference saves memory. Its authors report up to 6.4 points better than DPO on AlpacaEval 2 and 7.5 points on Arena-Hard, without substantially longer responses.

```mermaid
flowchart LR
    Q["Preference tuning a model"] -->|"data far from model's outputs"| I["Iterative DPO or PPO"]
    Q -->|"checkable reward available"| R["Online RL such as PPO"]
    Q -->|"data close to model, little compute"| D["DPO family"]
    D -->|"unanimous labels"| IPO["IPO"]
    D -->|"pairs nearly identical"| DP["DPO-Positive"]
    D -->|"length creeping up"| LS["Length-regularized DPO or SimPO"]
```

*The first decision is about data coverage; the variant choice addresses whichever failure from Part 4 the data makes most likely.*

### What to monitor during DPO training

The loss alone can look healthy while the model degrades, as the toy showed. Track these alongside it:

1. **Log-probability of chosen responses.** If it falls steadily, preferred answers are becoming less likely, the Smaug failure.
2. **Implicit reward margins.** Margins that grow without bound on training pairs signal overfitting to unanimous preferences.
3. **Average output length** on a fixed set of prompts, to catch length exploitation early.
4. **KL from the reference on fresh samples**, measured by generating from the policy, since the loss never does.
5. **A held-out evaluation on the target task**, especially a checkable one, because none of the above guarantees the outputs got better.

> **What to remember:** Use DPO when the preference data is close to the model's own outputs; otherwise regenerate data iteratively or use PPO, especially for checkable tasks. Pick a variant for the failure your data invites, and monitor chosen log-probabilities, margins, length and on-policy KL.

## Trade-offs and limitations

- The derivation assumes Bradley-Terry preferences, a single reward per response, and the same reference model throughout. Real preferences are inconsistent across labellers and contexts, which neither DPO nor classic RLHF models.
- Both toy simulations use a handful of responses and hand-picked numbers. They show mechanisms, not magnitudes; how much drift, overfitting or displacement occurs in a real model depends on data, model and hyperparameters.
- The PPO-versus-DPO comparisons cited come from specific models, datasets and implementations. PPO's advantage depended on implementation details the same study identified, and a less carefully tuned PPO may not match its results.
- DPO's reported wins in its original paper (61% against 57% for PPO on TL;DR summarization, judged by GPT-4) and the later comparisons used different tasks and evaluation methods, so the results are not directly in conflict; they measure different situations.
- Variants each fix one failure, sometimes at the cost of new hyperparameters, and their benchmark gains come largely from chat evaluations judged by models, which have their own length and style biases.

## Common misconceptions or mistakes

- **"DPO is an approximation to RLHF."** The derivation is exact: both share the same optimum. The differences come from optimizing it on fixed, sparse data rather than on the policy's own samples.
- **"DPO doesn't use a reward model."** It does not train a separate one, but the policy is the reward model: β log(π/π_ref) is the implicit reward, and its errors behave like a reward model's.
- **"Falling DPO loss means the model is improving."** The loss can fall while the preferred responses become less likely and probability flows to responses nobody compared.
- **"β controls how far the model moves, as in RLHF."** With unanimous preferences the loss keeps pushing margins regardless of β; the leash it is supposed to set can slip.

## Sources

- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (NeurIPS 2023): https://arxiv.org/abs/2305.18290
- Xu et al., "Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study" (ICML 2024): https://arxiv.org/abs/2404.10719
- Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Preferences" (2023): https://arxiv.org/abs/2310.12036
- Pal et al., "Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive" (2024): https://arxiv.org/abs/2402.13228
- Park et al., "Disentangling Length from Quality in Direct Preference Optimization" (2024): https://arxiv.org/abs/2403.19159
- Meng, Xia and Chen, "SimPO: Simple Preference Optimization with a Reference-Free Reward" (2024): https://arxiv.org/abs/2405.14734
- Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT, 2022): https://arxiv.org/abs/2203.02155
