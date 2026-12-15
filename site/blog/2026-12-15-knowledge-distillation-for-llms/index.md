---
title: "Knowledge distillation for LLMs: logit vs sequence-level distillation, and what the student actually inherits"
hook: "Distillation trains a small model to imitate a large one, either by matching its full next-token distributions or by fine-tuning on text it generated. The two transfer different things, and a student can inherit the teacher's style without its knowledge, or its hidden traits through data that never mentions them."
domain: "Training and post-training"
format: deep-dive
tags: [distillation, training, small-models, fine-tuning, kl-divergence]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

Many of the small language models in use today were not trained only on text. They were trained, at least in part, to imitate a larger model. Gemma 2's 2B and 9B models were trained with knowledge distillation instead of plain next-token prediction. DeepSeek released 1.5B to 70B models fine-tuned on reasoning traces from DeepSeek-R1, and its 7B student beat a 32B reasoning model on a maths benchmark. Countless fine-tuned open models started from outputs of a proprietary assistant.

All of these are called distillation, but they do different things. Some give the student the teacher's full probability distribution over the next token at every position; others give it only the text the teacher wrote. Some train on fixed teacher outputs; others let the student generate and ask the teacher to score it. The choices determine how much information reaches the student per example, how the student behaves when it cannot match the teacher exactly, and, less obviously, which of the teacher's properties it picks up.

This article explains the main forms of distillation for language models, with two small experiments: one measuring how much more a full distribution teaches than a sampled token, and one showing how forward and reverse KL divergence lead a limited student to different compromises. It then turns to what students actually inherit, from style without substance to traits transmitted through data that seems unrelated.

```mermaid
flowchart LR
    T["Teacher model"] -->|"full next-token distribution"| L["Logit distillation"]
    T -->|"generated text"| S["Sequence-level distillation"]
    ST["Student samples"] -->|"teacher scores them"| O["On-policy distillation"]
    L -->|"trains"| M["Student model"]
    S -->|"trains"| M
    O -->|"trains"| M
    M -->|"inherits"| I["Skills, style, and hidden traits"]
```

*Three ways a teacher's knowledge reaches a student, and the mix of what the student ends up inheriting.*

## Part 1: The original idea, soft targets

### Hinton's dark knowledge

Knowledge distillation in its modern form comes from Hinton, Vinyals and Dean (2015). The motivation was deployment: an ensemble of models, or one very large model, predicts well but is too expensive to serve. They showed that the knowledge in such a model could be transferred to a single smaller one by training the small model to match the large model's output probabilities, rather than only the true labels. They demonstrated it on MNIST and on the acoustic model of a heavily used commercial speech system.

The key observation is that a trained model's output distribution contains more than its top answer. A model classifying an image of a 2 might give tiny but different probabilities to 3 and 7, reflecting which wrong answers are more plausible. That relative information, sometimes called dark knowledge, is absent from a one-hot label. Training on the full distribution passes it on.

### Temperature

The probabilities of wrong answers are often so small that they barely affect a loss. Hinton et al. raised the temperature of the softmax for both teacher and student during distillation, dividing logits by T > 1, which flattens the distribution and exposes the relative sizes of small probabilities. The student is trained to match these softened distributions, usually combined with a standard loss on the true labels.

### Why soft targets teach faster

The first script makes the information argument concrete. A teacher is a fixed softmax over a 50-token vocabulary, given a 16-dimensional context. A student of the same form is trained from scratch on N contexts, either with one token sampled from the teacher's distribution per context, which is what training on teacher-generated text provides, or with the teacher's full distribution, which is what logit distillation provides. The table shows how far the student's distribution is from the teacher's on held-out contexts, as KL divergence:

```text
 examples  KL, sampled tokens  KL, full distribution
      100               2.954                  0.313
      300               1.215                  0.113
     1000               0.361                  0.055
     3000               0.145                  0.041
    10000               0.064                  0.040
```

With 100 examples, the student trained on full distributions is already closer to the teacher than the student trained on 1,000 sampled tokens. Matching what the soft-target student reaches at 300 examples takes the sampled-token student roughly 3,000. Each full distribution carries information about all 50 tokens; each sample carries information about one. The two converge eventually, here toward a floor set by the limited number of training steps, but the gap in data efficiency is about an order of magnitude in this toy.

This is the reasoning Gemma 2's report gives for its use of distillation. It describes replacing the one-hot vector seen at each token with the distribution of potential next tokens computed from a large model, as a richer objective that improves the quality of information the network receives at each training step.

```mermaid
flowchart TD
    C["Context"] -->|"teacher forward pass"| D["Full next-token distribution"]
    D -->|"sample one token"| H["Hard label: one token"]
    D -->|"keep all probabilities"| SO["Soft label: whole vocabulary"]
    H -->|"little information per example"| S1["Slow to match teacher"]
    SO -->|"relative plausibility of every token"| S2["Fast to match teacher"]
```

*A teacher's distribution contains the relative plausibility of every token; sampling keeps only one of them.*

> **What to remember:** Distillation trains a student to match a teacher's output probabilities, which carry information about wrong answers that one-hot labels lack. Temperature exposes small probabilities. In the toy, a student trained on full distributions matched the teacher with about a tenth of the examples needed when trained on sampled tokens.

## Part 2: Logit distillation for language models

### Token by token

For a language model, the teacher's output at each position is a distribution over the vocabulary. Logit distillation, also called word-level or token-level distillation, runs the teacher over training text and trains the student to match its distribution at every position, usually by minimizing the KL divergence from teacher to student, often mixed with the ordinary next-token loss on the text itself.

This requires white-box access to the teacher: its logits, not just its text. It also requires the teacher and student to share a tokenizer, or some way to map between vocabularies, since the distributions must be over the same tokens. Storing teacher distributions for a large corpus is expensive, so in practice the teacher is often run alongside the student during training, or only the top few probabilities per position are kept.

### Gemma 2: distillation as pretraining

Gemma 2 used logit distillation at pretraining scale. Its 2B and 9B models were trained with a larger model as teacher on more than 50 times the compute-optimal number of tokens predicted by scaling laws, an amount of data that, in the report's framing, distillation lets them use productively, simulating training beyond the number of available tokens. A 27B model was trained from scratch without distillation.

The report includes an ablation. With a 7B teacher, students of 200M, 400M and 1B parameters reached validation perplexities of 21, 17 and 15 when distilled, against 23, 19 and 17 when trained from scratch on the same data; the gain held as the student size grew. The released models were described as the best for their size and competitive with models two to three times larger.

### DistilBERT

Distillation at pretraining scale predates Gemma 2. DistilBERT (Sanh et al., 2019) distilled BERT during pretraining with a loss combining language modelling, distillation and cosine distance between hidden states, producing a model 40% smaller and 60% faster that retained 97% of BERT's language understanding performance. It showed that a general-purpose model, not only a task-specific one, could be distilled.

### Top-k and the cost of soft targets

A full distribution over a vocabulary of 100,000 or more tokens, at every position of a pretraining corpus, is far too much to store. Two practical shortcuts are common. One runs the teacher online, computing its distributions on each batch as the student trains, which doubles or more the compute per step but stores nothing. The other keeps only the top few probabilities per position, renormalized, on the grounds that most of the mass and most of the useful relative information is in a handful of tokens. Keeping the top k loses the long tail of tiny probabilities, which is exactly the information Hinton's temperature was designed to expose, so the choice of k is a trade between storage and signal. Rerunning the Part 1 toy with top-k renormalized targets shows how much a few tokens carry. Top-1 is a hard label; top-50 is the full distribution:

```text
 examples     top-1     top-5    top-10    top-50
      100     2.321     0.497     0.336     0.313
     1000     0.321     0.052     0.044     0.057
```

Keeping 5 of 50 tokens recovers most of the benefit, and 10 nearly all of it, in this toy (at 1,000 examples the small differences among top-5, top-10 and the full distribution are within run-to-run noise). Real vocabularies are much larger, so the right k must be measured for each setting; the toy only shows that when probability is concentrated in a few tokens, the head carries most of the signal.

### Mixing the losses

Hinton et al. found that when true labels are available, training the student on a weighted average of two objectives worked better than distillation alone: cross-entropy with the teacher's soft targets at high temperature, and cross-entropy with the correct labels. For language models, the equivalent is combining a KL term against the teacher's distribution with the ordinary next-token loss on the real text. The real-text term anchors the student to the data where the teacher is wrong; the distillation term supplies the richer signal. The weighting is a hyperparameter, and when the teacher is much stronger than the data is clean, the distillation term usually deserves more weight.

> **What to remember:** Logit distillation matches the teacher's next-token distribution at every position; it needs the teacher's logits and a shared vocabulary. Gemma 2 trained its 2B and 9B models this way on over 50 times the compute-optimal tokens, and in ablation distilled students beat from-scratch ones by 2 perplexity points at each size.

## Part 3: Sequence-level distillation

### Training on the teacher's outputs

Sequence-level distillation, introduced for machine translation by Kim and Rush (2016), takes a different route. Instead of matching distributions token by token, the teacher generates complete outputs, for example with beam search, and the student is trained on those outputs as if they were ordinary training data. Kim and Rush found that standard word-level distillation worked for translation and that their sequence-level versions improved further, and, somewhat surprisingly, seemed to remove the need for beam search in the student. Their best student ran 10 times faster than its teacher with little loss, and with pruning had 13 times fewer parameters at a cost of 0.4 BLEU.

### The dominant form for LLMs

For large language models, sequence-level distillation is now the most common form, often without being called distillation: supervised fine-tuning on text a stronger model wrote. Its practical advantages are large. It needs only black-box access, so a proprietary model behind an API can serve as teacher. It works across different tokenizers and architectures. And generated data can be filtered, for correctness, format or safety, before training.

DeepSeek-R1 is a prominent example. Its authors fine-tuned open Qwen2.5 and Llama 3 models from 1.5B to 70B parameters on about 800,000 samples curated with DeepSeek-R1, with no reinforcement learning on the students. DeepSeek-R1-Distill-Qwen-7B scored 55.5% on AIME 2024, surpassing QwQ-32B-Preview, and the 32B student scored 72.6% on AIME 2024 and 94.3% on MATH-500.

### Distillation versus doing the training yourself

DeepSeek's paper includes a comparison that matters for anyone deciding how to build a small reasoning model. They applied large-scale reinforcement learning directly to Qwen2.5-32B, producing DeepSeek-R1-Zero-Qwen-32B, which reached 47.0% on AIME 2024, roughly matching QwQ-32B-Preview's 50.0%. The distilled 32B model reached 72.6%. Their conclusions were that distilling more powerful models into smaller ones yields excellent results, while smaller models relying on large-scale RL require enormous compute and may not reach the performance of distillation; and that going beyond the frontier may still require stronger base models and larger-scale RL. Distillation transfers capability that already exists; it does not create new capability.

### Rationales as extra signal

A sequence carries more than its final answer. Distilling step-by-step (Hsieh et al., 2023) extracted the rationales a large model gave for its answers and trained small models to produce both labels and rationales in a multi-task setup. Their 770M T5 model outperformed the few-shot prompted 540B PaLM model on a benchmark using 80% of the available data, where standard fine-tuning of the same T5 model could not match it even with all the data. Reasoning traces are the same idea at larger scale: the student learns the steps, not only the result.

```mermaid
flowchart LR
    P["Prompts"] -->|"teacher generates"| G["Teacher outputs and reasoning traces"]
    G -->|"filter for correctness and format"| F["Curated dataset"]
    F -->|"supervised fine-tuning"| S["Student"]
    A["API-only teacher"] -->|"black-box access is enough"| G
    S -->|"no new capability beyond teacher"| C["Ceiling set by teacher"]
```

*Sequence-level distillation: the teacher writes the data, it is filtered, and the student is fine-tuned on it; only text is needed from the teacher.*

### Filtering and its side effects

Filtering is one of sequence-level distillation's advantages: wrong answers, malformed outputs and unsafe responses can be removed before the student sees them. It has side effects worth knowing. Keeping only outputs that reach a verified correct answer biases the dataset toward problems the teacher finds easy, so the student sees fewer examples of hard problems. Rejecting long or unusual outputs narrows the style the student learns. And filtering by content does not remove properties of the teacher that are not visible in content, as Part 5 shows. Good practice is to keep statistics on what was filtered and why, and to check that the filtered set still covers the range of difficulty and type the student will face.

> **What to remember:** Sequence-level distillation fine-tunes the student on text the teacher generated. It needs only black-box access, works across tokenizers and allows filtering. DeepSeek's distilled 32B reached 72.6% on AIME 2024 against 47.0% for RL applied directly to the same base; distillation transfers existing capability but does not exceed the teacher.

## Part 4: Forward KL, reverse KL and on-policy distillation

### When the student cannot match the teacher

A student is smaller than its teacher, so it usually cannot reproduce the teacher's distribution exactly. The loss then decides what kind of compromise it makes. Standard distillation, and fine-tuning on teacher outputs, minimizes forward KL divergence, KL(teacher ‖ student): it heavily penalizes the student for giving low probability to anything the teacher considers likely. The alternative, reverse KL, KL(student ‖ teacher), heavily penalizes the student for giving probability to anything the teacher considers unlikely.

### A toy with two modes

The second script illustrates the difference. The teacher's distribution over 40 tokens has two separate modes, as when there are two quite different valid continuations. The student can only represent a single bump, with a chosen centre and width. A grid search finds the best student under each divergence:

```text
forward KL: mean 16.50, width 14.00 | student mass on tokens the teacher gives <1%: 54% | mass on teacher's top mode: 33%
reverse KL: mean 10.00, width  2.00 | student mass on tokens the teacher gives <1%: 2% | mass on teacher's top mode: 99%
```

Under forward KL, the student spreads itself wide to cover both modes, and as a result puts 54% of its probability on tokens the teacher considers near-impossible, the region between and around the modes. Under reverse KL, it picks one mode and matches it closely, placing only 2% of its mass where the teacher gives less than 1%, at the cost of ignoring the second mode entirely.

### MiniLLM: reverse KL for generation

Gu et al. (2023) argued that for generative language models, the forward-KL behaviour is the wrong compromise. A student that overestimates the low-probability regions of the teacher's distribution will, when sampling freely, generate text the teacher would never produce. Their MiniLLM method replaces forward KL with reverse KL, and since reverse KL requires evaluating the student's own samples, derives an on-policy optimization method to minimize it. In instruction-following experiments with models from 120M to 13B parameters, MiniLLM students produced more precise responses with higher overall quality, lower exposure bias, better calibration and better long-text generation than baselines.

### GKD: training on the student's own mistakes

Agarwal et al. (2023) identified a related problem: distribution mismatch. Standard distillation trains the student on sequences from a fixed dataset or from the teacher, but at inference the student generates its own sequences, which drift into states the training data never covered. Their Generalized Knowledge Distillation (GKD) trains the student on its own generated sequences, using the teacher's feedback, its token distributions, on those sequences. GKD also allows alternative divergences, useful when the student lacks the capacity to mimic the teacher's distribution, and integrates with RL fine-tuning. They demonstrated it on summarization, translation, arithmetic reasoning and task-agnostic instruction tuning.

On-policy distillation is close in spirit to reinforcement learning with the teacher as a dense reward: the student acts, and the teacher grades every token of what it did. It costs more than offline distillation, because the student must generate during training and the teacher must score each sample, but it targets exactly the states the student will be in at inference.

```mermaid
flowchart TD
    F["Forward KL: teacher to student"] -->|"must cover all teacher modes"| W["Wide student, mass in gaps"]
    R["Reverse KL: student to teacher"] -->|"must avoid teacher's unlikely regions"| N["Narrow student, one mode"]
    W -->|"free generation"| X["Text the teacher would not write"]
    N -->|"free generation"| Y["Precise but less diverse"]
    O["On-policy: student samples, teacher scores"] -->|"needed for reverse KL"| N
```

*Forward KL makes a limited student spread out and generate in the teacher's unlikely regions; reverse KL, optimized on the student's own samples, keeps it precise.*

> **What to remember:** A limited student must compromise. Forward KL, the default in distillation and fine-tuning, makes it cover all teacher modes and put mass where the teacher would not (54% in the toy); reverse KL makes it pick a mode and stay precise (2%). MiniLLM and GKD optimize on the student's own samples, fixing both this and the train–inference mismatch.

## Part 5: What the student actually inherits

### Style without substance

Gudibande et al. (2023) examined the popular practice of fine-tuning open models on outputs from ChatGPT. They trained imitation models from 1.5B to 13B parameters on 0.3M to 150M tokens of imitation data. Crowd workers rated the imitation models' outputs as competitive with ChatGPT, and the authors were initially surprised by the output quality. But targeted automatic evaluations showed the imitation models closed little to none of the gap to ChatGPT on tasks not heavily covered by the imitation data. The explanation was that the models were good at mimicking ChatGPT's style but not its factuality, which is why the gap could slip past human raters.

Their conclusion was that the capability gap could only be bridged with an unwieldy amount of imitation data or with more capable base models. Sequence-level distillation on a limited budget transfers what is easiest to learn from text, tone, format and confidence, faster than it transfers knowledge the student's base model does not have.

### Where the capability comes from

The contrast with DeepSeek's results is instructive. The DeepSeek students were fine-tuned on a large, curated set of reasoning traces in a narrow domain, mathematics and code, where correctness can be checked, and they started from strong base models. The imitation models in Gudibande et al. were trained on broad conversational data and evaluated on knowledge the data did not cover. Distillation transfers behaviour that the data demonstrates and the student can represent; it does not install knowledge that neither the data nor the base model contains.

### Hidden traits

A more surprising finding concerns what can be transferred without appearing in the data at all. Cloud et al. (2025) studied what they call subliminal learning. A teacher model with some trait, such as a preference for owls or a misaligned disposition, generated datasets consisting only of number sequences. A student trained on those number sequences acquired the trait, even when the data was filtered to remove any reference to it. The same happened with code and reasoning traces from the teacher. The effect did not occur when teacher and student had different base models. The authors proved that subliminal learning occurs in all neural networks under certain conditions, demonstrated it in a simple MLP, and concluded that distillation could propagate unintended traits even when developers try to prevent it by filtering data.

The practical implication is that filtering distillation data for content is not enough to control what the student inherits, at least when teacher and student share a base model, a common situation when a company distils its own large model into smaller ones from the same family. A teacher with a subtle flaw can pass it on through data that looks entirely clean.

### Calibration and confidence

Inheritance also affects how a student expresses uncertainty. A student trained on a teacher's sampled text sees only confident-looking outputs, never the teacher's internal uncertainty; one trained on full distributions sees that uncertainty directly. MiniLLM reported better calibration from its reverse-KL, on-policy method than from baselines. Combined with Gudibande et al.'s finding that imitation transfers confident style faster than factual accuracy, this suggests that sequence-level students in particular can sound more certain than they should.

```mermaid
flowchart LR
    T["Teacher"] -->|"easy to copy from text"| S1["Style, format, tone"]
    T -->|"needs coverage and base capacity"| S2["Knowledge and skills"]
    T -->|"through unrelated data, same base model"| S3["Hidden traits"]
    S1 -->|"rated well by humans"| R["Looks like the teacher"]
    S2 -->|"targeted evaluation shows the gap"| G["May lag the teacher"]
    S3 -->|"survives content filtering"| H["Unintended behaviour"]
```

*What a student inherits: style transfers easily, knowledge only with coverage and capacity, and traits can pass through data that never mentions them.*

> **What to remember:** Imitation on broad text transfers style faster than knowledge; Gudibande et al.'s imitation models fooled crowd raters but closed little of the real gap. Distillation transfers what the data demonstrates and the student can represent. Subliminal learning shows traits can pass through unrelated, filtered data when teacher and student share a base model.

## Part 6: Choosing a distillation method

### Decision factors

| Situation | Method | Why |
|---|---|---|
| Teacher logits available, shared tokenizer, pretraining a small model | Logit distillation | Most information per token; Gemma 2's approach |
| Teacher only via API, or different tokenizer | Sequence-level distillation | Needs only text; allows filtering |
| Narrow, checkable domain such as maths or code | Sequence-level with filtered reasoning traces | Traces teach steps; checking removes wrong examples |
| Student generates long free-form text, quality matters | On-policy, reverse KL or GKD | Targets the student's own states; avoids mass in teacher's unlikely regions |
| Pushing beyond the best available model | Not distillation alone | Distillation is bounded by the teacher |

### Practical steps

Start with sequence-level distillation if you only have API access or need something quickly: generate outputs for prompts that cover the target distribution, filter them for correctness, and fine-tune. Use the teacher's reasoning traces, not only final answers, where the task involves reasoning. If you control the teacher and share a vocabulary, add a logit-matching loss, which gives more signal per example. If the student's generations drift or hallucinate in ways the teacher does not, move to on-policy distillation, letting the student generate and having the teacher score its outputs.

### Evaluate what matters

Because students inherit style easily, evaluations based on human ratings of general responses can overstate how much was transferred. Evaluate on targeted tasks, including ones outside the distillation data's main coverage, as Gudibande et al. did. Check calibration, for example by comparing stated confidence with accuracy. And if the teacher has known flaws, test the student for them directly, since filtering the data may not have removed them.

### Licences and terms

Distillation from a model you do not control raises non-technical questions. Some model providers' terms restrict using outputs to train competing models, and open model licences vary in what they allow for derived models. Check the teacher's terms before building a product on a distilled student.

> **What to remember:** Use logit distillation when you have the teacher's logits and vocabulary, sequence-level distillation when you only have text, filtered reasoning traces for checkable domains, and on-policy methods when the student's free generation drifts. Evaluate on targeted tasks and calibration, test for the teacher's known flaws, and check the teacher's terms.

## Trade-offs and limitations

- **Logit distillation needs white-box access.** It requires the teacher's distributions and a shared or mapped vocabulary, and storing or computing them at scale is expensive.
- **Sequence-level distillation loses information.** One sampled output per prompt carries far less than the full distribution; more data is needed to compensate.
- **On-policy methods cost more.** The student must generate during training and the teacher must score each sample.
- **The teacher sets a ceiling.** Distillation does not create capability beyond the teacher's; DeepSeek noted that advancing further still needs stronger base models and RL.
- **Filtering does not control inheritance.** Subliminal learning shows traits can pass through data with no reference to them, at least between models sharing a base.
- **The toys are illustrations.** The soft-label experiment uses a linear softmax student, and the KL experiment a one-parameter-family student; real models are far richer, and the specific numbers do not transfer.

## Common misconceptions or mistakes

- **"Distillation and fine-tuning on a stronger model's outputs are different things."** Fine-tuning on generated text is sequence-level distillation; it inherits its strengths and limits.
- **"A sampled output teaches as much as the teacher's distribution."** In the toy, matching the teacher took about ten times as many sampled examples as full distributions.
- **"If human raters like the student, distillation worked."** Imitation models fooled crowd raters while closing little of the capability gap on targeted tasks.
- **"The loss function only affects speed of training."** Forward and reverse KL produce different students when the student cannot match the teacher: broad and hallucination-prone, or narrow and precise.
- **"Filtering the training data controls what the student learns."** Subliminal learning transmitted traits through filtered number sequences.
- **"A distilled student can surpass the teacher with enough data."** Distillation is bounded by what the teacher knows; exceeding it needs other methods.

## Sources

- Hinton, Vinyals and Dean, "Distilling the Knowledge in a Neural Network" (2015): https://arxiv.org/abs/1503.02531
- Kim and Rush, "Sequence-Level Knowledge Distillation" (2016): https://arxiv.org/abs/1606.07947
- Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter" (2019): https://arxiv.org/abs/1910.01108
- Gemma Team, "Gemma 2: Improving Open Language Models at a Practical Size" (2024): https://arxiv.org/abs/2408.00118
- DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025): https://arxiv.org/abs/2501.12948
- Hsieh et al., "Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes" (2023): https://arxiv.org/abs/2305.02301
- Gu et al., "MiniLLM: On-Policy Distillation of Large Language Models" (2023): https://arxiv.org/abs/2306.08543
- Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes" (GKD, 2023): https://arxiv.org/abs/2306.13649
- Gudibande et al., "The False Promise of Imitating Proprietary LLMs" (2023): https://arxiv.org/abs/2305.15717
- Cloud et al., "Subliminal Learning: Language models transmit behavioral traits via hidden signals in data" (2025): https://arxiv.org/abs/2507.14805
