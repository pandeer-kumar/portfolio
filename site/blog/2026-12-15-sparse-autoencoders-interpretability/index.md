---
title: "Sparse autoencoders for interpretability: how they pull features out of superposition, and what they still miss"
hook: "Single neurons in a language model respond to unrelated things. Sparse autoencoders split activations into millions of features that mostly mean one thing each, enough to find a Golden Gate Bridge feature in Claude 3 Sonnet and steer with it. They also leave a lot unexplained."
domain: "Alignment and interpretability"
format: paper
tags: [interpretability, sparse-autoencoders, superposition, features, mechanistic-interpretability]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

Mechanistic interpretability tries to explain a neural network by breaking it into parts that can each be understood. The obvious parts are neurons, but in language models most neurons are polysemantic: one neuron responds to academic citations, English dialogue, HTTP requests and Korean text, with no common thread. Explaining the network neuron by neuron fails at the first step.

Sparse autoencoders (SAEs) are the method that changed this. An SAE is a second, small network trained to rewrite a model's internal activations as a sum of a few directions chosen from a much larger dictionary. Each direction, called a feature, tends to respond to one recognizable thing. Anthropic's 2023 paper "Towards Monosemanticity" applied the method to a small model; its 2024 follow-up "Scaling Monosemanticity" found millions of features in Claude 3 Sonnet, including features for specific places, people, code errors and deception, and showed that turning a feature up changes the model's behaviour in the way its label predicts.

This article explains why neurons are polysemantic, how an SAE is built and trained, what a small experiment shows about the trade-off at its core, what the large-scale results found, and where the method falls short. The shortfalls are real: SAEs miss many concepts, leave part of every activation unexplained, and in at least one careful test did not beat simple baselines at a practical task.

```mermaid
flowchart LR
    M["Language model"] -->|"record activations at one layer"| A["Activation vectors"]
    A -->|"train to reconstruct sparsely"| S["Sparse autoencoder"]
    S -->|"decoder columns"| F["Dictionary of feature directions"]
    F -->|"look at top-activating text"| I["Human or automated labels"]
    F -->|"clamp a feature during a forward pass"| B["Change in model behaviour"]
    I -->|"compare"| B
```

*An SAE is trained on one layer's activations; its features are then labelled from the text that activates them and checked by steering the model with them.*

## Part 1: Why neurons are the wrong unit

Before an SAE makes sense, the problem it solves has to be clear.

### Polysemantic neurons

"Towards Monosemanticity" opens with examples: in the vision model Inception v1, a single neuron responds to both cat faces and fronts of cars; in a small language model, a single neuron responds to a mixture of academic citations, English dialogue, HTTP requests and Korean text. Neurons like these are not rare oddities. In language models they are the norm, and they make it impossible to describe what a layer computes in terms of what its neurons do.

### Superposition: more features than dimensions

The leading explanation is superposition. A model's layer has a fixed number of dimensions, say 4,096. The number of concepts a language model would benefit from tracking, such as specific entities, syntactic roles, languages, code constructs and topics, is far larger. Anthropic's "Toy Models of Superposition" (Elhage and colleagues, 2022) showed in small, fully understood networks that when features are sparse, meaning each is present in only a small fraction of inputs, a network can store more features than it has dimensions by giving each one a direction that is not perpendicular to the others.

The cost is interference: when two features whose directions overlap are present together, each looks slightly like the other. If features are rarely present at the same time, the interference is rare, and the network accepts it in exchange for representing many more concepts. The toy models showed a phase change: as features become sparser, networks switch from representing only the most important features, one per dimension, to packing many features into superposition.

Superposition explains polysemanticity. A neuron is one coordinate axis. If dozens of feature directions each have a component along that axis, the neuron fires for all of them, and looking at it alone shows a confusing mixture.

### What would fix it

If activations are sums of a few feature directions out of a large set, the task is to find that set: a dictionary of directions such that every activation is approximately a sparse combination of them. This is dictionary learning, an old problem in signal processing, and an SAE is one way to solve it. The directions it finds are not tied to neurons, so they can be much more numerous than the layer's dimensions, which superposition requires.

```mermaid
flowchart TD
    C["Many concepts the model tracks"] -->|"each rarely present"| S["Stored as overlapping directions"]
    S -->|"more directions than dimensions"| L["Layer with d dimensions"]
    L -->|"each neuron is one axis"| N["Neuron sees parts of many directions"]
    N -->|"result"| P["Polysemantic neuron"]
    L -->|"dictionary learning"| D["Recover the directions themselves"]
```

*Superposition stores sparse features as overlapping directions; neurons read mixtures of them, so the directions have to be recovered directly.*

> **What to remember:** Neurons are polysemantic because models store more sparse features than they have dimensions, each as a direction that overlaps others. Interpretable units have to be recovered as directions, not read off neurons, and dictionary learning is the tool.

## Part 2: How a sparse autoencoder works

An SAE is simple to describe. The difficulty is in training it well and judging the result.

### The architecture

An SAE takes one activation vector *x* from a chosen layer of the model and does two things:

```text
encoder:  f = ReLU(W_enc · x + b_enc)        f has M entries, M much larger than d
decoder:  x̂ = W_dec · f + b_dec              each column of W_dec is one feature direction
loss:     ‖x − x̂‖²  +  λ · Σ |f_i|            reconstruction error plus a sparsity penalty
```

The encoder maps the *d*-dimensional activation to *M* feature activations, with *M* many times *d*: Anthropic's experiments used expansion factors from 1× to 256× in the first paper and up to about 34 million features for a production model. The ReLU keeps activations non-negative and makes most of them exactly zero. The decoder rebuilds the activation as a weighted sum of its columns, one column per feature.

The loss pulls in two directions. The reconstruction term wants *x̂* to equal *x*. The L1 penalty, the sum of absolute feature activations, wants as few features active as possible. With a large dictionary and no penalty, the SAE could reconstruct perfectly with a dense, uninterpretable code. With a strong penalty, it must explain each activation with a handful of features, which forces each feature to capture a common, reusable direction.

### What the features are

A trained SAE gives two views of each feature. Its decoder column is the direction in the model's activation space the feature writes; its encoder row determines when it fires. To learn what a feature means, researchers run the model over a large text sample, record where the feature activates most strongly, and look at those contexts. A feature whose top contexts all mention the Golden Gate Bridge, in several languages, is labelled accordingly. Labelling millions of features by hand is impossible, so it is usually done by a language model reading top-activating examples, and the labels are scored by how well they predict activations on new text.

### Training details that matter

The papers report several practical issues:

- **Dead features.** Some features stop firing during training and never recover, wasting dictionary capacity. "Towards Monosemanticity" periodically resampled dead features, resetting their weights toward inputs the SAE reconstructed poorly. In "Scaling Monosemanticity", roughly 2% of features were dead in the 1M-feature SAE, 35% in the 4M and 65% in the 34M.
- **Lots of data.** The first paper trained on 8 billion activation vectors from a one-layer model with a 512-neuron MLP.
- **Normalization.** Activations are scaled to a standard norm, and decoder columns are constrained to unit length, so the penalty cannot be dodged by shrinking activations while growing decoder weights.

> **What to remember:** An SAE encodes an activation into many non-negative feature activations, decodes it as a weighted sum of feature directions, and is trained to reconstruct accurately while keeping few features active. Features are labelled from the text that activates them most.

## Part 3: The trade-off in a small experiment

The tension between reconstruction and sparsity is the heart of SAE design. A small experiment makes it concrete, because unlike in a real model, the true features are known.

### Setup

The script builds 48 random feature directions in a 16-dimensional space, three times more features than dimensions, which is superposition. Each input is a sum of whichever features are active, each active 4% of the time with a random strength, so an average input contains about two features. It then asks whether neurons, PCA directions or an SAE recover the 48 true directions, scoring each true feature by its best cosine similarity with any learned direction.

```python
# Superposition in miniature, then a sparse autoencoder that recovers the hidden features.
import numpy as np
rng = np.random.default_rng(0)

D, F, P_ACTIVE = 16, 48, 0.04            # 16-dim activations, 48 true features, each on 4% of the time
true_dirs = rng.normal(size=(F, D)); true_dirs /= np.linalg.norm(true_dirs, axis=1, keepdims=True)

def sample(n):
    on = rng.random((n, F)) < P_ACTIVE
    mags = rng.uniform(0.5, 1.5, size=(n, F))
    return (on * mags) @ true_dirs, on        # activations are sparse sums of feature directions

# Sparse autoencoder: f = ReLU(W_e x + b_e), x_hat = W_d f + b_d, loss = |x - x_hat|^2 + lam * |f|_1
# trained with Adam for 6,000 steps of 512 inputs; decoder columns renormalized to unit length each step
```

```text
48 features packed into 16 dimensions; average features active per input: 1.9
  neurons (standard basis)   mean best cosine 0.53, features matched above 0.9: 0%
  PCA directions             mean best cosine 0.57, features matched above 0.9: 0%

sparse autoencoder with 96 latents, sweeping the sparsity penalty:
  penalty   variance explained   active latents per input   dead latents   mean best cosine   features matched >0.9
      0.0               100.0%                       53.6             0%               0.62                      0%
     0.02                99.8%                       30.4             4%               0.76                      2%
      0.1                97.6%                       21.3             0%               0.82                      6%
      0.3                90.0%                       10.3             3%               0.91                     69%
      1.0                61.9%                        2.7             2%               0.94                     92%
```

### What it shows

Neurons and PCA find none of the features. That is expected: with 48 features in 16 dimensions, no set of 16 directions can match 48, and PCA finds directions of high variance, which are blends of many features.

The SAE rows show the trade-off directly. With no penalty, the SAE reconstructs perfectly and uses 54 of its 96 latents on every input: a dense code, no better than PCA at finding features. As the penalty rises, fewer latents fire per input and the learned directions line up with the true features: at a penalty of 1.0, 92% of true features have a learned direction within cosine 0.9, and about 2.7 latents fire per input, close to the true 1.9. But reconstruction drops to 62% of variance explained.

Part of that loss is shrinkage, a known side effect of the L1 penalty: since the penalty charges for activation size, the SAE systematically under-reports how strongly each feature is present, so reconstructions are too small even when the right features are chosen. The script measures it by comparing the size of the reconstruction, ignoring the bias, with the size of the true activation:

```text
shrinkage: size of the reconstruction relative to the true activation
  penalty  0.0: reconstruction norm / true norm = 1.06
  penalty  0.3: reconstruction norm / true norm = 0.74
  penalty  1.0: reconstruction norm / true norm = 0.42
```

At the penalty that recovered 92% of features, reconstructions are less than half the true size. The features are right; their strengths are not. This matters for any use that depends on how strongly a feature is active, such as ranking features by importance or steering by a calibrated amount, and it is the specific problem that the newer activation functions below set out to remove.

The middle setting, 0.3, finds most features and keeps 90% of the variance; no setting does both perfectly.

```mermaid
flowchart LR
    W["Weak sparsity penalty"] -->|"many latents per input"| R1["Accurate reconstruction, blended features"]
    S["Strong sparsity penalty"] -->|"few latents per input"| R2["Clean features, poor reconstruction"]
    R1 -->|"too dense to interpret"| G["The useful range lies between"]
    R2 -->|"shrinkage hides real activation"| G
```

*Sparsity and faithfulness pull against each other; every SAE is a chosen point on that curve.*

### How newer SAEs improve the trade-off

The trade-off curve, variance explained against the number of active features, is the standard way to compare SAE designs, and two changes moved it.

OpenAI's "Scaling and evaluating sparse autoencoders" (Gao and colleagues, 2024) replaced the L1 penalty with a TopK activation: keep exactly the *k* largest feature activations for each input and zero the rest. Sparsity is then set directly, there is no penalty to shrink activations, and tuning is simpler. With modifications that left few dead latents even at the largest scale, they found clean scaling laws in autoencoder size and sparsity, and trained a 16-million-latent SAE on GPT-4 activations over 40 billion tokens.

Google DeepMind's JumpReLU SAEs (Rajamanoharan and colleagues, 2024) replace the ReLU with a function that outputs zero below a learned threshold and the full value above it, and train the number of active features directly rather than through an L1 proxy, avoiding shrinkage. They report better reconstruction at a given sparsity on Gemma 2 9B than Gated and TopK SAEs, without losing interpretability in manual and automated studies. DeepMind then released Gemma Scope, JumpReLU SAEs for every layer and sub-layer of Gemma 2 2B and 9B and selected layers of 27B, so researchers outside large labs could use SAEs without training them.

> **What to remember:** Neurons and PCA cannot recover features in superposition; an SAE can, but only by trading reconstruction for sparsity: in the toy run, 92% of features recovered at 62% variance explained. TopK and JumpReLU activations improve that trade-off by setting sparsity directly instead of penalizing it.

## Part 4: What large SAEs found

The case for SAEs rests on results from production-scale models.

### Claude 3 Sonnet's features

"Scaling Monosemanticity" (Templeton and colleagues, 2024) trained three SAEs, with about 1 million, 4 million and 34 million features, on the residual stream halfway through Claude 3 Sonnet. The authors chose the residual stream because it is smaller than the MLP layers, making SAEs cheaper, and because it may reduce what they call cross-layer superposition; they chose the middle layer expecting abstract features there. They used scaling laws to choose the number of training steps for the 34M SAE. In all three, fewer than 300 features were active on an average token, and reconstruction explained at least 65% of the variance of the activations.

The features were often highly abstract. Many were multilingual, responding to the same concept across languages, and multimodal, responding to images of a concept as well as text about it. The paper lists features for famous people, countries and cities, type signatures in code, and a range of safety-relevant topics: unsafe code, bias, sycophancy, deception and power seeking, and dangerous or criminal information. It also found feature splitting: a concept represented by one feature in the 1M SAE appeared as several more specific features in larger SAEs, so dictionary size acts like a zoom level.

### Steering: features cause behaviour

Finding a feature that fires on Golden Gate Bridge text shows correlation. To test whether the model uses the feature, the authors clamped features to artificially high or low values during the forward pass. Clamping the Golden Gate Bridge feature to 10 times its maximum observed activation made the model start to identify itself as the Golden Gate Bridge. Clamping a transit infrastructure feature to 5 times its maximum made the model mention a bridge where it otherwise would not. The paper reports that the same kind of intervention can modify the model's outputs more broadly, force it to make specific errors, and circumvent its safeguards. Among the features it catalogues are ones for producing scam emails and for sycophantic praise, both of which bear directly on safety.

This is the stronger evidence. A feature whose label predicts both when it fires and what happens when it is forced on is describing something the model actually computes with.

```mermaid
sequenceDiagram
    participant P as Prompt
    participant M as Model layers
    participant S as SAE at middle layer
    participant O as Output
    P->>M: forward pass to the middle layer
    M->>S: residual stream activation
    S->>S: encode, set one feature to 10x its maximum
    S->>M: decode and replace the activation
    M->>O: remaining layers run on the edited activation
    Note over O: behaviour shifts toward the clamped feature's concept
```

*Steering replaces the model's activation with the SAE reconstruction after editing one feature, then lets the rest of the model run; the change in output tests the feature's label.*

### What the features still miss

The same paper is direct about gaps. Claude 3 Sonnet can list all of London's boroughs and name tens of streets in many of them, but the authors found features for only about 60% of the boroughs in the 34M SAE. Their conclusion is that the model contains many more features than they found, and that a complete dictionary would need to be much larger, or the remaining concepts are represented in ways an SAE at one layer does not capture.

Then there is the unexplained variance. "At least 65% of variance explained" means up to a third of the activation's variance is not captured by the features. Researchers call this the dark matter of the model: the part of the computation that the dictionary does not describe. If an important behaviour depends on it, no feature will show it.

### How features are labelled and scored

With millions of features, interpretation has to be automated, and the method shapes what "interpretable" means in these papers. The usual procedure has two steps. An explainer model reads a feature's top-activating text excerpts, with the activating tokens highlighted, and writes a short description. A second step tests that description: a model is given the description and new text, and asked to predict where the feature fires. The correlation between predicted and actual activations is the feature's interpretability score. "Scaling Monosemanticity" used a version of this to compare features against neurons across many examples, and found features far more interpretable on that measure.

The scoring has known blind spots. A description that captures the strongest activations scores well even if weaker activations, which are far more numerous, follow a different pattern. A feature that fires on a broad but coherent concept can score lower than a narrow one even if it is more useful. And the score says nothing about what the feature does downstream, which is why the papers pair it with steering experiments. The paper's own framing is that each feature's interpretation must establish two things: when the feature is active, the concept is reliably present (specificity), and intervening on the feature produces the related behaviour (influence on behaviour).

### Other results

Cunningham and colleagues (2023) independently showed SAEs learn features that are more interpretable and monosemantic than directions found by other methods, measured with automated interpretability scoring. They also showed SAE features could pinpoint the components responsible for a model's behaviour on the indirect object identification task more precisely than previous decompositions. The OpenAI paper introduced metrics beyond reconstruction, including recovery of hypothesized features, explainability of activation patterns and sparsity of downstream effects, and found that all of them improved with autoencoder size.

> **What to remember:** SAEs on Claude 3 Sonnet found millions of abstract, multilingual features, and clamping a feature changed behaviour as its label predicted. But the 34M SAE explained at least 65% of variance, not all, and covered only about 60% of London boroughs the model knows.

## Part 5: Limits and open questions

The excitement around SAEs in 2023 and 2024 was followed by careful testing, and the results temper the strongest claims.

### Do SAEs help with practical tasks?

Kantamneni and colleagues ("Are Sparse Autoencoders Useful? A Case Study in Sparse Probing", 2025) asked a practical question. A probe is a simple classifier trained on a model's activations to detect a concept. If SAE features really are the model's concepts, training probes on them should help in hard settings: little data, class imbalance, noisy labels, or a shift between training and test data. They tested exactly that.

The result was mostly negative. SAEs occasionally beat baselines on individual datasets, but the authors could not build ensembles combining SAEs with baselines that consistently outperformed ensembles of baselines alone. Uses that initially looked promising, like finding spurious correlations, detecting poor dataset quality and training multi-token probes, could be matched with simple non-SAE baselines. Their conclusion is that interpretability methods must be evaluated on downstream tasks against strong baselines, not only by how interpretable their features look.

### Why features may not be the model's units

Several issues explain why SAE features may not match what the model actually uses:

- **The dictionary depends on choices.** Feature splitting shows that dictionary size changes which features appear. The sparsity level, the layer, and the training data change them too. There is no single canonical set of features to find, only decompositions that are more or less useful.
- **Sparsity is a bias, not a guarantee.** The SAE finds the sparsest description it can, which encourages features that look clean to humans. The model is not trained to be sparse in that dictionary, so clean-looking features may combine or split the model's own variables.
- **One layer at a time.** An SAE describes one layer's activations. Explaining a computation requires connecting features across layers, and features at different layers do not line up automatically. Anthropic's 2025 circuit-tracing work moves in this direction: instead of an SAE that reconstructs one layer's activations, it trains a cross-layer transcoder that replaces the model's MLP layers with interpretable features, and traces how those features influence each other from input to output in what it calls attribution graphs. It applies the method to an 18-layer model and, in a companion paper, to Claude 3.5 Haiku.
- **Reconstruction changes behaviour.** Replacing activations with SAE reconstructions degrades the model's predictions, because the unexplained part is lost. Any explanation built on the SAE is an explanation of a slightly different model.

### Where SAEs are useful today

None of this makes SAEs useless; it narrows what they are good for:

- **Exploration and hypothesis generation.** Browsing features is a fast way to find what concepts a model represents, including unexpected ones, which can then be tested with other methods.
- **Steering and auditing.** Features give a handle for testing how a concept affects behaviour, as the clamping experiments showed, and for looking for representations of safety-relevant concepts.
- **Building blocks for circuits.** Features are better starting units than neurons for tracing how a model computes an answer, even if the circuit has to be checked.

### A practical workflow

For someone who wants to use SAEs on an open model, released dictionaries like Gemma Scope remove the most expensive step. A sensible workflow, built around the evidence above, looks like this:

1. **Pick the layer and size deliberately.** Middle layers tend to hold more abstract features; early layers hold more token-level ones. Smaller dictionaries give coarser features, larger ones split them. Try more than one size before concluding a concept is or is not represented.
2. **Check the reconstruction cost first.** Replace the layer's activations with the SAE's reconstruction and measure how much the model's loss rises on your data. If it rises a lot, explanations built on the SAE describe a noticeably different model.
3. **Find candidate features from both directions.** Search for features whose top activations match a concept you care about, and also look at which features are most active on the specific inputs whose behaviour you want to explain.
4. **Test labels by intervention.** Clamp or remove a candidate feature and see whether the behaviour changes as the label predicts. A label that survives this is worth much more than one that only reads well.
5. **Compare with a plain baseline.** If the goal is detection or monitoring, train a linear probe on the raw activations for the same concept and compare. Use the SAE where it wins or where its interpretability is the point.

```mermaid
flowchart TD
    Q["Question about a model"] -->|"what concepts does it represent?"| E["SAE features: good for exploration"]
    Q -->|"does concept X change behaviour?"| S["Steer with the feature, then verify"]
    Q -->|"detect concept X reliably"| P["Compare SAE probe against a plain linear probe"]
    Q -->|"explain a full computation"| C["Features across layers, with unexplained remainder"]
    P -->|"often"| B["Plain probe is as good"]
```

*SAEs are strongest as a tool for discovery and steering; for detection tasks, plain probes are the baseline to beat.*

> **What to remember:** In a careful test on probing tasks, SAEs did not consistently beat simple baselines. Their dictionaries depend on size, sparsity and layer, and they leave part of each activation unexplained. They are most useful for exploring what a model represents and testing concepts by steering.

## Trade-offs and limitations

- The toy experiment has true features that are exactly sparse, linear and independent, which is the assumption SAEs are built on. Real models need not satisfy it, so the toy's clean recovery at high sparsity overstates what is possible on real activations.
- The toy SAE uses the original L1 design; TopK and JumpReLU SAEs reach better points on the reconstruction–sparsity trade-off, so the specific numbers should not be read as current practice.
- Feature labels come from the text that activates a feature most strongly. A feature may behave differently at weaker activations, so labels describe the strongest cases more reliably than the typical ones.
- Large SAEs are expensive: training on billions of activations and storing millions of features costs compute comparable to a fraction of the model's own training, which limits who can study frontier models this way.
- Steering results are demonstrations on chosen features; they show that some labels are causally accurate, not that all of them are.

## Common misconceptions or mistakes

- **"Each SAE feature is a concept the model has."** It is a direction the SAE found useful for sparse reconstruction. Many correspond well to concepts; the set as a whole depends on size, sparsity and layer.
- **"SAEs explain the model."** The 34M-feature SAE on Claude 3 Sonnet explained at least 65% of variance, not all of it, and the unexplained part can carry important computation.
- **"A clean-looking feature is a good feature."** Interpretability scores and steering demos are evidence, but downstream tests against simple baselines are what show usefulness, and those have been mixed.
- **"Bigger SAEs find all the features eventually."** Larger dictionaries split features and find more, but dead features grew to 65% in the 34M SAE, and coverage gaps like the London boroughs remained.

## Sources

- Elhage et al., "Toy Models of Superposition" (Anthropic, 2022): https://arxiv.org/abs/2209.10652
- Bricken et al., "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" (Anthropic, 2023): https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Templeton et al., "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet" (Anthropic, 2024): https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models" (2023): https://arxiv.org/abs/2309.08600
- Gao et al., "Scaling and evaluating sparse autoencoders" (OpenAI, 2024): https://arxiv.org/abs/2406.04093
- Rajamanoharan et al., "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders" (Google DeepMind, 2024): https://arxiv.org/abs/2407.14435
- Lieberum et al., "Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2" (Google DeepMind, 2024): https://arxiv.org/abs/2408.05147
- Ameisen et al., "Circuit Tracing: Revealing Computational Graphs in Language Models" (Anthropic, 2025): https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Kantamneni et al., "Are Sparse Autoencoders Useful? A Case Study in Sparse Probing" (2025): https://arxiv.org/abs/2502.16681
