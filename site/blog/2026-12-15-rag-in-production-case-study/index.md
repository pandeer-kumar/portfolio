---
title: "Scaling a RAG system in production: what broke and what fixed it at DoorDash, with LinkedIn's retrieval lesson"
hook: "DoorDash's support chatbot cut hallucinations by 90% and severe compliance issues by 99%, not with a better model but with a two-tier guardrail, an LLM judge built from reading thousands of transcripts, and regression tests on every prompt change. LinkedIn's matching lesson: chunking threw away the structure that answered the question."
domain: "Production case studies"
format: case-study
tags: [rag, production, guardrails, llm-evaluation, customer-support]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

Retrieval-augmented generation, RAG, is the most common way to put a language model in front of customers: retrieve relevant documents, put them in the prompt, and have the model answer from them. A demo takes an afternoon. A system that thousands of people rely on every day takes much longer, and the published accounts of what that work involved are more useful than most tutorials, because they describe what actually went wrong.

This case study follows DoorDash's account of building a RAG-based support chatbot for Dashers, the independent contractors who deliver orders, published on its engineering blog in September 2024. It is unusually specific about the failures it met and the systems it built to deal with them. A second, shorter case from LinkedIn's customer-service team, published as a research paper, covers a failure DoorDash's account does not focus on: what is lost when documents are chopped into chunks for retrieval.

The two accounts share a lesson. In both, the large improvements came from engineering around the model, in retrieval structure, checking, evaluation and process, rather than from a better model. All figures below are as the companies reported them; neither account publishes enough detail to reproduce its numbers, and the illustrative models in this article are labelled as such.

```mermaid
flowchart LR
    D["Dasher's messages"] -->|"summarize the issue"| S["Issue summary"]
    S -->|"find similar resolved cases"| R["Relevant KB articles"]
    R -->|"fill the prompt template"| G["LLM draft response"]
    G -->|"check grounding and policy"| GR["LLM Guardrail"]
    GR -->|"passes"| U["Shown to the Dasher"]
    GR -->|"fails"| H["Retry or hand to a human agent"]
    U -->|"sampled transcripts"| J["LLM Judge and human review"]
    J -->|"fixes to KB, retrieval, prompts"| R
```

*DoorDash's system as its write-up describes it: a RAG pipeline, an online guardrail on every response, and an offline judge whose findings feed back into the knowledge base, retrieval and prompts.*

## Part 1: The starting point and why RAG

### The problem

When Dashers run into trouble during a delivery, they can contact DoorDash support. The existing automated system was flow-based: it relied on pre-built resolution paths, so only a small subset of issues could be resolved automatically. DoorDash had a good collection of knowledge-base articles, but three things limited them. The relevant article was hard to find. Finding the useful information within an article took time. And the articles were all in English, while many Dashers preferred another language.

Those three problems are close to a definition of what RAG is for. Retrieval finds the relevant article; the language model extracts and states the part that matters; and the model can answer in the Dasher's language from English sources.

### The pipeline

The RAG pipeline the write-up describes has three steps. Because a Dasher's issue is usually spread across several messages and follow-up questions, the system first condenses the whole conversation into a summary of the core problem. It then uses the summary to search historical data for the top N similar cases that were previously resolved with information from knowledge-base articles, and each matched case brings its article with it. Finally, the articles, the summary and the conversation fill a prompt template, and the model generates the response.

The retrieval step is worth noticing. It does not search articles directly by the Dasher's words; it searches past resolved cases and takes their articles. Past cases are phrased the way Dashers describe problems, so they match new issues better than articles written in the company's terminology would, and each one is already linked to an article that resolved it.

> **What to remember:** DoorDash's flow-based support covered only a small subset of issues, and its knowledge base was hard to search, hard to read quickly and English-only. Its RAG pipeline summarizes the conversation, retrieves similar resolved cases with their articles, and generates from those.

## Part 2: What broke

The write-up lists five challenges, each of which is general to production RAG.

### Ungrounded answers

The chatbot sometimes produced responses that diverged from the intended context: natural, plausible and wrong. DoorDash attributes many of these to outdated or incorrect DoorDash-related information the model absorbed in training from public discussions on sites such as Quora, Reddit and Twitter. When the retrieved article and the model's prior knowledge disagree, the model sometimes follows its prior. Users cannot tell.

### Summarization errors upstream

Retrieval depends on the issue summary, and the summary depends on understanding a multi-turn conversation in which the issue changes as it goes. The write-up stresses that the summarization must be highly accurate for the rest of the pipeline to work. An error here is invisible downstream: the retriever faithfully finds articles about the wrong problem, and the model faithfully answers it.

### Language drift

Because models are trained mostly on English, they occasionally ignored instructions to respond in another language, particularly when the prompt itself was in English. DoorDash reports this as infrequent and decreasing with larger models. It matters more than its frequency suggests, because answering in a language other than English was one of the reasons for building the system in the first place.

### Actions that disagree with words

The model could also take actions by calling APIs, and those calls had to be consistent with what the response said. A response that tells a Dasher one thing while the system does another is worse than either alone.

### Latency

Depending on the model and the size of the prompt, latency varied from under a second to tens of seconds, with larger prompts slower. Every fix that adds a model call, such as a check, a retry or a summary, adds to it.

```mermaid
flowchart TD
    C["Conversation"] -->|"summary wrong"| W1["Retrieves the wrong articles"]
    W1 -->|"answers the wrong question"| X["Bad response"]
    R["Right articles"] -->|"model prefers stale prior knowledge"| W2["Ungrounded answer"]
    W2 -->|"fluent but wrong"| X
    P["English prompt, other-language user"] -->|"instruction ignored"| W3["Wrong language"]
    W3 -->|"fluent but wrong"| X
    A["API call"] -->|"inconsistent with text"| W4["Says one thing, does another"]
    W4 -->|"fluent but wrong"| X
```

*The failure points sit at every stage, and several of them, such as a wrong summary, produce fluent responses that look correct.*

> **What to remember:** DoorDash met five failures: answers not grounded in the retrieved articles, often from stale prior knowledge; summarization errors that send retrieval to the wrong problem; replies in the wrong language; API actions inconsistent with the text; and latency from sub-second to tens of seconds.

## Part 3: Fix one, a guardrail on every response

### Two tiers instead of one

The LLM Guardrail is an online check applied to every response before the Dasher sees it. It checks that the response is grounded in the retrieved information, coherent with the conversation, and compliant with company policy. Its main job is catching hallucinations, responses unrelated or only partly related to the articles.

DoorDash first tried a more sophisticated guardrail model and found the added latency and token usage prohibitively expensive. It moved to two tiers. The first is a cheap, in-house semantic similarity check that compares the response with segments of the relevant articles using a sliding window; a response that closely matches an article is unlikely to be a hallucination. Only if this check flags a response does the second tier run: an LLM evaluator given the response, the articles and the conversation history, which judges groundedness, coherence and compliance, and explains its decision for debugging. A response must pass every check to be shown.

### Why two tiers pay off

The script below models the trade-off with assumed figures: 100,000 responses a day, a 20 ms similarity check, a 1.5-second judge call at $0.004, and 15% of responses flagged by the cheap check. None of these numbers come from DoorDash; they show the shape of the saving.

```python
R = 100_000                 # responses per day
cheap_ms, judge_ms = 20, 1500
judge_cost = 0.004          # dollars per judged response
flag_rate = 0.15            # share failing the cheap similarity check
for name, judged in [("LLM judge on every response", R), ("similarity check, judge if flagged", R * flag_rate)]:
    lat = cheap_ms * (name.startswith("similarity")) + judge_ms * judged / R
    print(name, judged, judged * judge_cost, lat)
```

```text
Guardrail per 100,000 responses (assumed costs):
design                             judge calls  cost/day  mean added latency
LLM judge on every response            100,000       400            1,500 ms
similarity check, judge if flagged      15,000        60              245 ms
  p95 added latency, two-tier: 1520 ms (any flagged response pays the judge); single-tier: 1500 ms
```

Under these assumptions, the two-tier design calls the judge on 15% of responses, cutting judge cost and mean added latency by about 85%. The tail does not improve: any response the cheap check flags still pays for the full judge, so the 95th-percentile latency is the same. The design is a bet that most responses are fine and that a cheap check can recognize most of the fine ones.

The cheap check has a blind spot that the design accepts. A response can be lexically similar to an article and still wrong, by negating a sentence or mixing up two conditions, and the similarity check will pass it. The design trades those misses for cost.

### When the guardrail fails a response

The guardrail's drawback is latency: generating, checking, and possibly retrying with another check, all before the Dasher sees anything. DoorDash's response is to treat failure as a handoff: because problematic responses are relatively few, defaulting to a human agent when the guardrail rejects a response preserves quality while keeping automation high.

DoorDash reports that the guardrail reduced overall hallucinations by 90% and cut potentially severe compliance issues by 99%.

```mermaid
flowchart LR
    G["Draft response"] -->|"sliding-window similarity to KB"| C{"Close match?"}
    C -->|"yes, most responses"| U["Show to Dasher"]
    C -->|"no"| J["LLM evaluator: grounded, coherent, compliant?"]
    J -->|"passes"| U
    J -->|"fails"| H["Retry or hand to human"]
    J -->|"rationale"| D["Debugging log"]
```

*The two-tier guardrail: a cheap similarity check clears most responses, an LLM evaluator examines the rest, and failures go to a person rather than to the user.*

> **What to remember:** DoorDash checks every response with a cheap similarity test and calls an LLM evaluator only on flagged ones, after a single heavier guardrail proved too slow and expensive. Failures go to human agents. It reports 90% fewer hallucinations and 99% fewer severe compliance issues.

## Part 4: Fix two, an evaluation loop built from transcripts

### Outcome metrics were not actionable

DoorDash could measure the chatbot through Dasher feedback, the rate at which conversations reached human agents, and delivery speed. None of these said what to fix. So the team manually reviewed thousands of chat transcripts and sorted quality problems into five areas: retrieval correctness, response accuracy, grammar and language accuracy, coherence with the context, and relevance to the Dasher's request.

### The LLM Judge

For each area, DoorDash built monitors, either by prompting a more capable model or by writing rule-based regular-expression metrics. The process for finding what to monitor is the transferable part. The judge is first asked open-ended questions about transcripts. The answers are summarized into common issues. High-frequency issues then become specific prompts or rules, effectively multiple-choice checks, for ongoing monitoring. Open-ended review finds problems; targeted checks track them.

A dedicated human team reviews random samples of transcripts, and the human and automated reviews are continuously calibrated against each other, so the judge's blind spots are found by people and the people's sampling is extended by the judge.

```mermaid
flowchart TD
    T["Sampled transcripts"] -->|"open-ended questions"| J["LLM Judge"]
    J -->|"answers summarized"| I["Common issues"]
    I -->|"frequent ones become"| M["Targeted prompts and regex rules"]
    M -->|"ongoing monitoring"| D["Quality dashboard by area"]
    H["Human reviewers on random samples"] -->|"calibrate"| J
    D -->|"points to"| F["KB, retrieval or prompt fixes"]
```

*The judge loop starts open-ended to discover failure types, then converts frequent ones into cheap targeted monitors, with human review keeping the judge honest.*

### Why start open-ended

The order matters. A judge given a fixed checklist from day one can only find the problems someone thought to list, and the problems that hurt a new system are usually the ones nobody anticipated, such as a stale policy repeated from a forum post, or a reply that is correct but answers the question the Dasher asked two messages ago. Open-ended questions, such as what is wrong with this response, if anything, cast a wide net at the cost of answers that must be summarized and clustered by people. Once an issue type recurs, a targeted check is cheaper, more consistent and easier to trend over time. The two kinds of question serve different purposes and are used in sequence: discovery first, then monitoring. Rules expressed as regular expressions fit where the failure is mechanical, such as a response in the wrong script or a missing required phrase, and cost nothing per call, which is why DoorDash uses them alongside model-based checks rather than sending everything to a model.

### What the loop fixed

The write-up names four sources of quality problems the loop surfaced: an insufficient knowledge base, inaccurate retrieval, model hallucination and suboptimal prompts. Human support agents act as subject-matter experts in fixing them.

- **The knowledge base.** Because the articles are the ground truth for responses, the judge's reviews drove updates to articles to remove misleading terminology, and a portal for maintaining articles was being built. Many apparent model failures were content failures.
- **Retrieval.** Two levers: query contextualization, condensing the query into a concise one while giving context through the conversation history, and choosing the best embedding model from a few candidates in the vector store.
- **Prompts.** Breaking complex prompts into smaller parts run in parallel where possible; stating desired actions with examples instead of using negative instructions, which models handle poorly; and using chain-of-thought prompting so the model's reasoning is visible, which helps find logic errors and hallucinations.

### Regression tests for prompts

The last piece is process. DoorDash uses an open-source evaluation tool, Promptfoo, like unit tests: any prompt change triggers a suite of predefined tests, and failing changes are blocked. Every newly identified issue is added to the suite. This turns the judge's discoveries into permanent protection, so a fix made in March is not silently undone by a prompt tweak in May.

> **What to remember:** Outcome metrics like feedback and escalation rate did not say what to fix, so DoorDash read thousands of transcripts, defined five quality areas, and built an LLM Judge that discovers issues with open-ended questions and tracks frequent ones with targeted checks. Fixes went into the knowledge base, retrieval and prompts, and every new issue became a blocking prompt regression test.

## Part 5: LinkedIn's lesson, chunking throws away structure

### The setting

LinkedIn's customer-service team faced a related problem: answering support questions from a large corpus of past issue tickets, of the kind kept in Jira. Its paper (Xu et al., 2024) describes the conventional approach: treat tickets as plain text, split them into chunks that fit the embedding model, retrieve the most similar chunks, and give them to the model. It names two limitations.

First, issue tickets have internal structure, fields such as summary, description and steps to reproduce, and they reference each other ("related to", "copied from", "caused by"). Flattening them into chunks loses that structure and hurts retrieval. Second, splitting long tickets into fixed-length segments separates related content: a ticket that describes the issue at the start and its solution at the end may be split so that the retrieved chunk omits the solution.

### The fix: a knowledge graph of tickets

LinkedIn parses each ticket into a tree of its sections, connects tickets to each other through explicit references and through high embedding similarity, and stores embeddings for the text-rich nodes. At question time, it finds the relevant tickets by embedding search, then uses the language model to translate the question into a graph query, in their example Cypher for Neo4j, that fetches the specific section needed, such as the steps to reproduce for the identified ticket. If the graph query fails, it falls back to ordinary text retrieval.

On a curated golden dataset, with GPT-4 and the E5 embedding model in both arms, mean reciprocal rank rose from 0.522 to 0.927, a 77.6% improvement, and BLEU from 0.057 to 0.377. In production, LinkedIn split its customer-service team randomly into two groups for about six months. The group with the tool had a median per-issue resolution time of 5 hours against 7 hours, a 28.6% reduction; the mean fell from 40 hours to 15 and the 90th percentile from 87 hours to 47.

### Why chunking loses answers

The script illustrates the second limitation with assumed ticket shapes: a problem description of 40–400 tokens, 0–800 tokens of discussion and logs, and a resolution of 20–200 tokens. A query matches the problem description, so the retrieved chunk is the one that starts with it; it contains the fix only if the whole ticket up to the end of the fix fits in the chunk.

```text
Share of retrieved units that contain the resolution, when the query matches the problem:
  fixed chunks of  256 tokens:  2.3%
  fixed chunks of  512 tokens: 23.2%
  fixed chunks of 1024 tokens: 85.8%
  ticket parsed into fields (problem -> resolution linked): 100.0% by construction
```

With 512-token chunks, under these assumptions, fewer than a quarter of retrieved chunks contain the answer, although the retrieval "succeeded" in finding the right ticket. Larger chunks help but dilute embeddings and fill the prompt. Linking problem and resolution as fields of one record makes the question moot. The numbers depend entirely on the assumed lengths; the mechanism does not.

```mermaid
flowchart LR
    T["Ticket: problem, discussion, fix"] -->|"fixed-size chunking"| C1["Chunk 1: problem"]
    T -->|"fixed-size chunking"| C2["Chunk 3: fix"]
    Q["Query matches problem"] -->|"retrieves"| C1
    C1 -->|"fix not included"| X["Incomplete answer"]
    T -->|"parse into fields"| G["Ticket node: problem linked to fix"]
    Q -->|"find ticket, query its fix field"| G
    G -->|"complete answer"| OK["Resolution returned"]
```

*Chunking can retrieve the right document and still miss the answer; parsing documents into linked fields keeps the question and its resolution together.*

DoorDash's retrieval design reaches a similar place by a different route: searching past resolved cases, each already linked to the article that resolved it, keeps the problem and the resolution connected without a graph.

> **What to remember:** LinkedIn found that chunking tickets lost both their internal structure and the link between problem and fix. Parsing tickets into a graph raised MRR from 0.522 to 0.927 and, in a six-month randomized split of the support team, cut median resolution time from 7 to 5 hours.

## Part 6: What transfers

### Lessons for any production RAG system

Reading the two accounts together gives a short list of practices with evidence behind them.

1. **Check every response before users see it, cheaply first.** A similarity check against the retrieved sources, escalating to a model judge only when it fails, made per-response checking affordable for DoorDash.
2. **Make failure a handoff, not an error.** Routing rejected responses to people kept quality high without giving up automation for the large majority of cases.
3. **Read transcripts before building metrics.** DoorDash's quality areas came from reading thousands of conversations; the judge's targeted checks came from open-ended questions. Outcome metrics showed that something was wrong but not what.
4. **Treat the knowledge base as part of the system.** Misleading terminology in articles caused failures that no prompt change could fix.
5. **Retrieve units that contain answers.** Searching past cases linked to articles, or parsing documents into linked fields, avoids retrieving the right document without the answer.
6. **Put every discovered failure in a regression suite.** Prompt changes are code changes and need tests that block regressions.
7. **Measure the business outcome with a control group.** LinkedIn's randomized split is the strongest evidence in either account that the system helped.

### What the accounts do not tell you

Both are written by the teams that built the systems, and neither is an independent evaluation. DoorDash reports relative reductions, such as 90% fewer hallucinations, without the base rates, volumes or how hallucinations were counted. LinkedIn's retrieval numbers come from a curated golden dataset whose size the summary figures do not convey, and its production comparison measures resolution time rather than answer quality. The models used have since been superseded. What holds up is the structure of the problems and the fixes, which recur across production RAG systems regardless of the model.

> **What to remember:** The improvements in both cases came from engineering around the model: per-response checking with a cheap first tier, human handoff, transcript-driven evaluation, knowledge-base fixes, retrieval units that keep answers intact, prompt regression tests, and a randomized production comparison.

## Part 7: Applying it, a rollout sequence

Neither account describes its rollout in detail, so this part is a synthesis: an order of work that follows from the failures and fixes above, for a team starting a support RAG system today.

### Before launch: build the evaluation first

Start by collecting a few hundred real conversations or tickets with known good resolutions, and read them. The point is the same as DoorDash's transcript review: to learn what kinds of questions arrive, how they are phrased, and what a correct answer looks like, before choosing metrics. From that reading, write down the failure categories that matter for the product. DoorDash's five, retrieval correctness, response accuracy, language, coherence and relevance, are a reasonable starting list for support.

Then build a golden set, as LinkedIn did, of queries with the documents that should be retrieved and the answers that should be given. Measure retrieval and answers separately. When an answer is wrong, the first question is whether the right material was retrieved; the fixes for the two cases are different, and a single end-to-end score hides which one you need.

### Retrieval: choose the unit before the embedding model

The most consequential retrieval decision is what a retrievable unit is. If documents have structure, such as tickets with fields, articles with sections, or resolved cases with links to articles, keep it. Retrieve units that contain an answer, not fixed-length slices. Only then compare embedding models, which DoorDash did among a few candidates, and add query rewriting for multi-turn conversations, which both its issue summary and its query contextualization do.

Test the summarizer on its own. DoorDash's point that summarization accuracy gates everything downstream suggests a separate check: for a sample of conversations, does the summary state the issue the user actually has? A wrong summary yields confident answers to the wrong question, which the guardrail will not catch because the answer is well grounded in the wrong article.

### Launch: shadow, then a slice, with a control group

Run the system in shadow first, generating answers that agents see but users do not, and score those with the judge and with agents' own judgements. Then serve a slice of traffic, with the guardrail on and handoff to people as the failure path. LinkedIn's randomized split of its support team is the model for measuring impact: compare a group with the system against one without, on the outcome the business cares about, such as resolution time or the share resolved without a person, rather than on offline scores.

### After launch: the loop

The steady state is DoorDash's loop. Sample transcripts daily for human review. Run the judge's open-ended questions on a larger sample to find new issue types, and turn frequent ones into targeted monitors. Route each fix to the component it belongs to: an article, the retrieval configuration, or a prompt. Add every fixed issue to the regression suite so it stays fixed. Track the guardrail's rejection rate and the handoff rate over time; a rising rejection rate is often the first sign that the knowledge base has fallen behind the product.

### Budgets to set explicitly

Three budgets deserve numbers before launch. A latency budget, split between summarization, retrieval, generation and checking, so that adding a check is a visible trade rather than a creeping cost. A cost per conversation, including judge calls, which is what made DoorDash abandon its first guardrail design. And a handoff budget, the share of conversations the human team can absorb, which sets how strict the guardrail can be.

```mermaid
flowchart LR
    R["Read real conversations"] -->|"define failure types"| G["Golden set: retrieval and answers"]
    G -->|"pick retrieval units, then embeddings"| B["Build pipeline"]
    B -->|"agents see, users do not"| S["Shadow mode"]
    S -->|"guardrail and handoff on"| L["Live slice with control group"]
    L -->|"judge, human review, regression suite"| O["Ongoing loop"]
```

*A rollout order synthesized from both accounts: evaluation before building, retrieval units before embeddings, shadow before live, and a measured comparison before scaling.*

> **What to remember:** Build the evaluation set and failure categories from real conversations before building the pipeline, choose what a retrievable unit is before choosing embeddings, test the summarizer separately, launch in shadow and then with a control group, and set latency, cost and handoff budgets up front.

## Trade-offs and limitations

- **Guardrail latency.** Every check, retry and handoff adds time; a two-tier design cuts the average but not the tail, because flagged responses still pay for the full judge.
- **Cheap checks have blind spots.** Similarity to sources cannot catch a response that copies article wording but reverses its meaning.
- **Handoffs cost people.** Defaulting to human agents preserves quality only while failure rates stay low enough for the support team to absorb.
- **LLM judges need calibration.** DoorDash pairs its judge with human review of random samples; a judge left uncalibrated drifts toward its own blind spots.
- **Graph construction is work.** LinkedIn's approach depends on parsing tickets into a schema and maintaining links; documents without consistent structure are harder to parse.
- **Self-reported results.** Both accounts come from the builders, report selected metrics, and omit base rates or dataset sizes; the illustrative models in this article use assumed figures.

## Common misconceptions or mistakes

- **"A better model will fix hallucinations."** DoorDash's 90% reduction came from a guardrail and process; it attributes many hallucinations to stale prior knowledge that any model can have.
- **"Check quality with an LLM on every response."** DoorDash found a single heavy guardrail too slow and expensive; a cheap first tier made checking affordable.
- **"Retrieval found the right document, so the answer is in context."** Fixed-size chunking can retrieve the right ticket's problem description and miss its resolution.
- **"Satisfaction and escalation rates tell you what to fix."** They tell you that something is wrong; reading transcripts and targeted judges tell you what.
- **"Prompts are configuration."** They change behaviour like code and need regression tests that block bad changes.
- **"Offline retrieval metrics prove business value."** LinkedIn backed its offline gains with a randomized production comparison; offline metrics alone would not have shown the effect on resolution time.

## Sources

- Jia, Wang, Bamba and Wang, "Path to high-quality LLM-based Dasher support automation" (DoorDash Engineering, September 2024): https://careersatdoordash.com/blog/large-language-modules-based-dasher-support-automation/
- Xu et al., "Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering" (LinkedIn, 2024; ACM DOI 10.1145/3626772.3661370): https://arxiv.org/abs/2404.17723
- Promptfoo, open-source prompt testing tool named in the DoorDash write-up: https://github.com/promptfoo/promptfoo
