---
title: "Why the window fills, and what a compaction has to keep"
series: "context-compaction-in-agent-harnesses"
order: 1
readTime: "11 min"
aiGenerated: true
---

An agent that works for an hour does not fit in its own context window. Every tool call appends its output to the conversation, every later model call re-reads all of it, and long before the hard limit the agent becomes slow, expensive and less accurate. Something has to be removed. This chapter works out how fast the context grows, why a bigger window does not solve the problem, and what an agent actually needs to keep. That inventory is the yardstick for judging every compaction strategy in the rest of the series.

## How an agent's context grows

Start with the loop that almost every agent harness runs. A harness is the program around the model: it holds the conversation, sends it to the model, runs the tools the model asks for, and appends the results. One iteration, called a turn here, looks like this:

1. The harness sends the whole conversation so far to the model.
2. The model replies with some reasoning and a tool call, for example "read `src/parser.py`".
3. The harness runs the tool and gets an observation: the tool's output, such as the file's contents.
4. The harness appends the reasoning, the tool call and the observation to the conversation, and goes back to step 1.

The diagram shows the loop and the one thing that never shrinks.

```mermaid
flowchart LR
    H["Conversation history"] -->|"whole history as input"| M["Model call"]
    M -->|"reasoning and tool call"| T["Tool execution"]
    T -->|"observation text"| A["Append step"]
    M -->|"reasoning text"| A
    A -->|"history grows by one turn"| H
```

*Nothing in the plain loop ever removes anything, so the input to every model call is the sum of all earlier turns.*

Follow one turn around the diagram. The model call takes the whole history as input. Its output, the reasoning and the tool call, is short: usually tens to a few hundred tokens. The observation coming back from the tool is often long: a source file, a test log, a web page. Both go into the append step, and the history comes back one turn larger.

The asymmetry between what the model writes and what the tools return is large in practice. The Manus team reported an average input-to-output token ratio of about 100:1 for their agent, and about 50 tool calls for a typical task. A JetBrains Research study of the SWE-agent coding agent measured that observations, the tool outputs, made up about 84% of the tokens in an average turn. In other words, the context is mostly old tool output.

> **What to remember:** An agent's context is an append-only log in which tool outputs dominate. The model's own words are a small fraction of what it re-reads every turn.

## The arithmetic: cost grows with the square of the turn count

The growth matters because every model call pays for its entire input again. Write the cost of a run as the sum of the input sizes of every call:

```text
total input = sum over t = 1..T of ( P + sum over i < t of (a + o_i) )
            ≈ P·T + (a + ō) · T·(T − 1) / 2
```

Every term, in plain words:

- **T** is the number of turns in the run.
- **P** is the fixed prefix sent on every call: the system prompt, the tool definitions and the user's task.
- **a** is the size of the model's own reasoning and tool call for one turn.
- **o_i** is the size of the observation returned in turn *i*, and **ō** is its average.
- The inner sum is everything that happened before turn *t*. The outer sum adds up all the calls.

The first term grows linearly with T: the prefix is resent once per call. The second term grows with T squared, because turn 1's observation is re-read on turn 2, turn 3, and every turn after. Doubling the length of a task roughly quadruples the second term. This is why long agent runs get expensive suddenly rather than gradually.

A worked example makes it concrete. Take a 60-turn coding run with a 6,000-token prefix, 250 tokens of reasoning and tool call per turn, and observations that cycle through realistic sizes (a 3,000-token file read, a 400-token `ls`, a 1,200-token grep, a 2,500-token test log, a 300-token edit confirmation, an 1,800-token second file). The script below sums the input under three policies: keep everything, replace observations older than 10 turns with a short placeholder, and fold the oldest 21 turns into a 1,500-token summary whenever 31 unsummarized turns pile up. Chapter 2 explains those two policies in detail. Here they only show the scale of the effect.

```python
# Input tokens an agent sends over a 60-turn run under three context policies.
PROMPT = 6_000                     # system prompt + task, sent on every call
ACT = 250                          # reasoning + tool call per turn
OBS = [3000, 400, 1200, 2500, 300, 1800]   # tool output sizes, cycled
PLACEHOLDER = 20                   # "[output omitted]" marker
SUMMARY = 1_500                    # size of a written summary
TURNS = 60

def obs(i):
    return OBS[i % len(OBS)]

def raw(t):
    # context before turn t: prompt + every earlier turn in full
    return PROMPT + sum(ACT + obs(i) for i in range(t))

def masked(t, window=10):
    # observations older than `window` turns are replaced by a placeholder
    return PROMPT + sum(ACT + (obs(i) if i >= t - window else PLACEHOLDER)
                        for i in range(t))

def summarized(n=21, keep=10):
    # every time n+keep unsummarized turns pile up, fold the oldest n into one summary
    ctx, extra, start, sizes = [], 0, 0, []
    for t in range(TURNS):
        if t - start >= n + keep:
            folded = sum(ACT + obs(i) for i in range(start, start + n))
            extra += PROMPT + SUMMARY + folded   # the summarizer call reads all of it
            start += n
        tail = sum(ACT + obs(i) for i in range(start, t))
        sizes.append(PROMPT + (SUMMARY if start else 0) + tail)
    return sizes, extra

r = [raw(t) for t in range(TURNS)]
m = [masked(t) for t in range(TURNS)]
s, s_extra = summarized()
print(f"{'policy':<12}{'peak context':>14}{'total input':>14}")
print(f"{'raw':<12}{max(r):>14,}{sum(r):>14,}")
print(f"{'masking':<12}{max(m):>14,}{sum(m):>14,}")
print(f"{'summary':<12}{max(s):>14,}{sum(s) + s_extra:>14,}  (incl. {s_extra:,} for summarizer calls)")
```

Running it prints:

```text
policy        peak context   total input
raw                110,950     3,541,500
masking             37,760     1,666,200
summary             61,000     2,289,250  (incl. 89,900 for summarizer calls)
```

Read the rows one at a time. Keeping everything, the last call sends about 111,000 tokens, and the run as a whole sends 3.5 million. Masking old observations caps the context near 38,000 tokens and cuts the total to 47% of raw. Summarization caps it at 61,000 and cuts the total to 65%, including the 90,000 tokens the summarizer itself had to read.

Two details in these numbers recur throughout the series. First, the summary policy has a *higher* peak than masking, because it keeps up to 31 turns in full between folds, while masking keeps only 10 observations in full at any time. Second, summarization costs tokens of its own: someone has to read the turns being folded. These are numbers from a toy model with no prompt caching; chapter 3 adds caching and the ranking changes. The shape of the problem does not change: without some form of removal, cost grows with the square of the run length.

> **What to remember:** Each call re-reads everything before it, so total input grows with the square of the number of turns. Removing old observations is the single biggest lever, because observations are most of the tokens.

## Why a bigger window does not solve it

Context windows have grown from 8,000 tokens to a million and more. It is tempting to treat compaction as a stopgap until windows are large enough. Three separate problems argue against that.

**Cost does not care about the limit.** The quadratic term above applies whatever the window size. A run that fits in a 1-million-token window still pays to re-read its early observations on every later turn. Prompt caching, which charges less for a prefix the provider has already processed, lowers the price of re-reading but still bills every cached token, and chapter 3 shows how easily compaction itself breaks the cache.

**Accuracy degrades with length.** Chroma's "Context Rot" report evaluated 18 models, including GPT-4.1, Claude 4, Gemini 2.5 and Qwen3, on deliberately simple tasks while varying only the input length. Performance fell as inputs grew, in every experiment, and fell faster when the question and the relevant passage shared few words, or when the context contained distractors: passages on the same topic that do not answer the question. Earlier work, "Lost in the Middle" by Liu and colleagues, found that models used information at the start and end of a long input better than information in the middle. An agent's context is full of distractors by construction: three versions of the same file, two test runs, a grep that matched the wrong function.

**Anthropic's engineering guidance frames the same effect as a budget.** Its September 2025 post on context engineering describes an "attention budget" that every added token draws on. The argument is that attention relates every token to every other, and that models see fewer long sequences than short ones in training. The post's practical conclusion is to look for the smallest set of high-signal tokens that does the job, not the largest set that fits.

The third point is an interpretation, and the mechanism is not settled. The measured fact is the second point: on controlled tasks, more input means lower accuracy, even well inside the advertised window. The JetBrains study saw the same thing end to end: in three of its five model configurations, the cheapest context-management strategy also solved more SWE-bench Verified tasks than keeping everything.

> **What to remember:** Long windows remove the hard failure, not the cost or the accuracy loss. Measured accuracy falls with input length well before the limit, so compaction helps quality as well as cost.

## What an agent needs to keep

Before comparing strategies, decide what "losing information" means for an agent. The useful question is not "how much text survived" but "can the agent still take the right next action". An agent's next action depends on a small number of kinds of state. The table lists them, with where else that state lives and so whether dropping it from the context is recoverable.

| State | Example | Also lives in | If dropped from context |
|---|---|---|---|
| Goal and constraints | "Fix the parser; do not change the public API" | Only the user's messages | Unrecoverable: the agent may violate a constraint |
| Decisions and reasons | "Chose regex over a tokenizer because inputs are one line" | Only the conversation | Unrecoverable: the agent may undo or re-debate them |
| Current artifact state | Contents of `parser.py` after edits | The file system | Recoverable: read the file again |
| Raw tool output | A 2,500-token test log | Nowhere, unless re-run | Recoverable by re-running, at a cost |
| Failed attempts | "Approach A broke test 7 with KeyError" | Only the conversation | Unrecoverable: the agent may retry approach A |
| Exact identifiers | A branch name, a ticket ID, an error string | Partly in the environment | Often unrecoverable from a paraphrase |
| Pending work | "Still need to update the docs" | Only the conversation, or a to-do file | Unrecoverable unless written down |

The pattern in the table is the most useful idea in this chapter. State falls into two classes. **Environment-backed** state, such as files, can be dropped and fetched again, because the environment is the record. **Conversation-only** state, such as constraints, decisions and failures, exists nowhere else, so dropping it loses it.

Manus's write-up states the same principle as a design rule: compression should be restorable. A web page's text can go as long as its URL stays; a document's contents can go as long as its path stays. Its stated reason is that nobody can know which observation will matter ten steps later, so any irreversible compression is a risk.

Note what this implies for old observations specifically. A file read 30 turns ago is usually *stale*: the agent has edited the file since, so the old contents are not just redundant but wrong. Keeping them is worse than dropping them, because the model may act on the outdated text. This is part of why removing old observations can raise accuracy, not merely preserve it.

> **What to remember:** Sort context into what the environment can give back (files, re-runnable outputs) and what only the conversation holds (constraints, decisions, failures, pending work). Compaction can drop the first class freely; it must preserve the second.

## The families of compaction

Every technique in production falls into one of five families, distinguished by what they remove and whether they write anything new. The diagram arranges them by the question each one answers.

```mermaid
flowchart TD
    F["Context near its budget"] -->|"drop old tool outputs"| M["Masking and clearing"]
    F -->|"drop whole old turns"| T["Truncation"]
    F -->|"rewrite old turns as prose"| S["LLM summarization"]
    F -->|"drop by type and dependency"| E["Structured eviction"]
    F -->|"move state out of the window"| X["Externalization: notes, files, sub-agents"]
    M -->|"keeps reasoning and calls"| K["Agent continues"]
    S -->|"keeps a lossy digest"| K
    E -->|"keeps what later steps depend on"| K
```

*The families differ in what they remove and whether they write anything new; only summarization asks a model to decide what matters.*

Walk through the branches:

- **Masking and clearing** replace old tool outputs with a short placeholder and keep everything the model itself wrote. SWE-agent's observation masking and the Claude API's tool-result clearing are both in this family. They are deterministic, cost nothing to run, and target exactly the tokens that dominate the context. Chapter 2 covers both.
- **Truncation** drops entire old turns, reasoning included. It is the crudest option and breaks the chain of the agent's own reasoning. The JetBrains paper notes that a "delete whole turns" baseline in related work performed worse for exactly this reason.
- **LLM summarization** asks a model to rewrite old turns as a summary and puts the summary in their place. It is the only family that can, in principle, preserve conversation-only state while bounding the context. It is also the only one that can invent things, costs a model call, and blocks the agent while it runs. OpenHands' condenser, Claude Code's auto-compact and the server-side compaction features of the Claude and OpenAI APIs are all here.
- **Structured eviction** drops content by type and by what later steps depend on, using annotations made during the run rather than a summary written afterwards. The Context Window Lifecycle scheme from 2026, covered in chapter 3, is an example.
- **Externalization** moves state out of the window on purpose: the agent writes notes or a to-do file, or hands an exploration to a sub-agent that returns only a short result. Anthropic's guidance describes sub-agents that may use tens of thousands of tokens internally but return a 1,000–2,000-token distilled result.

These families combine. The best-measured configuration in the JetBrains study masks observations early and summarizes only as a last resort. Claude Code pairs summarization with re-reading recently used files. The next chapter takes the main mechanisms apart one at a time.

> **What to remember:** There are five families: masking, truncation, summarization, structured eviction and externalization. Only summarization uses a model to decide what matters, which makes it both the most flexible and the most lossy.

## Trade-offs and limitations

- The quadratic cost model ignores prompt caching, which changes the price of re-reading a prefix by an order of magnitude on most APIs. Chapter 3 redoes the arithmetic with caching, and the ranking of strategies changes.
- The worked example uses invented but plausible sizes. Real observation sizes vary far more, and one 40,000-token log can dominate a whole run. The point is the growth law, not the exact totals.
- The evidence that long contexts hurt accuracy comes mostly from controlled retrieval tasks (Context Rot, Lost in the Middle) and from coding-agent benchmarks. How much it matters for a given agent depends on how many distractors its context accumulates, which only measurement on that agent's own traces can show.
- The state inventory is this series' analysis, not a published taxonomy. It is meant as a checklist for evaluating summaries, and some agents will have other kinds of state, such as credentials held in the conversation or a user's stated preferences.

## Common misconceptions or mistakes

- **"Compaction is only needed when the window is full."** Cost grows quadratically from the first turn, and measured accuracy degrades well inside the window. Waiting for the hard limit means paying the most and running degraded for the longest.
- **"Old observations are harmless history."** An old read of a file that has since been edited is not history, it is a wrong statement about the present. Keeping stale tool output can mislead the model.
- **"Summarizing everything preserves the most."** Summarization rewrites conversation-only state in the summarizer's words. Exact strings, failed approaches and constraints are exactly what a paraphrase tends to blur. The environment-backed parts did not need summarizing at all.
- **"Bigger context windows make this a solved problem."** Bigger windows move the hard failure further out. They do not change the quadratic cost or the accuracy loss with length.

## Sources

- Anthropic, "Effective context engineering for AI agents" (September 2025): https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Lindenbauer et al., "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management" (arXiv 2508.21433, v3): https://arxiv.org/abs/2508.21433
- Yichao Ji, "Context Engineering for AI Agents: Lessons from Building Manus" (July 2025): https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- Hong, Troynikov and Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance" (Chroma, July 2025): https://research.trychroma.com/context-rot
- Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (TACL 2024): https://aclanthology.org/2024.tacl-1.9/
- Semenov and Dorofeev, "Beyond Compaction: Structured Context Eviction for Long-Horizon Agents" (arXiv 2606.11213): https://arxiv.org/abs/2606.11213
