---
title: "Context compaction: what agent harnesses throw away when the window fills"
hook: "On SWE-bench, blanking old tool outputs matched LLM summaries at lower cost, and with prompt caching the wrong masking schedule costs more than doing nothing."
domain: "Agents and harnesses"
format: deep-dive
tags: [agents, context-engineering, compaction, prompt-caching, harness-design]
readTime: "38 min"
date: 2026-12-15
aiGenerated: true
---


Every long-running agent outgrows its context window. Tool outputs pile up, each model call re-reads all of them, and cost grows with the square of the number of turns while accuracy drifts down well before the hard limit. Harnesses deal with this by compacting: removing or rewriting old context so the agent can keep going. How they do it decides what the agent forgets.

This article explains compaction mechanically. It starts with the growth arithmetic and an inventory of what an agent actually needs to remember, separating state the environment can give back from state that exists only in the conversation. It then takes apart the mechanisms in use today: SWE-agent's observation masking, the Claude API's tool-result clearing and threshold compaction, OpenHands' rolling condenser, OpenAI's encrypted compaction items and the Codex CLI's history rebuild. It ends with the evidence: a controlled comparison on SWE-bench Verified, Copilot's production data, and a worked cost model showing how prompt caching changes which strategy is cheap.

The short version: clearing old tool outputs is free and goes after most of the tokens; summarization is the fallback that actually bounds the context; and with caching, how often a strategy edits the past matters more than how many tokens it removes.

```mermaid
flowchart LR
    G["Context grows each turn"] -->|"what must survive"| I["State inventory"]
    I -->|"how each mechanism edits history"| M["Masking, clearing, summarizing"]
    M -->|"success, cost, cache, what is lost"| E["Evidence and choice"]
```

*The article moves from why compaction is needed, to how each mechanism works, to how they compare when measured.*

## Part 1: Why the window fills, and what a compaction has to keep

An agent that works for an hour does not fit in its own context window. Every tool call appends its output to the conversation, every later model call re-reads all of it, and long before the hard limit the agent becomes slow, expensive and less accurate. Something has to be removed. This part works out how fast the context grows, why a bigger window does not solve the problem, and what an agent actually needs to keep. That inventory is the yardstick for judging every compaction strategy in the rest of this article.

### How an agent's context grows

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

### The arithmetic: cost grows with the square of the turn count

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

A worked example makes it concrete. Take a 60-turn coding run with a 6,000-token prefix, 250 tokens of reasoning and tool call per turn, and observations that cycle through realistic sizes (a 3,000-token file read, a 400-token `ls`, a 1,200-token grep, a 2,500-token test log, a 300-token edit confirmation, an 1,800-token second file). The script below sums the input under three policies: keep everything, replace observations older than 10 turns with a short placeholder, and fold the oldest 21 turns into a 1,500-token summary whenever 31 unsummarized turns pile up. Part 2 explains those two policies in detail. Here they only show the scale of the effect.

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

Two details in these numbers recur throughout the article. First, the summary policy has a *higher* peak than masking, because it keeps up to 31 turns in full between folds, while masking keeps only 10 observations in full at any time. Second, summarization costs tokens of its own: someone has to read the turns being folded. These are numbers from a toy model with no prompt caching; part 3 adds caching and the ranking changes. The shape of the problem does not change: without some form of removal, cost grows with the square of the run length.

> **What to remember:** Each call re-reads everything before it, so total input grows with the square of the number of turns. Removing old observations is the single biggest lever, because observations are most of the tokens.

### Why a bigger window does not solve it

Context windows have grown from 8,000 tokens to a million and more. It is tempting to treat compaction as a stopgap until windows are large enough. Three separate problems argue against that.

**Cost does not care about the limit.** The quadratic term above applies whatever the window size. A run that fits in a 1-million-token window still pays to re-read its early observations on every later turn. Prompt caching, which charges less for a prefix the provider has already processed, lowers the price of re-reading but still bills every cached token, and part 3 shows how easily compaction itself breaks the cache.

**Accuracy degrades with length.** Chroma's "Context Rot" report evaluated 18 models, including GPT-4.1, Claude 4, Gemini 2.5 and Qwen3, on deliberately simple tasks while varying only the input length. Performance fell as inputs grew, in every experiment, and fell faster when the question and the relevant passage shared few words, or when the context contained distractors: passages on the same topic that do not answer the question. Earlier work, "Lost in the Middle" by Liu and colleagues, found that models used information at the start and end of a long input better than information in the middle. An agent's context is full of distractors by construction: three versions of the same file, two test runs, a grep that matched the wrong function.

**Anthropic's engineering guidance frames the same effect as a budget.** Its September 2025 post on context engineering describes an "attention budget" that every added token draws on. The argument is that attention relates every token to every other, and that models see fewer long sequences than short ones in training. The post's practical conclusion is to look for the smallest set of high-signal tokens that does the job, not the largest set that fits.

The third point is an interpretation, and the mechanism is not settled. The measured fact is the second point: on controlled tasks, more input means lower accuracy, even well inside the advertised window. The JetBrains study saw the same thing end to end: in three of its five model configurations, the cheapest context-management strategy also solved more SWE-bench Verified tasks than keeping everything.

> **What to remember:** Long windows remove the hard failure, not the cost or the accuracy loss. Measured accuracy falls with input length well before the limit, so compaction helps quality as well as cost.

### What an agent needs to keep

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

The pattern in the table is the most useful idea in this part. State falls into two classes. **Environment-backed** state, such as files, can be dropped and fetched again, because the environment is the record. **Conversation-only** state, such as constraints, decisions and failures, exists nowhere else, so dropping it loses it.

Manus's write-up states the same principle as a design rule: compression should be restorable. A web page's text can go as long as its URL stays; a document's contents can go as long as its path stays. Its stated reason is that nobody can know which observation will matter ten steps later, so any irreversible compression is a risk.

Note what this implies for old observations specifically. A file read 30 turns ago is usually *stale*: the agent has edited the file since, so the old contents are not just redundant but wrong. Keeping them is worse than dropping them, because the model may act on the outdated text. This is part of why removing old observations can raise accuracy, not merely preserve it.

> **What to remember:** Sort context into what the environment can give back (files, re-runnable outputs) and what only the conversation holds (constraints, decisions, failures, pending work). Compaction can drop the first class freely; it must preserve the second.

### The families of compaction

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

- **Masking and clearing** replace old tool outputs with a short placeholder and keep everything the model itself wrote. SWE-agent's observation masking and the Claude API's tool-result clearing are both in this family. They are deterministic, cost nothing to run, and target exactly the tokens that dominate the context. Part 2 covers both.
- **Truncation** drops entire old turns, reasoning included. It is the crudest option and breaks the chain of the agent's own reasoning. The JetBrains paper notes that a "delete whole turns" baseline in related work performed worse for exactly this reason.
- **LLM summarization** asks a model to rewrite old turns as a summary and puts the summary in their place. It is the only family that can, in principle, preserve conversation-only state while bounding the context. It is also the only one that can invent things, costs a model call, and blocks the agent while it runs. OpenHands' condenser, Claude Code's auto-compact and the server-side compaction features of the Claude and OpenAI APIs are all here.
- **Structured eviction** drops content by type and by what later steps depend on, using annotations made during the run rather than a summary written afterwards. The Context Window Lifecycle scheme from 2026, covered in part 3, is an example.
- **Externalization** moves state out of the window on purpose: the agent writes notes or a to-do file, or hands an exploration to a sub-agent that returns only a short result. Anthropic's guidance describes sub-agents that may use tens of thousands of tokens internally but return a 1,000–2,000-token distilled result.

These families combine. The best-measured configuration in the JetBrains study masks observations early and summarizes only as a last resort. Claude Code pairs summarization with re-reading recently used files. The next part takes the main mechanisms apart one at a time.

> **What to remember:** There are five families: masking, truncation, summarization, structured eviction and externalization. Only summarization uses a model to decide what matters, which makes it both the most flexible and the most lossy.

## Part 2: Masking, clearing and summarizing, mechanically

Part 1 showed that an agent's context is mostly old tool output and that its cost grows with the square of the run length. Harnesses respond in a handful of concrete ways, and the documentation for each tends to describe what it achieves rather than what it does to the message list. This part takes the main mechanisms apart: which messages each one touches, when it fires, what it writes in their place, and what invariants it has to respect so that the next API call is still valid. The examples come from SWE-agent, the Claude API, OpenHands, the OpenAI API and the open-source Codex CLI.

### Observation masking: blank the old tool outputs

Observation masking is the simplest mechanism that works. It keeps every message the model wrote, its reasoning and its tool calls, and replaces the *output* of every tool call older than a window with a short placeholder.

The JetBrains Research paper formalizes the SWE-agent version. A trajectory is the fixed prompt followed by turns, and each turn *i* has reasoning *r_i*, an action *a_i* and an observation *o_i*. Masking with window *M* rewrites only the observations:

```text
o'_i = placeholder    if i < t − M   (older than the window)
o'_i = o_i            otherwise
```

In words: on turn *t*, any observation from more than *M* turns ago becomes a line like "Previous 8 lines omitted for brevity". The reasoning *r_i* and the action *a_i* of every turn stay word for word. The paper used *M* = 10 for SWE-agent after tuning.

The code below applies the same rule to a message list in the shape most tool-calling APIs use, where each assistant message may carry a tool call with an ID and each tool message carries the result for one ID.

```python
# A message list in the shape most tool-calling APIs use.
history = [
    {"role": "user", "text": "Fix the failing parser test. Do not change the public API."},
    {"role": "assistant", "text": "Reading the test.", "call": "c1"},
    {"role": "tool", "call": "c1", "text": "def test_parse(): ... (2,900 tokens)"},
    {"role": "assistant", "text": "Running it.", "call": "c2"},
    {"role": "tool", "call": "c2", "text": "KeyError: 'span' at parser.py:88 (2,400 tokens)"},
    {"role": "assistant", "text": "Reading parser.py.", "call": "c3"},
    {"role": "tool", "call": "c3", "text": "class Parser: ... (3,100 tokens)"},
    {"role": "assistant", "text": "Patching line 88.", "call": "c4"},
    {"role": "tool", "call": "c4", "text": "edit applied"},
]

def mask(history, keep_last=2, placeholder="[output removed to save space]"):
    """Observation masking: blank all but the newest `keep_last` tool outputs."""
    tool_idx = [i for i, m in enumerate(history) if m["role"] == "tool"]
    old = set(tool_idx[:-keep_last]) if keep_last else set(tool_idx)
    return [dict(m, text=placeholder) if i in old else m for i, m in enumerate(history)]

def safe_cut(history, want):
    """Largest index <= want that does not separate a tool call from its result."""
    cut = want
    while cut > 0 and history[cut]["role"] == "tool":
        cut -= 1          # a result must stay with the assistant message that called it
    return cut

for m in mask(history):
    print(f"{m['role']:<9} {m['text']}")
print("naive cut at 4 ->", safe_cut(history, 4))
```

It prints:

```text
user      Fix the failing parser test. Do not change the public API.
assistant Reading the test.
tool      [output removed to save space]
assistant Running it.
tool      [output removed to save space]
assistant Reading parser.py.
tool      class Parser: ... (3,100 tokens)
assistant Patching line 88.
tool      edit applied
```

followed by `naive cut at 4 -> 3`. Look at what survived. The test file and the 2,400-token error log are gone, about 5,300 tokens. The user's constraint is intact. And the fact that mattered from the error log, "line 88", survives because the model restated it in its own words: "Patching line 88". This is the mechanism that makes masking work. Models tend to restate the important part of an observation in their next reasoning step, and masking keeps that reasoning.

It is also the mechanism's weak point. Whatever the model did *not* restate is gone, and the exact error message (`KeyError: 'span'`) is no longer anywhere in the context. If the agent later needs the exact string, it has to re-run the test. For file reads that is cheap; for an expensive query or a flaky test it may not be.

The `safe_cut` function shows an invariant that every mechanism in this part has to respect. Tool-calling APIs reject a conversation in which a tool result appears without the assistant message that requested it, or a tool call appears without its result. So any operation that removes a *range* of messages, as truncation and summarization do, must move its cut point to a boundary that keeps each call and its result together. Masking sidesteps the problem because it edits content without removing messages: the tool message still exists, with placeholder text.

> **What to remember:** Masking blanks old tool outputs and keeps every word the model wrote. It works because models restate what mattered; it loses whatever they did not restate.

### Tool-result clearing on the Claude API

The Claude API offers the same idea as a server-side feature called context editing. Its tool-result clearing strategy, `clear_tool_uses_20250919`, is configured in the request and applied on Anthropic's side before the prompt reaches the model. The documented options and defaults are:

| Option | Default | What it controls |
|---|---|---|
| `trigger` | 100,000 input tokens | Clearing starts once the prompt exceeds this; can also be a count of tool uses |
| `keep` | 3 tool uses | How many of the most recent tool call and result pairs are left intact |
| `clear_at_least` | none | A minimum number of tokens to clear; if it cannot be reached, nothing is cleared |
| `exclude_tools` | none | Tool names whose calls and results are never cleared |
| `clear_tool_inputs` | false | Whether to clear the call parameters too, not just the results |

Walk through one request with the defaults. Say the conversation is 120,000 tokens, of which 14 tool results take 90,000. The prompt exceeds the 100,000 trigger, so the API clears results oldest first, leaving the 3 most recent pairs untouched. Each cleared result is replaced with placeholder text telling the model it was removed. The tool *calls* stay visible unless `clear_tool_inputs` is set, so the model can still see that it once read `parser.py` and can read it again. The response includes a `context_management` field reporting how many tool uses and input tokens were cleared.

Two design decisions in this feature are worth understanding.

**The client keeps the full history.** The documentation states that edits are applied server-side and the client continues to hold the unmodified conversation. Nothing is lost on the client, and a later request with different settings could send everything again.

**Clearing breaks the prompt cache.** Prompt caching lets a request reuse the provider's processed state for a prefix it has seen before, at a fraction of the price. Changing any earlier content invalidates the cache from that point on. That is why `clear_at_least` exists: the documentation recommends clearing enough tokens each time to make the cache invalidation worthwhile. Part 3 quantifies this, and it turns out to decide whether masking saves money at all.

The same page offers `clear_thinking_20251015`, which applies the same idea to the model's extended-thinking blocks from earlier turns.

> **What to remember:** Tool-result clearing is masking as an API feature: oldest results first, keep the newest few, keep the calls. Its `clear_at_least` option exists because every clearing breaks the cache.

### Rolling LLM summarization: the OpenHands condenser

Summarization replaces a range of old messages with a summary written by a model. The OpenHands software-agent SDK implements a rolling version in `LLMSummarizingCondenser`, and its source shows the moving parts clearly.

The condenser watches the conversation, which OpenHands calls a view of events. It decides that condensation is needed for one of three reasons: the view has more than `max_size` events (default 240), the token count exceeds the effective limit (the smaller of its own `max_tokens` and the agent model's input limit), or someone explicitly requested it. A token overflow or an explicit request is a hard requirement. An event count over the limit is a soft one, because that threshold is only a housekeeping heuristic.

When it fires, it chooses what to forget:

1. Keep the first `keep_first` events (default 2), so the system prompt and the initial task are never summarized.
2. Choose how many events to keep from the tail. For an event-count trigger the target is half of `max_size`; for a token trigger, enough tail to bring the total under half the token limit.
3. Move the cut so it does not split an atomic unit, such as a tool call and its result.
4. Send everything between the head and the tail, including any previous summary, to a separate summarizer model.
5. Replace those events with the summary.

The lifecycle looks like this.

```mermaid
stateDiagram-v2
    [*] --> Growing: task starts
    Growing --> Growing: turn appended, under limits
    Growing --> Condensing: events over max_size or tokens over limit
    Condensing --> Growing: middle replaced by summary, head and tail kept
    Condensing --> Failed: summarizer call errors repeatedly
    Growing --> [*]: task finishes
```

*The summary folds into itself: each condensation summarizes the previous summary plus the newly forgotten events, so early details pass through several rewrites.*

Follow the states. Most of the time the conversation is in Growing, gaining a turn per step. When a limit is crossed it moves to Condensing, the summarizer runs, and the conversation returns to Growing at roughly half its previous size. Because the head is kept and the previous summary is part of what is forgotten, the summary is *recursive*: on the fourth condensation, a detail from turn 5 has been rewritten four times. Each rewrite is a chance to drop it.

The summarizer prompt matters as much as the trigger. OpenHands asks for named sections: the user's context and requirements, task tracking with exact task IDs, completed and pending work, current state, and for code tasks the file paths and signatures, failing tests with their error messages, changes made, dependencies, and version-control status. Map that against the state inventory from part 1 and the coverage is good: constraints, decisions, failures and pending work each have a slot. What a prompt cannot guarantee is that the summarizer fills them faithfully.

Halving on each condensation is a deliberate choice. Condensing to just under the limit would trigger again a few turns later, paying for a summarizer call each time. Condensing to half buys many turns between calls, at the price of forgetting more each time.

> **What to remember:** A rolling condenser keeps the head and a recent tail, summarizes the middle together with the previous summary, and drops to about half the limit. Early details survive only if every successive summary repeats them.

### Server-side compaction in the Claude and OpenAI APIs

Both major APIs now offer summarization as a request option, so the harness does not have to orchestrate the summarizer call itself. The two designs differ in one important way: whether the summary is readable.

The Claude API's threshold compaction (`compact_20260112`) works inside an ordinary request. When the input tokens reach the trigger (default 150,000, minimum 50,000), the API writes a summary, returns it as a `compaction` block in the response, and continues the response from the compacted context. On the next request the client appends the response as usual, and the API drops everything before the compaction block. The summary is ordinary text, produced from a prompt that, by default, asks for state, next steps and learnings inside `<summary>` tags. An `instructions` parameter replaces that prompt entirely. A `pause_after_compaction` option stops after the summary so the client can add content, such as recent turns it wants kept verbatim, before continuing. Anthropic also documents an on-demand variant, where the client asks for a summary explicitly and can keep recent turns word for word or run the compaction in the background.

OpenAI's Responses API does the same with `context_management` and a `compact_threshold`. When the rendered token count crosses the threshold, the server compacts and emits a compaction item in the response stream. That item is encrypted and, in the documentation's words, not intended to be human-interpretable. The client replays it on the next request, and may drop everything before it. An explicit `compaction_trigger` input item forces a compaction immediately.

The sequence is the same in both; the diagram uses the Claude naming.

```mermaid
sequenceDiagram
    participant C as Harness
    participant A as API server
    participant M as Model
    C->>A: full history, 152,000 tokens, compaction enabled
    A->>M: summarize the conversation so far
    M-->>A: summary text
    A->>M: continue from the summary plus the latest turn
    M-->>A: next tool call
    A-->>C: compaction block and tool call
    C->>A: compaction block, tool call, tool result
    A->>M: input starts at the compaction block
```

*The harness never deletes anything itself; the server marks where the new context starts, and everything before that marker stops being sent to the model.*

Walk through it. The harness sends 152,000 tokens, over the 150,000 trigger. The server has the model write a summary, then continues the same request from the summary, so the harness receives both the compaction block and the next tool call in one response. On the following request the harness sends everything back, and the server starts the model's input at the compaction block.

The readable and the opaque designs trade different things. A readable summary can be logged, inspected, tested against the state inventory, and edited by the harness. An opaque item can carry state that is not text: OpenAI documents that it carries forward reasoning and tool declarations added mid-conversation. But nobody outside the provider can check what it kept.

> **What to remember:** Server-side compaction moves the summarizer call into the API and marks where the new context starts. Claude returns readable text; OpenAI returns an encrypted item that cannot be inspected.

### How a coding agent rebuilds its history: Codex CLI

The open-source Codex CLI shows what a harness does around the summary, which is where much of the engineering is. Its compaction code (`codex-rs/core/src/compact.rs` on the main branch at the time of writing) runs a summarization prompt over the current history and then builds a *replacement* history rather than splicing a summary into the old one.

The replacement history is assembled from four parts:

1. **The initial context, rendered fresh**: base instructions and the current environment state, generated again rather than copied, so they reflect the present.
2. **The most recent user messages, verbatim**, selected newest first until a budget of 20,000 tokens is used (`COMPACT_USER_MESSAGE_MAX_TOKENS`).
3. **The summary**, stored as a message that starts with a fixed prefix, so later compactions can recognise it and do not treat it as a user message.
4. **Items the harness pins** as always retained.

Everything else, the assistant messages and tool outputs, is dropped. The diagram shows the selection.

```mermaid
flowchart LR
    H["Old history"] -->|"user messages, newest first, up to 20,000 tokens"| U["Kept user messages"]
    H -->|"whole history read by the model"| S["Summary with fixed prefix"]
    H -->|"tool outputs and assistant turns"| D["Dropped"]
    E["Current environment"] -->|"rendered again"| I["Initial context"]
    I -->|"first"| N["New history"]
    U -->|"then"| N
    S -->|"then"| N
```

*The user's own words are copied, not paraphrased, because they hold the goal and the constraints; everything the agent did is reduced to the summary.*

Read it against part 1's inventory. Goal and constraints live in user messages, so Codex keeps those verbatim, up to the budget. Environment-backed state is regenerated from the environment, not remembered. Decisions, failures and pending work, the conversation-only state the agent produced itself, survive only through the summary.

One more detail shows the edge cases a harness has to handle. If the compaction call itself exceeds the context window, which can happen precisely when compaction is most needed, Codex removes the oldest history item and retries. A comment in the code notes that it trims from the beginning to preserve the cache prefix and keep recent messages intact.

Claude Code's documented behaviour follows the same pattern at the user level. It auto-compacts when the conversation approaches a configurable auto-compact window (at least 100,000 tokens, capped at the model's context window), and `/compact` takes instructions about what to preserve, as can a "Compact instructions" section in the project's `CLAUDE.md`. Anthropic's September 2025 post described its compaction as a model-written summary that keeps decisions, unresolved bugs and implementation details, followed by the five most recently accessed files.

> **What to remember:** Good harnesses rebuild the context rather than patch it: fresh environment state, the user's words verbatim, a summary of the agent's own work, and recently used files re-read.

### The mechanisms side by side

| Mechanism | Removes | Writes | Model call | Respects call/result pairs by | Main loss |
|---|---|---|---|---|---|
| Observation masking (SWE-agent) | Old tool outputs | Placeholder | No | Editing content, not removing messages | Details the model did not restate |
| Tool-result clearing (Claude API) | Oldest tool results | Placeholder | No | Keeping calls unless told otherwise | Same, plus a cache break per clearing |
| Rolling condenser (OpenHands) | Middle of history | Recursive summary | Yes, separate model | Moving the cut to unit boundaries | Details dropped across repeated rewrites |
| Threshold compaction (Claude, OpenAI APIs) | Everything before the marker | Summary or encrypted item | Yes, inside the request | Server-side handling | Whatever the summary omits; opaque on OpenAI |
| History rebuild (Codex CLI) | Assistant turns and tool outputs | Fresh context, user messages, summary | Yes | Rebuilding from scratch | Agent's own decisions and failures, unless summarized |

## Part 3: What each strategy loses, and what the evidence says

Part 2 described what each compaction mechanism does to the message list. The practical question is which one to use, and the answer depends on three things the mechanisms themselves do not show: how often each one makes the agent fail, what it does to the prompt cache, and what kind of information it silently drops. This part goes through the published measurements, then works out the cache economics, which turn out to reverse some of the conclusions, and ends with the approaches designed to lose less and a way to choose.

### The controlled comparison: masking against summarization

The most careful public comparison is the JetBrains Research paper "The Complexity Trap" (Lindenbauer et al., NeurIPS 2025 workshop). It ran SWE-agent on SWE-bench Verified, a set of 500 real GitHub issues with tests that check whether an agent's patch fixes them, under three policies:

- **Raw agent**: keep everything.
- **Observation masking**: replace observations older than 10 turns with a placeholder.
- **LLM summary**: when 31 unsummarized turns accumulate, summarize the oldest 21 with an OpenHands-style prompt and keep the last 10 in full.

It used five model configurations: Qwen3-32B with and without thinking, Qwen3-Coder 480B, and Gemini 2.5 Flash with and without thinking, with a turn limit of 250. Solve rate is the share of the 500 issues fixed. Cost is the average dollars per issue. A selection of the reported results, with 95% confidence intervals on the solve rate:

| Model | Strategy | Solve rate | Cost per issue |
|---|---|---|---|
| Qwen3-Coder 480B | Raw agent | 53.4% ± 4.3 | $1.29 |
| Qwen3-Coder 480B | Masking | 54.8% ± 4.4 | $0.61 |
| Qwen3-Coder 480B | LLM summary | 53.8% ± 4.2 | $0.64 |
| Gemini 2.5 Flash | Raw agent | 32.8% ± 4.1 | $0.41 |
| Gemini 2.5 Flash | Masking | 35.6% ± 4.2 | $0.18 |
| Gemini 2.5 Flash | LLM summary | 36.0% ± 4.1 | $0.24 |
| Gemini 2.5 Flash, thinking | Raw agent | 40.4% ± 4.3 | $0.56 |
| Gemini 2.5 Flash, thinking | Masking | 36.4% ± 4.2 | $0.24 |
| Gemini 2.5 Flash, thinking | LLM summary | 31.4% ± 4.0 | $0.25 |

Three findings come out of the full table.

**Both strategies roughly halved the cost** in the configurations with long enough trajectories, and the paper marks most of those reductions as statistically significant. Neither strategy significantly lowered the solve rate in most configurations; in three of the five, the cheapest strategy also solved more issues than the raw agent.

**Summarization did not beat masking.** Masking was cheapest in four of five configurations, and its solve rate was within noise of summarization's everywhere except Gemini 2.5 Flash with thinking, where masking was five points better. Look at the confidence intervals before reading more into the small differences: ±4 points on a 500-issue benchmark means a one-point gap is not evidence of anything.

**Summaries made trajectories longer.** With LLM summary, Gemini 2.5 Flash averaged 52 turns per issue against 44 with masking, and Qwen3-Coder 480B ran 13% longer than with masking. The authors' explanation is that a summary reads like progress and hides signs of failure that would otherwise make the agent stop. That is a hypothesis; the measured fact is the longer runs, which eat much of the saving from a bounded context. Generating the summaries also cost up to 7.2% of the total per issue.

The paper's caveats are real and the authors state them. It covers one domain, software engineering, where tool outputs are long and noisy, which favours masking. Both strategies used fixed triggers that ignore what the agent is doing. And the window size for masking needed retuning for a second scaffold: reusing 10 on OpenHands degraded results badly until it was raised, because OpenHands keeps retry turns that SWE-agent drops.

> **What to remember:** On SWE-bench Verified, masking old observations matched LLM summarization's solve rate at equal or lower cost, and summaries made agents run longer. The evidence is from one domain, with fixed triggers.

### The hybrid that beat both

The same paper tested a combination: mask observations from the start, and summarize only when the masked context still grows too large. The reasoning is that masking saves tokens immediately, while summarization is the only thing that bounds the context, so it should be the last resort.

The obvious parameters made the hybrid *worse*. Reusing the individual settings (summarize after 21 turns, window 10) cost more than either strategy alone, which the authors attribute to compounding cache inefficiencies and the extra summarizer calls. Tuned so that summarization fires at 43 turns, roughly when a masked context reaches the size a raw context has at 21 turns (about 30,000 tokens), it cost 7% less than masking and 11% less than summarization, and solved 2.6 points more than the raw agent with Qwen3-Coder 480B.

The caveat: the hybrid was tested on a 50-issue subset, with one model. Two and a half points on 50 issues is about one issue. The direction is plausible and consistent with the rest of the paper; the size of the effect is not established.

> **What to remember:** Masking early and summarizing late is the best-measured design, but only with parameters tuned so summarization rarely fires. Naively combined, the two cost more than either alone.

### What compaction does to the prompt cache

The JetBrains paper touches on caching only in passing: it notes that summarizer calls can reuse almost none of the cache, and it blames cache inefficiencies for the naive hybrid's extra cost. On a hosted API with prompt caching, the number of tokens is only half the story. The other half is how many of them are *cache reads*.

The mechanism, briefly. Prompt caching stores the provider's processed state for a prefix of the prompt. If the next request starts with exactly the same tokens, that prefix is billed as a cache read; anything after the first changed token is processed again and written to the cache. On the Claude API's published multipliers, a cache read costs 0.1 times the base input price and a five-minute cache write costs 1.25 times (some newer models read at 0.05 times). The Manus write-up calls the KV-cache hit rate the single most important metric for a production agent, quoting a tenfold price difference between cached and uncached input.

An append-only conversation is ideal for this: each request is the previous one plus a turn, so almost everything is a cache read. Compaction edits the past, which is exactly what invalidates a cache.

The script below redoes part 1's 60-turn run with that pricing. Each call pays 0.1 for the longest prefix it shares with the previous call and 1.25 for the rest. It compares the raw agent; *rolling* masking, which masks one more observation every turn, as a fixed window does; *batched* masking, which waits until 20 observations are unmasked and then masks down to 10 in one go; and the summary policy, whose summarizer calls are billed at the base price.

```python
# Same 60-turn run, now priced with prompt caching. A call pays 0.1x for the
# longest prefix it shares with the previous call and 1.25x to cache the rest.
PROMPT, ACT, PLACEHOLDER, SUMMARY, TURNS = 6_000, 250, 20, 1_500, 60
OBS = [3000, 400, 1200, 2500, 300, 1800]
READ, WRITE, BASE = 0.10, 1.25, 1.00

def obs(i):
    return OBS[i % len(OBS)]

def cost(calls, extra_uncached=0):
    """calls: list of contexts, each a list of (segment_id, tokens)."""
    total, prev = 0.0, []
    for ctx in calls:
        hit = 0
        for a, b in zip(prev, ctx):           # longest common prefix, in tokens
            if a != b:
                break
            hit += b[1]
        size = sum(tok for _, tok in ctx)
        total += READ * hit + WRITE * (size - hit)
        prev = ctx
    return total + BASE * extra_uncached

def turn(i, masked):
    return [(f"act{i}", ACT), (f"obs{i}", PLACEHOLDER if masked else obs(i))]

def run(policy):
    calls, extra, cut, start = [], 0, 0, 0
    for t in range(TURNS):
        ctx = [("prompt", PROMPT)]
        if policy == "raw":
            for i in range(t): ctx += turn(i, False)
        elif policy == "rolling mask":          # mask one more observation every turn
            for i in range(t): ctx += turn(i, i < t - 10)
        elif policy == "batched mask":          # mask only once 20 unmasked turns pile up
            if t - cut > 20: cut = t - 10
            for i in range(t): ctx += turn(i, i < cut)
        elif policy == "summary":               # fold 21 turns once 31 are unsummarized
            if t - start >= 31:
                extra += PROMPT + SUMMARY * (start > 0) + sum(ACT + obs(i) for i in range(start, start + 21))
                start += 21
            if start: ctx.append((f"summary@{start}", SUMMARY))
            for i in range(start, t): ctx += turn(i, False)
        calls.append(ctx)
    return cost(calls, extra)

base = run("raw")
for p in ["raw", "rolling mask", "batched mask", "summary"]:
    c = run(p)
    print(f"{p:<14}{c:>12,.0f} token-units  ({c / base:.0%} of raw)")
```

It prints:

```text
raw                481,742 token-units  (100% of raw)
rolling mask     1,199,182 token-units  (249% of raw)
batched mask       417,870 token-units  (87% of raw)
summary            476,292 token-units  (99% of raw)
```

This is this article' analysis on a toy model, not a published measurement, but the mechanism behind the numbers is simple and worth tracing. Without caching, rolling masking cut the total to 47% of raw (part 1). With caching, it costs two and a half times raw. On every turn, a fixed window masks the observation that just left the window, ten turns back. That edit invalidates the cache from that point on, so every call re-writes the last ten turns, about 15,000 tokens, at 1.25 times the base price, instead of reading them at 0.1 times. The raw agent's prompts are larger, but almost entirely cache reads.

Batching the masking fixes it. Masking ten observations at once, every ten turns, breaks the cache once per ten turns instead of every turn, and the smaller prompt then caches normally: 87% of raw. That is the purpose of the Claude API's `clear_at_least` option from part 2, and of Manus's rule to keep the context append-only. Summarization, which rewrites the context only once per 21 turns, comes out about even with raw on cost while bounding the context. These numbers depend on the invented sizes; the ordering depends only on how often each policy edits the past.

> **What to remember:** With prompt caching, what costs money is editing the past, not the size of the context. A fixed rolling window that masks one observation per turn can cost more than doing nothing; compact rarely and in large steps.

### Compaction in production: rare, expensive and on the critical path

A 2026 Microsoft Research preprint, "Benchmarking Long-Horizon Agent Context Compaction with CompactionBench" (Liu et al.), measured compaction at scale. It analysed 13.5 million GitHub Copilot agentic coding sessions from 3.2 million users, 760 million model calls in all. Only 7.8% of sessions triggered compaction, but those sessions accounted for 44.2% of all tokens consumed. The authors also report that compaction caused substantial foreground delay and sharply reduced prefix-cache reuse. These are a vendor's own measurements of its own product, and the preprint had not been peer reviewed at the time of writing.

Their proposed fix, APEC (asynchronous progressive compaction), attacks both costs. It prepares fine-grained, indexed summaries in the background while the agent keeps working, and appends them to a stable prefix rather than rewriting the history, so the cache survives. The paper reports up to 25.4% lower total cost and 9.6% shorter execution time, with task quality improved, across frontier models on their new benchmark. The general shape of background compaction is below; it describes the pattern, not APEC's exact protocol.

```mermaid
sequenceDiagram
    participant H as Harness
    participant A as Agent model
    participant S as Summarizer
    H->>A: context nearing the budget
    H->>S: older turns, in the background
    A-->>H: next tool call, agent keeps working
    S-->>H: summary of the older turns
    H->>H: append summary, stop sending the turns it covers
    H->>A: stable prefix, summary, recent turns
```

*The agent never waits for the summary, and the summary is appended rather than spliced into the middle, so the cached prefix before it stays valid.*

Trace it. When the context nears its budget, the harness starts a summarizer on the older turns but does not stop the agent, which keeps issuing tool calls. When the summary arrives, the harness appends it and stops sending the turns it covers. The agent's next request starts with the same stable prefix as before, so that part is still a cache read. The Claude API's on-demand compaction documents a background mode built on the same idea.

A second 2026 preprint, "Parallel Context Compaction for Long-Horizon LLM Agent Serving" (Cim et al.), adds a reliability observation. Blocking summarization stalls the agent for tens of seconds. The summarizer largely ignores instructions about summary length. And both the length of summaries and what they retain vary substantially from run to run, so the agent's retained knowledge is unpredictable. Their proposal summarizes blocks of history in parallel, which gives finer control over volume and reduced wall time at matched output volume on HotpotQA and LoCoMo.

> **What to remember:** In Copilot's data, the few sessions that compact consume nearly half the tokens. Blocking, cache-breaking summarization is the expensive part, and background, append-only designs remove most of that cost.

### What summaries lose, specifically

The cost results say little about *which* information is lost. The 2026 "Beyond Compaction" paper (Semenov and Dorofeev) lists four limitations of summarization-based compaction, and they line up with part 1's state inventory:

- **Unpredictable lossiness.** Which details survive depends on the summarizer's judgment on that run. The Parallel Compaction paper's observation of run-to-run variance is the measured version of this.
- **Destroyed causal structure.** A summary says what happened, often not why. "Switched to approach B" survives; "because approach A broke test 7 with a KeyError" often does not, and the agent may later retry A.
- **Blocking cost.** The summary has to be written before the agent can continue.
- **Compression-induced hallucination.** A summarizer can state things that never happened, such as a test that "now passes", and the agent then treats them as facts.

Combine these with the inventory and a pattern appears. The conversation-only state, which compaction most needs to keep, is exactly what summaries blur: exact strings become paraphrases, failed attempts become one clause or nothing, decisions lose their reasons. Environment-backed state, which summaries spend words on, could have been re-read from the environment.

> **What to remember:** Summaries most reliably lose the things only the conversation holds: exact strings, failed attempts and the reasons for decisions. They can also invent progress.

### Approaches that lose less

Four lines of work aim to keep compaction's savings while losing less.

**Restorable compression.** Manus's rule from part 1: drop content only if a pointer to it stays, such as a URL or a file path, so the agent can fetch it again. Masking with an informative placeholder ("output of `pytest tests/test_parser.py`, 2,400 tokens, re-run to see") is a cheap version of this.

**Structured eviction.** The Context Window Lifecycle (CWL) scheme in "Beyond Compaction" has the agent annotate its own trajectory as it goes, as typed episodes linked by dependencies. When the budget is exceeded, a deterministic policy with no model call evicts content in priority order. It keeps user turns and the exploration the agent is still reasoning over, and sheds action episodes whose effects are already persisted in the environment first. The authors report a single session completing 89 sequential tasks across 80 million tokens with no measurable drop in accuracy against isolated per-task sessions. That is one paper's self-reported result on its own benchmarks, but the design follows directly from the environment-backed versus conversation-only distinction.

**Optimized summarization instructions.** ACON (Kang et al., Microsoft) treats the summarizer's guidelines as something to optimize. It runs the agent, finds failures caused by compression, has a model revise the guidelines to keep what was missing, and repeats; it then distils the result into a smaller compressor model. On AppWorld, OfficeBench and a multi-objective QA task, the authors report 26–54% lower peak token usage with higher task success than other compression baselines. This is the systematic form of Anthropic's advice to tune a compaction prompt for recall first, then precision, on real traces.

**Externalized state.** Notes, to-do files and sub-agents move state out of the window on purpose, so less of it depends on a summary. Anthropic's guidance describes an agent that keeps a progress file and reads it back after each context reset, and sub-agents that explore in their own context and return a short result. Manus describes rewriting a `todo.md` at each step to keep the plan at the end of the context, where the model attends to it most.

> **What to remember:** The approaches that lose less either keep a way back to what they drop, decide what to drop from the run's structure rather than a summary, or move state into files before it needs compacting.

### Choosing a strategy

The evidence above, combined, suggests an order of preference. The diagram is this article' synthesis, not a published procedure.

```mermaid
flowchart TD
    Q["Context near its budget"] -->|"tool outputs dominate"| M["Clear old outputs in large batches"]
    M -->|"still too large"| S["Summarize, keeping user messages verbatim"]
    Q -->|"long conversation, little tool output"| S
    S -->|"must not block the agent"| B["Summarize in the background, append-only"]
    Q -->|"state can live in files"| N["Write notes or a to-do file first"]
    N -->|"fewer things to summarize"| M
```

*Clearing comes first because it is free and targets the bulk of the tokens; summarization is the fallback that bounds the context, and notes reduce how much it has to carry.*

Walk through it. If tool outputs dominate, as in coding and browsing agents, clear old outputs first, in large batches so the cache breaks rarely. If the context is still too large, summarize, keeping the user's messages verbatim and asking the summarizer by name for decisions with reasons, failed attempts with their error strings, and pending work. If the agent cannot afford to wait, run the summary in the background and append it. Before any of this, anything that can live in a file should: notes and to-do lists survive every compaction unchanged.

Then measure on the agent's own traces, as the JetBrains authors had to when their window size did not transfer between scaffolds. Three numbers matter: task success, cost including cache behaviour, and turns per task, which caught the trajectory elongation that summaries caused.

> **What to remember:** Clear early in large steps, summarize late with a prompt that names conversation-only state, keep user messages exact, prefer appending to rewriting, and measure success, cost and turns on real traces.

## Trade-offs and limitations

- The quadratic cost model ignores prompt caching, which changes the price of re-reading a prefix by an order of magnitude on most APIs. Part 3 redoes the arithmetic with caching, and the ranking of strategies changes.
- The worked example uses invented but plausible sizes. Real observation sizes vary far more, and one 40,000-token log can dominate a whole run. The point is the growth law, not the exact totals.
- The evidence that long contexts hurt accuracy comes mostly from controlled retrieval tasks (Context Rot, Lost in the Middle) and from coding-agent benchmarks. How much it matters for a given agent depends on how many distractors its context accumulates, which only measurement on that agent's own traces can show.
- The state inventory is this article' analysis, not a published taxonomy. It is meant as a checklist for evaluating summaries, and some agents will have other kinds of state, such as credentials held in the conversation or a user's stated preferences.
- Masking keeps the context growing: the placeholders and the model's own messages still accumulate, just more slowly. On a long enough run it reaches the limit anyway, which is why the best-performing configurations in part 3 fall back to summarization.
- Every summarizing mechanism adds a model call on the critical path. In the in-request designs the agent waits for the summary before it can act; in Codex's and OpenHands' designs the harness waits. Background variants exist, and part 3 covers what they cost.
- Readable summaries can be tested and audited; encrypted ones cannot. A harness on OpenAI's server-side compaction has to trust the provider's choice of what to keep, and has no way to check it beyond end-to-end task results.
- The defaults described here (100,000 and 150,000 token triggers, keep 3, `max_size` 240, a 20,000-token user-message budget) are current documentation and source code, and they change. Treat them as examples of the design space, not stable constants.
- Almost all the controlled evidence is from coding agents, whose tool outputs are long and re-fetchable. Agents with short, unrepeatable observations, such as conversations with users or one-off API reads, benefit less from masking and depend more on good summaries.
- The cache arithmetic in this part is a toy model with one pricing scheme. Real savings depend on the provider's multipliers, cache lifetime, and how long the agent pauses between calls; a cache that expires between turns makes the raw agent's advantage disappear.
- Several results here (CompactionBench and APEC, CWL, Parallel Compaction, ACON) come from single papers, some of them preprints, evaluated mostly on benchmarks their authors built. None has been independently replicated.
- Every strategy uses some trigger, by tokens, turns or events, that knows nothing about the task's structure. Compacting in the middle of a delicate multi-step edit is riskier than compacting between subtasks, and no evaluated system yet chooses the moment semantically.

## Common misconceptions or mistakes

- **"Compaction is only needed when the window is full."** Cost grows quadratically from the first turn, and measured accuracy degrades well inside the window. Waiting for the hard limit means paying the most and running degraded for the longest.
- **"Old observations are harmless history."** An old read of a file that has since been edited is not history, it is a wrong statement about the present. Keeping stale tool output can mislead the model.
- **"Summarizing everything preserves the most."** Summarization rewrites conversation-only state in the summarizer's words. Exact strings, failed approaches and constraints are exactly what a paraphrase tends to blur. The environment-backed parts did not need summarizing at all.
- **"Bigger context windows make this a solved problem."** Bigger windows move the hard failure further out. They do not change the quadratic cost or the accuracy loss with length.
- **Cutting a message range without checking tool-call pairs.** Removing a tool call but not its result, or the reverse, produces a conversation that tool-calling APIs reject. Any truncation or summarization must move its cut to a call/result boundary.
- **Assuming the summarizer sees what the agent saw.** A separate summarizer model with its own prompt reads the history as a transcript. It does not know which details the agent was about to need unless the prompt asks for them by category.
- **Summarizing the user's instructions.** The goal and constraints are the one part of the history that has to stay exact. Codex copies user messages verbatim for this reason. A paraphrased constraint ("keep the API stable") is weaker than the original ("do not change the public API").
- **Clearing a little at a time.** Each clearing invalidates the prompt cache from the edited point onward. Removing 2,000 tokens to break a 100,000-token cache costs far more than it saves; this is what `clear_at_least` guards against.
- **"Fewer tokens means lower cost."** With prompt caching, a strategy that edits the context every turn can cost more than keeping everything. Count cache writes, not just tokens.
- **"LLM summarization is the sophisticated, therefore better, option."** In the only controlled comparison, it did not beat masking on solve rate, cost more, and made trajectories longer. Use it where nothing simpler bounds the context.
- **"A good summary is a short one."** The summary's job is to carry the state the agent cannot get back elsewhere. Brevity achieved by dropping failed attempts and exact error strings causes repeated work.
- **"Tune the window once and reuse it."** The JetBrains masking window of 10 worked on SWE-agent and failed on OpenHands until retuned, because the two harnesses record turns differently. Parameters do not transfer between harnesses.

## Sources

- Anthropic, "Effective context engineering for AI agents" (September 2025): https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Lindenbauer et al., "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management" (arXiv 2508.21433, v3): https://arxiv.org/abs/2508.21433
- Yichao Ji, "Context Engineering for AI Agents: Lessons from Building Manus" (July 2025): https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- Hong, Troynikov and Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance" (Chroma, July 2025): https://research.trychroma.com/context-rot
- Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (TACL 2024): https://aclanthology.org/2024.tacl-1.9/
- Semenov and Dorofeev, "Beyond Compaction: Structured Context Eviction for Long-Horizon Agents" (arXiv 2606.11213): https://arxiv.org/abs/2606.11213
- Claude API documentation, "Context editing": https://platform.claude.com/docs/en/build-with-claude/context-editing
- Claude API documentation, "Compaction overview": https://platform.claude.com/docs/en/build-with-claude/compaction
- Claude API documentation, "Compaction at a token threshold": https://platform.claude.com/docs/en/build-with-claude/compaction-threshold
- OpenAI API documentation, "Compaction": https://developers.openai.com/api/docs/guides/compaction
- OpenHands software-agent SDK, `llm_summarizing_condenser.py`: https://github.com/OpenHands/software-agent-sdk/blob/main/openhands-sdk/openhands/sdk/context/condenser/llm_summarizing_condenser.py
- OpenHands software-agent SDK, summarizer prompt `summarizing_system.j2`: https://github.com/OpenHands/software-agent-sdk/blob/main/openhands-sdk/openhands/sdk/context/condenser/prompts/summarizing_system.j2
- OpenAI Codex CLI, `compact.rs`: https://github.com/openai/codex/blob/main/codex-rs/core/src/compact.rs
- Claude Code documentation, "Model configuration" (auto-compact window): https://code.claude.com/docs/en/model-config
- Claude Code documentation, "Manage costs effectively" (custom compaction instructions): https://code.claude.com/docs/en/costs
- Liu et al., "Benchmarking Long-Horizon Agent Context Compaction with CompactionBench" (Microsoft Research, 2026): https://www.microsoft.com/en-us/research/publication/benchmarking-long-horizon-agent-context-compaction-with-compactionbench/
- Cim et al., "Parallel Context Compaction for Long-Horizon LLM Agent Serving" (arXiv 2605.23296): https://arxiv.org/abs/2605.23296
- Kang et al., "ACON: Optimizing Context Compression for Long-horizon LLM Agents" (arXiv 2510.00615): https://arxiv.org/abs/2510.00615
- Claude API documentation, "Prompt caching" (pricing multipliers): https://platform.claude.com/docs/en/build-with-claude/prompt-caching