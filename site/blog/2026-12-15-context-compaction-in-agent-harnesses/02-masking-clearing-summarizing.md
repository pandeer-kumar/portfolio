---
title: "Masking, clearing and summarizing, mechanically"
series: "context-compaction-in-agent-harnesses"
order: 2
readTime: "13 min"
aiGenerated: true
---

Chapter 1 showed that an agent's context is mostly old tool output and that its cost grows with the square of the run length. Harnesses respond in a handful of concrete ways, and the documentation for each tends to describe what it achieves rather than what it does to the message list. This chapter takes the main mechanisms apart: which messages each one touches, when it fires, what it writes in their place, and what invariants it has to respect so that the next API call is still valid. The examples come from SWE-agent, the Claude API, OpenHands, the OpenAI API and the open-source Codex CLI.

## Observation masking: blank the old tool outputs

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

The `safe_cut` function shows an invariant that every mechanism in this chapter has to respect. Tool-calling APIs reject a conversation in which a tool result appears without the assistant message that requested it, or a tool call appears without its result. So any operation that removes a *range* of messages, as truncation and summarization do, must move its cut point to a boundary that keeps each call and its result together. Masking sidesteps the problem because it edits content without removing messages: the tool message still exists, with placeholder text.

> **What to remember:** Masking blanks old tool outputs and keeps every word the model wrote. It works because models restate what mattered; it loses whatever they did not restate.

## Tool-result clearing on the Claude API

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

**Clearing breaks the prompt cache.** Prompt caching lets a request reuse the provider's processed state for a prefix it has seen before, at a fraction of the price. Changing any earlier content invalidates the cache from that point on. That is why `clear_at_least` exists: the documentation recommends clearing enough tokens each time to make the cache invalidation worthwhile. Chapter 3 quantifies this, and it turns out to decide whether masking saves money at all.

The same page offers `clear_thinking_20251015`, which applies the same idea to the model's extended-thinking blocks from earlier turns.

> **What to remember:** Tool-result clearing is masking as an API feature: oldest results first, keep the newest few, keep the calls. Its `clear_at_least` option exists because every clearing breaks the cache.

## Rolling LLM summarization: the OpenHands condenser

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

The summarizer prompt matters as much as the trigger. OpenHands asks for named sections: the user's context and requirements, task tracking with exact task IDs, completed and pending work, current state, and for code tasks the file paths and signatures, failing tests with their error messages, changes made, dependencies, and version-control status. Map that against the state inventory from chapter 1 and the coverage is good: constraints, decisions, failures and pending work each have a slot. What a prompt cannot guarantee is that the summarizer fills them faithfully.

Halving on each condensation is a deliberate choice. Condensing to just under the limit would trigger again a few turns later, paying for a summarizer call each time. Condensing to half buys many turns between calls, at the price of forgetting more each time.

> **What to remember:** A rolling condenser keeps the head and a recent tail, summarizes the middle together with the previous summary, and drops to about half the limit. Early details survive only if every successive summary repeats them.

## Server-side compaction in the Claude and OpenAI APIs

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

## How a coding agent rebuilds its history: Codex CLI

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

Read it against chapter 1's inventory. Goal and constraints live in user messages, so Codex keeps those verbatim, up to the budget. Environment-backed state is regenerated from the environment, not remembered. Decisions, failures and pending work, the conversation-only state the agent produced itself, survive only through the summary.

One more detail shows the edge cases a harness has to handle. If the compaction call itself exceeds the context window, which can happen precisely when compaction is most needed, Codex removes the oldest history item and retries. A comment in the code notes that it trims from the beginning to preserve the cache prefix and keep recent messages intact.

Claude Code's documented behaviour follows the same pattern at the user level. It auto-compacts when the conversation approaches a configurable auto-compact window (at least 100,000 tokens, capped at the model's context window), and `/compact` takes instructions about what to preserve, as can a "Compact instructions" section in the project's `CLAUDE.md`. Anthropic's September 2025 post described its compaction as a model-written summary that keeps decisions, unresolved bugs and implementation details, followed by the five most recently accessed files.

> **What to remember:** Good harnesses rebuild the context rather than patch it: fresh environment state, the user's words verbatim, a summary of the agent's own work, and recently used files re-read.

## The mechanisms side by side

| Mechanism | Removes | Writes | Model call | Respects call/result pairs by | Main loss |
|---|---|---|---|---|---|
| Observation masking (SWE-agent) | Old tool outputs | Placeholder | No | Editing content, not removing messages | Details the model did not restate |
| Tool-result clearing (Claude API) | Oldest tool results | Placeholder | No | Keeping calls unless told otherwise | Same, plus a cache break per clearing |
| Rolling condenser (OpenHands) | Middle of history | Recursive summary | Yes, separate model | Moving the cut to unit boundaries | Details dropped across repeated rewrites |
| Threshold compaction (Claude, OpenAI APIs) | Everything before the marker | Summary or encrypted item | Yes, inside the request | Server-side handling | Whatever the summary omits; opaque on OpenAI |
| History rebuild (Codex CLI) | Assistant turns and tool outputs | Fresh context, user messages, summary | Yes | Rebuilding from scratch | Agent's own decisions and failures, unless summarized |

## Trade-offs and limitations

- Masking keeps the context growing: the placeholders and the model's own messages still accumulate, just more slowly. On a long enough run it reaches the limit anyway, which is why the best-performing configurations in chapter 3 fall back to summarization.
- Every summarizing mechanism adds a model call on the critical path. In the in-request designs the agent waits for the summary before it can act; in Codex's and OpenHands' designs the harness waits. Background variants exist, and chapter 3 covers what they cost.
- Readable summaries can be tested and audited; encrypted ones cannot. A harness on OpenAI's server-side compaction has to trust the provider's choice of what to keep, and has no way to check it beyond end-to-end task results.
- The defaults described here (100,000 and 150,000 token triggers, keep 3, `max_size` 240, a 20,000-token user-message budget) are current documentation and source code, and they change. Treat them as examples of the design space, not stable constants.

## Common misconceptions or mistakes

- **Cutting a message range without checking tool-call pairs.** Removing a tool call but not its result, or the reverse, produces a conversation that tool-calling APIs reject. Any truncation or summarization must move its cut to a call/result boundary.
- **Assuming the summarizer sees what the agent saw.** A separate summarizer model with its own prompt reads the history as a transcript. It does not know which details the agent was about to need unless the prompt asks for them by category.
- **Summarizing the user's instructions.** The goal and constraints are the one part of the history that has to stay exact. Codex copies user messages verbatim for this reason. A paraphrased constraint ("keep the API stable") is weaker than the original ("do not change the public API").
- **Clearing a little at a time.** Each clearing invalidates the prompt cache from the edited point onward. Removing 2,000 tokens to break a 100,000-token cache costs far more than it saves; this is what `clear_at_least` guards against.

## Sources

- Lindenbauer et al., "The Complexity Trap" (arXiv 2508.21433, v3): https://arxiv.org/abs/2508.21433
- Claude API documentation, "Context editing": https://platform.claude.com/docs/en/build-with-claude/context-editing
- Claude API documentation, "Compaction overview": https://platform.claude.com/docs/en/build-with-claude/compaction
- Claude API documentation, "Compaction at a token threshold": https://platform.claude.com/docs/en/build-with-claude/compaction-threshold
- OpenAI API documentation, "Compaction": https://developers.openai.com/api/docs/guides/compaction
- OpenHands software-agent SDK, `llm_summarizing_condenser.py`: https://github.com/OpenHands/software-agent-sdk/blob/main/openhands-sdk/openhands/sdk/context/condenser/llm_summarizing_condenser.py
- OpenHands software-agent SDK, summarizer prompt `summarizing_system.j2`: https://github.com/OpenHands/software-agent-sdk/blob/main/openhands-sdk/openhands/sdk/context/condenser/prompts/summarizing_system.j2
- OpenAI Codex CLI, `compact.rs`: https://github.com/openai/codex/blob/main/codex-rs/core/src/compact.rs
- Claude Code documentation, "Model configuration" (auto-compact window): https://code.claude.com/docs/en/model-config
- Claude Code documentation, "Manage costs effectively" (custom compaction instructions): https://code.claude.com/docs/en/costs
- Anthropic, "Effective context engineering for AI agents": https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
