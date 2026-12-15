---
title: "Choosing a harness and context strategy for a complex agent system: compaction, notes, session resets or sub-agents"
hook: "On a 2,000-turn task, masking alone overflowed a 200k window, masking plus summaries cost 29.7M token-units and fresh sessions with a progress file cost 24.7M. Which one wins depends on where the task's state can live."
domain: "Agents and harnesses"
format: deep-dive
tags: [agents, harness-design, context-engineering, compaction, multi-agent]
readTime: "27 min"
date: 2026-12-15
aiGenerated: true
---

A simple agent needs very little harness: a loop, a few tools and a context window that never fills. A complex agent system is different. It runs for hundreds or thousands of tool calls, spans several context windows, sometimes splits work across agents, and must survive crashes and redeploys. For a system like that, the harness is most of the engineering, and the central design question is where the agent's working state lives and what happens to it when the context window fills.

There are several published answers, and they disagree on the surface. Anthropic's context-engineering guide lists compaction, structured note-taking and sub-agent architectures as three separate techniques. Its long-running-agent harness says compaction alone was not enough and resets the context at each session, carrying state in a progress file and git. Its research system fans out to parallel sub-agents and reports a large quality gain at about fifteen times the tokens of a chat. Cognition argues the opposite for most tasks: keep one thread, because parallel agents make conflicting decisions. Manus keeps a single thread too, but treats the file system as memory and designs every compression to be reversible.

These are not competing fashions. Each is the right answer to a different task shape. This article builds the decision from the mechanism up. It starts with what a harness decides and where state can live. It then turns the published experience into a short set of questions about the task, walks through the strategies from the cheapest and least lossy to the most structural, and runs a cost model of one long task under each strategy, with prompt-cache pricing, at three task lengths. It ends with reference designs for three kinds of complex system and what to measure before committing to one.

```mermaid
flowchart LR
    T["Task shape"] -->|"how long, how coupled"| Q["Where must state live?"]
    Q -->|"in the conversation"| C["Compaction in one thread"]
    Q -->|"in files and the environment"| S["Notes and session resets"]
    Q -->|"in independent slices"| A["Sub-agents with hand-backs"]
    C -->|"measure"| M["Success, cost, turns"]
    S -->|"measure"| M
    A -->|"measure"| M
```

*The strategy follows from where the task's state can be kept outside the model's context; every choice is then checked on the same three numbers.*

## Part 1: What a harness decides

A harness is everything around the model call: the code that assembles each prompt, runs the tools the model asks for, decides what to keep, and decides when the work is done. For a complex system, it helps to list those decisions explicitly, because each one interacts with the context strategy.

### The parts of a harness

Six pieces of a harness matter for this discussion.

- **The loop.** How often the model is consulted. Most coding and research agents run a ReAct-style loop, one model call per tool call, sometimes with an explicit plan written first. The loop sets how many times the context is re-read, which is where most of the cost goes.
- **Context assembly.** What goes into each request: the system prompt, tool definitions, project instructions, the conversation so far, and anything retrieved. This is where caching is won or lost, because a provider can only reuse the processed state of a prefix that has not changed.
- **State stores.** Places other than the context where the agent can put and later read information: files, a git history, a database, a memory tool, a to-do list.
- **Compaction.** The policy for shrinking the context when it grows too large: clearing old tool outputs, summarizing, or both.
- **Delegation.** Whether the agent can start other agents with their own context windows, and what those agents hand back.
- **Recovery.** What happens when a tool fails, the process crashes or the harness is redeployed mid-task: whether the run resumes from a checkpoint or starts over.

The first five decide what the model sees. The sixth decides whether a long task survives the infrastructure it runs on.

```mermaid
flowchart TD
    L["Loop: when to call the model"] -->|"each call reads"| C["Assembled context"]
    C -->|"grows with every turn"| K["Compaction policy"]
    K -->|"moves durable facts to"| S["State stores: files, git, memory"]
    S -->|"read back on demand"| C
    L -->|"may start"| D["Sub-agents with own windows"]
    D -->|"hand back summaries or file paths"| C
    R["Recovery: checkpoints"] -->|"restores"| S
```

*The context is the only thing the model sees; compaction, state stores and delegation are all ways of keeping it small without losing what the task needs.*

### Why the window is a budget, not a container

The first instinct with a long task is to use a model with a bigger window. The evidence says that does not remove the problem, for two reasons.

The first is quality. Chroma's "Context Rot" report evaluated 18 models, including GPT-4.1, Claude 4, Gemini 2.5 and Qwen3, on tasks deliberately kept simple so that input length was the only variable. Performance degraded as input grew, often in non-uniform ways. On LongMemEval, the models did well when given a focused prompt of about 300 tokens containing only the relevant part of a chat history, and consistently worse when given the full 113,000-token history that contained it. The extra tokens added a retrieval step, and retrieval inside a long context is where the models slipped. Anthropic's context-engineering guide draws the same conclusion and calls the result an attention budget: every added token draws it down, so context should be treated as a finite resource with diminishing returns.

The second is cost. An agent that calls the model once per tool call re-reads its whole context on every call. If each turn adds a roughly constant number of tokens, the total input over a run grows with the square of the number of turns. Prompt caching cuts the price of re-reading an unchanged prefix to about a tenth, but it does not change the shape of the curve, and anything that rewrites the past breaks the cache from that point on.

So the window is a budget to spend carefully, not a container to fill. A complex system needs a policy for what earns a place in it.

### Three places state can live

Everything an agent knows during a task lives in one of three places, and the choice of strategy is mostly a choice about which one holds each kind of state.

- **The context window.** Fast to use, since the model sees it directly, but expensive per token, subject to context rot, and lost or rewritten at every compaction.
- **The environment.** The files the agent has edited, the git history, the test results, the database rows. This state survives any compaction, and the agent can read it again with a tool call. Its weakness is that it records what happened, not why.
- **Explicit memory.** Notes the agent writes on purpose: a progress file, a to-do list, a feature checklist, a memory tool's store. It survives compaction and records intent and decisions, but only if the agent writes it, and only as well as the agent writes it.

The useful distinction is between state the environment can give back and state that exists only in the conversation. A file's contents can be re-read; the reason the agent chose one approach over another, the error message from an attempt it abandoned, or the user's clarification in turn twelve cannot, unless something wrote them down. Every compaction strategy is safe for the first kind and risky for the second. Manus states this as a design rule: its compression is always restorable, so a web page can be dropped from the context as long as its URL stays, and a document's contents can go as long as its path in the sandbox remains.

```mermaid
flowchart LR
    W["Context window"] -->|"agent writes deliberately"| M["Explicit memory: notes, checklists"]
    W -->|"side effect of tool calls"| E["Environment: files, git, tests"]
    E -->|"re-read with a tool"| W
    M -->|"re-read at session start"| W
    W -->|"compaction drops or rewrites"| X["Lost unless written down"]
```

*Anything that only exists in the conversation, such as reasons, abandoned attempts and user clarifications, is lost at compaction unless the agent moves it to memory first.*

> **What to remember:** A harness decides the loop, context assembly, state stores, compaction, delegation and recovery. Treat the window as a budget, and sort the task's state into what the environment can give back and what exists only in the conversation, because that sorting decides the strategy.

## Part 2: The questions that pick the design

The published systems differ because their tasks differ. Five questions about the task capture most of the difference. They are this article's synthesis of the sources, not a published procedure, and each points to the source that motivates it.

### How long is the task, in tool calls?

The length of a run decides whether compaction is needed at all. Manus reports that a typical task takes around 50 tool calls. Anthropic's research system describes production conversations spanning hundreds of turns. Anthropic's long-running coding harness targets work that spans many context windows, hours or days, such as building a web app against a list of over 200 features.

At around 50 tool calls with moderate outputs, a modern window holds the whole run, and the right strategy is often just to keep the context clean and cache-friendly. At hundreds of calls, something must be removed. At thousands, even an aggressively cleared single context eventually fills, and the design has to plan for starting fresh. Part 4 puts numbers on these thresholds for one task shape.

### Can the environment hold the state?

This is the most important question. In software engineering the answer is mostly yes: code, tests and commits record progress, and an agent can read them back. In a long customer-support conversation the answer is mostly no: the history of what the customer said and what was promised lives only in the conversation.

When the environment can hold the state, a fresh context is cheap to rebuild, and session resets with a progress file become viable. When it cannot, the conversation has to carry the state forward, and the design falls back on summarization, preferably with notes the agent writes during the run so that the summary has less to carry.

### Can the work be split into independent slices?

Anthropic's research system works because research decomposes: one sub-agent can investigate one company's board members while another investigates a different company, and neither needs the other's findings to do its job. The same write-up is explicit about the limit: domains where all agents must share the same context or where there are many dependencies between agents are not a good fit, and most coding tasks involve fewer truly parallelizable tasks than research.

Cognition's argument is the same limit, stated as a principle. In its example, a task to build a game is split between one sub-agent building the background and another building the player's character, and they come back in visually incompatible styles because each made decisions the other could not see. Its two principles are to share full context and traces rather than individual messages, and that actions carry implicit decisions, so conflicting decisions produce bad results.

### How much does an error cost, and can it be checked?

A task with a cheap, reliable check, such as a test suite, can afford more aggressive strategies, because the check catches what a lossy compaction broke. Anthropic's harness found that the agent would mark features as done without end-to-end testing, and that giving it browser automation to test as a user would improved results substantially. A task without such a check depends more heavily on the context being complete, because nothing outside the model catches a forgotten constraint.

### What do latency and cost allow?

Two numbers from the sources frame the budget. Anthropic reports that in its data agents use about four times the tokens of a chat interaction, and multi-agent systems about fifteen times. Manus reports an input-to-output ratio of about 100 to 1 for its agent, and points out that for Claude Sonnet a cached input token costs $0.30 per million against $3 uncached, a tenfold difference. In an agent, input dominates, and the cache hit rate dominates the input bill. A strategy that saves tokens but rewrites the prefix on every turn can cost more than one that keeps more tokens but leaves the prefix alone.

| Question | If the answer is… | It points toward |
|---|---|---|
| How long is the run? | Tens of tool calls | One clean, cache-friendly context |
| | Hundreds | Clearing old tool output, then summarizing |
| | Thousands, many windows | Session resets with explicit handoff state |
| Can the environment hold the state? | Yes (code, files, records) | Resets and notes; aggressive clearing is safe |
| | No (the conversation is the state) | Summaries, with notes written during the run |
| Can the work be split? | Independent slices | Sub-agents that hand back summaries or files |
| | Tightly coupled decisions | One thread, with compaction |
| Is there a reliable check? | Yes | Lossier strategies are acceptable |
| | No | Keep more context; verify summaries |
| Is cost tight? | Yes | Cache-stable prefix, batched compaction, no fan-out |

> **What to remember:** Ask how long the run is, whether the environment can hold the state, whether the work splits into independent slices, whether errors can be checked, and what the cost budget is. The answers, not the framework, pick the design.

## Part 3: The strategies, from lightest to most structural

The strategies form a ladder. The lower rungs change little and lose little; the higher rungs change the shape of the system. A complex system usually uses several at once, and the usual mistake is to reach for a higher rung before the lower ones are in place.

```mermaid
flowchart TD
    J["Just-in-time retrieval: load by reference"] -->|"context still grows"| C["Clear old tool outputs in batches"]
    C -->|"still near the budget"| S["Summarize, keep recent turns verbatim"]
    S -->|"summary must carry too much"| N["Notes and checklists written during the run"]
    N -->|"task spans many windows"| R["Session resets with a handoff file"]
    R -->|"work splits into independent slices"| A["Sub-agents with own windows"]
```

*Each rung is used when the one below it is no longer enough; the lower rungs stay in place underneath the higher ones.*

### Rung one: load context just in time

The cheapest token is one that never enters the window. Anthropic's guide describes "just in time" context: instead of loading all relevant data up front, the agent keeps lightweight references, such as file paths, stored queries and links, and loads the content with a tool when it needs it. Claude Code uses a hybrid, according to the same guide: project instruction files are placed in context up front, while glob and grep let the agent find and read files on demand.

This is not a compaction strategy, but it decides how much compaction is needed later. An agent that reads a 3,000-line file to find one function puts 3,000 lines into a context that will be re-read on every following turn. An agent that greps first and reads twenty lines puts in twenty.

### Rung two: clear old tool outputs

In coding and browsing agents, tool outputs are most of the context. Clearing them, by replacing an old output with a short placeholder while keeping the call that produced it, removes the bulk of the tokens and loses only state the environment can give back. Anthropic's guide calls tool result clearing one of the safest, lightest-touch forms of compaction.

The strongest public evidence for this rung is the JetBrains Research paper "The Complexity Trap" (Lindenbauer et al.), which ran SWE-agent on SWE-bench Verified with several models. Masking observations older than ten turns roughly halved the cost against keeping everything, and matched LLM summarization's solve rate at equal or lower cost in most configurations. With summaries, the agents also ran longer: Gemini 2.5 Flash averaged 52 turns per issue with summaries against 44 with masking.

Two details decide whether clearing pays off on a cached API. Clear in batches rather than one output per turn, because each clearing edits the past and breaks the cache from that point; clearing many outputs at once breaks it rarely. And keep the call that produced each cleared output, so the model knows the information exists and how to get it back.

### Rung three: summarize, but late

Clearing cannot bound the context on its own: the calls, the agent's reasoning and the placeholders still accumulate. Summarization is the step that bounds it. When the context crosses a threshold, a model call rewrites the older part of the history as a summary, and the run continues from the summary plus the most recent turns.

Anthropic's guide describes how Claude Code does this: the message history is passed to the model to summarize, preserving architectural decisions, unresolved bugs and implementation details while discarding redundant tool outputs, and the agent continues with the compressed context plus the five most recently accessed files. It also gives the most useful advice on writing the summarizer's prompt: tune it on complex agent traces, first maximizing recall so that it captures every relevant piece of information, then improving precision by cutting what is superfluous.

Summaries are where conversation-only state is lost, so this rung should fire as late and as rarely as possible. The JetBrains paper tested exactly that combination: mask from the start, summarize only when the masked context is still too large. With parameters tuned so summarization fired late, the hybrid was cheaper than either strategy alone on a small subset; with naive parameters it cost more than either. GitHub Copilot's production data, analysed in a 2026 Microsoft Research preprint, shows why getting this right matters: only 7.8% of agent sessions triggered compaction, but those sessions consumed 44.2% of all tokens.

### Rung four: notes the agent writes during the run

A summary written at the end of a long context has to reconstruct everything at once, under pressure, from a context that is by then degraded. Notes written during the run spread that work out and write each fact down while it is fresh.

Anthropic's guide calls this structured note-taking: the agent regularly writes notes to a store outside the context window and pulls them back in later. It gives Claude Code's to-do list and a custom agent's NOTES.md file as examples, and describes Claude playing Pokémon keeping precise tallies across thousands of game steps, such as how many steps it had spent training in one area and how many levels a character had gained toward a target.

Manus adds a second reason to keep a to-do file: attention. Its agent rewrites a todo.md file as it works, checking items off. Because the latest version is always near the end of the context, the global plan stays in the model's recent attention instead of being buried in the middle of a long history. Manus describes this as using natural language to bias the model's focus toward the objective, without architectural changes.

Notes and summaries complement each other. With good notes, a summary has less to carry, and what it drops is less likely to matter.

### Rung five: reset the session, hand off through files

When a task spans many context windows, compaction runs again and again, and each summary is a summary of a summary. Anthropic's long-running-agent harness reports that compaction alone was not sufficient: even a frontier model running in a loop across many windows fell short of building a production-quality web app from a high-level prompt. Its observed failures were trying to do too much at once, running out of context mid-feature and leaving the next session to guess, and, later in the project, a fresh session seeing progress and declaring the job done.

Its fix moves the state out of the conversation entirely. An initializer session sets up the environment: an init.sh script to start the app, a claude-progress.txt file logging what agents have done, an initial git commit, and a feature list of over 200 end-to-end features, all marked as failing. Every later session is told to work on one feature at a time, commit with a descriptive message, update the progress file, and leave the code in a state fit to merge. The authors chose JSON for the feature list because the model was less likely to inappropriately change or overwrite JSON than Markdown, and they told the agent that removing or editing tests was unacceptable.

```mermaid
sequenceDiagram
    participant H as Harness
    participant A as New session
    participant F as Progress file and git
    participant E as App and tests
    H->>A: fresh context, same prompt
    A->>F: read progress log, feature list, git log
    A->>E: start the app, run a basic end-to-end check
    A->>E: implement one failing feature, test it
    A->>F: commit, mark feature passing, append progress
    A-->>H: session ends, context discarded
```

*Each session starts empty and rebuilds its picture of the task from files; nothing depends on a summary surviving from the session before.*

The important step is the second one. Each session begins by reading the progress file, the feature list and the git log, then starts the app and runs a basic end-to-end test before touching anything. That catches a broken state left by the previous session before new work makes it worse. A session's picture of the task is rebuilt from files every time, so no summary of a summary is ever involved.

This rung works only when the environment can hold the state, which is why it suits software so well. It also shifts work onto the agent: if a session forgets to update the progress file, the next one inherits a gap. The harness's footnote is worth noting too: the "initializer" and "coding" agents differ only in their first user prompt; the system prompt, tools and harness are identical.

### Rung six: sub-agents with their own windows

The last rung splits the work across context windows that run at the same time. An orchestrator writes a plan, hands each sub-agent a slice with a brief, and receives back a condensed result. Anthropic's guide says each sub-agent might use tens of thousands of tokens exploring, but returns a distilled summary, often 1,000 to 2,000 tokens. The detailed search context stays isolated in the sub-agent, and the lead agent works on the synthesis.

Anthropic's research system is the main published example. With Claude Opus 4 as the lead and Claude Sonnet 4 sub-agents, it outperformed a single Claude Opus 4 agent by 90.2% on the company's internal research evaluation. In its BrowseComp analysis, token usage alone explained 80% of the variance in performance, which the authors read as support for an architecture that adds capacity by spreading work across separate windows. Two of its context details are worth copying. The lead agent saves its plan to memory at the start, because a context over 200,000 tokens would be truncated and the plan must survive. And sub-agents can write their outputs to a file system and pass back lightweight references, which the write-up says reduces the "game of telephone" of passing everything through the coordinator.

```mermaid
flowchart TD
    L["Lead agent: plan saved to memory"] -->|"brief with scope and output format"| S1["Sub-agent 1, own window"]
    L -->|"brief"| S2["Sub-agent 2, own window"]
    L -->|"brief"| S3["Sub-agent 3, own window"]
    S1 -->|"writes full results"| F["Shared file or artifact store"]
    S2 -->|"writes full results"| F
    S3 -->|"1,000 to 2,000 token summary"| L
    F -->|"lightweight references"| L
```

*Each sub-agent's exploration stays in its own window; the lead receives summaries or file references and keeps its plan outside its context.*

The costs are explicit in the same write-up: about fifteen times the tokens of a chat, worthwhile only when the task's value justifies it, and a poor fit for work with many dependencies between agents. It also describes a bottleneck: the lead runs sub-agents synchronously, waiting for each batch to finish, so it cannot steer them and one slow sub-agent blocks the rest.

> **What to remember:** Climb the ladder only as far as the task needs: load by reference, clear old outputs in batches, summarize late with a recall-first prompt, write notes during the run, reset sessions with a handoff file when the task spans many windows, and fan out only for independent slices.

## Part 4: A cost model of one long task

Published results come from different tasks, models and prices, so they cannot be compared directly. To see how the strategies differ on the same task, the script below models one long agent run and bills it under each strategy, using prompt-cache pricing.

### The model

The task is a sequence of tool calls. Each tool output's size is drawn from a log-normal distribution with a median of about 1,500 tokens and a long tail, which is roughly the shape of file reads, test output and search results. Each model call outputs a 150-token action. The system prompt is 8,000 tokens, the window is 200,000 and summarization triggers at 150,000.

Costs are in units of one uncached input token. A call pays 0.1 for the prefix it shares with the previous call to the same context (a cache read), 1.25 for everything after the first difference (a cache write), and 5 per output token. These are the ratios of the Claude API's published prices for a Sonnet-class model. The strategies are:

- **Raw**: keep everything. On long runs this overflows the window, so its cost is a reference point, not a real option.
- **Summarize at 150k**: when the context crosses the trigger, one call writes a 3,000-token summary, and the run continues from the summary plus the last 10 turns.
- **Mask**: once 20 tool outputs are unmasked, replace all but the newest 10 with a 20-token placeholder, in one batch.
- **Mask plus summarize**: mask as above, and summarize only if the masked context still crosses the trigger.
- **Sessions plus progress file**: a fresh context every 50 turns; each session spends four turns re-orienting (reading the progress file, the git log, running a check), masks as above, and appends 400 tokens to the progress file at the end.
- **Six sub-agents**: a lead hands each worker a sixth of the task; each worker starts with a 1,000-token brief, spends six turns re-discovering shared context, masks as above, and returns a 1,500-token summary.

```python
import random

READ, WRITE, OUT = 0.1, 1.25, 5.0
SYSTEM, ACTION, WINDOW, TRIGGER = 8_000, 150, 200_000, 150_000
SUMMARY, NOTE, HANDBACK = 3_000, 400, 1_500

def task(seed=7, turns=300):
    rng = random.Random(seed)
    return [int(rng.lognormvariate(7.4, 0.9)) for _ in range(turns)]

def new_bill(): return {'cost': 0.0, 'calls': 0, 'summaries': 0, 'overflow': False}

class Ctx:
    """A context is a list of (id, tokens) segments. A call pays READ for the
    prefix it shares with the previous call and WRITE for the rest."""
    def __init__(s, bill): s.seg, s.prev, s.bill, s.peak = [], [], bill, 0
    def size(s): return sum(t for _, t in s.seg)
    def call(s, out_tokens):
        shared = 0
        for a, b in zip(s.prev, s.seg):
            if a != b: break
            shared += a[1]
        s.bill['cost'] += shared * READ + (s.size() - shared) * WRITE + out_tokens * OUT
        s.bill['calls'] += 1
        s.peak = max(s.peak, s.size())
        s.prev = list(s.seg)

def run_single(obs, mask_every=None, keep=10, summarize=False):
    b = new_bill(); c = Ctx(b); c.seg = [('sys', SYSTEM)]
    for i, o in enumerate(obs):
        c.call(ACTION)
        c.seg += [(f'a{i}', ACTION), (f'o{i}', o)]
        if mask_every:   # batched masking: wait, then mask down to `keep`
            live = [k for k, (sid, t) in enumerate(c.seg) if sid.startswith('o') and t > 20]
            if len(live) >= mask_every:
                for k in live[:-keep]: c.seg[k] = (c.seg[k][0] + 'm', 20)
        if summarize and c.size() > TRIGGER:   # blocking summary, keep the last 10 turns
            c.call(SUMMARY); b['summaries'] += 1
            c.seg = [('sys', SYSTEM), (f's{i}', SUMMARY)] + c.seg[-20:]
        if c.size() > WINDOW: b['overflow'] = True
    c.call(ACTION)
    return b, c.peak
# run_sessions and run_subagents follow the same pattern; see the description above.
```

### Results at 300 turns

```text
task: 300 tool turns, 683,487 tokens of tool output, median 1,475
strategy                   cost (M)  vs raw  peak ctx  calls summaries  overflow
raw, no compaction            12.14    1.00   736,487    301         0  True
summarize at 150k              4.10    0.34   152,835    307         6  False
mask (batch 20 -> 10)          3.82    0.31   103,750    301         0  False
mask + summarize at 150k       3.82    0.31   103,750    301         0  False
sessions + progress file       3.37    0.28    88,728    330         0  False
6 sub-agents                   3.65    0.30    90,305    349         0  False
```

Read the table from the top. Keeping everything would need a 736,000-token context and cost three times as much as anything else, so some strategy is mandatory at this length. Summarizing alone keeps the run inside the window but fires six times; each of those is a lossy rewrite of the history. Masking alone costs a little less, peaks at about 104,000 tokens, and never needs a summary, so at 300 turns masking plus summarize behaves exactly like masking: the safety net never fires. Session resets are cheapest, because each fresh session's context stays small, even after paying for re-orientation. Sub-agents cost slightly less than masking in one thread, for the same reason, but more than resets because each worker re-discovers shared context.

The spread between the four sensible strategies is small, about 20%. At this length the choice should be made on what each one loses, not on cost.

### Results as the task gets longer

The same model at three lengths, for the strategies that run in one thread or in sequential sessions. Each cell shows cost and peak context; an exclamation mark means the run overflowed the 200,000-token window.

```text
 turns         mask only        mask + summarize          sessions
   300       3.8M  103k        3.8M  103k   0 sum       3.4M   88k 
  1000      19.3M  228k!      15.2M  153k   1 sum      11.9M   98k 
  2000      55.2M  396k!      29.7M  153k   4 sum      24.7M  119k 
```

Three things change with length.

**Masking alone stops being enough.** At 1,000 turns, the placeholders and actions alone exceed the window, so masking needs summarization behind it. This is the reason summarization exists at all: it is the only one-thread strategy that bounds the context.

**The cost gap widens.** At 2,000 turns, session resets cost 17% less than masking plus summarization, and they never produce a summary of a summary. The one-thread run fired four summaries, each one compressing what the previous one had already compressed.

**Session resets have their own growth.** The peak context of the session strategy rises from 88,000 to 119,000 tokens over 2,000 turns, because the progress file grows by 400 tokens per session and every session reads all of it. Over 40 sessions that is 16,000 tokens of notes. A real harness has to prune or summarize its progress file too, which is the same problem one level up, at a much slower rate.

### Sub-agents depend on re-discovery

The sub-agent result depends heavily on one assumption: how much each worker has to rediscover because it does not share the lead's context.

```text
sub-agents on the 300-turn task, by how much each worker must re-discover:
   0 setup turns per worker: cost 3.13M
   6 setup turns per worker: cost 3.65M
  20 setup turns per worker: cost 5.16M
  40 setup turns per worker: cost 7.33M
```

With well-separated slices that need no shared setup, sub-agents are the cheapest option in the model. With 20 turns of re-discovery per worker, which is plausible for coding work where each worker must read the same parts of a codebase, they cost a third more than masking in one thread. That is the quantitative side of Cognition's argument, and of Anthropic's note that coding tasks have fewer truly parallel parts than research. The model leaves out the quality side, conflicting decisions between workers, which makes coupled tasks worse still.

### What the model leaves out

The model has no notion of task success, so it cannot show the quality cost of summaries or the conflicting decisions of parallel workers; those come from the evidence in part 3. It assumes a perfect cache within each context and none across contexts, while real providers expire cached prefixes after a few minutes and some share a cached system prompt across sessions, which would make resets and sub-agents cheaper. Its tool outputs are random rather than drawn from real traces, and the re-orientation and re-discovery costs are assumptions, which is why the sweep above varies one of them. Use it to see the shape of the trade-offs, then measure on real traces.

> **What to remember:** At a few hundred turns the sensible strategies cost within about 20% of each other, so choose on what each loses. At thousands of turns, masking needs summaries behind it, and session resets with a progress file are cheapest and avoid summaries of summaries, as long as the progress file itself is kept short. Sub-agents are cheap only when workers do not have to rediscover shared context.

## Part 5: Designs for three kinds of complex system

Putting the questions, the ladder and the model together gives three reference designs. They are starting points to measure against, not prescriptions.

```mermaid
flowchart TD
    Q["Run longer than one window?"] -->|"no"| A["One thread: just-in-time loading, batched clearing"]
    Q -->|"yes"| E["Can files and the environment hold the state?"]
    E -->|"yes"| P["Can it split into independent slices?"]
    E -->|"no"| B["One thread: clear early, summarize late, notes during the run"]
    P -->|"no, decisions are coupled"| R["Session resets with progress file and checklist"]
    P -->|"yes"| F["Lead with sub-agents; plan and results in files"]
```

*A decision path through the five questions; every branch keeps the lower rungs of the ladder, and every result is then measured on success, cost and turns.*

### Design A: a long-horizon build in one codebase

A coding agent that must build or migrate something large over many hours. The environment holds most of the state, the work is tightly coupled because every change touches shared code, and there is a check in the form of tests.

Use one agent at a time, with session resets. An initializer session writes a checklist of end-to-end requirements in a structured format the agent is told only to update, a script that starts the system and runs a smoke test, and a progress file. Each later session reads those files and the commit log, runs the smoke test, works on one item, verifies it end to end, commits, and appends to the progress file. Within a session, clear old tool outputs in batches and keep summarization as a fallback for unusually long sessions. Prune the progress file when it grows, keeping decisions and open problems and dropping completed detail. If sub-agents are used at all, use them as Cognition describes Claude Code using them in June 2025: to answer a well-defined question, not to write code in parallel.

### Design B: a research or analysis system

A system that must gather information from many sources and synthesize it, such as due diligence, literature review or competitive analysis. The work splits into slices that can be investigated independently, the value per task is high, and the final synthesis is where coherence matters.

Use a lead agent with parallel sub-agents. The lead writes its plan to memory before anything else. Each sub-agent gets a brief with a clear scope, an output format and a boundary, so two workers do not cover the same ground. Sub-agents write full findings to a shared store and return short summaries with references. Budget for roughly fifteen times the tokens of a chat, per Anthropic's figure, and confirm the task's value justifies it. Within each sub-agent, the lower rungs still apply: load just in time and clear old outputs.

### Design C: a long conversation with a person

An assistant that works with one user over hundreds of turns, such as a support agent, a tutor or a planning assistant. The conversation is the state: what the person said, what was agreed, what they prefer. The environment holds little of it, and there may be no automatic check.

Stay in one thread. Keep the user's own messages verbatim through every compaction, because they are the one thing that cannot be recovered. Have the agent maintain notes as it goes: decisions, commitments, preferences and open questions, in a structured file that survives compaction. Summarize late, with a summarizer prompt tuned for recall on real conversations as Anthropic's guide recommends. Tool outputs here are usually small, so clearing saves less than in a coding agent; notes do most of the work.

### Concerns every complex system shares

Some harness decisions apply whatever the context strategy.

- **Keep the prefix stable.** Manus's first rule is to keep the prompt prefix stable, keep the context append-only, and make serialization deterministic, because a single changed token invalidates the cache from that point. A timestamp at the top of the system prompt is the classic mistake. Unstable JSON key order is a subtler one.
- **Do not remove tools mid-run.** Manus masks tool availability by constraining decoding rather than removing tool definitions, because removing definitions changes the prefix and breaks the cache, and earlier turns may refer to tools that are no longer defined.
- **Keep failures in the context.** Manus reports that leaving failed actions and their error output in the context helps the model avoid repeating them. A compaction policy that cleans up errors removes that evidence.
- **Checkpoint and resume.** Anthropic's research system resumes from where the agent was when an error occurred, rather than restarting, and combines the model's own adaptation with deterministic safeguards such as retries and regular checkpoints.
- **Deploy without breaking running agents.** The same system uses rainbow deployments, keeping old and new versions running and shifting traffic gradually, because a long-running agent can be anywhere in its process when the code changes.

### What to measure before committing

Whatever the design, decide on it with measurements from the system's own traces, not from a benchmark in a different domain. The JetBrains authors found that even a window size for masking did not transfer between two scaffolds on the same benchmark. Three numbers are enough to compare strategies: task success on a fixed set of real tasks, total cost including cache reads and writes, and turns per task, which caught the longer trajectories that summaries caused. For systems with sessions or sub-agents, add two more: how often a session starts from a broken or misread state, and how much each new context spends re-discovering what an earlier one already knew.

> **What to remember:** A coupled long build wants session resets with files; a decomposable research task wants a lead with sub-agents; a long conversation wants one thread with notes and late summaries. In every design, keep the prefix stable, keep errors visible, checkpoint, and measure success, cost and turns on real traces.

## Trade-offs and limitations

- **Session resets depend on the agent's discipline.** A progress file is only as good as what each session writes. If one session forgets to record a decision, every later session works without it, and nothing flags the gap. The smoke test at the start of each session catches broken code, not missing reasoning.
- **Notes become their own context problem.** A progress file or memory store that grows without limit ends up needing the same compaction as the conversation it replaced, as the cost model's growing peak showed.
- **Sub-agents trade context for coordination.** Separate windows avoid context rot in each worker, but workers cannot see each other's decisions. The cost model shows how re-discovery eats the savings; the quality cost of conflicting decisions is harder to measure and was outside the model.
- **The evidence is narrow.** The controlled comparison of masking and summarization covers software engineering only. The multi-agent result is on Anthropic's internal evaluation. The long-running harness is a demonstration on web-app building. Results in other domains may differ.
- **The cost model is a sketch.** It has no notion of success, assumes a perfect cache within each context, and uses synthetic tool outputs and assumed re-orientation costs. It shows the shape of the trade-offs, not the size they will have in a particular system.
- **Provider features move the boundaries.** Server-side compaction, context editing, memory tools and longer cache lifetimes change the relative costs. The questions in part 2 stay the same; the thresholds between rungs do not.

## Common misconceptions or mistakes

- **"A bigger context window removes the need for a context strategy."** Models degrade as input grows even on simple tasks, and the cost of re-reading grows with the square of the turn count. A bigger window moves the threshold; it does not remove it.
- **"Compaction means summarization."** Clearing old tool outputs is cheaper, loses only state the environment can return, and in the JetBrains comparison matched summarization's solve rate. Summarization should be the late fallback, not the first tool.
- **"Multi-agent is the advanced version of single-agent."** It is a different trade-off. It wins on decomposable, high-value tasks and loses on coupled ones, where workers make conflicting decisions and rediscover shared context at their own expense.
- **"A summary can carry everything forward."** Summaries lose conversation-only state, such as reasons, abandoned attempts and user clarifications, and repeated summaries compound the loss. Write those facts to notes while they are fresh.
- **"Cleaning errors out of the context helps the agent."** Removing failed attempts removes the evidence that stops the agent repeating them.
- **"Small edits to the prompt are free."** Any change to the prefix, such as a timestamp, a reordered JSON key or a removed tool, invalidates the cache from that point, and in an agent where input dominates that can multiply the bill.
- **"Pick the strategy from a benchmark."** Parameters did not even transfer between two scaffolds on the same benchmark. Measure success, cost and turns on the system's own traces.

## Sources

- Anthropic, "Effective harnesses for long-running agents" (Justin Young, November 2025): https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents
- Anthropic, "Effective context engineering for AI agents" (September 2025): https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Anthropic, "How we built our multi-agent research system" (June 2025): https://www.anthropic.com/engineering/multi-agent-research-system
- Walden Yan, "Don't Build Multi-Agents" (Cognition, June 2025): https://cognition.ai/blog/dont-build-multi-agents
- Yichao Ji, "Context Engineering for AI Agents: Lessons from Building Manus" (July 2025): https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- Hong, Troynikov and Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance" (Chroma, July 2025): https://research.trychroma.com/context-rot
- Lindenbauer et al., "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management" (arXiv 2508.21433): https://arxiv.org/abs/2508.21433
- Liu et al., "Benchmarking Long-Horizon Agent Context Compaction with CompactionBench" (Microsoft Research, 2026): https://www.microsoft.com/en-us/research/publication/benchmarking-long-horizon-agent-context-compaction-with-compactionbench/
- Claude API documentation, "Prompt caching" (pricing multipliers): https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- Companion articles on this site: "Context compaction: what agent harnesses throw away when the window fills", "ReAct, plan-and-execute, replanning: what each agent loop costs and how it fails", and the article on multi-agent fan-out conflicts.
