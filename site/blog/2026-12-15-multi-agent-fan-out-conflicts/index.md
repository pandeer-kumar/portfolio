---
title: "Multi-agent fan-out: why sub-agents duplicate work and overwrite each other"
hook: "Eight sub-agents reading at random cover 36 of 40 sources and waste 44 reads; two that edit the same file lose an update in 36% of runs. The fixes are old ones from distributed systems."
domain: "Agents and harnesses"
format: deep-dive
tags: [multi-agent, orchestration, concurrency, sub-agents, coordination]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

Splitting an agent's task across sub-agents that run in parallel is the most direct way to spend more compute on it. A lead agent breaks the task into pieces, hands each piece to a sub-agent with its own context window, and combines what comes back. When it works, it is faster and finds more. Anthropic reports that its research system, with Claude Opus 4 leading Claude Sonnet 4 sub-agents, outperformed a single Claude Opus 4 agent by 90.2% on an internal research evaluation.

It also fails in two characteristic ways. Sub-agents duplicate each other's work, because none of them can see what the others are doing. And when they change shared state, such as files, records or the final answer's assumptions, they overwrite and contradict each other. Both failures have the same root: parallel workers with private context and a shared world. That is the oldest problem in concurrent programming, and most of the fixes come from there.

This article explains the two failures mechanically, with a small model of each, and the coordination patterns that prevent them. It then covers the measured evidence on when fan-out pays at all, because the cheapest way to avoid coordination failures is often not to fan out.

```mermaid
flowchart TD
    L["Lead agent"] -->|"brief 1"| A["Sub-agent A"]
    L -->|"brief 2"| B["Sub-agent B"]
    L -->|"brief 3"| C["Sub-agent C"]
    A -->|"reads and writes"| S["Shared world: web, files, records"]
    B -->|"reads and writes"| S
    C -->|"reads and writes"| S
    A -->|"findings"| L
    B -->|"findings"| L
    C -->|"findings"| L
```

*Sub-agents see only their own brief and the shared world, never each other; duplication comes from overlapping reads, conflicts from overlapping writes.*

## Part 1: What fan-out buys, and what it costs

Before the failure modes, it helps to be precise about why fan-out works at all, because the reason also explains when it does not.

### The orchestrator-worker pattern

The architecture in the overview diagram is what Anthropic's guidance calls orchestrator-workers: a central model dynamically breaks a task down, delegates the pieces to worker models, and synthesizes the results. The difference from plain parallelization is that the pieces are not fixed in advance; the orchestrator chooses them for each input.

In Anthropic's research system the lead agent plans the research, spawns sub-agents with specific search tasks, and each sub-agent searches, evaluates results with interleaved thinking, and returns a condensed finding. The lead combines the findings and may spawn more sub-agents. A separate step adds citations at the end.

### Why it helps: more tokens, in separate windows

Anthropic's analysis of the BrowseComp benchmark, which tests whether browsing agents can find hard-to-locate information, found that three factors explained 95% of the variance in performance. Token usage alone explained 80%; the number of tool calls and the choice of model were the other two. Fan-out works mainly because it lets the system spend more tokens on the problem than one context window can hold, each sub-agent exploring in its own clean window and returning only a summary.

The same post states the cost plainly. Agents use about 4× as many tokens as chat interactions, and multi-agent systems about 15×. Fan-out is economical only when the task is valuable enough to pay for that.

### What the multiplier means for a budget

The 15× figure is easier to reason about as a budget. Suppose a single agent answers a research question in 40,000 tokens. At 15× a chat, and roughly 4× an agent, a multi-agent version of the same question lands around 150,000 tokens: the lead's planning and synthesis, plus each sub-agent's own instructions, searches and reading. Most of that is sub-agent reading, which is exactly the part duplication wastes. If a third of the sub-agents' reads are duplicates, as in the four-agent row of the model in Part 2, about a third of the extra spend buys nothing.

That arithmetic is why the two halves of this article are connected. Coordination failures are not only a correctness problem; they set how much of fan-out's large token bill turns into coverage. A fan-out with good partitioning spends the multiplier on new information. A fan-out without it spends the same multiplier and gets a fraction of the benefit.

### When it hurts

The most systematic test of when fan-out helps is a 2025 study by Kim and colleagues from Google and MIT, "Towards a Science of Scaling Agent Systems". It compared a single agent with four multi-agent architectures (independent, centralized, decentralized and hybrid) across 260 configurations, six benchmarks and three model families, holding tools, prompts and compute fixed. The relative change against a single agent ranged from **+80.8%** on decomposable financial reasoning with centralized coordination to **−70.0%** on sequential planning.

Three patterns stood out:

- **A capability ceiling.** When a single agent already scored above about 45% on a task, adding agents gave negative returns: coordination cost more than the remaining headroom.
- **Tool-heavy overhead.** Tasks with many tools, such as 16-tool business workflows, paid an efficiency penalty for coordination that grew with environmental complexity.
- **Error amplification.** Independent agents, whose outputs are combined without a check, amplified trace-level errors 17.2× into the final output. Centralized coordination, where an orchestrator validates before aggregating, held this to 4.4×.

Anthropic draws the same line from production. Domains where all agents need the same context, or where there are many dependencies between agents, are a poor fit today, and it names most coding tasks as an example: they involve fewer truly parallelizable tasks than research does.

```mermaid
flowchart TD
    T["Task"] -->|"pieces depend on each other"| S["Single agent"]
    T -->|"pieces independent"| Q["Single agent already strong?"]
    Q -->|"yes, above about 45%"| S
    Q -->|"no"| W["Pieces write shared state?"]
    W -->|"no, read-only"| F["Fan out, orchestrator checks results"]
    W -->|"yes"| G["Fan out only with isolation or a single writer"]
```

*Fan-out pays for independent, read-heavy pieces of tasks a single agent finds hard; dependencies and shared writes are where the coordination costs come from.*

> **What to remember:** Fan-out works mostly by spending more tokens in separate context windows, at roughly 15× the tokens of a chat. It helps decomposable tasks and hurts sequential ones, by up to 70% in one controlled study.

## Part 2: Duplicated work

Duplication is the cheaper of the two failures, because it wastes tokens rather than corrupting results. It is also the more common, and the easiest to see in a trace.

### How it happens

A sub-agent knows three things: the brief the lead gave it, its tools, and what it has found so far. It does not know what the other sub-agents were told or what they are doing. If two briefs overlap, or one brief is vague enough to be read as the other, the two sub-agents run the same searches and read the same pages, and nothing in either context tells them so.

Anthropic describes this exactly. Its lead agent at first gave short instructions such as "research the semiconductor shortage". These were vague enough that sub-agents misinterpreted the task or ran exactly the same searches as other agents: one explored the 2021 automotive chip crisis while two others duplicated each other's work on 2025 supply chains. The same post reports early versions spawning 50 sub-agents for simple queries.

Duplication also appears inside agents. The MAST study (Cemri and colleagues, 2025) annotated more than 1,600 traces from seven multi-agent frameworks and built a taxonomy of 14 failure modes. The single most common mode in its initial analysis was **step repetition**, the unnecessary repetition of steps already completed, at 15.7% of failures.

### How much it wastes

The model below makes the cost concrete. There are 40 relevant sources; each sub-agent reads 10. Uncoordinated sub-agents pick their 10 independently, which is what happens when every brief says "research X". Partitioned sub-agents get disjoint slices from the lead.

```python
# How much of a fan-out is wasted when sub-agents are not told how to split the work.
# N relevant sources; each of n sub-agents reads k of them.
N, k = 40, 10

def uncoordinated(n):
    # each sub-agent picks k sources at random, independently of the others
    covered = N * (1 - (1 - k / N) ** n)
    return covered, n * k - covered      # unique sources found, duplicate reads

def partitioned(n):
    # the lead gives each sub-agent a disjoint slice of the sources
    covered = min(N, n * k)
    return covered, 0

print(f"{'agents':>6} {'reads':>6} {'unique (random)':>16} {'wasted':>7} {'unique (split)':>15}")
for n in (1, 2, 4, 8):
    u, w = uncoordinated(n)
    p, _ = partitioned(n)
    print(f"{n:>6} {n*k:>6} {u:>16.1f} {w:>7.1f} {p:>15}")
```

```text
agents  reads  unique (random)  wasted  unique (split)
     1     10             10.0     0.0              10
     2     20             17.5     2.5              20
     4     40             27.3    12.7              40
     8     80             36.0    44.0              40
```

The formula is the standard coverage result: each source is missed by one sub-agent with probability 1 − *k*/*N*, so by all *n* with probability (1 − *k*/*N*)^*n*. Read the rows. With four uncoordinated sub-agents, 40 reads find 27 sources, and almost a third of the reading is wasted. Four partitioned sub-agents find all 40 with the same reads. Doubling to eight uncoordinated sub-agents still leaves 4 sources unfound and wastes 44 reads, more than half.

Real sub-agents are not random: they all start from the most obvious searches, which makes overlap worse than this model, because every agent's first page of results is the same. The model is a lower bound on waste for vague briefs.

### Patterns that prevent it

**Partition explicitly, in the brief.** The lead's brief should say what is in scope and, just as important, what is not. Anthropic's list of what each sub-agent needs is an objective, an output format, guidance on the tools and sources to use, and clear task boundaries. "Cover 2021–2022 automotive supply; another agent covers 2025; do not search for current shortages" prevents the overlap in its example.

**Partition on a real dimension.** Splits along time period, entity, source type or sub-question are disjoint by construction. Splits along vague themes ("economic factors", "technical factors") overlap, because most sources discuss both.

**Scale the fan-out to the task.** Anthropic embedded explicit rules in the lead's prompt: simple fact-finding uses one agent with 3–10 tool calls, direct comparisons 2–4 sub-agents with 10–15 calls each, and complex research more than 10 sub-agents with clearly divided responsibilities. A cap on fan-out is a cap on duplication.

**Share a ledger of claimed work.** When the work cannot be partitioned in advance, as in crawling or open-ended search, a shared record of what is taken works like a work queue. Each sub-agent claims an item (a URL, a sub-question) atomically before working on it and skips items already claimed. This is the only pattern of the four that needs shared state, and it needs an atomic claim operation, the subject of Part 3.

```mermaid
sequenceDiagram
    participant A as Sub-agent A
    participant L as Claim ledger
    participant B as Sub-agent B
    A->>L: claim "2021 automotive shortage"
    L-->>A: granted
    B->>L: claim "2021 automotive shortage"
    L-->>B: already claimed by A
    B->>L: claim "2025 supply chains"
    L-->>B: granted
```

*An atomic claim turns overlapping intentions into disjoint work: the second claimant learns of the overlap before spending a single search on it.*

### What a brief that prevents overlap contains

The four patterns above all live in the brief, so it is worth seeing one written out. Here is a brief for one of three sub-agents researching the semiconductor shortage, following Anthropic's four elements:

```text
Objective: Explain how the 2021-2022 automotive chip shortage started and ended.
Scope: Automotive demand and supply only, January 2021 to December 2022.
Out of scope: Current (2025) supply chains and consumer electronics; other agents cover these.
Sources: Industry reports, manufacturer earnings calls, trade press. Avoid general news summaries.
Output: At most 10 findings, each with one source URL, its date, and a confidence of high, medium or low.
Stop when: You have covered the start, the peak and the recovery, or after 15 tool calls.
```

Each line removes a specific failure. The objective says what a finished answer looks like, so the sub-agent does not drift into adjacent questions. The scope and out-of-scope lines draw the partition and name its neighbours, which is the line that prevents the semiconductor example's duplication: the sub-agent knows someone else owns 2025. The sources line keeps it from spending its budget on the same overview articles every other sub-agent will also find first. The output format makes the combining step in Part 4 possible, because findings that carry sources can be checked for overlap. The stopping rule caps the cost of a sub-agent that cannot find what it was sent for, which Anthropic lists among its early failures as searching endlessly for nonexistent sources.

Writing briefs like this costs the lead agent tokens and time before any sub-agent starts. That cost is the price of the partition. A lead that skips it moves the cost into the sub-agents, where it is paid several times over as duplicated reading.

> **What to remember:** Sub-agents duplicate work because they cannot see each other, and vague briefs make overlap the default. Partition in the brief along a real dimension, cap the fan-out, and use an atomic claim ledger when work cannot be split up front.

## Part 3: Conflicting writes

Duplication wastes tokens. Conflicting writes produce wrong results that look right. There are two kinds: two agents changing the same state, and two agents making incompatible decisions about different state.

### Kind one: the lost update

A coding sub-agent edits a file by reading it, deciding on a change, and writing the result. If two sub-agents do this to the same file and their windows overlap, the second write is based on a version that no longer exists. With whole-file writes, the second simply replaces the file and the first agent's change disappears. Database engineers call this a lost update.

```mermaid
sequenceDiagram
    participant A as Sub-agent A
    participant F as config.py
    participant B as Sub-agent B
    A->>F: read version 1
    B->>F: read version 1
    A->>F: write version 1 plus A's change
    B->>F: write version 1 plus B's change
    Note over F: A's change is gone, and both agents report success
```

*Both writes succeed and both agents report success; the loss is visible only to someone who checks for A's change afterwards.*

How often does this happen? The model below starts two sub-agents at random times in a 100-second window. Each reads the file, thinks for a fixed time, and writes. An update is lost whenever the second agent reads before the first writes.

```python
# Two sub-agents edit the same file: read it, think for a while, write the whole file back.
import random
random.seed(1)

def run(trials, think, protocol):
    lost = 0
    for _ in range(trials):
        start = sorted(random.uniform(0, 100) for _ in range(2))
        a_read, b_read = start
        a_write, b_write = a_read + think, b_read + think
        overlap = b_read < a_write         # B read before A wrote
        if protocol == "last-write-wins" and overlap:
            lost += 1                      # B's write silently drops A's change
        # compare-and-swap: B's write is rejected, B re-reads and retries, nothing is lost
    return lost / trials

for think in (5, 20, 60):
    print(f"think {think:>2}s of a 100s window: lost update in "
          f"{run(100_000, think, 'last-write-wins'):.0%} of runs with last-write-wins, "
          f"{run(100_000, think, 'compare-and-swap'):.0%} with compare-and-swap")
```

```text
think  5s of a 100s window: lost update in 10% of runs with last-write-wins, 0% with compare-and-swap
think 20s of a 100s window: lost update in 36% of runs with last-write-wins, 0% with compare-and-swap
think 60s of a 100s window: lost update in 84% of runs with last-write-wins, 0% with compare-and-swap
```

The simulation matches the closed form: two uniform start times fall within *t* of each other with probability 1 − (1 − *t*/100)². The number to notice is how fast it grows with thinking time. Agents are slow writers: a sub-agent may spend a minute of model calls between reading a file and writing it back. With unprotected writes, a collision that would be rare for a program taking milliseconds becomes the common case.

### Why agents make lost updates worse than ordinary programs

Ordinary programs have the same race, and databases and file systems have long-standing defences against it. Agents make it worse in four ways that are worth naming, because each one weakens a defence that programmers usually rely on.

First, agents are slow, as the model shows. The window between read and write is seconds to minutes of model calls, not microseconds, so the probability of an overlap is high even with only two writers.

Second, agents work from a copy of the state in their context, not from the state itself. The file an agent read ten tool calls ago is still in its context, looking current. Unless the harness or the tool forces a fresh read, the agent writes against whatever it remembers. A program that reads and writes in one function call has no such stale copy.

Third, agents report success based on their own actions. Sub-agent A wrote its change and the write returned without error, so it reports that the change is done. Nothing in A's context tells it that B later overwrote the file. The lead receives two success reports and one of the changes is missing.

Fourth, agent retries repeat whole operations. If a sub-agent's write times out and the harness retries the sub-agent's turn, the agent may re-read the file, now containing another agent's change, and write its own version over it again. Without a version check, retries widen the window instead of closing it.

Each of these has the same answer: make the write itself check that the state is still what the agent believes it is. Compare-and-swap below does exactly that, and it does not depend on the agent remembering to re-read.

### Kind two: conflicting decisions

The subtler conflict involves no shared file at all. Walden Yan of Cognition gives the example of a task to build a Flappy Bird clone, split into a background with pipes and a bird that moves. One sub-agent builds a background in the style of Super Mario Bros.; the other builds a bird that does not look like a game asset. Even when each sub-agent is given the original task as context, the bird and background can come out in completely different visual styles, because neither can see what the other chose.

Yan's two principles generalize this: share context, and share full agent traces rather than just individual messages; and actions carry implicit decisions, so conflicting decisions carry bad results. Every action a sub-agent takes commits to choices nobody wrote down: a visual style, a naming convention, a data format, an assumption about an interface. Two sub-agents making those choices independently will make some of them differently, and each part can be correct on its own while the whole is broken.

MAST's taxonomy has several modes of this kind under "inter-agent misalignment": proceeding with wrong assumptions instead of asking for clarification (6.8%), task derailment (7.4%), and reasoning-action mismatch (13.2%).

### Patterns that prevent conflicts

**Single writer.** The simplest rule: sub-agents read and report; only the lead writes. Cognition observed in June 2025 that Claude Code's sub-agents worked this way, never in parallel with the main agent on code, and usually only answering a question rather than writing code. The research system works the same way: sub-agents return findings and the lead writes the report. This removes both kinds of conflict, because all decisions about shared state are made in one context.

**Isolation, then merge.** When sub-agents must write, give each its own copy. For code, that is a separate branch in its own `git worktree`, a second working directory attached to the same repository. Each sub-agent's edits cannot touch another's, and conflicts surface at merge time as explicit merge conflicts instead of silent overwrites. Isolation moves the conflict to a point where it is visible; it does not remove the need to resolve it.

**Optimistic concurrency.** Each write states the version it was based on, and the store rejects the write if the version has changed: compare-and-swap. The rejected agent re-reads and redoes its change against the new version, which is the 0% column in the model above. For files, a hash or modification time serves as the version. An edit tool that replaces an exact snippet of text, rather than the whole file, has a narrower version of the same property: the edit fails if the snippet has changed, and changes elsewhere in the file are kept.

**Leases on shared resources.** A sub-agent takes a time-limited lock on a file or record before editing it. Locks suit cases where redoing work is expensive. The lease's expiry matters for agents in particular, since an agent that crashes or stalls mid-task would otherwise hold its lock forever.

**Decide shared choices up front.** For decision conflicts, none of the above helps, because there is no shared object to protect. The fix is to make the implicit decisions explicit before fanning out: the lead writes the interface, the style, the data format into every brief, or a first sub-agent produces them and the rest build on its output. This turns a parallel task into a short sequential step followed by a parallel one.

```mermaid
flowchart LR
    W["Sub-agent wants to write"] -->|"can the lead write it?"| SW["Single writer: return the change"]
    W -->|"separate copies possible"| I["Isolate: own worktree, merge later"]
    W -->|"shared store with versions"| O["Compare-and-swap, retry on conflict"]
    W -->|"redo is expensive"| LK["Take a lease first"]
```

*The patterns differ in when a conflict is detected: never possible, at merge, at write time, or before work starts.*

> **What to remember:** Unprotected writes from slow agents collide often: 36% of runs in the model when thinking takes a fifth of the window. Prefer a single writer; otherwise isolate, use compare-and-swap or take leases. Decision conflicts need the shared choices written into every brief before fanning out.

## Part 4: Combining results and catching errors

The last step of a fan-out, combining what the sub-agents return, is where duplicated and conflicting work either gets caught or reaches the user.

### Verification decides how errors propagate

The 17.2× and 4.4× figures from Part 1 measure this directly. When sub-agent outputs are combined without checks, any one sub-agent's error passes through to the final output, and with more sub-agents there are more chances for one to be wrong. When an orchestrator validates each result before aggregating, many errors stop there.

MAST's third failure category, task verification, makes up about a quarter of its annotated failures: premature termination (6.2%), no or incomplete verification (8.2%) and incorrect verification (9.1%). Its example is a ChatDev-generated chess program that passed superficial checks such as compiling but did not follow the rules of chess. The study also reports that systems with explicit verifiers had fewer failures overall, and that adding a check of the high-level task objective to ChatDev raised task success by 15.6% on its programming benchmark. The authors caution that a verifier is not enough on its own, because overall success rates stayed low.

For fan-out specifically, a useful verification pass checks three things that only the combining step can see:

1. **Overlap**: findings that are the same fact found twice, which should be merged, not counted as corroboration.
2. **Contradiction**: findings or changes that disagree, which need a decision, not concatenation.
3. **Coverage**: parts of the original task that no sub-agent addressed, which the duplication in Part 2 tends to cause.

### What sub-agents should hand back

The combining step can only check what the sub-agents return, so the return format matters as much as the brief. A sub-agent's final message is a compression of everything it did. If it returns only conclusions, the lead cannot tell whether two conclusions rest on the same source, whether a conclusion was guessed, or which parts of the brief were never covered.

A return that supports the three checks above has four parts. Findings, each with the source it came from, so overlap can be detected by comparing sources rather than wording. A confidence per finding, so contradictions between a high-confidence and a low-confidence finding can be settled without another search. An explicit list of what the sub-agent did not cover and why, such as no sources found or budget exhausted, so gaps are visible instead of silent. And, for sub-agents that changed anything, a list of what they changed, so the lead can confirm each change is still present after the other sub-agents finish.

Anthropic describes a related design choice: letting sub-agents write their outputs to a file system and pass the lead lightweight references, instead of routing everything through the lead's context. This reduces the information lost when a sub-agent summarizes, and the token cost of copying large outputs through the conversation. It also turns sub-agent output into shared state, so the write-protection patterns in Part 3 apply to it as well.

### The synchronous bottleneck

Anthropic's lead agent waits for each batch of sub-agents to finish before continuing. The post names the cost: the lead cannot steer sub-agents mid-task, sub-agents cannot coordinate, and the whole system can wait on one slow sub-agent. Asynchronous execution would allow more parallelism, at the price of exactly the coordination problems in Parts 2 and 3, now occurring while work is in progress rather than only at the end. Synchronous batches are a coordination pattern too: they limit how much can go wrong between checkpoints.

### Practical defaults

| Situation | Default |
|---|---|
| Breadth-first research, many independent sources | Fan out with partitioned briefs; sub-agents read only; lead writes |
| Coding change touching several files | One agent; sub-agents only to answer questions |
| Several independent features in one repository | One agent per feature, each in its own worktree; merge with review |
| Shared records or tickets updated by several agents | Versioned writes with compare-and-swap, or leases |
| Output whose parts must be consistent (UI, API, report style) | Fix the shared choices in the brief, or build sequentially |

> **What to remember:** The combining step is where fan-out errors are caught or passed on: an orchestrator that checks results held error amplification to 4.4× against 17.2× without checks. Check combined results for overlap, contradiction and coverage.

## Trade-offs and limitations

- The two models here are deliberately simple. The coverage model assumes sub-agents pick sources at random; real sub-agents pick the same obvious sources first, so overlap is usually worse. The lost-update model assumes one fixed thinking time and two agents; more agents collide more.
- The 90.2% figure is from Anthropic's internal research evaluation and has not been reproduced independently. The scaling study's numbers come from specific benchmarks and models; its regression explains under half the variance (cross-validated R² of 0.373), so its rules of thumb, like the 45% ceiling, are tendencies, not thresholds.
- MAST's percentages come from its initial annotated set across specific frameworks and 2024–2025 models, and the distribution differs a lot between frameworks.
- Single-writer designs give up parallel writes entirely. For tasks that are mostly writing, such as large refactors, that removes most of fan-out's speed benefit, and isolation with merge is the realistic alternative.
- Compare-and-swap avoids lost updates but not wasted work: the rejected agent must redo its change, and under heavy contention agents can keep retrying, which costs the same tokens as duplication.

## Common misconceptions or mistakes

- **"More sub-agents means more coverage."** Uncoordinated sub-agents overlap; in the model, eight find fewer than twice what four find. Coverage grows with partitioning, not headcount.
- **"Give every sub-agent the full task and they will stay consistent."** In Cognition's example they still made incompatible style choices. Consistency needs the shared decisions themselves in every brief, or one context making them.
- **"Two findings that agree corroborate each other."** If two sub-agents read the same source, agreement is duplication, not independent confirmation.
- **"Multi-agent is always better for hard tasks."** In the controlled study it ranged from +80.8% to −70.0% depending on whether the task decomposed, and gave negative returns once a single agent was already strong.

## Sources

- Anthropic, "How we built our multi-agent research system": https://www.anthropic.com/engineering/multi-agent-research-system
- Anthropic, "Building effective agents": https://www.anthropic.com/engineering/building-effective-agents
- Walden Yan (Cognition), "Don't Build Multi-Agents" (June 2025): https://cognition.ai/blog/dont-build-multi-agents
- Cemri et al., "Why Do Multi-Agent LLM Systems Fail?" (2025): https://arxiv.org/abs/2503.13657
- Kim et al., "Towards a Science of Scaling Agent Systems" (2025): https://arxiv.org/abs/2512.08296
- Git documentation, `git worktree`: https://git-scm.com/docs/git-worktree
