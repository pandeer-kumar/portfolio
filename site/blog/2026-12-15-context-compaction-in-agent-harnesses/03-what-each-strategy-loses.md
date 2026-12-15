---
title: "What each strategy loses, and what the evidence says"
series: "context-compaction-in-agent-harnesses"
order: 3
readTime: "14 min"
aiGenerated: true
---

Chapter 2 described what each compaction mechanism does to the message list. The practical question is which one to use, and the answer depends on three things the mechanisms themselves do not show: how often each one makes the agent fail, what it does to the prompt cache, and what kind of information it silently drops. This chapter goes through the published measurements, then works out the cache economics, which turn out to reverse some of the conclusions, and ends with the approaches designed to lose less and a way to choose.

## The controlled comparison: masking against summarization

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

## The hybrid that beat both

The same paper tested a combination: mask observations from the start, and summarize only when the masked context still grows too large. The reasoning is that masking saves tokens immediately, while summarization is the only thing that bounds the context, so it should be the last resort.

The obvious parameters made the hybrid *worse*. Reusing the individual settings (summarize after 21 turns, window 10) cost more than either strategy alone, which the authors attribute to compounding cache inefficiencies and the extra summarizer calls. Tuned so that summarization fires at 43 turns, roughly when a masked context reaches the size a raw context has at 21 turns (about 30,000 tokens), it cost 7% less than masking and 11% less than summarization, and solved 2.6 points more than the raw agent with Qwen3-Coder 480B.

The caveat: the hybrid was tested on a 50-issue subset, with one model. Two and a half points on 50 issues is about one issue. The direction is plausible and consistent with the rest of the paper; the size of the effect is not established.

> **What to remember:** Masking early and summarizing late is the best-measured design, but only with parameters tuned so summarization rarely fires. Naively combined, the two cost more than either alone.

## What compaction does to the prompt cache

The JetBrains paper touches on caching only in passing: it notes that summarizer calls can reuse almost none of the cache, and it blames cache inefficiencies for the naive hybrid's extra cost. On a hosted API with prompt caching, the number of tokens is only half the story. The other half is how many of them are *cache reads*.

The mechanism, briefly. Prompt caching stores the provider's processed state for a prefix of the prompt. If the next request starts with exactly the same tokens, that prefix is billed as a cache read; anything after the first changed token is processed again and written to the cache. On the Claude API's published multipliers, a cache read costs 0.1 times the base input price and a five-minute cache write costs 1.25 times (some newer models read at 0.05 times). The Manus write-up calls the KV-cache hit rate the single most important metric for a production agent, quoting a tenfold price difference between cached and uncached input.

An append-only conversation is ideal for this: each request is the previous one plus a turn, so almost everything is a cache read. Compaction edits the past, which is exactly what invalidates a cache.

The script below redoes chapter 1's 60-turn run with that pricing. Each call pays 0.1 for the longest prefix it shares with the previous call and 1.25 for the rest. It compares the raw agent; *rolling* masking, which masks one more observation every turn, as a fixed window does; *batched* masking, which waits until 20 observations are unmasked and then masks down to 10 in one go; and the summary policy, whose summarizer calls are billed at the base price.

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

This is this series' analysis on a toy model, not a published measurement, but the mechanism behind the numbers is simple and worth tracing. Without caching, rolling masking cut the total to 47% of raw (chapter 1). With caching, it costs two and a half times raw. On every turn, a fixed window masks the observation that just left the window, ten turns back. That edit invalidates the cache from that point on, so every call re-writes the last ten turns, about 15,000 tokens, at 1.25 times the base price, instead of reading them at 0.1 times. The raw agent's prompts are larger, but almost entirely cache reads.

Batching the masking fixes it. Masking ten observations at once, every ten turns, breaks the cache once per ten turns instead of every turn, and the smaller prompt then caches normally: 87% of raw. That is the purpose of the Claude API's `clear_at_least` option from chapter 2, and of Manus's rule to keep the context append-only. Summarization, which rewrites the context only once per 21 turns, comes out about even with raw on cost while bounding the context. These numbers depend on the invented sizes; the ordering depends only on how often each policy edits the past.

> **What to remember:** With prompt caching, what costs money is editing the past, not the size of the context. A fixed rolling window that masks one observation per turn can cost more than doing nothing; compact rarely and in large steps.

## Compaction in production: rare, expensive and on the critical path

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

## What summaries lose, specifically

The cost results say little about *which* information is lost. The 2026 "Beyond Compaction" paper (Semenov and Dorofeev) lists four limitations of summarization-based compaction, and they line up with chapter 1's state inventory:

- **Unpredictable lossiness.** Which details survive depends on the summarizer's judgment on that run. The Parallel Compaction paper's observation of run-to-run variance is the measured version of this.
- **Destroyed causal structure.** A summary says what happened, often not why. "Switched to approach B" survives; "because approach A broke test 7 with a KeyError" often does not, and the agent may later retry A.
- **Blocking cost.** The summary has to be written before the agent can continue.
- **Compression-induced hallucination.** A summarizer can state things that never happened, such as a test that "now passes", and the agent then treats them as facts.

Combine these with the inventory and a pattern appears. The conversation-only state, which compaction most needs to keep, is exactly what summaries blur: exact strings become paraphrases, failed attempts become one clause or nothing, decisions lose their reasons. Environment-backed state, which summaries spend words on, could have been re-read from the environment.

> **What to remember:** Summaries most reliably lose the things only the conversation holds: exact strings, failed attempts and the reasons for decisions. They can also invent progress.

## Approaches that lose less

Four lines of work aim to keep compaction's savings while losing less.

**Restorable compression.** Manus's rule from chapter 1: drop content only if a pointer to it stays, such as a URL or a file path, so the agent can fetch it again. Masking with an informative placeholder ("output of `pytest tests/test_parser.py`, 2,400 tokens, re-run to see") is a cheap version of this.

**Structured eviction.** The Context Window Lifecycle (CWL) scheme in "Beyond Compaction" has the agent annotate its own trajectory as it goes, as typed episodes linked by dependencies. When the budget is exceeded, a deterministic policy with no model call evicts content in priority order. It keeps user turns and the exploration the agent is still reasoning over, and sheds action episodes whose effects are already persisted in the environment first. The authors report a single session completing 89 sequential tasks across 80 million tokens with no measurable drop in accuracy against isolated per-task sessions. That is one paper's self-reported result on its own benchmarks, but the design follows directly from the environment-backed versus conversation-only distinction.

**Optimized summarization instructions.** ACON (Kang et al., Microsoft) treats the summarizer's guidelines as something to optimize. It runs the agent, finds failures caused by compression, has a model revise the guidelines to keep what was missing, and repeats; it then distils the result into a smaller compressor model. On AppWorld, OfficeBench and a multi-objective QA task, the authors report 26–54% lower peak token usage with higher task success than other compression baselines. This is the systematic form of Anthropic's advice to tune a compaction prompt for recall first, then precision, on real traces.

**Externalized state.** Notes, to-do files and sub-agents move state out of the window on purpose, so less of it depends on a summary. Anthropic's guidance describes an agent that keeps a progress file and reads it back after each context reset, and sub-agents that explore in their own context and return a short result. Manus describes rewriting a `todo.md` at each step to keep the plan at the end of the context, where the model attends to it most.

> **What to remember:** The approaches that lose less either keep a way back to what they drop, decide what to drop from the run's structure rather than a summary, or move state into files before it needs compacting.

## Choosing a strategy

The evidence above, combined, suggests an order of preference. The diagram is this series' synthesis, not a published procedure.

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

- Almost all the controlled evidence is from coding agents, whose tool outputs are long and re-fetchable. Agents with short, unrepeatable observations, such as conversations with users or one-off API reads, benefit less from masking and depend more on good summaries.
- The cache arithmetic in this chapter is a toy model with one pricing scheme. Real savings depend on the provider's multipliers, cache lifetime, and how long the agent pauses between calls; a cache that expires between turns makes the raw agent's advantage disappear.
- Several results here (CompactionBench and APEC, CWL, Parallel Compaction, ACON) come from single papers, some of them preprints, evaluated mostly on benchmarks their authors built. None has been independently replicated.
- Every strategy uses some trigger, by tokens, turns or events, that knows nothing about the task's structure. Compacting in the middle of a delicate multi-step edit is riskier than compacting between subtasks, and no evaluated system yet chooses the moment semantically.

## Common misconceptions or mistakes

- **"Fewer tokens means lower cost."** With prompt caching, a strategy that edits the context every turn can cost more than keeping everything. Count cache writes, not just tokens.
- **"LLM summarization is the sophisticated, therefore better, option."** In the only controlled comparison, it did not beat masking on solve rate, cost more, and made trajectories longer. Use it where nothing simpler bounds the context.
- **"A good summary is a short one."** The summary's job is to carry the state the agent cannot get back elsewhere. Brevity achieved by dropping failed attempts and exact error strings causes repeated work.
- **"Tune the window once and reuse it."** The JetBrains masking window of 10 worked on SWE-agent and failed on OpenHands until retuned, because the two harnesses record turns differently. Parameters do not transfer between harnesses.

## Sources

- Lindenbauer et al., "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management" (arXiv 2508.21433, v3): https://arxiv.org/abs/2508.21433
- Liu et al., "Benchmarking Long-Horizon Agent Context Compaction with CompactionBench" (Microsoft Research, 2026): https://www.microsoft.com/en-us/research/publication/benchmarking-long-horizon-agent-context-compaction-with-compactionbench/
- Cim et al., "Parallel Context Compaction for Long-Horizon LLM Agent Serving" (arXiv 2605.23296): https://arxiv.org/abs/2605.23296
- Semenov and Dorofeev, "Beyond Compaction: Structured Context Eviction for Long-Horizon Agents" (arXiv 2606.11213): https://arxiv.org/abs/2606.11213
- Kang et al., "ACON: Optimizing Context Compression for Long-horizon LLM Agents" (arXiv 2510.00615): https://arxiv.org/abs/2510.00615
- Claude API documentation, "Prompt caching" (pricing multipliers): https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- Claude API documentation, "Compaction overview" (on-demand and background compaction): https://platform.claude.com/docs/en/build-with-claude/compaction
- Claude API documentation, "Context editing" (`clear_at_least`): https://platform.claude.com/docs/en/build-with-claude/context-editing
- Yichao Ji, "Context Engineering for AI Agents: Lessons from Building Manus": https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- Anthropic, "Effective context engineering for AI agents": https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
