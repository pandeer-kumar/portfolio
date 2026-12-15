---
title: "Context compaction: what agent harnesses throw away when the window fills"
hook: "On SWE-bench, blanking old tool outputs matched LLM summaries at lower cost, and with prompt caching the wrong masking schedule costs more than doing nothing."
domain: "Agents and harnesses"
format: deep-dive
tags: [agents, context-engineering, compaction, prompt-caching, harness-design]
chapters: 3
readTime: "38 min"
date: 2026-12-15
aiGenerated: true
---

Every long-running agent outgrows its context window. Tool outputs pile up, each model call re-reads all of them, and cost grows with the square of the number of turns while accuracy drifts down well before the hard limit. Harnesses deal with this by compacting: removing or rewriting old context so the agent can keep going. How they do it decides what the agent forgets.

This series explains compaction mechanically. It starts with the growth arithmetic and an inventory of what an agent actually needs to remember, separating state the environment can give back from state that exists only in the conversation. It then takes apart the mechanisms in use today: SWE-agent's observation masking, the Claude API's tool-result clearing and threshold compaction, OpenHands' rolling condenser, OpenAI's encrypted compaction items and the Codex CLI's history rebuild. It ends with the evidence: a controlled comparison on SWE-bench Verified, Copilot's production data, and a worked cost model showing how prompt caching changes which strategy is cheap.

The short version: clearing old tool outputs is free and goes after most of the tokens; summarization is the fallback that actually bounds the context; and with caching, how often a strategy edits the past matters more than how many tokens it removes.

```mermaid
flowchart LR
    G["Context grows each turn"] -->|"what must survive"| I["State inventory"]
    I -->|"how each mechanism edits history"| M["Masking, clearing, summarizing"]
    M -->|"success, cost, cache, what is lost"| E["Evidence and choice"]
```

*The series moves from why compaction is needed, to how each mechanism works, to how they compare when measured.*

## Chapters

1. [Why the window fills, and what a compaction has to keep](01-why-the-window-fills.md): the quadratic cost of re-reading, why bigger windows do not fix accuracy, environment-backed versus conversation-only state, and the five families of compaction.
2. [Masking, clearing and summarizing, mechanically](02-masking-clearing-summarizing.md): observation masking, the Claude API's clearing and compaction, the OpenHands condenser, OpenAI's compaction items and the Codex CLI's history rebuild.
3. [What each strategy loses, and what the evidence says](03-what-each-strategy-loses.md): masking against summarization on SWE-bench Verified, the prompt-cache arithmetic, Copilot's production data, what summaries drop, and how to choose.
