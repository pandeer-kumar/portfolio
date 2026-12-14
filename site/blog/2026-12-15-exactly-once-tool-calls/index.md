---
title: "Exactly-once tool calls in agent loops"
hook: "Temporal and LangGraph will both run your refund tool twice by design; this is how to make the second run harmless."
domain: "Agents and harnesses"
format: deep-dive
tags: [agents, idempotency, temporal, langgraph, mcp]
chapters: 4
readTime: "55 min"
date: 2026-12-15
aiGenerated: true
---

Durable agent runtimes make the agent loop survive crashes by re-running work. Temporal retries Activities until they succeed. LangGraph re-runs a node from its first line after a retry, a crash or a human-approval pause. Both document this as at-least-once execution. For a tool that reads, that is free. For a tool that refunds, emails, deploys or opens tickets, every re-run is a chance to do it twice.

This series explains, mechanically, how to turn at-least-once execution into effectively-once effects. It starts with every path by which a tool call repeats, including two that come from the model itself rather than the runtime. It then takes idempotency keys apart into the five mechanisms a receiving service needs, and works out which identifiers in Temporal and LangGraph are stable enough to build keys from, and why LangGraph's durability mode decides the answer. It ends with the cases keys do not cover: unknown outcomes, APIs with no key support, keys that expire mid-retry, MCP's lack of a key field, and models that make the same decision twice.

The reader is assumed to run agents on Temporal or LangGraph with real side effects. Every chapter stands on its own, with a worked example traced step by step and its own sources.

```mermaid
flowchart LR
    M["Model decides an action"] -->|"decision saved first"| R["Durable runtime"]
    R -->|"retries and resumes with a stable key"| T["Tool server"]
    T -->|"claim, fingerprint, stored outcome"| P["External provider"]
    P -->|"result or timeout"| C["Reconcile unknown outcomes"]
    C -->|"recorded result"| R
```

*Each hop in this chain gets one chapter: why the runtime repeats work, how the tool server recognises repeats, where the stable key comes from, and what to do at the provider when keys run out.*

## Chapters

1. [Why an agent's tool call runs twice](01-why-tool-calls-run-twice.md): the five paths to a duplicate, the unknown-outcome window traced with timestamps, and where a durable runtime's guarantee ends.
2. [Idempotency keys, mechanically](02-idempotency-keys-mechanically.md): atomic claims, parameter fingerprints, lock timeouts, stored outcomes and retention, built up into a working Redis wrapper.
3. [Where the key comes from: Temporal and LangGraph](03-deriving-keys-in-durable-runtimes.md): which identifiers are stable, why the model's decision must be saved before any tool runs, and how LangGraph's durability modes change the answer.
4. [When keys are not enough: unknown outcomes, keyless APIs and MCP](04-when-keys-are-not-enough.md): reconciliation, the transactional outbox, retry horizons against key retention, keys for MCP tools, and business invariants.
