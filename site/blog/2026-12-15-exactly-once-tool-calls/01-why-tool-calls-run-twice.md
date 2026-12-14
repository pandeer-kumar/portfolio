---
title: "Why an agent's tool call runs twice"
series: "exactly-once-tool-calls"
order: 1
readTime: "15 min"
aiGenerated: true
---

An agent decides to refund an order, calls the payments tool, and the refund goes through. Then the worker process dies before it records that the call finished. The runtime retries, which is what it was built to do, and the customer gets refunded twice. Nothing here is a bug in Temporal, LangGraph or the payment API. Each did exactly what it promises. The duplicate comes from how those promises fit together, and this chapter traces every path that leads to a second execution.

## The vocabulary, defined once

A few terms recur through the whole series. They are defined here in plain words so later chapters can use them without hedging.

A **side effect** is any change a tool makes outside the agent's own state: a row written to someone else's database, an email sent, a payment captured, a Kubernetes object created. Reading data is not a side effect. Writing a checkpoint of the agent's own state is not a side effect in this sense either, because the runtime owns it and can roll it back.

An operation is **idempotent** when running it several times has the same result as running it once. Temporal's documentation uses exactly this definition. "Set the ticket status to closed" is idempotent: the second run finds it closed and leaves it closed. "Append a comment to the ticket" is not: the second run adds a second comment.

**At-least-once** execution means the system guarantees the operation runs, and may run it more than once to get that guarantee. **At-most-once** means the system never runs it twice, and may not run it at all. **Exactly-once execution**, in the strict sense of the code running one time, is what nobody can promise across a network, for reasons the next section works through.

**Effectively-once** is the practical goal: the code may run several times, but the outside world ends up as if it ran once. Idempotency is how you get from at-least-once execution to effectively-once effects.

> **What to remember:** "Exactly once" is a property of effects you build, not a delivery guarantee you buy. Runtimes give you at-least-once execution; idempotent side effects turn that into effectively-once.

## Why no runtime can promise exactly-once execution

Start with the simplest possible case: one caller, one remote service, one request. The caller sends "capture payment of 40 EUR for order 8812". It waits. No response arrives within its timeout.

The caller now has to decide what to do, and it has exactly one fact: no response arrived. That single fact is consistent with three different histories:

1. The request was lost on the way in. The payment was never captured.
2. The service captured the payment, and the response was lost on the way back.
3. The service is still working and will capture the payment in a few seconds.

From the caller's side, all three look identical. If it retries, it risks a double capture in histories 2 and 3. If it does not retry, it leaves the order unpaid in history 1. There is no third option that is correct in all three histories, because the caller cannot observe which one happened.

This is not a limitation of a particular library. It follows from the setup: two machines that only learn about each other through messages that can be lost or delayed. Any system built on top, however clever, inherits it. A workflow engine is one more caller with a timeout.

So every durable runtime picks a side. It either retries, accepting that the operation may run twice (at-least-once), or it does not, accepting that the operation may not run at all (at-most-once). Temporal makes this choice explicit: with the default retry policy an Activity is at-least-once, and setting maximum attempts to 1 makes it at-most-once, including the possibility of zero executions.

The Temporal documentation states the resulting guarantee precisely. With retries allowed, an Activity will be "observed as completed exactly once", while the code itself may run several times and may even partially complete more than once. Read that carefully. "Observed" is about what the workflow sees in its history: exactly one recorded result. It says nothing about how many times your HTTP call to the payment provider happened.

> **What to remember:** A caller that times out cannot tell "never happened" from "happened, reply lost". Every runtime therefore chooses at-least-once or at-most-once. "Observed exactly once" describes the runtime's record, not the outside world.

## The five paths to a second execution

In an agent system, a single logical decision ("refund order 8812") can be executed more than once through five distinct paths. They sit at different layers, and a fix at one layer does nothing for the others. The diagram below groups them.

```mermaid
flowchart TD
    D["Model decides: refund order 8812"] -->|"tool call"| T["Tool code runs"]
    T -->|"HTTP request"| P["Payment API"]
    C["HTTP client retry"] -->|"resends same request"| P
    R["Runtime retry of the step"] -->|"re-runs tool code"| T
    S["Resume after crash or interrupt"] -->|"re-runs the node from its start"| T
    M["Model re-plans after a restart"] -->|"emits a new tool call"| D
    A["Model repeats itself in-context"] -->|"emits the same call again"| D
```

*Five sources of duplicate execution, each entering at a different layer: transport, runtime, resume, and the model itself (twice).*

Walk through the diagram from the bottom of the stack upward.

### Path 1: the HTTP client retries

Many HTTP clients and SDKs retry on connection errors or 5xx responses. The AWS Builders' Library article on idempotent APIs describes AWS building default retry behaviour into some of its SDKs, made safe by a client token the SDK generates once and reuses on every retry. Stripe describes its Ruby library doing the same: it retries automatically with an idempotency key, using increasing backoff with jitter.

This path is the easiest to reason about, because the retry happens inside one function call and reuses the same request object. If the library attaches a key, the server can recognise the repeat. If it does not, the server sees two independent requests.

### Path 2: the runtime retries the step

The runtime wraps your tool code in a unit it knows how to retry. In Temporal that unit is an Activity. In LangGraph it is a node (or a task inside a node).

Temporal's default retry policy has an initial interval of 1 second, a backoff coefficient of 2.0, a maximum interval of 100 seconds and unlimited attempts. The waits between attempts are therefore 1 s, 2 s, 4 s, 8 s, 16 s, 32 s, 64 s, then 100 s for every later attempt. An Activity that keeps failing for an hour is attempted roughly 40 times: the first eight attempts use up about two minutes, and the remaining 58 minutes at 100 seconds each add about 35 more. Every one of those attempts runs your tool code from the top.

LangGraph's `RetryPolicy` defaults to 3 attempts in total, starting at 0.5 seconds with a backoff factor of 2.0, a 128-second cap and jitter on. Its documentation is explicit that a retry re-runs the entire node function from the start, which gives at-least-once semantics for the node and does not make external side effects happen exactly once.

The important detail is how the runtime decides to retry. It retries on an exception, which is the easy case: the tool raised, so it probably did not finish. It also retries on a timeout, which is the dangerous case. Temporal's documentation states that the server does not detect a worker crash directly; it relies on the Start-To-Close timeout to force a retry. A timeout looks exactly like the caller in the previous section who heard nothing back. The tool code may have finished its side effect a millisecond before the worker died.

### Path 3: resume re-runs the node

LangGraph writes checkpoints at super-step boundaries. A **super-step** is one round of the graph's execution: every node scheduled for that round runs, their state updates are applied together, and then a checkpoint can be saved. Nothing inside a node function is checkpointed by default.

That has a direct consequence. When a run resumes after a crash, it restarts from the last saved checkpoint, so the node that was in flight runs again from its first line. The same is true after a human-in-the-loop pause. The LangGraph interrupt documentation says that on resume the node restarts from the beginning, not from the line where `interrupt()` was called, so any code before the interrupt runs again.

Here is a concrete case. A node creates a Jira ticket, then calls `interrupt()` to ask a human to approve the ticket's priority. The human approves an hour later. The node restarts from its first line, creates a second ticket, reaches `interrupt()` again, and this time gets the stored resume value and continues. The run looks healthy. The project now has two tickets.

### Path 4: the model re-plans after a restart

This path is specific to agents, and it is the one most teams miss.

In a classic workflow, the input to a step is fixed: "charge order 8812 for 40 EUR" is computed by deterministic code from durable state, so a retry computes the same thing. In an agent, the input to the tool step is produced by a model call. If the runtime restarts *before* the model's output was saved, it calls the model again. A model call is not deterministic: the second call can pick a different tool, different arguments, or the same tool with a fresh tool-call ID.

So the "same" side effect may come back with a different identity. Any de-duplication scheme that keys on the tool-call ID the model generated, or on a hash of the arguments, will see the second call as new. Chapter 3 shows exactly where this happens in LangGraph and Temporal and how to stop it.

### Path 5: the model repeats itself

The last path has no crash at all. Within one healthy run, the model can emit the same tool call twice: because a previous result was truncated out of its context, because the result looked like an error, or simply because it lost track. This one is this series' own inference from how tool-calling loops work, not a documented runtime behaviour, but the practitioner write-ups listed in the sources report it in production.

The runtime sees two distinct tool calls with two distinct IDs, both legitimately recorded. No retry mechanism is involved, so no retry-level fix catches it. Whether the second call is a duplicate or an intentional second action ("send a reminder") is a business question the tool has to answer.

> **What to remember:** Duplicates enter at the transport, the runtime, the resume path, and twice through the model. Paths 1–3 replay the same decision; paths 4–5 produce a new decision that happens to repeat an old effect. They need different defences.

## The dangerous window, traced step by step

Paths 2 and 3 share one mechanism, and it is worth tracing with real values. The sequence below follows a Temporal Activity that issues a refund.

```mermaid
sequenceDiagram
    participant W as Workflow history
    participant A as Worker running the activity
    participant P as Payment API
    W->>A: attempt 1 scheduled (start-to-close 30s)
    A->>P: POST /refunds order=8812 amount=40.00
    P-->>A: 200 refund re_1 created
    Note over A: worker is OOM-killed before reporting
    W->>W: 30s pass with no completion: timeout
    W->>A: attempt 2 scheduled after 1s backoff
    A->>P: POST /refunds order=8812 amount=40.00
    P-->>A: 200 refund re_2 created
    A->>W: completed with re_2
```

*The refund happened at 12:00:00.4; the history only learns about a refund at 12:00:31.2, and it is the second one.*

Here is the timeline with numbers.

- **12:00:00.000.** The workflow schedules the refund Activity with a Start-To-Close timeout of 30 seconds. The event history records that it was scheduled.
- **12:00:00.050.** A worker picks up attempt 1 and starts running the Activity function.
- **12:00:00.400.** The payment API commits refund `re_1` for 40.00 EUR and returns 200.
- **12:00:00.410.** The worker process is OOM-killed by the kubelet before it sends the completion back to the Temporal service.
- **12:00:30.050.** The Start-To-Close timeout expires. From the service's point of view, attempt 1 is indistinguishable from a worker that never started the HTTP call.
- **12:00:31.050.** After the 1-second initial interval, attempt 2 is dispatched to another worker. It calls the same function with the same input.
- **12:00:31.200.** The payment API commits refund `re_2`. The Activity completes, and the history records `re_2` as the one and only result.

From the workflow's point of view, everything worked: one Activity, one result. The event history is a correct record of what the workflow observed. It is not a record of what the payment provider did.

The window between "side effect committed remotely" (12:00:00.400) and "completion recorded durably" cannot be closed by making it shorter. A faster worker reduces the probability that a crash lands inside it, but the window always exists, because the remote commit and the local record are two writes on two machines with no shared transaction.

Temporal's heartbeat mechanism adds a second variant of the same window. When an Activity's heartbeat timeout fires, the attempt fails and a retry may be scheduled. The documentation notes that the service does not stop the Activity code still running on the old worker, so the timed-out attempt and the new attempt can run at the same time. Now the duplicate is not sequential, it is concurrent: two calls to the payment API can be in flight at once. Chapter 2's in-progress lock exists for exactly this case.

> **What to remember:** Between the remote commit and the local record there is always a window. A crash inside it turns a success into a retry. You cannot make the window disappear, only make the retry harmless.

## Where the runtime's guarantee ends

It helps to draw the line explicitly between what the runtime makes durable and what it does not. The next diagram shows one agent step and which parts survive a crash.

```mermaid
flowchart LR
    H["Event history or checkpoint"] -->|"replays recorded results"| WF["Agent loop code"]
    WF -->|"schedules step with input"| ACT["Tool step"]
    ACT -->|"external write"| EXT["Payment, email, ticket"]
    ACT -->|"result, if the worker survives"| H
    EXT -->|"no rollback channel"| X["Outside the runtime's durability"]
```

*The runtime can replay what is in the history; it has no channel back from the external system, so the external write sits outside every guarantee it offers.*

On the left, the runtime owns its state. In Temporal, completed Activities are not re-executed during replay: the workflow takes their inputs and outputs from the event history. In LangGraph, a resumed run restores state from the last checkpoint, and completed tasks inside a node return their stored results instead of running again.

On the right, the external system owns its state. The runtime has no way to ask it "did attempt 1 already do this?" unless you build that question into the tool. It has no way to undo a write. The arrow labelled "no rollback channel" is the whole problem in one line.

This is where the most common misconception comes from. "We moved our agent to durable execution, so tool calls are exactly-once now." Durable execution makes the *orchestration* reliable. It guarantees that a decision is eventually executed and that its result is recorded once. It deliberately does not guarantee that the side effect behind the decision happened once, and both Temporal and LangGraph documentation say so in nearly the same words: make your side effects idempotent.

> **What to remember:** Durable execution protects the agent's own state and the record of what it did. Everything the tool changes outside that boundary is your responsibility.

## Which paths each layer can close

Putting the five paths against the defences shows why a single fix is never enough. This is the series' own synthesis of the sources, not a table from any one of them.

| Path | Same decision or new one? | Closed by an idempotency key on the request? | Closed by the runtime's record? |
| --- | --- | --- | --- |
| 1. HTTP client retry | Same | Yes, if the library reuses the key | No, the runtime never sees it |
| 2. Runtime retries the step | Same | Yes, if the key is derived from durable state | No, by design it re-runs the step |
| 3. Resume re-runs the node | Same | Yes, same condition | Partly: wrapping the effect in a task skips it if the task's result was saved |
| 4. Model re-plans after restart | New | Only if the key comes from something saved before the model call | Yes, if the model's output was saved before the restart |
| 5. Model repeats itself | New | No: it is a new decision with a new identity | No |

The rows split into two groups. For paths 1–3, the duplicate carries the same intent, and the defence is mechanical: give the request a stable identity that survives the retry, and have the receiving service recognise it. Chapter 2 explains how a service does the recognising. Chapter 3 explains where the stable identity comes from in Temporal and LangGraph.

For paths 4–5, the duplicate is a fresh decision. A key derived from the decision's own identity will be different, so it cannot match. The defences there are about ordering (save the model's output before acting on it) and about business-level checks (is there already an open refund for order 8812?). Chapter 4 covers those, along with the cases where the downstream service has no idempotency support at all.

> **What to remember:** Same-decision duplicates are solved with a stable key. New-decision duplicates are solved by persisting decisions before acting, and by business-level uniqueness.

## Trade-offs and limitations

Everything in this series assumes the side effect matters enough to pay for. That is not always true.

**Read-only tools need none of this.** A search, a database `SELECT`, a `kubectl get`: running them twice costs a little latency and changes nothing. Spending engineering time on de-duplicating them is waste. MCP's tool annotations even encode this distinction: `readOnlyHint` marks a tool that does not modify its environment.

**Naturally idempotent writes need very little.** "Set replicas to 3", "upsert the customer's email", "PUT this object". Repeating them converges to the same state. The remaining risk is ordering (a stale retry overwriting a newer value), which is a different problem from duplication.

**Some duplicates are cheap.** A duplicate Slack notification to an internal channel is mildly annoying. A duplicate refund, payout or production deployment is not. Rank tools by the cost of a duplicate and spend effort accordingly.

**At-most-once is sometimes the right answer.** If a duplicate is far worse than a missed action, and a human can retry by hand, configure the step with a single attempt. In Temporal that is maximum attempts of 1. You then need alerting on failures, because a failure is no longer self-healing.

## Common misconceptions or mistakes

1. **Treating "durable" as "exactly-once".** Moving an agent onto Temporal or a LangGraph checkpointer and assuming tool calls can no longer repeat. Both systems document at-least-once execution for the code that performs side effects.

2. **Putting side effects before `interrupt()`.** In LangGraph the node restarts from its first line on resume, so anything above the interrupt runs again. Put the side effect after the interrupt, or in its own node.

3. **Treating a timeout as a failure.** Code that catches a timeout and marks the operation "failed" (or retries with a fresh request) assumes history 1 from the first section. Histories 2 and 3 are equally likely. A timeout means "unknown".

4. **Only guarding against runtime retries.** A team adds keys keyed on the tool-call ID, which covers paths 1–3, then is surprised by duplicates after a crash: path 4 produced a new tool-call ID.

## Sources

- Temporal, "Activity Definition" (idempotency definition, "observed as completed exactly once", replay does not re-execute completed Activities): https://docs.temporal.io/activity-definition
- Temporal, "Retry Policies" (default values: 1 s initial interval, 2.0 coefficient, 100 s maximum interval, unlimited attempts; maximum attempts of 1): https://docs.temporal.io/encyclopedia/retry-policies
- Temporal, "Detecting Activity failures" (Start-To-Close as crash detection; heartbeat timeout does not stop running code): https://docs.temporal.io/encyclopedia/detecting-activity-failures
- Temporal blog, "What is idempotency? And why it matters for durable systems" (at-least-once by default, at-most-once with one attempt, replay from event history): https://temporal.io/blog/idempotency-and-durable-execution
- LangGraph docs, "Fault tolerance" (RetryPolicy defaults, at-least-once node execution, checkpoints at super-step boundaries): https://docs.langchain.com/oss/python/langgraph/fault-tolerance
- LangGraph docs, "Interrupts" (node restarts from the beginning on resume; side effects before `interrupt` should be idempotent): https://docs.langchain.com/oss/python/langgraph/interrupts
- LangGraph docs, "Graph API: re-execution and idempotency" (tasks return stored results on resume): https://docs.langchain.com/oss/python/langgraph/graph-api
- AWS Builders' Library, "Making retries safe with idempotent APIs" (client tokens, SDK default retries): https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-apis/
- Stripe blog, "Designing robust and predictable APIs with idempotency" (client retries with backoff and jitter): https://stripe.com/blog/idempotency
- Model Context Protocol blog, "Tool Annotations as Risk Vocabulary" (`readOnlyHint` and the other hints): https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/
- Practitioner reports of agents repeating side-effecting tool calls: https://dev.to/milo_antaeus_784320e2f2f9/why-your-ai-agent-sent-that-email-twice-an-idempotency-field-guide-46le and https://www.c-sharpcorner.com/article/your-ai-agent-called-the-same-tool-twice-how-do-you-prevent-duplicate-actions-in-production
