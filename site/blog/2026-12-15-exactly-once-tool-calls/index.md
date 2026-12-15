---
title: "Exactly-once tool calls in agent loops"
hook: "Temporal and LangGraph will both run your refund tool twice by design; this is how to make the second run harmless."
domain: "Agents and harnesses"
format: deep-dive
tags: [agents, idempotency, temporal, langgraph, mcp]
readTime: "55 min"
date: 2026-12-15
aiGenerated: true
---


Durable agent runtimes make the agent loop survive crashes by re-running work. Temporal retries Activities until they succeed. LangGraph re-runs a node from its first line after a retry, a crash or a human-approval pause. Both document this as at-least-once execution. For a tool that reads, that is free. For a tool that refunds, emails, deploys or opens tickets, every re-run is a chance to do it twice.

This article explains, mechanically, how to turn at-least-once execution into effectively-once effects. It starts with every path by which a tool call repeats, including two that come from the model itself rather than the runtime. It then takes idempotency keys apart into the five mechanisms a receiving service needs, and works out which identifiers in Temporal and LangGraph are stable enough to build keys from, and why LangGraph's durability mode decides the answer. It ends with the cases keys do not cover: unknown outcomes, APIs with no key support, keys that expire mid-retry, MCP's lack of a key field, and models that make the same decision twice.

The reader is assumed to run agents on Temporal or LangGraph with real side effects. Each part stands on its own, with a worked example traced step by step.

```mermaid
flowchart LR
    M["Model decides an action"] -->|"decision saved first"| R["Durable runtime"]
    R -->|"retries and resumes with a stable key"| T["Tool server"]
    T -->|"claim, fingerprint, stored outcome"| P["External provider"]
    P -->|"result or timeout"| C["Reconcile unknown outcomes"]
    C -->|"recorded result"| R
```

*Each hop in this chain gets one part: why the runtime repeats work, how the tool server recognises repeats, where the stable key comes from, and what to do at the provider when keys run out.*

## Part 1: Why an agent's tool call runs twice

An agent decides to refund an order, calls the payments tool, and the refund goes through. Then the worker process dies before it records that the call finished. The runtime retries, which is what it was built to do, and the customer gets refunded twice. Nothing here is a bug in Temporal, LangGraph or the payment API. Each did exactly what it promises. The duplicate comes from how those promises fit together, and this part traces every path that leads to a second execution.

### The vocabulary, defined once

A few terms recur through the whole series. They are defined here in plain words so later parts can use them without hedging.

A **side effect** is any change a tool makes outside the agent's own state: a row written to someone else's database, an email sent, a payment captured, a Kubernetes object created. Reading data is not a side effect. Writing a checkpoint of the agent's own state is not a side effect in this sense either, because the runtime owns it and can roll it back.

An operation is **idempotent** when running it several times has the same result as running it once. Temporal's documentation uses exactly this definition. "Set the ticket status to closed" is idempotent: the second run finds it closed and leaves it closed. "Append a comment to the ticket" is not: the second run adds a second comment.

**At-least-once** execution means the system guarantees the operation runs, and may run it more than once to get that guarantee. **At-most-once** means the system never runs it twice, and may not run it at all. **Exactly-once execution**, in the strict sense of the code running one time, is what nobody can promise across a network, for reasons the next section works through.

**Effectively-once** is the practical goal: the code may run several times, but the outside world ends up as if it ran once. Idempotency is how you get from at-least-once execution to effectively-once effects.

> **What to remember:** "Exactly once" is a property of effects you build, not a delivery guarantee you buy. Runtimes give you at-least-once execution; idempotent side effects turn that into effectively-once.

### Why no runtime can promise exactly-once execution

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

### The five paths to a second execution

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

#### Path 1: the HTTP client retries

Many HTTP clients and SDKs retry on connection errors or 5xx responses. The AWS Builders' Library article on idempotent APIs describes AWS building default retry behaviour into some of its SDKs, made safe by a client token the SDK generates once and reuses on every retry. Stripe describes its Ruby library doing the same: it retries automatically with an idempotency key, using increasing backoff with jitter.

This path is the easiest to reason about, because the retry happens inside one function call and reuses the same request object. If the library attaches a key, the server can recognise the repeat. If it does not, the server sees two independent requests.

#### Path 2: the runtime retries the step

The runtime wraps your tool code in a unit it knows how to retry. In Temporal that unit is an Activity. In LangGraph it is a node (or a task inside a node).

Temporal's default retry policy has an initial interval of 1 second, a backoff coefficient of 2.0, a maximum interval of 100 seconds and unlimited attempts. The waits between attempts are therefore 1 s, 2 s, 4 s, 8 s, 16 s, 32 s, 64 s, then 100 s for every later attempt. An Activity that keeps failing for an hour is attempted roughly 40 times: the first eight attempts use up about two minutes, and the remaining 58 minutes at 100 seconds each add about 35 more. Every one of those attempts runs your tool code from the top.

LangGraph's `RetryPolicy` defaults to 3 attempts in total, starting at 0.5 seconds with a backoff factor of 2.0, a 128-second cap and jitter on. Its documentation is explicit that a retry re-runs the entire node function from the start, which gives at-least-once semantics for the node and does not make external side effects happen exactly once.

The important detail is how the runtime decides to retry. It retries on an exception, which is the easy case: the tool raised, so it probably did not finish. It also retries on a timeout, which is the dangerous case. Temporal's documentation states that the server does not detect a worker crash directly; it relies on the Start-To-Close timeout to force a retry. A timeout looks exactly like the caller in the previous section who heard nothing back. The tool code may have finished its side effect a millisecond before the worker died.

#### Path 3: resume re-runs the node

LangGraph writes checkpoints at super-step boundaries. A **super-step** is one round of the graph's execution: every node scheduled for that round runs, their state updates are applied together, and then a checkpoint can be saved. Nothing inside a node function is checkpointed by default.

That has a direct consequence. When a run resumes after a crash, it restarts from the last saved checkpoint, so the node that was in flight runs again from its first line. The same is true after a human-in-the-loop pause. The LangGraph interrupt documentation says that on resume the node restarts from the beginning, not from the line where `interrupt()` was called, so any code before the interrupt runs again.

Here is a concrete case. A node creates a Jira ticket, then calls `interrupt()` to ask a human to approve the ticket's priority. The human approves an hour later. The node restarts from its first line, creates a second ticket, reaches `interrupt()` again, and this time gets the stored resume value and continues. The run looks healthy. The project now has two tickets.

#### Path 4: the model re-plans after a restart

This path is specific to agents, and it is the one most teams miss.

In a classic workflow, the input to a step is fixed: "charge order 8812 for 40 EUR" is computed by deterministic code from durable state, so a retry computes the same thing. In an agent, the input to the tool step is produced by a model call. If the runtime restarts *before* the model's output was saved, it calls the model again. A model call is not deterministic: the second call can pick a different tool, different arguments, or the same tool with a fresh tool-call ID.

So the "same" side effect may come back with a different identity. Any de-duplication scheme that keys on the tool-call ID the model generated, or on a hash of the arguments, will see the second call as new. Part 3 shows exactly where this happens in LangGraph and Temporal and how to stop it.

#### Path 5: the model repeats itself

The last path has no crash at all. Within one healthy run, the model can emit the same tool call twice: because a previous result was truncated out of its context, because the result looked like an error, or simply because it lost track. This one is this article' own inference from how tool-calling loops work, not a documented runtime behaviour, but the practitioner write-ups listed in the sources report it in production.

The runtime sees two distinct tool calls with two distinct IDs, both legitimately recorded. No retry mechanism is involved, so no retry-level fix catches it. Whether the second call is a duplicate or an intentional second action ("send a reminder") is a business question the tool has to answer.

> **What to remember:** Duplicates enter at the transport, the runtime, the resume path, and twice through the model. Paths 1–3 replay the same decision; paths 4–5 produce a new decision that happens to repeat an old effect. They need different defences.

### The dangerous window, traced step by step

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

Temporal's heartbeat mechanism adds a second variant of the same window. When an Activity's heartbeat timeout fires, the attempt fails and a retry may be scheduled. The documentation notes that the service does not stop the Activity code still running on the old worker, so the timed-out attempt and the new attempt can run at the same time. Now the duplicate is not sequential, it is concurrent: two calls to the payment API can be in flight at once. Part 2's in-progress lock exists for exactly this case.

> **What to remember:** Between the remote commit and the local record there is always a window. A crash inside it turns a success into a retry. You cannot make the window disappear, only make the retry harmless.

### Where the runtime's guarantee ends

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

### Which paths each layer can close

Putting the five paths against the defences shows why a single fix is never enough. This is the article' own synthesis of the sources, not a table from any one of them.

| Path | Same decision or new one? | Closed by an idempotency key on the request? | Closed by the runtime's record? |
| --- | --- | --- | --- |
| 1. HTTP client retry | Same | Yes, if the library reuses the key | No, the runtime never sees it |
| 2. Runtime retries the step | Same | Yes, if the key is derived from durable state | No, by design it re-runs the step |
| 3. Resume re-runs the node | Same | Yes, same condition | Partly: wrapping the effect in a task skips it if the task's result was saved |
| 4. Model re-plans after restart | New | Only if the key comes from something saved before the model call | Yes, if the model's output was saved before the restart |
| 5. Model repeats itself | New | No: it is a new decision with a new identity | No |

The rows split into two groups. For paths 1–3, the duplicate carries the same intent, and the defence is mechanical: give the request a stable identity that survives the retry, and have the receiving service recognise it. Part 2 explains how a service does the recognising. Part 3 explains where the stable identity comes from in Temporal and LangGraph.

For paths 4–5, the duplicate is a fresh decision. A key derived from the decision's own identity will be different, so it cannot match. The defences there are about ordering (save the model's output before acting on it) and about business-level checks (is there already an open refund for order 8812?). Part 4 covers those, along with the cases where the downstream service has no idempotency support at all.

> **What to remember:** Same-decision duplicates are solved with a stable key. New-decision duplicates are solved by persisting decisions before acting, and by business-level uniqueness.

## Part 2: Idempotency keys, mechanically

Part 1 showed that a retry cannot tell "never happened" from "happened, reply lost", so the only safe retry is one the receiving side can recognise as a repeat. An idempotency key is the label that makes that recognition possible. This part explains what the receiving side must do with the label, step by step, because "just send an idempotency key" hides four separate mechanisms, and skipping any one of them leaves a duplicate path open.

### The simple version: remember what you have done

An **idempotency key** is a string the caller attaches to a request to say "this is the same operation as any other request carrying this string". The caller sends the same key on every retry of one logical operation, and a different key for a genuinely new operation.

The receiving side (call it the **service**, whether it is Stripe, an AWS API or a tool server you own) keeps a record per key. The simplest possible scheme is:

1. When a request arrives, look up its key.
2. If there is no record, run the operation, store the response under the key, and return it.
3. If there is a record, return the stored response without running anything.

With one caller and requests that never overlap, this is already enough. Retry 1 finds no record and charges the card. Retry 2 finds the record and returns the same "charged" response. The card is charged once, and the caller sees the same answer both times.

Stripe documents essentially this behaviour for its v1 API: it saves the status code and body of the first request made with a key, and later requests with that key get the saved response back. AWS describes the same idea with a different name: EC2's `ClientToken` is a caller-supplied unique request identifier, and a repeated token gets an equivalent response instead of a second instance.

Every complication in the rest of this part comes from relaxing one of the two assumptions above: that requests never overlap, and that the service never crashes mid-operation.

> **What to remember:** At its core, an idempotency key is a lookup: same key, same stored response, no second execution. The hard parts are concurrency, crashes, misuse and expiry.

### Complication 1: two requests with the same key at the same time

Requests overlap more often than intuition suggests. Part 1 showed one source: when a Temporal heartbeat timeout fires, the old attempt keeps running while the retry starts. An HTTP client with a short timeout produces the same overlap: it gives up after 2 seconds and resends while the first request is still being processed.

Here is the naive implementation, written against Redis, and the race it contains.

```python
import json
import redis

r = redis.Redis(decode_responses=True)

def run_once_naive(key: str, args: dict, effect):
    stored = r.get(f"idem:{key}")
    if stored is not None:              # step A: check
        return json.loads(stored)
    result = effect(**args)             # step B: act
    r.set(f"idem:{key}", json.dumps(result), ex=86_400)  # step C: record
    return result
```

Trace two requests, X and Y, carrying the key `refund-8812`:

| Time (ms) | Request X | Request Y | Redis holds |
| --- | --- | --- | --- |
| 0 | `GET idem:refund-8812` → nil | | nothing |
| 3 | | `GET idem:refund-8812` → nil | nothing |
| 5 | calls payment API | | nothing |
| 8 | | calls payment API | nothing |
| 410 | `SET` result `re_1` | | `re_1` |
| 415 | | `SET` result `re_2` | `re_2` |

Both requests passed the check because neither had recorded anything yet. This is the classic check-then-act race, and Temporal's idempotency post describes the same shape with a `UserExists()` check followed by `CreateUser()`.

The fix is to make "check" and "claim" a single atomic step, so exactly one request can win. There are two standard ways to get that atomicity:

- **A conditional write.** Redis `SET key value NX` sets the key only if it does not already exist, and replies `OK` to the caller that set it and nil to everyone else. Redis's own documentation presents `SET ... NX EX` as a simple locking primitive for exactly this reason: of several callers racing on one key, one gets `OK`.
- **A unique constraint.** Insert a row into a table with a unique index on the key. The database lets one insert through and rejects the other. Brandur Leach's write-up of Stripe-style keys in Postgres uses exactly this: a unique index on `(user_id, idempotency_key)`, so that one of two concurrent requests succeeds and the other gets a 409 Conflict.

The winner then marks the record as **in progress** before it does anything else. The loser reads the record, sees "in progress", and returns a conflict instead of executing. Stripe's error documentation tells callers what to do with that conflict: a 409 meaning another request with the same key is still executing should be retried later, with the same key and the same parameters.

```mermaid
sequenceDiagram
    participant X as Request X
    participant Y as Request Y
    participant K as Key store
    participant P as Payment API
    X->>K: claim refund-8812 if absent
    K-->>X: claimed, state in progress
    Y->>K: claim refund-8812 if absent
    K-->>Y: refused, already in progress
    Y-->>Y: return 409, retry later with same key
    X->>P: refund 40.00 EUR
    P-->>X: refund re_1
    X->>K: store state done with re_1
```

*Only the request that won the atomic claim ever reaches the payment API; the other one is told to come back later rather than told "no".*

Walking through the diagram: X and Y both try to claim the key. The store lets only X through and stores "in progress". Y is refused and returns a 409, which tells its caller "not yet, try again". X performs the refund and replaces "in progress" with "done" and the response. When Y's caller retries a few seconds later, it finds "done" and gets `re_1` back, the same response X got.

> **What to remember:** "Check, then act" races. "Atomically claim, then act" does not. The loser of the claim must answer "in progress, retry later", never "OK" and never "failed".

### Complication 2: the same key with different parameters

A key says "this is the same operation". What should the service do if the second request with the same key asks for something different, say a refund of 400.00 instead of 40.00?

Every serious implementation answers the same way: reject it. Stripe compares the incoming parameters with the original request and returns an error if they differ. AWS returns a validation error for a parameter mismatch between idempotent requests, on the reasoning that the customer most likely intended a different outcome. Brandur's implementation returns a 409 with a "params mismatch" message and calls this situation a bug in the client.

The alternatives are both worse. Returning the stored response would tell the caller "your 400.00 refund succeeded" when 40.00 was refunded. Executing the new request would make the key meaningless.

To detect the mismatch, the service stores a **fingerprint** of the request next to the key: a hash of a canonical form of the parameters. "Canonical" means two requests that mean the same thing produce the same bytes before hashing: keys sorted, no insignificant whitespace, numbers in one format. Without canonicalisation, `{"amount": 40, "order": 8812}` and `{"order": 8812, "amount": 40}` would look different.

This complication matters more for agents than for ordinary API clients, and that is this article' own analysis. A conventional client builds parameters with deterministic code, so a mismatch really is a bug. An agent's parameters come from a model call. If the key survives a restart but the model is called again (path 4 in part 1), the new parameters may differ slightly: an amount rounded differently, a reason string reworded. The mismatch error is then the system correctly telling you that a different decision is trying to reuse an old identity. Part 3 shows how to avoid putting the system in that position.

> **What to remember:** Store a fingerprint of the parameters with the key and reject any reuse with different parameters. For agents, a mismatch usually means the model was re-run, not that the client has a typo.

### Complication 3: the service crashes in the middle

Now relax the second assumption. The service claims the key, marks it "in progress", calls the payment provider, and crashes before writing "done".

The record now says "in progress" forever. Every retry gets a 409. The operation is stuck. There are two pieces to unsticking it.

**A lock timeout.** The "in progress" state must expire. Brandur's schema stores a `locked_at` timestamp and treats a lock older than a timeout as abandoned, so the next request can take it over. In Redis, the `EX` option on the claim gives the same effect: `SET key value NX EX 120` claims the key for 120 seconds. If the owner dies, the claim disappears by itself.

The timeout has to be longer than the slowest legitimate execution. If a refund can take 90 seconds under load and the claim lasts 60, a second request can take over a claim whose owner is still working. That reintroduces the concurrent duplicate from complication 1.

**A downstream key.** The takeover request will call the payment provider again. Whether that charges twice depends on whether the service passed its own idempotency key downstream. Brandur's implementation does: it calls Stripe with a key built from its own record ID, so a takeover after a crash reuses the Stripe key, and Stripe's de-duplication prevents the double charge.

This is a chain. Each hop that performs or forwards a side effect needs its own idempotency, keyed deterministically from the hop before it. A break anywhere in the chain is a duplicate path.

#### Recovery points: when the operation has several steps

Real operations often do several things: write a local row, call a provider, enqueue a receipt email. Brandur's design splits such an operation into **atomic phases**, groups of local database writes committed in one transaction, separated by calls to foreign systems. After each phase the record's `recovery_point` field moves forward: `started`, then `ride_created`, then `charge_created`, then `finished`.

A retry reads the recovery point and skips everything before it. If the crash happened after `ride_created` but before the charge, the retry does not create a second ride; it goes straight to the charge, with the same downstream key. A rule from that write-up is worth stating on its own: commit the local phase before starting any foreign call. Then a crash during the foreign call can never lose the local record of having attempted it.

The state diagram below shows the life of a single key record with these pieces in place.

```mermaid
stateDiagram-v2
    [*] --> InProgress: first request claims the key
    InProgress --> InProgress: retry while running gets 409
    InProgress --> Abandoned: owner crashes, lock times out
    Abandoned --> InProgress: next retry takes over the claim
    InProgress --> Done: operation finishes, response stored
    Done --> Done: retry with same params gets stored response
    Done --> Expired: retention window passes
    Expired --> [*]: record deleted, key is new again
```

*A key is only ever "in progress" for one owner at a time; abandonment hands it to the next retry rather than failing it.*

Read the diagram from the top. The first request moves the key from nothing to "in progress". While it runs, retries bounce off with a 409. If the owner crashes, the lock eventually times out and the next retry takes the claim over. That retry relies on the recovery point and the downstream key to avoid repeating work. When the operation finishes, the record moves to "done" with the stored response, and every later retry with matching parameters gets that response. Finally, after the retention window, the record is deleted, and the key means nothing.

> **What to remember:** An in-progress claim needs a timeout longer than the slowest execution. A takeover is only safe if every downstream call also carries a deterministic key.

### Complication 4: what exactly to store and return

"Return the stored response" leaves two questions open: which responses are stored, and must the replay be byte-identical?

**Which responses.** Stripe's v1 behaviour is to save the result once endpoint execution has begun, including 500 errors. Requests that fail validation, or that conflict with a concurrent request, are not saved, because no endpoint started executing. The logic is sound. If execution began, its outcome may include a side effect, so the service must never run it a second time under the same key, even after an error. If validation failed, nothing happened, and a corrected retry is allowed to run. Stripe's newer v2 API documents a different choice: it retries failed or partially failed work to completion where possible and returns an updated response. That is a recovery-point design exposed to the client.

**Byte-identical or equivalent.** The AWS article argues for a "semantically equivalent" response rather than an identical one. Its example: the first `RunInstances` call returns an instance in state `pending`; a retry a minute later returns the same instance ID in state `running`. The caller learns the same fact ("your instance is i-0abc") with current details. AWS also rejects the tempting alternative of returning `ResourceAlreadyExists` on the retry. That error is truthful, but the caller cannot tell whether its own earlier request created the resource, so it creates a side effect from the client's point of view.

For a tool server in an agent system, this choice affects the model directly, and the following is this article' analysis. The stored response becomes the tool result the model reads. A response like "refund re_1 created" lets the model continue correctly. A response like "error: duplicate request" invites the model to try something else, possibly a different tool that achieves the same effect, which reopens path 5 from part 1.

> **What to remember:** Store the outcome of anything that started executing, errors included. Replay an equivalent success, not a "duplicate" error, so the caller (or model) learns what actually happened.

### Complication 5: how long to remember

Records cannot live forever. Stripe removes keys once they are at least 24 hours old, and after that a reused key is treated as new. Brandur's design runs a "reaper" that deletes old keys, suggesting a threshold of about 72 hours. AWS ties retention to the resource: for EC2 instances, the lifetime of the resource plus an interval.

Retention defines a hard contract with the caller: **a retry is only safe inside the retention window.** A retry that arrives after the record was deleted is a brand-new operation. Part 4 shows how a long-running workflow with unlimited retries can step outside that window without anyone noticing.

### Putting it together: a key-checking wrapper for a tool

The code below combines all five pieces for a tool server that fronts an external API. It is deliberately small. In production the same logic usually lives in Postgres, so that the claim and the local writes commit in one transaction, as the AWS article requires for the token and the mutation.

```python
import hashlib
import json
import uuid

import redis

r = redis.Redis(decode_responses=True)

CLAIM_TTL_S = 120          # must exceed the slowest legitimate execution
RESULT_TTL_S = 24 * 3600   # the retry window callers can rely on

# Delete the claim only if we still own it; a plain DEL could remove
# a claim another request took over after ours expired.
_release = r.register_script(
    "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0"
)

class InProgress(Exception):
    """Another request holds this key; retry later with the same key and args."""

class KeyReused(Exception):
    """Same key, different arguments: a different operation reusing an identity."""

def fingerprint(args: dict) -> str:
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()

def run_once(key: str, args: dict, effect) -> dict:
    rkey, fp = f"idem:{key}", fingerprint(args)
    claim = json.dumps({"state": "in_progress", "fp": fp, "owner": uuid.uuid4().hex})
    if r.set(rkey, claim, nx=True, ex=CLAIM_TTL_S):      # atomic claim: one winner
        try:
            # Pass the key downstream so a takeover after our crash is also safe.
            result = effect(**args, idempotency_key=key)
        except Exception:
            _release(keys=[rkey], args=[claim])          # nothing stored: allow a retry
            raise
        r.set(rkey, json.dumps({"state": "done", "fp": fp, "result": result}), ex=RESULT_TTL_S)
        return result

    raw = r.get(rkey)
    if raw is None:                    # claim expired between our SET and GET
        return run_once(key, args, effect)
    record = json.loads(raw)
    if record["fp"] != fp:
        raise KeyReused(key)
    if record["state"] == "in_progress":
        raise InProgress(key)
    return record["result"]            # replay the stored outcome
```

Trace it with concrete values. The agent's refund tool is called with key `wf-7f3a:refund:8812` and arguments `{"order": 8812, "amount": "40.00"}`. The fingerprint is the SHA-256 of `{"amount":"40.00","order":8812}`.

1. **Attempt 1** wins the `SET NX`, calls the provider with the same key, gets `{"refund": "re_1"}`, and overwrites the claim with the done record for 24 hours.
2. **A concurrent attempt** arriving at the same moment loses the `SET NX`, reads the claim, sees matching fingerprint and state `in_progress`, and raises `InProgress`. Its caller backs off and retries.
3. **That retry**, 2 seconds later, loses the `SET NX` again (the done record exists), reads it, and returns `{"refund": "re_1"}`.
4. **A re-planned call** with `{"order": 8812, "amount": "40.0"}` under the same key gets `KeyReused`, because the canonical bytes differ. That is correct: the service cannot know that `"40.0"` and `"40.00"` mean the same thing, so the normalisation has to happen before the key and fingerprint are computed.

One deliberate choice deserves a note. When `effect` raises, the wrapper releases the claim, allowing a retry to run the effect again. That is safe only because the key is also passed downstream: if the exception was a timeout after the provider committed, the provider's own de-duplication catches the retry. Against a provider without idempotency support, releasing on exception would be wrong. Part 4 covers that case.

> **What to remember:** A working key check is five things together: atomic claim, fingerprint check, expiring lock, stored outcome, and a key passed to every downstream hop.

## Part 3: Where the key comes from: Temporal and LangGraph

Part 2 assumed the caller already had a good idempotency key. In an agent, that is the hard part. The key has to be identical on every re-execution of one decision, across retries, crashes and resumes, and different for every genuinely new decision. Get the first half wrong and retries duplicate effects. Get the second half wrong and two real refunds collapse into one. This part works out which identifiers in Temporal and LangGraph meet both conditions, and why the answer depends on *when* the model's decision was saved.

### The two conditions, stated precisely

Call one model output that leads to one side effect a **decision**. "Refund 40.00 EUR on order 8812" emitted at step 7 of conversation 42 is one decision. The same model emitting the same refund at step 15, after the customer asked again, is a second decision, even with identical arguments.

A key derivation is correct when:

1. **Stability.** Every execution of the same decision produces the same key. Executions include HTTP retries, runtime retries, a resumed run in a fresh process, and a replay after a deploy.
2. **Uniqueness.** Two different decisions never produce the same key, even when their arguments are identical, and even across runs of the same workflow.

Stability means the key must be computed only from data that was **durable before the side effect started**: data the runtime will hand back unchanged on every re-execution. LangGraph's fault-tolerance documentation states this rule directly: derive the key from state that is already durable, or persist it in a separate step that completes before the side effect.

Everything in this part follows from that one sentence. The question for each candidate identifier is: was this value saved before the tool ran, and will the runtime return the same value after a crash?

> **What to remember:** A key is only as stable as the most recently saved input it was computed from. If any part was produced after the last durable save, a crash can change it.

### Five candidate keys, judged against the two conditions

Here are the identifiers engineers usually reach for, judged against the two conditions. The judgements are this article' analysis, built on the runtime behaviour documented in the sources.

| Candidate | Stable across retries and resumes? | Unique per decision? | Verdict |
| --- | --- | --- | --- |
| Random UUID generated in the tool | No: each attempt draws a new one | Yes | De-duplicates nothing |
| Hash of the tool arguments | Yes, if the arguments are identical | No: two real refunds of 40.00 collide | AWS explicitly rejects this design |
| The model's tool-call ID | Only if the model's output was saved before the tool ran | Yes, in practice | Good, with a durability condition |
| Run ID + step ID from the runtime | Yes within one run | Yes within one run, not across a reset | Good, Temporal's documented default |
| Business key (order + action) | Yes | Only if the business allows one such action | Best when it exists |

The random UUID fails stability by construction. LangGraph's documentation traces the failure exactly: attempt 1 generates K1 and charges; the process dies before the node returns, so K1 is never saved; attempt 2 generates K2 and charges again.

The argument hash fails uniqueness. The AWS article rejects it with an example: two launches of identical EC2 instances may both be intended, so identical parameters cannot imply "same request".

The remaining three can all work. Which one is right depends on the runtime, so the rest of this part goes through Temporal and LangGraph in turn.

### Temporal: the model's decision is in the history before the tool runs

Temporal's integration with the OpenAI Agents SDK shows one common shape for a Temporal agent. The agent loop, choosing tools and handing off, runs inside the **Workflow**: deterministic code whose progress is recorded in an event history. Model calls always run as **Activities**: ordinary code that may do I/O, retried by Temporal according to the retry policy. Tools that do I/O are also Activities, wrapped with `activity_as_tool()`.

The ordering that falls out of this design is what makes keys easy. The diagram traces one agent step.

```mermaid
flowchart LR
    L["Agent loop in the workflow"] -->|"schedule model call"| M["Model call activity"]
    M -->|"response with tool call id call_9Qx"| H["Event history"]
    H -->|"recorded response, replayed on restart"| L
    L -->|"schedule refund with call_9Qx and args"| T["Refund tool activity"]
    T -->|"refund with key derived from call_9Qx"| P["Payment API"]
    T -->|"tool result"| H
```

*The tool activity is only scheduled after the model's response is in the history, so every attempt of the tool sees the same tool-call ID.*

Follow the arrows. The workflow schedules the model call. When the model call completes, its response, including the tool-call ID `call_9Qx` and its arguments, is written to the event history. Only then does the workflow code continue and schedule the refund Activity, passing `call_9Qx` and the arguments as its input.

Now consider each failure:

- **The refund Activity times out and is retried.** Temporal re-runs the Activity with the same recorded input. The key is the same.
- **The worker running the workflow crashes and another worker replays it.** During replay, completed Activities are not executed again; the workflow takes their results from the event history. The model call returns the recorded `call_9Qx` response, so the workflow schedules the same refund with the same input.
- **The model call itself times out after the model answered.** The retry gets a new response with a new tool-call ID. That is harmless: no refund was scheduled from the lost response, because the workflow never saw it.

That last case is the important one. The decision's identity can change only while no side effect has been started from it. Once a side effect starts, the decision is already durable. That ordering closes path 4 from part 1 (the model re-plans after a restart) for every tool scheduled this way.

#### Choosing the key inside the Activity

Temporal's documentation recommends combining the Workflow Run ID and the Activity ID as an idempotency key: consistent across retry attempts, unique among Workflow Executions. In Python those come from `activity.info()`:

```python
from temporalio import activity

@activity.defn
async def issue_refund(order_id: int, amount: str, tool_call_id: str) -> dict:
    info = activity.info()
    # Documented default: constant across attempts of this activity, unique per run.
    run_key = f"{info.workflow_run_id}:{info.activity_id}"
    # Alternative that also survives a workflow reset: identity of the decision itself.
    decision_key = f"{info.workflow_id}:{tool_call_id}"
    activity.logger.info("attempt %s with key %s", info.attempt, decision_key)
    return await payments.refund(order_id, amount, idempotency_key=decision_key)
```

Both lines satisfy the two conditions in the common case. They differ at the edges, and the difference is worth working through, as this article' own analysis.

**Run ID + Activity ID** is unique as long as you stay inside one run. A new run gets a new run ID: a workflow retry, continue-as-new, or an operator resetting the workflow to an earlier point. Temporal's blog notes the first of these: the fallback does not survive a Workflow retry, because a retry starts a new run. Suppose an operator resets a workflow to just before the model call to recover from a bug. The new run re-executes the model call (a new decision) and then the refund. With run ID + Activity ID, the refund gets a new key, which is correct if the operator wants the refund re-done. It is a duplicate if the original refund had already succeeded.

**Workflow ID + tool-call ID** ties the key to the model's decision, not to the run. After a reset that replays an *existing* decision, the key matches. After a reset that re-runs the model, the tool-call ID is new and so is the key. Either way, the key changes exactly when the decision changes. The cost is depending on the model provider's tool-call IDs being unique within a workflow, which is true in practice but is the provider's property, not Temporal's.

**A business key** such as `refund:order-8812` is stronger still, and Temporal's blog recommends business identifiers where they exist. It also blocks a legitimate second refund on the same order until the provider forgets the key. Use it when the business rule really is "at most one of these per order".

> **What to remember:** In Temporal the model call is an Activity, so its output is in the event history before any tool runs. Any key built from that output, or from the run and Activity IDs, is stable by construction.

### LangGraph: stability depends on the durability mode

LangGraph's agent loop is usually two nodes: a model node that appends an assistant message containing tool calls, and a tools node that executes them. A conditional edge sends control back to the model node until no tool calls remain.

LangGraph writes checkpoints at super-step boundaries: after all nodes of one step have run and their updates have been applied. The model node runs in one super-step and the tools node in the next. So the tool-call IDs the tools node reads were produced in the previous super-step, and whether they are durable depends on whether that super-step's checkpoint was written before the tools node started.

That is exactly what the **durability mode** controls. LangGraph documents three:

- **`exit`** saves state only when the run exits: on success, on error, or at an interrupt. No intermediate checkpoints are written, so a crash mid-run cannot be resumed from the middle.
- **`async`** (the default on LangGraph's agent server) writes each checkpoint in the background while the next step runs. The documentation notes a small risk that a checkpoint is not written if the process crashes during execution.
- **`sync`** writes each checkpoint before the next step starts.

Here is the failure that `async` allows, traced with concrete values. This trace is this article' analysis of the documented semantics, not a reported incident.

```mermaid
sequenceDiagram
    participant G as Graph runner
    participant C as Checkpointer
    participant T as Tools node
    participant P as Payment API
    G->>C: save step 6 (model emitted call_abc), in background
    G->>T: start step 7 without waiting
    T->>P: refund 40.00, key thread-42:call_abc
    P-->>T: refund re_1
    Note over G,C: process crashes, step 6 save never lands
    G->>C: resume from step 5
    G->>G: model node re-runs, emits call_def
    G->>T: step 7 again
    T->>P: refund 40.00, key thread-42:call_def
```

*With background checkpointing the side effect can start before the decision it depends on is durable, so the resumed run makes a new decision with a new key.*

Walk through it:

1. In step 6 the model node emits an assistant message with tool call `call_abc`: refund 40.00 on order 8812.
2. Under `async`, the runner hands the step 6 checkpoint to the checkpointer and immediately starts step 7.
3. The tools node computes the key `thread-42:call_abc` and the payment API creates refund `re_1`.
4. The pod is evicted. The step 6 checkpoint write was still in flight and never landed in Postgres.
5. The run resumes from the last durable checkpoint, step 5. The model node runs again and, being a fresh model call, emits `call_def`.
6. The tools node computes `thread-42:call_def`, a key the payment API has never seen, and refund `re_2` is created.

The key derivation was reasonable. The durability mode made its input non-durable. Under `sync`, step 7 cannot begin until step 6's checkpoint is saved, so a crash during step 7 resumes from step 6 with `call_abc` intact, and the retry hits the same key. LangGraph's documentation makes the same recommendation for the related pattern of generating a key in its own node: it only survives a process crash if the checkpoint in between is durable, so use `sync` durability.

The code for a tools node that derives keys correctly is short. The correctness lives in the durability mode, not in the code.

```python
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig

def run_tools(state: dict, config: RunnableConfig) -> dict:
    thread_id = config["configurable"]["thread_id"]
    last = state["messages"][-1]              # assistant message from the previous super-step
    results = []
    for call in last.tool_calls:              # each call: {"name", "args", "id"}
        key = f"{thread_id}:{call['id']}"     # durable only if that super-step was checkpointed
        output = TOOLS[call["name"]](**call["args"], idempotency_key=key)
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
    return {"messages": results}

# Write each checkpoint before the next step starts, so call["id"] is durable
# before any tool runs.
graph.invoke(inputs, {"configurable": {"thread_id": "thread-42"}}, durability="sync")
```

> **What to remember:** In LangGraph the tool-call ID is durable only if the model node's checkpoint was written before the tools node started. `sync` guarantees that; `async` usually does; `exit` never does.

### Tasks and interrupts: two features that look like they solve this

Two LangGraph features are often mistaken for de-duplication. Each narrows the problem; neither removes it.

**Tasks.** A task wraps one operation inside a node. With a checkpointer, a completed task's result is stored, and when the node replays after a resume, completed tasks return their stored results instead of running again. LangGraph's documentation recommends wrapping side effects in tasks for exactly this reason.

The gap is the word "completed". A task's result is stored after the task returns. If the process dies while the task's HTTP call is in flight, or after the provider committed but before the task returned, the task has not completed, and it runs again on resume. That is part 1's window, moved inside the node. Tasks shrink the set of re-executions from "everything in the node" to "the one operation that was in flight". The in-flight one still needs a key.

**Interrupts.** A human-approval step usually looks like: the model proposes a refund, `interrupt()` pauses for approval, then the refund executes. The node restarts from its first line on resume, so the order of operations inside that node decides what repeats. LangGraph's guidance is to put side effects after the interrupt or in a separate node, and to re-read external state after a long interrupt before acting.

```mermaid
flowchart LR
    A["Model node proposes refund"] -->|"tool call saved in checkpoint"| B["Approval node calls interrupt"]
    B -->|"human approves, node re-runs from its start"| C["Refund node"]
    C -->|"re-read order state, then refund with saved key"| P["Payment API"]
```

*Splitting proposal, approval and execution into separate nodes means the only code that re-runs on resume is the approval node, which has no side effects.*

In the diagram, the decision is saved when the model node's step is checkpointed. The approval node contains nothing but the interrupt, so its replay on resume costs nothing. The refund node runs once approval is recorded, derives its key from the saved tool-call ID, and checks the order's current state first, because an hour may have passed and someone may already have refunded the order by hand.

### Running LangGraph on Temporal

In July 2026 Temporal published a LangGraph plugin, in public preview, that runs a LangGraph graph as a Temporal Workflow. Each node can execute as a Temporal Activity, and execution is checkpointed at every node. The announcement also argues that LangGraph's own checkpoints are durable data rather than durable execution, because a LangGraph run lives in a single process.

For keys, the consequence is this article' inference: running a node as an Activity moves the durability boundary from LangGraph's checkpointer to Temporal's event history. A model node's output is recorded when its Activity completes, before the tools node is scheduled, which gives the same ordering guarantee as the Temporal section above, without relying on a durability mode. The tool node's Activity is still executed at least once, though, and the announcement says nothing about idempotency. Keys are still needed; only the source of their stability changes.

> **What to remember:** Tasks shrink what re-runs but not the in-flight window. Interrupts re-run the node, so keep side effects out of the node that pauses. Hosting the graph on Temporal changes where decisions are saved, not whether tools need keys.

## Part 4: When keys are not enough: unknown outcomes, keyless APIs and MCP

The first three parts built a clean story: the runtime retries, a stable key travels with every retry, and the receiving service recognises the repeat. Each link in that story has a failure mode of its own. The outcome can stay unknown even with a key. Many APIs accept no key at all. Keys expire while retries continue. MCP has no field for one. The model can make a duplicate decision that no key can catch. This part takes each failure mode in turn, says what breaks, and gives the mechanism that covers it.

### Failure mode 1: the outcome stays unknown

A key prevents a blind duplicate. It does not tell you what happened. After a timeout, the tool holds a key and no answer. Part 1's three histories are all still possible: never arrived, committed with the reply lost, or still running.

Retrying with the same key collapses those histories correctly *if* the provider honours the key and still remembers it. When it does not, or when you cannot retry (because the effect is no longer wanted, or the provider is down), you have to find out what happened before deciding what to do next. LangGraph's fault-tolerance documentation states the rule plainly: treat missing local state as unknown, not as proof the effect did not happen, and query the provider for the operation's status before compensating or continuing.

Querying requires something to query by. This is where a design choice made at write time pays off at read time. The rest of this section is this article' analysis.

- **Attach your own reference to the external object.** Many APIs that create things accept a client reference or metadata field: an order number, a correlation ID, a description. Put the idempotency key there. After a timeout, search for an object carrying that reference.
- **Prefer APIs that let you choose the identifier.** A `PUT /tickets/{your-id}` is easier to reconcile than a `POST /tickets` that assigns an ID you never received.
- **Record "attempted" before calling.** Brandur's design commits the local phase before starting any foreign call. A reconciliation job can then find every operation that was attempted but never confirmed, instead of discovering them from customer complaints.

The diagram shows the decision a tool, or a reconciliation job, makes after a timeout.

```mermaid
flowchart TD
    T["Call timed out, outcome unknown"] -->|"look up by our reference"| Q["Query the provider"]
    Q -->|"object found"| F["Record it as done, return the real result"]
    Q -->|"not found, provider honours keys"| R["Retry with the same key"]
    Q -->|"not found, no key support"| W["Wait out the in-flight window, query again"]
    Q -->|"provider cannot be queried"| H["Park the step for a human"]
    W -->|"still not found"| R2["Retry once, accept small duplicate risk"]
```

*The query comes first in every branch; "retry" is only safe once you know the first attempt is not sitting in the provider, or the provider will recognise the repeat.*

Walk through the branches. The timeout leads to a lookup by your reference. If the object exists, the first attempt succeeded: record that and return the actual result, so the agent sees success. If it does not exist and the provider honours keys, retry with the same key; even if the first attempt is still in flight, the provider will match the two. If the provider has no key support, "not found" might mean "still processing", so wait longer than the provider's plausible processing time and query again before retrying. If the provider offers no way to query, no automated rule is safe, and the step should stop and ask a person.

The "wait, then query again" branch is a probabilistic defence, not a guarantee. It narrows the window in which a slow first attempt can still commit after you decided it failed. It cannot close it.

> **What to remember:** A timeout produces a question, not a failure. Answer it by querying with a reference you attached at write time, before retrying or compensating.

### Failure mode 2: the downstream API has no idempotency support

Plenty of real tools sit on APIs without keys: SMTP relays, legacy internal services, webhooks into third-party systems, shell commands in a sandbox. Brandur's write-up is blunt about this case: when the target API has no idempotency key, an indeterminate error such as a timeout has to be marked as failed, not retried, because a retry could duplicate the effect.

That gives three honest options, in order of preference.

#### Option A: make the effect naturally idempotent

Change the operation so repeating it is harmless. Instead of "create ticket", use "create or update the ticket whose external reference is `refund-8812`", if the system supports an upsert or a lookup by external reference. Instead of "append comment", write the comment with a marker and skip writing it if a comment with that marker exists. The second form is a check-then-act, so it still races under concurrency (part 2). It is acceptable when the tool server holds the in-progress claim from part 2's wrapper, so at most one attempt runs at a time.

#### Option B: at-most-once with a ledger and a human

Record the intent locally, call the API once, and never retry automatically after an ambiguous error. In Temporal terms that is maximum attempts of 1 on that Activity, which the documentation describes as at-most-once execution, including the possibility of zero executions. LangGraph's documentation suggests moving such effects out of retryable nodes, for example running them from an error handler after retries are exhausted, or from a separate worker that de-duplicates by task ID.

The price is that some operations will neither succeed nor fail cleanly, and someone has to look. For a "send the customer a refund confirmation email" tool, a rare missing email is usually far better than a rare duplicate.

#### Option C: the transactional outbox, for effects driven by your own data

When the side effect follows from a change in your own database ("order refunded, so notify the customer"), the **transactional outbox** pattern separates the decision from the delivery. In the same database transaction that records the business change, insert a row into an `outbox` table describing the message to send. A separate relay process reads unsent outbox rows, delivers them, and marks them sent.

The transaction makes the decision atomic: the refund record and the intent to notify either both exist or neither does. The relay is still at-least-once: if it crashes after delivering and before marking the row sent, it delivers again. So the receiver still needs to de-duplicate, by the outbox row's ID. The outbox does not remove the need for idempotency. It moves the duplicate risk from "the agent's tool call" to "one relay with one stable message ID", which is a much easier place to solve it.

```mermaid
sequenceDiagram
    participant A as Agent tool
    participant D as Orders database
    participant R as Outbox relay
    participant E as Email service
    A->>D: one transaction: mark refunded + outbox row 5521
    D-->>A: committed
    R->>D: read unsent outbox rows
    D-->>R: row 5521, notify customer 77
    R->>E: send with message id 5521
    E-->>R: accepted
    R->>D: mark row 5521 sent
```

*The agent's tool only writes to its own database, in one transaction; the network call that can duplicate happens in the relay, under a stable row ID.*

The agent's tool no longer touches the network. It performs one local transaction, which either commits or does not. Retrying the tool after a crash is safe when the transaction itself is guarded: for example, a unique constraint on `(order_id, 'refund_notification')` in the outbox makes the second insert fail harmlessly. Delivery happens later, in a process whose only job is delivery, carrying ID 5521 on every attempt.

Here is a minimal, runnable version using SQLite, to make the atomicity concrete.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
CREATE TABLE outbox (
    id INTEGER PRIMARY KEY,
    dedupe TEXT UNIQUE,          -- one notification per order and kind
    payload TEXT,
    sent INTEGER DEFAULT 0
);
INSERT INTO orders VALUES (8812, 'paid');
""")

def refund_tool(order_id: int) -> str:
    with db:  # one transaction: both writes commit together or not at all
        db.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order_id,))
        db.execute(
            "INSERT OR IGNORE INTO outbox (dedupe, payload) VALUES (?, ?)",
            (f"refund-notice:{order_id}", f"Your order {order_id} was refunded."),
        )
    return "refunded"

def relay(send) -> None:
    rows = db.execute("SELECT id, payload FROM outbox WHERE sent = 0").fetchall()
    for row_id, payload in rows:
        send(message_id=row_id, body=payload)  # receiver de-duplicates on message_id
        with db:
            db.execute("UPDATE outbox SET sent = 1 WHERE id = ?", (row_id,))

refund_tool(8812)
refund_tool(8812)  # a retried tool call: UPDATE is idempotent, INSERT OR IGNORE skips
relay(lambda message_id, body: print(message_id, body))  # prints once: 1 Your order 8812 ...
```

The two calls to `refund_tool` simulate a runtime retry. The `UPDATE` sets the same status twice, which is harmless. The second `INSERT OR IGNORE` hits the unique `dedupe` column and does nothing. The relay sends one message. If the relay crashed between `send` and the `UPDATE`, it would send row 1 again on restart, and the receiver's de-duplication on `message_id` would have to absorb it.

> **What to remember:** Without provider keys, choose between making the effect naturally idempotent, accepting at-most-once with a human in the loop, or moving delivery into an outbox with one stable message ID.

### Failure mode 3: retries outlive the key

Part 2 ended with the contract that a retry is only safe inside the provider's retention window. Durable runtimes are very good at retrying for a long time, which is how that contract gets broken.

Take Temporal's defaults: unlimited attempts, and a Schedule-To-Close timeout (the cap on the total time across all attempts) that defaults to infinity. Take Stripe's documented retention: keys are removed once they are at least 24 hours old, and the error-handling guide limits retries to the first 24 hours after the original request.

Now trace a plausible incident with those numbers. This is a constructed scenario, not a reported one.

- **Monday 10:00:00.** Attempt 1 of a refund Activity sends a refund with key `wf-7f3a:call_9Qx`. Stripe commits refund `re_1`. The response is lost when an egress proxy is restarted.
- **Monday 10:00:30.** The Start-To-Close timeout fires. Retries begin: 1 s, 2 s, 4 s and so on, reaching the 100-second maximum interval after about two minutes.
- **Monday 10:05 onward.** A bad firewall rule pushed in the same change now blocks all traffic from the worker pool to Stripe. Every attempt fails with a connection error. Each failure is retryable, and the policy has no limit, so Temporal keeps retrying every 100 seconds. Nobody notices, because the workflow shows as "running", not "failed".
- **Tuesday 10:20.** The firewall rule is fixed. The next attempt reaches Stripe with key `wf-7f3a:call_9Qx`. Stripe removed that key around 10:00 on Tuesday. The request is new. Refund `re_2` is created.

The key derivation was correct, the runtime behaved as documented, and the provider behaved as documented. The bug is in the gap between two documented numbers: an unbounded retry horizon against a bounded memory.

The fix is to bound the runtime's horizon below the provider's memory and make the end of the horizon a decision, not a silent continuation:

- Set the Activity's **Schedule-To-Close timeout** below the provider's retention, with margin: for a 24-hour key, something like 20 hours.
- When that timeout fires, do not start a fresh attempt. Route the workflow into the reconciliation path from failure mode 1: query the provider by reference, then decide.
- Alert on long-running retries well before the cap. A refund Activity still retrying after 30 minutes is already an incident.

The same arithmetic applies to your own key store. Part 2's wrapper kept results for 24 hours. Any caller allowed to retry for longer than that can slip past it.

> **What to remember:** A key protects only the retries that arrive while the provider still remembers it. Cap the runtime's total retry time below the shortest retention window in the chain, and end in reconciliation, not a retry.

### Failure mode 4: MCP has no place for the key

The Model Context Protocol (MCP) is a protocol for connecting agents to tool servers. Its `tools/call` request carries the tool name and arguments, and nothing in the tools section of the specification defines an idempotency key or a de-duplication rule for repeated calls. The request's JSON-RPC ID identifies one message, not one operation, and a retry gets a new ID.

What MCP does have is **tool annotations**, introduced in the 2025-03-26 revision. Two of them concern this article:

- `idempotentHint`: if true, calling the tool repeatedly with the same arguments has no additional effect. Defaults to false.
- `destructiveHint`: if true, the tool may perform destructive updates rather than only additive ones. Defaults to true.

These are descriptions, not mechanisms. The MCP blog's March 2026 post on annotations describes the client behaviour `idempotentHint` is meant to enable, "safe to retry on failure", and the specification requires clients to treat annotations as untrusted unless they come from a trusted server. A server that sets `idempotentHint: true` on a tool that sends email has not made the tool idempotent. It has told the client it may retry, which makes duplicates more likely, not less.

So where does the key go? The following design is this article' recommendation, not something MCP specifies.

1. **The host computes the key, not the model.** The key must come from durable runtime state (part 3). The model cannot produce it reliably, and a model-generated key changes whenever the model is re-run.
2. **The server declares a key parameter, and the host fills it.** The tool's input schema includes an `idempotency_key` field. The host removes that field from the schema it shows the model, and injects the value when it sends `tools/call`. The server treats a call without a key as a bug for any non-read-only tool.
3. **The server runs the part 2 wrapper.** Claim, fingerprint, stored outcome, downstream key. An MCP server is just another service that receives retries.
4. **Treat annotations as routing input, not as safety.** A host can use `readOnlyHint` and `idempotentHint` from servers it trusts to decide whether to retry automatically. It should never skip key injection because a server claims idempotency.

Temporal's OpenAI Agents integration adds a useful reminder. It runs each MCP operation as an Activity, so the call is retried and recorded like any other. But its documentation is explicit that Temporal's durability does not extend to MCP servers, which run independently of the workflow. The Activity wrapper gives you at-least-once delivery to the MCP server; what the server does with a repeat is up to the server.

> **What to remember:** MCP carries no idempotency key, and its annotations are untrusted hints. The host must derive the key from durable state and pass it as a host-filled argument; the server must enforce it.

### Failure mode 5: the model makes the same decision twice

The last failure mode is the one from part 1's path 5: no crash, no retry, just two distinct tool calls with the same intent. Every key scheme in this article gives them two different keys, because they are two different decisions.

Keys cannot fix this, because only the business can say whether the second refund is a duplicate or a second, intended refund. The defence is a **business invariant** checked inside the tool, close to the data. "An order can have at most one full refund." "A customer gets at most one apology credit per ticket." The tool reads current state before acting, and when the invariant would be violated it returns the existing result instead of creating a new one: "order 8812 already has refund re_1 for 40.00 EUR".

That tool result is part of the defence. Part 2 argued for returning an equivalent success, not a "duplicate" error, because the model reads the result and plans from it. A clear statement of the existing state lets the model continue correctly. An opaque error invites it to try another tool that reaches the same effect.

> **What to remember:** Repeated decisions need business invariants enforced inside the tool, and tool results that tell the model what already exists.

### Putting the layers together

The full defence for one side-effecting tool combines every part. The order of the checklist is the order a request meets them, from the model outward.

| Layer | Mechanism | Covers |
| --- | --- | --- |
| Agent runtime | Save the model's decision before any tool runs (Temporal history, LangGraph `sync`) | Model re-planning after a crash |
| Key derivation | Key from durable state: business key, run + step, or saved tool-call ID | Runtime retries and resumes |
| Tool server | Atomic claim, fingerprint, stored outcome, claim timeout | Concurrent and repeated calls |
| Tool logic | Business invariant checked against current state | Duplicate decisions by the model |
| Downstream call | Key passed to the provider, or outbox, or at-most-once | Takeovers after the tool server crashes |
| Time | Retry horizon capped below key retention, then reconcile | Retries that outlive memory |

Not every tool needs every layer. A read-only tool needs none. A tool that sets a field to a value needs little beyond ordering. A tool that moves money needs all of them.

## Trade-offs and limitations

Everything in this article assumes the side effect matters enough to pay for. That is not always true.

**Read-only tools need none of this.** A search, a database `SELECT`, a `kubectl get`: running them twice costs a little latency and changes nothing. Spending engineering time on de-duplicating them is waste. MCP's tool annotations even encode this distinction: `readOnlyHint` marks a tool that does not modify its environment.

**Naturally idempotent writes need very little.** "Set replicas to 3", "upsert the customer's email", "PUT this object". Repeating them converges to the same state. The remaining risk is ordering (a stale retry overwriting a newer value), which is a different problem from duplication.

**Some duplicates are cheap.** A duplicate Slack notification to an internal channel is mildly annoying. A duplicate refund, payout or production deployment is not. Rank tools by the cost of a duplicate and spend effort accordingly.

**At-most-once is sometimes the right answer.** If a duplicate is far worse than a missed action, and a human can retry by hand, configure the step with a single attempt. In Temporal that is maximum attempts of 1. You then need alerting on failures, because a failure is no longer self-healing.
**Storage and latency.** Every side-effecting call now costs at least two writes to the key store. That is negligible next to a payment API call, and noticeable for high-volume, cheap operations. Reserve the full mechanism for effects whose duplicates are costly.

**The key store is now critical.** If Redis is unavailable, the wrapper must either refuse to act (losing availability) or act without protection (losing safety). For money movement, refusing is usually right. Redis persistence settings matter too: a key store that loses its last second of writes on restart can forget a claim.

**Atomicity across two systems is still not free.** If the effect is a write to your own Postgres, store the key in the same transaction, as Brandur's design does, and the window from part 1 disappears for that write. If the effect is an external API, the key store and the external system are two systems again, and you depend on the provider honouring the key you passed downstream.

**Hashing parameters is not a substitute for a key.** The AWS article explicitly rejects deriving the token from a hash of the parameters, because two identical requests can be intentional (two identical instances, two identical refunds of a split order). A fingerprint detects misuse of a key; it does not replace the key.
**`sync` durability costs latency.** Every step now waits for a checkpoint write before continuing. For a Postgres checkpointer that is a round trip per super-step. On a 30-step agent run that adds up; on a run where one step issues refunds, it is the right price. Applying `sync` per run, only for graphs that contain side-effecting tools, keeps the cost where the risk is.

**Business keys can block legitimate actions.** A key of `refund:order-8812` stops a second, intended partial refund until the provider expires the key (24 hours at Stripe). If the business allows repeats, add a discriminator that is itself durable, such as the ID of the support ticket that triggered the refund.

**Tool-call IDs belong to the model provider.** Their uniqueness is a property of the provider's API, not of your runtime. If you switch providers, or use a local model server that numbers calls `call_0`, `call_1` per response, a key of `thread + tool-call ID` can collide across turns. Prefixing with something your runtime guarantees, such as the step number or Activity ID, removes that dependency.

**Nothing here helps against path 5.** A model that emits a second, distinct tool call for the same intent gets a second, distinct key. That needs a business-level check, covered in part 4.
**Reconciliation is product work, not plumbing.** "Query the provider by reference" assumes the provider has a query API and that you stored a reference. Many do not, and building the lookup is often the most expensive part. Budget for it per integration, starting with the tools whose duplicates cost money.

**At-most-once moves cost to people.** Every ambiguous failure becomes a task for a human. That is the right trade for rare, expensive effects. It does not scale to high-volume ones, where an outbox and receiver-side de-duplication are better.

**The outbox needs a database you control.** It only works when the triggering change is a write in your own transactional store. For effects that are purely "call this external API", it does not apply.

**Host-filled MCP arguments are a convention, not a standard.** Hosts and servers have to agree on the field name and behaviour. Until the specification addresses idempotency, interoperability across third-party MCP servers will be partial.

## Common misconceptions or mistakes

1. **Treating "durable" as "exactly-once".** Moving an agent onto Temporal or a LangGraph checkpointer and assuming tool calls can no longer repeat. Both systems document at-least-once execution for the code that performs side effects.

2. **Putting side effects before `interrupt()`.** In LangGraph the node restarts from its first line on resume, so anything above the interrupt runs again. Put the side effect after the interrupt, or in its own node.

3. **Treating a timeout as a failure.** Code that catches a timeout and marks the operation "failed" (or retries with a fresh request) assumes history 1 from the first section. Histories 2 and 3 are equally likely. A timeout means "unknown".

4. **Only guarding against runtime retries.** A team adds keys keyed on the tool-call ID, which covers paths 1–3, then is surprised by duplicates after a crash: path 4 produced a new tool-call ID.
1. **Returning an error to the loser of the claim as if it failed.** A caller that treats "in progress" as "failed" may give up, or may try a different path to achieve the same effect. The answer must mean "retry later".

2. **A claim timeout shorter than the operation.** A 30-second claim on an operation that sometimes takes 45 seconds lets a retry take over a live claim, and both calls reach the provider.

3. **Generating the key inside the wrapper.** A UUID generated per call is unique per attempt, which de-duplicates nothing. The key must come from the caller and be stable across its retries. Part 3 is about where it comes from.

4. **Assuming the downstream API dedupes because yours does.** The wrapper protects your service from duplicate calls. It does not stop the provider from executing twice after a takeover unless the provider receives and honours a key too.
1. **Generating the key in the same node or Activity that performs the effect.** The key is lost with the crash, and the retry generates a new one. LangGraph's documentation shows this exact failure.

2. **Running side-effecting graphs with `exit` or default `async` durability and assuming checkpoints protect tools.** Under `exit` there is nothing to resume from mid-run; under `async` the decision may not be durable when the tool starts.

3. **Using Workflow ID + Activity ID across continue-as-new.** Temporal's documented key adds the run ID to the Activity ID because the Activity ID alone is not described as unique across executions. If a new run after continue-as-new reuses an Activity ID from the previous run, two different decisions collide on one key (this article' inference). Use the run ID, the tool-call ID or a business key.

4. **Assuming `@task` makes a side effect exactly-once.** It stores the result after the task completes. A crash inside the task's call re-runs it.
1. **Trusting `idempotentHint` from a server you do not control.** The specification says to treat annotations from untrusted servers as untrusted. A wrong hint makes the client retry a tool that duplicates.

2. **Unlimited retries in front of a provider with a 24-hour key.** The default Temporal retry policy has no attempt limit and no total-time limit. Long outages turn into duplicates once the provider forgets the key.

3. **Treating "not found" right after a timeout as "never happened".** The first attempt can still be in flight. Without provider-side keys, wait out the processing window and query again before retrying.

4. **Answering a business-level duplicate with an error.** The model reads tool results. "Duplicate request" invites it to reach the same effect through another path; "refund re_1 already exists" lets it continue correctly.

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
- Stripe API reference, "Idempotent requests" (saved status code and body including 500s, parameter comparison, 24-hour removal, v2 behaviour, validation failures not saved): https://docs.stripe.com/api/idempotent_requests
- Stripe docs, "Low-level error handling" (409 when a request with the same key is still executing; retry with the same key and parameters): https://docs.stripe.com/error-low-level
- Brandur Leach, "Implementing Stripe-like Idempotency Keys in Postgres" (schema, unique index, `locked_at`, params mismatch 409, atomic phases, recovery points, downstream Stripe key, reaper): https://brandur.org/idempotency-keys
- Redis, "SET" command reference (NX, EX, reply values, lock pattern): https://redis.io/docs/latest/commands/set/
- Temporal, "OpenAI Agents SDK integration" (agent loop in the Workflow, model calls as Activities not repeated on replay, `activity_as_tool()`, MCP operations as Activities, MCP servers outside Temporal's durability): https://docs.temporal.io/develop/python/integrations/openai-agents
- Temporal blog, "LangGraph in production: Temporal's LangGraph Plugin adds Durable Execution" (July 2026, public preview, nodes as Activities, checkpoint per node, LangGraph checkpoints are durable data): https://temporal.io/blog/temporal-langgraph-plugin-durable-execution
- LangGraph docs, "Checkpointers: durability modes" (`exit`, `async`, `sync`): https://docs.langchain.com/oss/python/langgraph/checkpointers
- LangGraph docs, "Agent Server scaling" (`async` is the default durability mode): https://docs.langchain.com/langsmith/agent-server-scale
- Chris Richardson, "Pattern: Transactional outbox": https://microservices.io/patterns/data/transactional-outbox
- Model Context Protocol specification, "Tools" (2025-11-25; annotations untrusted unless from trusted servers; `tools/call` shape): https://modelcontextprotocol.io/specification/2025-11-25/server/tools
- Model Context Protocol specification, schema (ToolAnnotations fields and defaults): https://modelcontextprotocol.io/specification/2025-11-25/schema