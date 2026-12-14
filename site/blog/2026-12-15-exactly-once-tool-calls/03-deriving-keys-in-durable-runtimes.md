---
title: "Where the key comes from: Temporal and LangGraph"
series: "exactly-once-tool-calls"
order: 3
readTime: "13 min"
aiGenerated: true
---

Chapter 2 assumed the caller already had a good idempotency key. In an agent, that is the hard part. The key has to be identical on every re-execution of one decision, across retries, crashes and resumes, and different for every genuinely new decision. Get the first half wrong and retries duplicate effects. Get the second half wrong and two real refunds collapse into one. This chapter works out which identifiers in Temporal and LangGraph meet both conditions, and why the answer depends on *when* the model's decision was saved.

## The two conditions, stated precisely

Call one model output that leads to one side effect a **decision**. "Refund 40.00 EUR on order 8812" emitted at step 7 of conversation 42 is one decision. The same model emitting the same refund at step 15, after the customer asked again, is a second decision, even with identical arguments.

A key derivation is correct when:

1. **Stability.** Every execution of the same decision produces the same key. Executions include HTTP retries, runtime retries, a resumed run in a fresh process, and a replay after a deploy.
2. **Uniqueness.** Two different decisions never produce the same key, even when their arguments are identical, and even across runs of the same workflow.

Stability means the key must be computed only from data that was **durable before the side effect started**: data the runtime will hand back unchanged on every re-execution. LangGraph's fault-tolerance documentation states this rule directly: derive the key from state that is already durable, or persist it in a separate step that completes before the side effect.

Everything in this chapter follows from that one sentence. The question for each candidate identifier is: was this value saved before the tool ran, and will the runtime return the same value after a crash?

> **What to remember:** A key is only as stable as the most recently saved input it was computed from. If any part was produced after the last durable save, a crash can change it.

## Five candidate keys, judged against the two conditions

Here are the identifiers engineers usually reach for, judged against the two conditions. The judgements are this series' analysis, built on the runtime behaviour documented in the sources.

| Candidate | Stable across retries and resumes? | Unique per decision? | Verdict |
| --- | --- | --- | --- |
| Random UUID generated in the tool | No: each attempt draws a new one | Yes | De-duplicates nothing |
| Hash of the tool arguments | Yes, if the arguments are identical | No: two real refunds of 40.00 collide | AWS explicitly rejects this design |
| The model's tool-call ID | Only if the model's output was saved before the tool ran | Yes, in practice | Good, with a durability condition |
| Run ID + step ID from the runtime | Yes within one run | Yes within one run, not across a reset | Good, Temporal's documented default |
| Business key (order + action) | Yes | Only if the business allows one such action | Best when it exists |

The random UUID fails stability by construction. LangGraph's documentation traces the failure exactly: attempt 1 generates K1 and charges; the process dies before the node returns, so K1 is never saved; attempt 2 generates K2 and charges again.

The argument hash fails uniqueness. The AWS article rejects it with an example: two launches of identical EC2 instances may both be intended, so identical parameters cannot imply "same request".

The remaining three can all work. Which one is right depends on the runtime, so the rest of the chapter goes through Temporal and LangGraph in turn.

## Temporal: the model's decision is in the history before the tool runs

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

That last case is the important one. The decision's identity can change only while no side effect has been started from it. Once a side effect starts, the decision is already durable. That ordering closes path 4 from chapter 1 (the model re-plans after a restart) for every tool scheduled this way.

### Choosing the key inside the Activity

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

Both lines satisfy the two conditions in the common case. They differ at the edges, and the difference is worth working through, as this series' own analysis.

**Run ID + Activity ID** is unique as long as you stay inside one run. A new run gets a new run ID: a workflow retry, continue-as-new, or an operator resetting the workflow to an earlier point. Temporal's blog notes the first of these: the fallback does not survive a Workflow retry, because a retry starts a new run. Suppose an operator resets a workflow to just before the model call to recover from a bug. The new run re-executes the model call (a new decision) and then the refund. With run ID + Activity ID, the refund gets a new key, which is correct if the operator wants the refund re-done. It is a duplicate if the original refund had already succeeded.

**Workflow ID + tool-call ID** ties the key to the model's decision, not to the run. After a reset that replays an *existing* decision, the key matches. After a reset that re-runs the model, the tool-call ID is new and so is the key. Either way, the key changes exactly when the decision changes. The cost is depending on the model provider's tool-call IDs being unique within a workflow, which is true in practice but is the provider's property, not Temporal's.

**A business key** such as `refund:order-8812` is stronger still, and Temporal's blog recommends business identifiers where they exist. It also blocks a legitimate second refund on the same order until the provider forgets the key. Use it when the business rule really is "at most one of these per order".

> **What to remember:** In Temporal the model call is an Activity, so its output is in the event history before any tool runs. Any key built from that output, or from the run and Activity IDs, is stable by construction.

## LangGraph: stability depends on the durability mode

LangGraph's agent loop is usually two nodes: a model node that appends an assistant message containing tool calls, and a tools node that executes them. A conditional edge sends control back to the model node until no tool calls remain.

LangGraph writes checkpoints at super-step boundaries: after all nodes of one step have run and their updates have been applied. The model node runs in one super-step and the tools node in the next. So the tool-call IDs the tools node reads were produced in the previous super-step, and whether they are durable depends on whether that super-step's checkpoint was written before the tools node started.

That is exactly what the **durability mode** controls. LangGraph documents three:

- **`exit`** saves state only when the run exits: on success, on error, or at an interrupt. No intermediate checkpoints are written, so a crash mid-run cannot be resumed from the middle.
- **`async`** (the default on LangGraph's agent server) writes each checkpoint in the background while the next step runs. The documentation notes a small risk that a checkpoint is not written if the process crashes during execution.
- **`sync`** writes each checkpoint before the next step starts.

Here is the failure that `async` allows, traced with concrete values. This trace is this series' analysis of the documented semantics, not a reported incident.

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

## Tasks and interrupts: two features that look like they solve this

Two LangGraph features are often mistaken for de-duplication. Each narrows the problem; neither removes it.

**Tasks.** A task wraps one operation inside a node. With a checkpointer, a completed task's result is stored, and when the node replays after a resume, completed tasks return their stored results instead of running again. LangGraph's documentation recommends wrapping side effects in tasks for exactly this reason.

The gap is the word "completed". A task's result is stored after the task returns. If the process dies while the task's HTTP call is in flight, or after the provider committed but before the task returned, the task has not completed, and it runs again on resume. That is chapter 1's window, moved inside the node. Tasks shrink the set of re-executions from "everything in the node" to "the one operation that was in flight". The in-flight one still needs a key.

**Interrupts.** A human-approval step usually looks like: the model proposes a refund, `interrupt()` pauses for approval, then the refund executes. The node restarts from its first line on resume, so the order of operations inside that node decides what repeats. LangGraph's guidance is to put side effects after the interrupt or in a separate node, and to re-read external state after a long interrupt before acting.

```mermaid
flowchart LR
    A["Model node proposes refund"] -->|"tool call saved in checkpoint"| B["Approval node calls interrupt"]
    B -->|"human approves, node re-runs from its start"| C["Refund node"]
    C -->|"re-read order state, then refund with saved key"| P["Payment API"]
```

*Splitting proposal, approval and execution into separate nodes means the only code that re-runs on resume is the approval node, which has no side effects.*

In the diagram, the decision is saved when the model node's step is checkpointed. The approval node contains nothing but the interrupt, so its replay on resume costs nothing. The refund node runs once approval is recorded, derives its key from the saved tool-call ID, and checks the order's current state first, because an hour may have passed and someone may already have refunded the order by hand.

## Running LangGraph on Temporal

In July 2026 Temporal published a LangGraph plugin, in public preview, that runs a LangGraph graph as a Temporal Workflow. Each node can execute as a Temporal Activity, and execution is checkpointed at every node. The announcement also argues that LangGraph's own checkpoints are durable data rather than durable execution, because a LangGraph run lives in a single process.

For keys, the consequence is this series' inference: running a node as an Activity moves the durability boundary from LangGraph's checkpointer to Temporal's event history. A model node's output is recorded when its Activity completes, before the tools node is scheduled, which gives the same ordering guarantee as the Temporal section above, without relying on a durability mode. The tool node's Activity is still executed at least once, though, and the announcement says nothing about idempotency. Keys are still needed; only the source of their stability changes.

> **What to remember:** Tasks shrink what re-runs but not the in-flight window. Interrupts re-run the node, so keep side effects out of the node that pauses. Hosting the graph on Temporal changes where decisions are saved, not whether tools need keys.

## Trade-offs and limitations

**`sync` durability costs latency.** Every step now waits for a checkpoint write before continuing. For a Postgres checkpointer that is a round trip per super-step. On a 30-step agent run that adds up; on a run where one step issues refunds, it is the right price. Applying `sync` per run, only for graphs that contain side-effecting tools, keeps the cost where the risk is.

**Business keys can block legitimate actions.** A key of `refund:order-8812` stops a second, intended partial refund until the provider expires the key (24 hours at Stripe). If the business allows repeats, add a discriminator that is itself durable, such as the ID of the support ticket that triggered the refund.

**Tool-call IDs belong to the model provider.** Their uniqueness is a property of the provider's API, not of your runtime. If you switch providers, or use a local model server that numbers calls `call_0`, `call_1` per response, a key of `thread + tool-call ID` can collide across turns. Prefixing with something your runtime guarantees, such as the step number or Activity ID, removes that dependency.

**Nothing here helps against path 5.** A model that emits a second, distinct tool call for the same intent gets a second, distinct key. That needs a business-level check, covered in chapter 4.

## Common misconceptions or mistakes

1. **Generating the key in the same node or Activity that performs the effect.** The key is lost with the crash, and the retry generates a new one. LangGraph's documentation shows this exact failure.

2. **Running side-effecting graphs with `exit` or default `async` durability and assuming checkpoints protect tools.** Under `exit` there is nothing to resume from mid-run; under `async` the decision may not be durable when the tool starts.

3. **Using Workflow ID + Activity ID across continue-as-new.** Temporal's documented key adds the run ID to the Activity ID because the Activity ID alone is not described as unique across executions. If a new run after continue-as-new reuses an Activity ID from the previous run, two different decisions collide on one key (this series' inference). Use the run ID, the tool-call ID or a business key.

4. **Assuming `@task` makes a side effect exactly-once.** It stores the result after the task completes. A crash inside the task's call re-runs it.

## Sources

- Temporal, "OpenAI Agents SDK integration" (agent loop in the Workflow, model calls as Activities not repeated on replay, `activity_as_tool()`, MCP operations as Activities, MCP servers outside Temporal's durability): https://docs.temporal.io/develop/python/integrations/openai-agents
- Temporal, "Activity Definition" (Workflow Run ID + Activity ID as idempotency key; completed Activities not re-executed on replay): https://docs.temporal.io/activity-definition
- Temporal blog, "What is idempotency? And why it matters for durable systems" (run-ID fallback does not survive a Workflow retry; business identifiers; replay from history): https://temporal.io/blog/idempotency-and-durable-execution
- Temporal blog, "LangGraph in production: Temporal's LangGraph Plugin adds Durable Execution" (July 2026, public preview, nodes as Activities, checkpoint per node, LangGraph checkpoints are durable data): https://temporal.io/blog/temporal-langgraph-plugin-durable-execution
- LangGraph docs, "Fault tolerance" (derive keys from durable state, the K1/K2 failure, generated key in its own node needs `sync` durability, unknown outcomes): https://docs.langchain.com/oss/python/langgraph/fault-tolerance
- LangGraph docs, "Checkpointers: durability modes" (`exit`, `async`, `sync`): https://docs.langchain.com/oss/python/langgraph/checkpointers
- LangGraph docs, "Agent Server scaling" (`async` is the default durability mode): https://docs.langchain.com/langsmith/agent-server-scale
- LangGraph docs, "Graph API" (checkpoints at super-step boundaries, tasks restore completed results, choosing the unit of work): https://docs.langchain.com/oss/python/langgraph/graph-api
- LangGraph docs, "Interrupts" (node restarts on resume, side effects after the interrupt or in a separate node, re-read external state): https://docs.langchain.com/oss/python/langgraph/interrupts
- AWS Builders' Library, "Making retries safe with idempotent APIs" (why a hash of parameters is not a token): https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-apis/
- Stripe API reference, "Idempotent requests" (24-hour key removal): https://docs.stripe.com/api/idempotent_requests
