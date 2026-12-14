---
title: "When keys are not enough: unknown outcomes, keyless APIs and MCP"
series: "exactly-once-tool-calls"
order: 4
readTime: "14 min"
aiGenerated: true
---

The first three chapters built a clean story: the runtime retries, a stable key travels with every retry, and the receiving service recognises the repeat. Each link in that story has a failure mode of its own. The outcome can stay unknown even with a key. Many APIs accept no key at all. Keys expire while retries continue. MCP has no field for one. The model can make a duplicate decision that no key can catch. This chapter takes each failure mode in turn, says what breaks, and gives the mechanism that covers it.

## Failure mode 1: the outcome stays unknown

A key prevents a blind duplicate. It does not tell you what happened. After a timeout, the tool holds a key and no answer. Chapter 1's three histories are all still possible: never arrived, committed with the reply lost, or still running.

Retrying with the same key collapses those histories correctly *if* the provider honours the key and still remembers it. When it does not, or when you cannot retry (because the effect is no longer wanted, or the provider is down), you have to find out what happened before deciding what to do next. LangGraph's fault-tolerance documentation states the rule plainly: treat missing local state as unknown, not as proof the effect did not happen, and query the provider for the operation's status before compensating or continuing.

Querying requires something to query by. This is where a design choice made at write time pays off at read time. The rest of this section is this series' analysis.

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

## Failure mode 2: the downstream API has no idempotency support

Plenty of real tools sit on APIs without keys: SMTP relays, legacy internal services, webhooks into third-party systems, shell commands in a sandbox. Brandur's write-up is blunt about this case: when the target API has no idempotency key, an indeterminate error such as a timeout has to be marked as failed, not retried, because a retry could duplicate the effect.

That gives three honest options, in order of preference.

### Option A: make the effect naturally idempotent

Change the operation so repeating it is harmless. Instead of "create ticket", use "create or update the ticket whose external reference is `refund-8812`", if the system supports an upsert or a lookup by external reference. Instead of "append comment", write the comment with a marker and skip writing it if a comment with that marker exists. The second form is a check-then-act, so it still races under concurrency (chapter 2). It is acceptable when the tool server holds the in-progress claim from chapter 2's wrapper, so at most one attempt runs at a time.

### Option B: at-most-once with a ledger and a human

Record the intent locally, call the API once, and never retry automatically after an ambiguous error. In Temporal terms that is maximum attempts of 1 on that Activity, which the documentation describes as at-most-once execution, including the possibility of zero executions. LangGraph's documentation suggests moving such effects out of retryable nodes, for example running them from an error handler after retries are exhausted, or from a separate worker that de-duplicates by task ID.

The price is that some operations will neither succeed nor fail cleanly, and someone has to look. For a "send the customer a refund confirmation email" tool, a rare missing email is usually far better than a rare duplicate.

### Option C: the transactional outbox, for effects driven by your own data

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

## Failure mode 3: retries outlive the key

Chapter 2 ended with the contract that a retry is only safe inside the provider's retention window. Durable runtimes are very good at retrying for a long time, which is how that contract gets broken.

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

The same arithmetic applies to your own key store. Chapter 2's wrapper kept results for 24 hours. Any caller allowed to retry for longer than that can slip past it.

> **What to remember:** A key protects only the retries that arrive while the provider still remembers it. Cap the runtime's total retry time below the shortest retention window in the chain, and end in reconciliation, not a retry.

## Failure mode 4: MCP has no place for the key

The Model Context Protocol (MCP) is a protocol for connecting agents to tool servers. Its `tools/call` request carries the tool name and arguments, and nothing in the tools section of the specification defines an idempotency key or a de-duplication rule for repeated calls. The request's JSON-RPC ID identifies one message, not one operation, and a retry gets a new ID.

What MCP does have is **tool annotations**, introduced in the 2025-03-26 revision. Two of them concern this series:

- `idempotentHint`: if true, calling the tool repeatedly with the same arguments has no additional effect. Defaults to false.
- `destructiveHint`: if true, the tool may perform destructive updates rather than only additive ones. Defaults to true.

These are descriptions, not mechanisms. The MCP blog's March 2026 post on annotations describes the client behaviour `idempotentHint` is meant to enable, "safe to retry on failure", and the specification requires clients to treat annotations as untrusted unless they come from a trusted server. A server that sets `idempotentHint: true` on a tool that sends email has not made the tool idempotent. It has told the client it may retry, which makes duplicates more likely, not less.

So where does the key go? The following design is this series' recommendation, not something MCP specifies.

1. **The host computes the key, not the model.** The key must come from durable runtime state (chapter 3). The model cannot produce it reliably, and a model-generated key changes whenever the model is re-run.
2. **The server declares a key parameter, and the host fills it.** The tool's input schema includes an `idempotency_key` field. The host removes that field from the schema it shows the model, and injects the value when it sends `tools/call`. The server treats a call without a key as a bug for any non-read-only tool.
3. **The server runs the chapter 2 wrapper.** Claim, fingerprint, stored outcome, downstream key. An MCP server is just another service that receives retries.
4. **Treat annotations as routing input, not as safety.** A host can use `readOnlyHint` and `idempotentHint` from servers it trusts to decide whether to retry automatically. It should never skip key injection because a server claims idempotency.

Temporal's OpenAI Agents integration adds a useful reminder. It runs each MCP operation as an Activity, so the call is retried and recorded like any other. But its documentation is explicit that Temporal's durability does not extend to MCP servers, which run independently of the workflow. The Activity wrapper gives you at-least-once delivery to the MCP server; what the server does with a repeat is up to the server.

> **What to remember:** MCP carries no idempotency key, and its annotations are untrusted hints. The host must derive the key from durable state and pass it as a host-filled argument; the server must enforce it.

## Failure mode 5: the model makes the same decision twice

The last failure mode is the one from chapter 1's path 5: no crash, no retry, just two distinct tool calls with the same intent. Every key scheme in this series gives them two different keys, because they are two different decisions.

Keys cannot fix this, because only the business can say whether the second refund is a duplicate or a second, intended refund. The defence is a **business invariant** checked inside the tool, close to the data. "An order can have at most one full refund." "A customer gets at most one apology credit per ticket." The tool reads current state before acting, and when the invariant would be violated it returns the existing result instead of creating a new one: "order 8812 already has refund re_1 for 40.00 EUR".

That tool result is part of the defence. Chapter 2 argued for returning an equivalent success, not a "duplicate" error, because the model reads the result and plans from it. A clear statement of the existing state lets the model continue correctly. An opaque error invites it to try another tool that reaches the same effect.

> **What to remember:** Repeated decisions need business invariants enforced inside the tool, and tool results that tell the model what already exists.

## Putting the layers together

The full defence for one side-effecting tool combines every chapter. The order of the checklist is the order a request meets them, from the model outward.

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

**Reconciliation is product work, not plumbing.** "Query the provider by reference" assumes the provider has a query API and that you stored a reference. Many do not, and building the lookup is often the most expensive part. Budget for it per integration, starting with the tools whose duplicates cost money.

**At-most-once moves cost to people.** Every ambiguous failure becomes a task for a human. That is the right trade for rare, expensive effects. It does not scale to high-volume ones, where an outbox and receiver-side de-duplication are better.

**The outbox needs a database you control.** It only works when the triggering change is a write in your own transactional store. For effects that are purely "call this external API", it does not apply.

**Host-filled MCP arguments are a convention, not a standard.** Hosts and servers have to agree on the field name and behaviour. Until the specification addresses idempotency, interoperability across third-party MCP servers will be partial.

## Common misconceptions or mistakes

1. **Trusting `idempotentHint` from a server you do not control.** The specification says to treat annotations from untrusted servers as untrusted. A wrong hint makes the client retry a tool that duplicates.

2. **Unlimited retries in front of a provider with a 24-hour key.** The default Temporal retry policy has no attempt limit and no total-time limit. Long outages turn into duplicates once the provider forgets the key.

3. **Treating "not found" right after a timeout as "never happened".** The first attempt can still be in flight. Without provider-side keys, wait out the processing window and query again before retrying.

4. **Answering a business-level duplicate with an error.** The model reads tool results. "Duplicate request" invites it to reach the same effect through another path; "refund re_1 already exists" lets it continue correctly.

## Sources

- LangGraph docs, "Fault tolerance" (treat a missing acknowledgement as unknown, query the provider, move non-idempotent effects out of retryable nodes): https://docs.langchain.com/oss/python/langgraph/fault-tolerance
- Brandur Leach, "Implementing Stripe-like Idempotency Keys in Postgres" (commit local phases before foreign calls; indeterminate errors against keyless APIs marked failed): https://brandur.org/idempotency-keys
- Temporal blog, "What is idempotency? And why it matters for durable systems" (maximum attempts of 1 gives at-most-once): https://temporal.io/blog/idempotency-and-durable-execution
- Temporal, "Retry Policies" (unlimited attempts by default, 100 s maximum interval): https://docs.temporal.io/encyclopedia/retry-policies
- Temporal, "Detecting Activity failures" (Schedule-To-Close and Start-To-Close definitions and defaults): https://docs.temporal.io/encyclopedia/detecting-activity-failures
- Temporal, "OpenAI Agents SDK integration" (MCP operations as Activities; durability does not extend to MCP servers): https://docs.temporal.io/develop/python/integrations/openai-agents
- Stripe API reference, "Idempotent requests" (keys removed after at least 24 hours): https://docs.stripe.com/api/idempotent_requests
- Stripe docs, "Low-level error handling" (retries limited to the first 24 hours): https://docs.stripe.com/error-low-level
- Chris Richardson, "Pattern: Transactional outbox": https://microservices.io/patterns/data/transactional-outbox
- Model Context Protocol specification, "Tools" (2025-11-25; annotations untrusted unless from trusted servers; `tools/call` shape): https://modelcontextprotocol.io/specification/2025-11-25/server/tools
- Model Context Protocol specification, schema (ToolAnnotations fields and defaults): https://modelcontextprotocol.io/specification/2025-11-25/schema
- Model Context Protocol blog, "Tool Annotations as Risk Vocabulary: What Hints Can and Can't Do" (March 2026; introduced in 2025-03-26; `idempotentHint` as safe-to-retry): https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/
