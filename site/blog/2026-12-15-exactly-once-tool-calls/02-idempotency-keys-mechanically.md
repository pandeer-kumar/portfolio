---
title: "Idempotency keys, mechanically"
series: "exactly-once-tool-calls"
order: 2
readTime: "13 min"
aiGenerated: true
---

Chapter 1 showed that a retry cannot tell "never happened" from "happened, reply lost", so the only safe retry is one the receiving side can recognise as a repeat. An idempotency key is the label that makes that recognition possible. This chapter explains what the receiving side must do with the label, step by step, because "just send an idempotency key" hides four separate mechanisms, and skipping any one of them leaves a duplicate path open.

## The simple version: remember what you have done

An **idempotency key** is a string the caller attaches to a request to say "this is the same operation as any other request carrying this string". The caller sends the same key on every retry of one logical operation, and a different key for a genuinely new operation.

The receiving side (call it the **service**, whether it is Stripe, an AWS API or a tool server you own) keeps a record per key. The simplest possible scheme is:

1. When a request arrives, look up its key.
2. If there is no record, run the operation, store the response under the key, and return it.
3. If there is a record, return the stored response without running anything.

With one caller and requests that never overlap, this is already enough. Retry 1 finds no record and charges the card. Retry 2 finds the record and returns the same "charged" response. The card is charged once, and the caller sees the same answer both times.

Stripe documents essentially this behaviour for its v1 API: it saves the status code and body of the first request made with a key, and later requests with that key get the saved response back. AWS describes the same idea with a different name: EC2's `ClientToken` is a caller-supplied unique request identifier, and a repeated token gets an equivalent response instead of a second instance.

Every complication in the rest of this chapter comes from relaxing one of the two assumptions above: that requests never overlap, and that the service never crashes mid-operation.

> **What to remember:** At its core, an idempotency key is a lookup: same key, same stored response, no second execution. The hard parts are concurrency, crashes, misuse and expiry.

## Complication 1: two requests with the same key at the same time

Requests overlap more often than intuition suggests. Chapter 1 showed one source: when a Temporal heartbeat timeout fires, the old attempt keeps running while the retry starts. An HTTP client with a short timeout produces the same overlap: it gives up after 2 seconds and resends while the first request is still being processed.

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

## Complication 2: the same key with different parameters

A key says "this is the same operation". What should the service do if the second request with the same key asks for something different, say a refund of 400.00 instead of 40.00?

Every serious implementation answers the same way: reject it. Stripe compares the incoming parameters with the original request and returns an error if they differ. AWS returns a validation error for a parameter mismatch between idempotent requests, on the reasoning that the customer most likely intended a different outcome. Brandur's implementation returns a 409 with a "params mismatch" message and calls this situation a bug in the client.

The alternatives are both worse. Returning the stored response would tell the caller "your 400.00 refund succeeded" when 40.00 was refunded. Executing the new request would make the key meaningless.

To detect the mismatch, the service stores a **fingerprint** of the request next to the key: a hash of a canonical form of the parameters. "Canonical" means two requests that mean the same thing produce the same bytes before hashing: keys sorted, no insignificant whitespace, numbers in one format. Without canonicalisation, `{"amount": 40, "order": 8812}` and `{"order": 8812, "amount": 40}` would look different.

This complication matters more for agents than for ordinary API clients, and that is this series' own analysis. A conventional client builds parameters with deterministic code, so a mismatch really is a bug. An agent's parameters come from a model call. If the key survives a restart but the model is called again (path 4 in chapter 1), the new parameters may differ slightly: an amount rounded differently, a reason string reworded. The mismatch error is then the system correctly telling you that a different decision is trying to reuse an old identity. Chapter 3 shows how to avoid putting the system in that position.

> **What to remember:** Store a fingerprint of the parameters with the key and reject any reuse with different parameters. For agents, a mismatch usually means the model was re-run, not that the client has a typo.

## Complication 3: the service crashes in the middle

Now relax the second assumption. The service claims the key, marks it "in progress", calls the payment provider, and crashes before writing "done".

The record now says "in progress" forever. Every retry gets a 409. The operation is stuck. There are two pieces to unsticking it.

**A lock timeout.** The "in progress" state must expire. Brandur's schema stores a `locked_at` timestamp and treats a lock older than a timeout as abandoned, so the next request can take it over. In Redis, the `EX` option on the claim gives the same effect: `SET key value NX EX 120` claims the key for 120 seconds. If the owner dies, the claim disappears by itself.

The timeout has to be longer than the slowest legitimate execution. If a refund can take 90 seconds under load and the claim lasts 60, a second request can take over a claim whose owner is still working. That reintroduces the concurrent duplicate from complication 1.

**A downstream key.** The takeover request will call the payment provider again. Whether that charges twice depends on whether the service passed its own idempotency key downstream. Brandur's implementation does: it calls Stripe with a key built from its own record ID, so a takeover after a crash reuses the Stripe key, and Stripe's de-duplication prevents the double charge.

This is a chain. Each hop that performs or forwards a side effect needs its own idempotency, keyed deterministically from the hop before it. A break anywhere in the chain is a duplicate path.

### Recovery points: when the operation has several steps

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

## Complication 4: what exactly to store and return

"Return the stored response" leaves two questions open: which responses are stored, and must the replay be byte-identical?

**Which responses.** Stripe's v1 behaviour is to save the result once endpoint execution has begun, including 500 errors. Requests that fail validation, or that conflict with a concurrent request, are not saved, because no endpoint started executing. The logic is sound. If execution began, its outcome may include a side effect, so the service must never run it a second time under the same key, even after an error. If validation failed, nothing happened, and a corrected retry is allowed to run. Stripe's newer v2 API documents a different choice: it retries failed or partially failed work to completion where possible and returns an updated response. That is a recovery-point design exposed to the client.

**Byte-identical or equivalent.** The AWS article argues for a "semantically equivalent" response rather than an identical one. Its example: the first `RunInstances` call returns an instance in state `pending`; a retry a minute later returns the same instance ID in state `running`. The caller learns the same fact ("your instance is i-0abc") with current details. AWS also rejects the tempting alternative of returning `ResourceAlreadyExists` on the retry. That error is truthful, but the caller cannot tell whether its own earlier request created the resource, so it creates a side effect from the client's point of view.

For a tool server in an agent system, this choice affects the model directly, and the following is this series' analysis. The stored response becomes the tool result the model reads. A response like "refund re_1 created" lets the model continue correctly. A response like "error: duplicate request" invites the model to try something else, possibly a different tool that achieves the same effect, which reopens path 5 from chapter 1.

> **What to remember:** Store the outcome of anything that started executing, errors included. Replay an equivalent success, not a "duplicate" error, so the caller (or model) learns what actually happened.

## Complication 5: how long to remember

Records cannot live forever. Stripe removes keys once they are at least 24 hours old, and after that a reused key is treated as new. Brandur's design runs a "reaper" that deletes old keys, suggesting a threshold of about 72 hours. AWS ties retention to the resource: for EC2 instances, the lifetime of the resource plus an interval.

Retention defines a hard contract with the caller: **a retry is only safe inside the retention window.** A retry that arrives after the record was deleted is a brand-new operation. Chapter 4 shows how a long-running workflow with unlimited retries can step outside that window without anyone noticing.

## Putting it together: a key-checking wrapper for a tool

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

One deliberate choice deserves a note. When `effect` raises, the wrapper releases the claim, allowing a retry to run the effect again. That is safe only because the key is also passed downstream: if the exception was a timeout after the provider committed, the provider's own de-duplication catches the retry. Against a provider without idempotency support, releasing on exception would be wrong. Chapter 4 covers that case.

> **What to remember:** A working key check is five things together: atomic claim, fingerprint check, expiring lock, stored outcome, and a key passed to every downstream hop.

## Trade-offs and limitations

**Storage and latency.** Every side-effecting call now costs at least two writes to the key store. That is negligible next to a payment API call, and noticeable for high-volume, cheap operations. Reserve the full mechanism for effects whose duplicates are costly.

**The key store is now critical.** If Redis is unavailable, the wrapper must either refuse to act (losing availability) or act without protection (losing safety). For money movement, refusing is usually right. Redis persistence settings matter too: a key store that loses its last second of writes on restart can forget a claim.

**Atomicity across two systems is still not free.** If the effect is a write to your own Postgres, store the key in the same transaction, as Brandur's design does, and the window from chapter 1 disappears for that write. If the effect is an external API, the key store and the external system are two systems again, and you depend on the provider honouring the key you passed downstream.

**Hashing parameters is not a substitute for a key.** The AWS article explicitly rejects deriving the token from a hash of the parameters, because two identical requests can be intentional (two identical instances, two identical refunds of a split order). A fingerprint detects misuse of a key; it does not replace the key.

## Common misconceptions or mistakes

1. **Returning an error to the loser of the claim as if it failed.** A caller that treats "in progress" as "failed" may give up, or may try a different path to achieve the same effect. The answer must mean "retry later".

2. **A claim timeout shorter than the operation.** A 30-second claim on an operation that sometimes takes 45 seconds lets a retry take over a live claim, and both calls reach the provider.

3. **Generating the key inside the wrapper.** A UUID generated per call is unique per attempt, which de-duplicates nothing. The key must come from the caller and be stable across its retries. Chapter 3 is about where it comes from.

4. **Assuming the downstream API dedupes because yours does.** The wrapper protects your service from duplicate calls. It does not stop the provider from executing twice after a takeover unless the provider receives and honours a key too.

## Sources

- Stripe API reference, "Idempotent requests" (saved status code and body including 500s, parameter comparison, 24-hour removal, v2 behaviour, validation failures not saved): https://docs.stripe.com/api/idempotent_requests
- Stripe docs, "Low-level error handling" (409 when a request with the same key is still executing; retry with the same key and parameters): https://docs.stripe.com/error-low-level
- Brandur Leach, "Implementing Stripe-like Idempotency Keys in Postgres" (schema, unique index, `locked_at`, params mismatch 409, atomic phases, recovery points, downstream Stripe key, reaper): https://brandur.org/idempotency-keys
- AWS Builders' Library, "Making retries safe with idempotent APIs" (ClientToken, semantically equivalent responses, parameter mismatch validation error, ResourceAlreadyExists argument, retention, ACID recording): https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-apis/
- Temporal blog, "What is idempotency? And why it matters for durable systems" (check-then-set race with `UserExists()` / `CreateUser()`): https://temporal.io/blog/idempotency-and-durable-execution
- Temporal, "Detecting Activity failures" (timed-out attempt keeps running alongside the retry): https://docs.temporal.io/encyclopedia/detecting-activity-failures
- Redis, "SET" command reference (NX, EX, reply values, lock pattern): https://redis.io/docs/latest/commands/set/
