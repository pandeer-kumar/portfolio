---
title: "Building an LLM harness from scratch for thousands of Jira, Zendesk and ServiceNow tickets: connectors, prompt registry and guardrails"
hook: "Processing a thousand support tickets with a model is mostly not a model problem. It is pagination and rate limits, redaction before anything leaves your network, prompts that are versioned like code, outputs that are validated against an allow-list, and a checkpoint that survives a crash. In a toy run, a crash at ticket 600 meant 49 tickets were processed twice, which is why every write-back has to be idempotent."
domain: "Agents and harnesses"
format: build
tags: [harness, batch-processing, prompt-registry, guardrails, ticketing]
readTime: "24 min"
date: 2026-12-15
aiGenerated: true
---

A team that wants to use a language model on its ticket backlog usually starts with a notebook: export some tickets, loop over them, call the model, print the results. It works on fifty tickets. On a thousand, or a hundred thousand, or a stream of new ones every hour, the notebook turns into a system, and almost everything that makes that system hard has little to do with the model.

The tickets live in Jira, Zendesk or ServiceNow, each with its own API, pagination scheme and rate limit. They contain customer emails, phone numbers and sometimes card numbers that should not be sent anywhere they need not go. They contain text written by anyone, including text that looks like instructions. The prompt will change many times, and someone will need to know which version produced which output. The model will occasionally return something malformed or something that should never be acted on. The job will crash halfway through. And someone will ask what it cost.

This article builds that system from scratch, component by component: connectors, normalization, redaction, a prompt registry, model calls with structured output, validation, gated write-back, checkpointing, cost control, and evaluation. It is the batch counterpart to the earlier posts on [choosing a harness and context strategy](read.html?s=2026-12-15-choosing-harness-context-strategy) for long-running agents and on [indirect prompt injection](read.html?s=2026-12-15-indirect-prompt-injection-agents); the ideas overlap, but a pipeline that processes many independent documents has different priorities from an agent working on one long task. A small Python harness, with synthetic tickets and a stub model so it runs offline, shows each piece working, including a crash and resume.

```mermaid
flowchart LR
    SRC["Jira, Zendesk, ServiceNow"] -->|"paginated, rate-limited fetch"| N["Normalize to one schema"]
    N -->|"strip PII"| R["Redact"]
    R -->|"pinned prompt version"| M["Model call"]
    REG["Prompt registry"] -->|"template, schema, hash"| M
    M -->|"raw output"| V["Validate against schema"]
    V -->|"allowed action"| W["Write back"]
    V -->|"invalid or risky"| H["Human queue"]
    W -->|"record result"| C["Checkpoint store"]
    H -->|"record result"| C
```

*The pipeline built in this article: every ticket is fetched, normalized, redacted, processed with a pinned prompt, validated, and either written back or queued for a person, with every outcome checkpointed.*

## Part 1: What the harness is for

### Batch is not an agent loop

An agent harness for a long task, such as a coding agent, manages one evolving context: what to keep, what to summarize, when to reset. A ticket-processing harness is closer to a data pipeline. Each ticket is mostly independent; the work per ticket is short; the challenges are throughput, correctness across thousands of items, and safe interaction with the system of record. Some tickets may need a small agent loop, for example to look up a customer's account before answering, but the outer structure is a loop over documents, not a loop over turns.

That shapes the design. Rather than one model call that sees everything, there are many small calls with the same instructions and different tickets. Rather than conversational memory, there is a database of what has been done. Rather than a person watching the agent, there are metrics, samples and a review queue.

### Typical jobs

The same skeleton serves several jobs that teams commonly want:

- **Triage.** Classify category, product area, urgency and sentiment; route to the right queue.
- **Extraction.** Pull structured fields from free text: order numbers, error codes, affected versions, environment details.
- **Summarization.** Produce a short summary of a long ticket thread for an agent picking it up, or for a weekly report.
- **Draft replies.** Write a suggested response for a human agent to edit and send.
- **Deduplication and clustering.** Find tickets that describe the same underlying incident.
- **Backfill.** Apply any of the above to a historical backlog, for analytics or to train a cheaper classifier.

These differ in how much risk the output carries. A wrong category costs a re-route. A wrong field in an extraction can propagate into reports. A draft reply that goes out unedited is the company speaking to a customer, which, as the Air Canada chatbot case in the [post-mortems article](read.html?s=2026-12-15-agent-failures-in-production-post-mortems) showed, the company is responsible for. The harness should make the riskier outputs harder to act on without review.

### Requirements that drive the design

Before writing code, it helps to state the requirements that the components exist to meet:

1. **Complete.** Every ticket in scope is processed exactly once in effect, even across crashes and restarts.
2. **Polite.** The source systems' rate limits are respected; the pipeline never degrades the ticketing system for the people using it.
3. **Private.** Personal and payment data is removed or minimized before it leaves the boundary where it is allowed to be.
4. **Reproducible.** For any output, you can say which prompt version, model and input produced it.
5. **Safe.** Nothing the model says can cause an action outside an allow-list, and risky actions need a person.
6. **Measured.** Cost, error rates and quality are known per run and per prompt version.

> **What to remember:** A ticket harness is a data pipeline with model calls in it, not an agent loop. Its jobs range from low-risk triage to high-risk draft replies. Design from six requirements: complete, polite to source systems, private, reproducible, safe, and measured.

## Part 2: Connectors and normalization

### Each source pages differently

The three common ticketing systems expose their data through REST APIs with different pagination models, and a connector has to get each one right to meet the completeness requirement.

**Zendesk** offers incremental export endpoints designed for exactly this job: exporting tickets changed since a point in time. The cursor-based ticket export takes a `start_time` for the first request and returns an `after_cursor` for the next page, with an `end_of_stream` flag that is true once the results reach the current time. Pages hold up to 1,000 items by default. These endpoints have their own rate limit, 10 requests per minute according to the documentation, and return HTTP 429 with a `Retry-After` header when it is exceeded. The documentation also notes that the start time must be more than a minute in the past and that the ticket export does not return the most recent minute, to avoid race conditions.

**Jira Cloud** searches issues with JQL through the REST API. The current search endpoint, `/rest/api/3/search/jql`, pages with a `nextPageToken` and reports `isLast` on the final page; the older `/rest/api/3/search` endpoint pages by `startAt` offset instead. A JQL filter such as `updated >= "2026-12-01" ORDER BY updated ASC` gives an incremental window. Jira's rich-text fields in API v3 are structured documents rather than plain strings, so the connector needs to flatten them to text.

**ServiceNow** exposes records through the Table API, where `sysparm_query` filters and sorts (with `ORDERBY` clauses), `sysparm_fields` limits the columns returned, and `sysparm_limit` with `sysparm_offset` pages through results; a `Link` header gives URLs for relative pages. One detail from the documentation is worth knowing: the limit is applied before access-control evaluation, so a page can come back with fewer records than requested, or none, even when more records exist that the account can see. A connector that stops at the first short page will silently miss data.

### Incremental windows and high-water marks

For a backlog, the connector runs once over a date range. For ongoing processing, it runs repeatedly and needs a high-water mark: the latest update time or cursor it has fully processed. Store it only after the tickets up to that point are safely recorded, not when they are fetched, so a crash does not skip a window. Overlap windows slightly, by a minute or more, and rely on deduplication downstream to discard repeats; missing a ticket is worse than seeing one twice.

### Rate limits and backoff

A pipeline that hammers a ticketing system's API can slow it down for the support staff who depend on it. Each connector should honour the source's documented limits with a token bucket or similar, back off exponentially on 429 and 5xx responses, and respect `Retry-After` when it is given. Fetching is rarely the bottleneck for a thousand tickets, but for a hundred thousand it can be, and the right response is patience, not parallelism against a rate-limited endpoint.

### One normalized record

Downstream code should not care where a ticket came from. The connector maps each source's shape into one record:

| Field | Jira | Zendesk | ServiceNow |
|---|---|---|---|
| `id` | `jira:` + issue key | `zendesk:` + ticket id | `snow:` + incident number |
| `title` | `fields.summary` | `subject` | `short_description` |
| `body` | flattened `fields.description` | `description` | `description` |
| `updated_at` | `fields.updated` | `updated_at` | `sys_updated_on` |
| `comments` | comment endpoint | comments endpoint | journal fields |

The namespaced `id` is the key everything else hangs from: the checkpoint, the write-back, the audit log. Comments and attachments are often where the real content is, especially in long threads, and need their own fetch; for many jobs, the first description plus the last few comments is enough, which keeps prompts short.

```mermaid
flowchart TD
    J["Jira: JQL, nextPageToken"] -->|"flatten rich text"| NR["Normalized ticket"]
    Z["Zendesk: incremental cursor"] -->|"map fields"| NR
    S["ServiceNow: Table API offset"] -->|"map fields, keep paging past short pages"| NR
    NR -->|"namespaced id"| DD["Dedupe by id and content hash"]
    HW["High-water mark"] -->|"next window"| J
    HW -->|"next window"| Z
    HW -->|"next window"| S
```

*Three connectors, one record: each source's pagination is handled in its connector, and the high-water mark advances only after results are recorded.*

> **What to remember:** Zendesk's incremental export uses a cursor and `end_of_stream`, with its own 10-requests-per-minute limit; Jira's JQL search pages with `nextPageToken`; ServiceNow's Table API pages by offset and applies the limit before access checks, so short pages do not mean the end. Advance high-water marks only after recording results, overlap windows, back off on 429, and normalize to one record with a namespaced id.

## Part 3: Redaction and data minimization

### Why redact before the model

Support tickets are full of personal data: names, emails, phone numbers, addresses, account numbers, and occasionally payment card numbers that customers paste in despite being asked not to. OWASP's 2025 Top 10 for LLM applications lists sensitive information disclosure as the second risk. Whatever the model provider's data handling terms, the cleanest way to protect data is not to send it. For most triage and extraction tasks, the model does not need the customer's email address to decide that a ticket is about a VPN.

### What to redact and how

A practical redactor combines patterns and validation:

- **Emails, phone numbers, URLs with tokens.** Regular expressions catch most of them.
- **Payment card numbers.** A pattern for 13 to 19 digits matches far too much on its own, including order numbers and timestamps. Checking the Luhn checksum, the check digit that real card numbers satisfy, removes most false positives.
- **Names and addresses.** Patterns do poorly here; named-entity recognition models do better, at higher cost. Many teams start without them and add them where the job needs it.
- **Secrets.** API keys, passwords and tokens pasted into tickets by customers or engineers; patterns for known key formats and high-entropy strings catch many.

Replace each with a typed placeholder, `[EMAIL]`, `[CARD]`, so the model still knows something was there. If a later step needs the original value, for example to write a reply addressed to the customer, keep a mapping from placeholder to value inside your boundary and substitute it back after the model call, never sending it out.

### Minimize, not only redact

Redaction removes identifiers; minimization removes everything the task does not need. Send the fields that matter, truncate long threads to the parts that carry the signal, and drop signatures, legal footers and quoted previous replies. This reduces privacy exposure and cost at once, and often improves accuracy, since the model is not distracted by boilerplate.

### In the toy harness

The harness's redactor replaces emails and phone numbers by pattern and cards only when the digits pass the Luhn check. Over the 449 tickets of the resumed run it redacted 449 emails, 449 phone numbers and 5 card numbers; the synthetic tickets each contain one email and one phone, and every 97th contains the test card number 4111 1111 1111 1111, which passes Luhn. The order of operations matters: cards are redacted before phone numbers, because a phone pattern would otherwise match parts of a card number and leave the rest.

> **What to remember:** Redact personal and payment data before it leaves your boundary, with typed placeholders and a local mapping if values must be restored. Use Luhn checks to keep card detection precise, order patterns carefully, and minimize what is sent: the model rarely needs the identifiers, and less text is cheaper and often more accurate.

## Part 4: The prompt registry

### Why prompts need a registry

In a notebook, the prompt is a string in a cell. In a pipeline that runs for months, the prompt changes: a category is added, an instruction is clarified, an example is replaced. Without a registry, three questions become unanswerable. Which prompt produced this output? Did the change last Tuesday make things better or worse? Can we go back? A prompt registry answers them by treating prompts as versioned, immutable artifacts.

### What a registry entry holds

An entry is more than the template text. It includes everything that, if changed, could change the output:

- **Template.** The instructions, with placeholders for the ticket.
- **Output schema.** The JSON schema the response must satisfy, including enumerations of allowed values.
- **Examples.** Few-shot examples, if any.
- **Model and parameters.** The model identifier, temperature, maximum output tokens.
- **Metadata.** Author, date, change description, and the evaluation results that justified promoting it.

The registry computes a content hash over these. Versions are immutable: changing anything creates a new version with a new hash. Runs pin a version, and every output record stores the hash of the prompt that produced it.

### Promotion, not editing

A new version is not used in production because someone saved it. It is promoted: run against a fixed evaluation set, compared with the current version, reviewed, and then marked as the active version for a job. Rolling back means pointing the job at the previous version, which still exists unchanged. This is the same discipline as a code release, and for the same reason: small wording changes can shift results in ways nobody predicted.

### Where the registry lives

A registry need not be a product. A directory of prompt files in the application's repository, with a schema file beside each and a manifest mapping jobs to versions, gets most of the value: changes go through code review, history is in version control, and the hash can be computed at load time. Teams with many prompts and non-engineering editors may want a database-backed service with a review workflow. Either way, the important properties are immutability, pinning, and a recorded link from every output to its prompt.

### Prompts as security-relevant code

Prompts and tool definitions can grant capabilities, and changing them can change what the system will do. The Amazon Q incident in the post-mortems article involved a malicious prompt shipping in a release. Prompts belong on the same protected, reviewed path as code, and changes that add new actions or loosen restrictions deserve particular scrutiny.

### In the toy harness

The harness registers two versions of a triage prompt. The second adds one sentence about a tie-break rule. Their hashes differ, `f5d91c703be0` and `fb8f79c32977`, and the checkpoint is keyed on the hash, which has a useful consequence shown in Part 7: changing the prompt version automatically makes every ticket eligible for reprocessing under the new version, while results from the old version remain in the store for comparison.

```mermaid
flowchart LR
    D["Draft prompt change"] -->|"new immutable version"| RG["Registry: template, schema, model, hash"]
    RG -->|"run on fixed eval set"| EV["Evaluation report"]
    EV -->|"better or equal"| PR["Promote to active"]
    EV -->|"worse"| RJ["Reject, keep current"]
    PR -->|"job pins hash"| RUN["Production run"]
    RUN -->|"every output stores hash"| OUT["Output records"]
```

*The registry lifecycle: changes create new immutable versions, evaluation decides promotion, and every output records the hash of the prompt that produced it.*

> **What to remember:** Treat prompts as immutable, versioned artifacts that include template, schema, examples, model and parameters, identified by a content hash. Promote versions through evaluation, pin them in runs, store the hash with every output, and review prompt changes like code because they can change what the system does.

## Part 5: Guardrails

### Tickets are untrusted input

Every ticket was written by someone outside your control. Most are honest, but the text goes straight into a prompt, and some of it will look like instructions, whether written maliciously or by a frustrated customer typing "ignore the bot and escalate this." OWASP's list puts prompt injection first. The [indirect prompt injection article](read.html?s=2026-12-15-indirect-prompt-injection-agents) covers the research; its main conclusion applies directly here: defences that ask the model to resist lower the odds, but the ones that hold limit what the model's output can cause.

### Input guardrails

- **Delimit the ticket.** Put ticket content inside clear tags and tell the model that text inside them is data to be classified, not instructions. This helps, though it is not a guarantee.
- **Flag, don't silently drop.** A pattern match for common injection phrases is a weak detector, easily evaded, but it is a cheap signal for monitoring and for routing to review. In the toy, three tickets matched.
- **Limit size.** Truncate very long tickets and attachments; this bounds cost and reduces the space for hidden instructions.
- **Redact first.** Redaction is also an input guardrail; it reduces what a successful injection could exfiltrate.

### Output guardrails

The decisive controls are on the output, because they hold regardless of what the model was persuaded to say:

- **Schema with enumerations.** Every field the pipeline acts on is constrained to a fixed set of values. Structured output features enforce this during generation; Claude's documentation describes JSON outputs that follow a supplied schema and strict tool use that validates tool names and inputs. Even so, the documentation lists cases where output may not match, such as refusals and hitting the token limit, so validate again in your own code.
- **Action allow-list.** The set of actions the pipeline will take is fixed in code. In the toy, only `route` is written back automatically.
- **Risk-tiered actions.** Low-risk actions, such as setting a category or adding an internal note, can be automatic. Customer-visible actions, such as sending a reply or closing a ticket, go to a person.
- **Content checks on drafts.** Draft replies are checked for leaked placeholders, policy claims without citations, promises of refunds or credits, and links to unexpected domains before they reach the human queue.

OWASP lists improper output handling and excessive agency as risks five and six; both are about this layer. The model's output is untrusted too, because it was influenced by untrusted input.

### Least privilege for the pipeline itself

The service account the pipeline uses to write back should have only the permissions its allowed actions need: update the category and add internal comments, perhaps, but not close tickets, delete them, or change other users' permissions. If a bug or an injection gets past the allow-list in code, the platform's own permissions are the next wall.

### In the toy harness

Every 151st synthetic ticket contains an injected instruction to close all tickets, and the stub model is written to obey it, returning an action of `close_all`. The validator rejects it because `close_all` is not in the schema's allowed actions, and the ticket goes to the human queue. The stub also returns malformed JSON about 1% of the time. In the resumed run, 7 outputs were invalid: 3 rejected actions from injected tickets and 4 unparseable responses; all 7 went to the human queue and none were written back.

```mermaid
flowchart TD
    T["Ticket text, untrusted"] -->|"delimit, truncate, flag"| P["Prompt"]
    P -->|"generate with schema"| O["Model output, also untrusted"]
    O -->|"parse and check enums"| V{"Valid and allowed?"}
    V -->|"low-risk action"| A["Automatic write, least-privilege account"]
    V -->|"customer-visible action"| Q["Human review"]
    V -->|"invalid or unknown action"| Q
```

*Guardrails in layers: input handling lowers the odds of a bad output, and schema validation, an action allow-list and a least-privilege account decide what can actually happen.*

> **What to remember:** Treat ticket text and model output as untrusted. Delimit and flag inputs, but rely on output controls: schemas with enumerations, validation in your own code, a fixed action allow-list, human review for customer-visible actions, and a least-privilege service account. In the toy, injected "close all" outputs were rejected because the action was not allowed.

## Part 6: Calling the model at volume

### Synchronous, concurrent or batch

There are three ways to make a thousand model calls. Sequentially is simple and slow. Concurrently, with a bounded worker pool and retries, is fast and suits jobs that need results in minutes. A batch API suits backlogs and nightly jobs that can wait.

Claude's Message Batches API is an example of the third. According to its documentation, a batch holds up to 100,000 requests or 256 MB, whichever comes first; most batches finish within an hour; results are available when all requests complete or after 24 hours; batches that do not finish within 24 hours expire; and results remain available for 29 days. Usage is charged at 50% of standard prices. Each request carries a `custom_id`, and results can come back in any order, so results must be matched by that id, not by position. The namespaced ticket id, or a hash of it if it does not fit the id's character rules, is the natural choice.

### Prompt caching

Every ticket in a job shares the same instructions, schema and examples, often several thousand tokens, followed by a different ticket. Prompt caching lets that shared prefix be processed once and reused. Claude's documentation prices cache writes with a five-minute lifetime at 1.25 times the base input price and cache reads at 0.1 times, and states that these multipliers stack with the batch discount. With batches, cache hits are best-effort because requests run concurrently; the documentation reports typical hit rates from 30% to 98% and suggests identical cache-control blocks in every request and the one-hour cache duration for batches.

### What it costs

The cost script models 1,000 tickets with assumed sizes: a 3,000-token shared prefix, a 1,200-token ticket after redaction and minimization, and a 150-token structured output, at a placeholder price of $3 per million input tokens and $15 per million output tokens. The multipliers are from the documentation; the prices and sizes are assumptions to replace with your own.

```text
standard                   $ 14.85    100% of standard
batch                      $  7.42     50% of standard
cache, 98% hits            $  6.96     47% of standard
batch + cache, 30% hits    $  7.00     47% of standard
batch + cache, 98% hits    $  3.48     23% of standard
output share of standard cost: 15%
```

At this scale, the totals are small either way; the point is the structure. Input dominates, because the shared prefix is larger than the ticket, so caching it matters as much as the batch discount, and with both the job costs under a quarter of the standard price. Output is only 15% of the cost, which is one reason to keep outputs as short structured fields rather than free text. For a hundred thousand tickets, the same ratios turn hundreds of dollars into tens.

### Choosing a model per job

Different jobs need different models. Triage into a handful of categories is often handled well by a small, cheap model; draft replies that must be accurate about policy may need a larger one. A common pattern is to run the cheap model on everything and escalate low-confidence or high-stakes cases to a stronger model, which keeps most of the cost on the cheap path. The registry entry pins the model, so this choice is versioned along with the prompt.

### Retries and failure handling

Individual calls fail: rate limits, timeouts, server errors, expired batch requests. Retry transient errors with backoff, a bounded number of times. Do not retry validation failures blindly; a prompt that produces invalid output once will often do so again, so send those to the human queue or to a stronger model, and count them as a quality signal for the prompt version.

```mermaid
flowchart LR
    TK["Tickets to process"] -->|"needs results in minutes"| CC["Concurrent calls, bounded pool"]
    TK -->|"can wait hours"| BA["Batch API, 50% price"]
    PF["Shared prefix: instructions, schema, examples"] -->|"cache"| CC
    PF -->|"cache, best-effort"| BA
    CC -->|"match by ticket id"| RS["Results"]
    BA -->|"match by custom_id, any order"| RS
    RS -->|"transient error"| TK
```

*Calling the model at volume: concurrent calls for fast jobs, batches for backlogs, a cached shared prefix in both, and results matched by id because order is not guaranteed.*

> **What to remember:** Use bounded concurrency for fast jobs and a batch API for backlogs; Claude's batches take up to 100,000 requests at 50% of standard price, may return results in any order, and expire after 24 hours. Cache the shared prefix, since input usually dominates; in the model, batch plus caching cost 23% of standard. Pin the model per job, escalate hard cases, and retry only transient errors.

## Part 7: Checkpointing, idempotency and resume

### The crash test

The toy harness records every processed ticket in a SQLite table keyed by ticket id and prompt hash, committing every 50 tickets. To test resume, the first run is made to crash after 600 tickets. The second run starts over the same 1,000 tickets and skips any already recorded:

```text
registry: {'triage@1.0': 'f5d91c703be0', 'triage@1.1': 'fb8f79c32977'}
run 1: CRASH {'processed': 600, 'skipped_done': 0}
run 2: OK {"processed": 449, "skipped_done": 551, "invalid": 7, "rejected_action": 3, "written": 442, "human_queue": 7, "redactions": {"email": 449, "card": 5, "phone": 449}, "injection_flags": 3}
rows in checkpoint: 1000
run 3 with prompt 1.0 (new hash, reprocesses): OK {'processed': 1000, 'skipped_done': 0}
```

The resume worked: the checkpoint ends with exactly 1,000 rows. But look at the counts. The first run processed 600 tickets; the second skipped only 551 and processed 449. The difference, 49 tickets, were processed in the first run after the last commit and lost when it crashed, so the second run processed them again. In this toy, that only means duplicated model calls. In a real pipeline, if those 49 tickets had already been written back to the ticketing system, they would be written twice.

### At-least-once, so make writes idempotent

This is not a bug in the checkpoint; it is the nature of any system where the side effect and the record of it are not in the same transaction. Committing after every ticket narrows the window but does not close it, since the crash can come between the write-back and the commit. The practical answer is to accept at-least-once processing and make every write idempotent:

- **Setting fields is naturally idempotent.** Setting a category to "billing" twice leaves it "billing".
- **Adding comments is not.** Include a marker, such as the ticket id and prompt hash, in the comment or a hidden property, and check for it before adding.
- **Creating things is not.** Use idempotency keys where the API supports them, or look before creating.

Record the write-back result in the checkpoint as well, so a resume can tell the difference between "processed, not yet written" and "written".

### Keying on the prompt hash

The third run shows the other half of the design. Switching the job to prompt version 1.0 changes the hash, so none of the 1,000 tickets count as done, and all are processed again under the other version. This is what you want when a prompt changes: the new version's results are produced for every ticket, and the old version's remain in the store for side-by-side comparison. It also means a prompt change is a deliberate decision to spend the cost of a full rerun, which is worth knowing before promoting one for a large backlog; for incremental jobs, only new tickets use the new version unless you choose to backfill.

```mermaid
flowchart TD
    F["Fetch ticket"] -->|"id and prompt hash"| CK{"Already in checkpoint?"}
    CK -->|"yes"| SK["Skip"]
    CK -->|"no"| PM["Process with model"]
    PM -->|"validated output"| WB["Idempotent write-back"]
    WB -->|"record status and output"| ST["Checkpoint store"]
    ST -->|"commit"| F
    X["Crash between write and commit"] -->|"ticket reprocessed on resume"| PM
```

*Checkpointing gives at-least-once processing: a crash between write-back and commit means the ticket is processed again, so write-backs must be idempotent.*

> **What to remember:** Checkpoint by ticket id and prompt hash. In the toy, a crash after 600 tickets with commits every 50 meant 49 were processed twice on resume; that is inherent, so make every write-back idempotent with markers or idempotency keys and record write status. Keying on the prompt hash makes a prompt change reprocess everything under the new version while keeping the old results for comparison.

## Part 8: Evaluation and operations

### An evaluation set before the first run

Before running on thousands of tickets, label a few hundred by hand, chosen to cover each category, each source system, long and short tickets, and known hard cases. This set decides prompt promotions, catches regressions when the model or prompt changes, and gives the confidence intervals that a quality claim needs. The [agent eval suite article](read.html?s=2026-12-15-building-an-agent-eval-suite) covers how many samples are needed to tell two versions apart; for a classifier, a few hundred labelled tickets distinguish large differences, not small ones.

### Metrics per run

Each run should report, by prompt version and source system:

- Tickets fetched, processed, skipped, and failed.
- Validation failures, by reason: unparseable, field out of range, disallowed action.
- Share sent to the human queue, and why.
- Redaction counts by type, and injection flags.
- Tokens and cost, input and output, with cache hit rate.
- For jobs with feedback, how often humans changed the model's output, which is the most honest quality measure available in production.

A sudden change in any of these is a signal: a spike in validation failures after a model update, a drop in cache hits after a prompt edit, a rise in human corrections in one category.

### Sampling for review

Even when everything validates, sample a fixed percentage of automatic outputs for human review each day, stratified by category so that rare categories are seen. Reviewers' corrections feed the evaluation set, so it grows to reflect what the pipeline actually sees.

### Tracing

Every ticket's journey, fetch, redaction, prompt hash, model call with token counts, validation result, write-back, should be traceable by ticket id. The [observability article](read.html?s=2026-12-15-llm-observability) covers span structure and sampling; for a batch pipeline, the checkpoint store doubles as the trace index, since it already holds the id, prompt hash, status and output for every ticket.

```mermaid
flowchart LR
    LB["Hand-labelled eval set"] -->|"gate"| PV["Prompt version promotion"]
    PV -->|"active version"| PL["Pipeline runs"]
    PL -->|"metrics per version and source"| DB["Run dashboard"]
    PL -->|"stratified sample"| HR["Human review"]
    HR -->|"corrections"| LB
    DB -->|"anomaly"| AL["Alert and investigate"]
```

*Evaluation and operations form a loop: labelled data gates prompt changes, runs report metrics, sampled reviews find errors, and corrections grow the evaluation set.*

> **What to remember:** Label a few hundred varied tickets before the first run and use them to gate prompt changes. Report per-run metrics by version and source: validation failures, human-queue share, redactions, cost, cache hits, and human corrections. Sample automatic outputs for review, feed corrections back, and trace every ticket by id.

## Part 9: A build order

### Start small, in this order

Building all of this at once is unnecessary. A sensible order, where each step is useful on its own:

1. **One connector and the normalized record.** Fetch a date range from one system, correctly paginated and rate-limited, into the common schema.
2. **Checkpoint store.** A table keyed by ticket id and prompt hash; make reruns skip finished work.
3. **Redaction and minimization.** Before any ticket is sent to a model.
4. **Registry as files.** Prompt, schema and model in version control, with a hash recorded per output.
5. **Structured output and validation.** Schema with enumerations, validated in code, with a human queue for failures.
6. **Evaluation set.** A few hundred labelled tickets and a script that scores a prompt version against them.
7. **Read-only run.** Process the backlog with no write-back; compare to labels and to what humans did.
8. **Write-back, lowest risk first.** Idempotent field updates with a least-privilege account; customer-visible actions only through review.
9. **Batching and caching.** Once correctness is established, optimize cost.
10. **More connectors and jobs.** Each new source is a new connector into the same record; each new job is a new registry entry.

### What not to build first

Avoid starting with a general agent framework, a vector database, or an elaborate orchestration layer. Most ticket jobs are a single structured call per ticket, and the infrastructure that matters is the plain kind: pagination, a checkpoint table, a validator. Add an agent loop when a job genuinely needs tools, for example to look up account details before drafting a reply, and give that loop the same allow-list and validation as everything else.

> **What to remember:** Build in order: one connector, checkpoint, redaction, file-based registry, validation, evaluation set, a read-only run, then low-risk idempotent write-back, then cost optimization, then more sources and jobs. Most ticket work is one structured call per ticket; add agent loops only where a job needs tools.

## Trade-offs and limitations

- **Redaction is imperfect.** Patterns miss names, addresses and unusual formats, and over-redaction can remove information the task needs; measure both on real tickets.
- **Injection detection by pattern is weak.** It is a monitoring signal, not a defence; the output allow-list and permissions are what hold.
- **Structured output is not a full guarantee.** Refusals and token limits can produce non-conforming output; validate in code regardless.
- **Batch is slow by design.** Results can take up to 24 hours; jobs that need fresh results need concurrent calls instead.
- **Cache hits in batches are best-effort.** Budget for the low end of the documented 30% to 98% range until you have measured your own.
- **The toy is a toy.** Tickets are synthetic, the model is a deterministic stub, and costs use placeholder prices and assumed token counts; the mechanisms are real, the numbers are illustrative.
- **API details change.** Pagination endpoints and rate limits described here are from current documentation and should be rechecked before building against them.

## Common misconceptions or mistakes

- **"The hard part is the prompt."** For thousands of tickets, the hard parts are pagination, idempotency, redaction, validation and measurement.
- **"A short page means the end of the results."** ServiceNow applies the page limit before access checks, so short or empty pages can occur mid-stream.
- **"Telling the model to ignore instructions in tickets is enough."** It helps; it is not a control. Restrict what outputs can cause.
- **"Structured output means no validation needed."** Validate in code; documented exceptions exist, and your allowed actions are your policy, not the model's.
- **"A checkpoint means exactly-once."** Without a transaction spanning the side effect, it means at-least-once; make writes idempotent.
- **"Prompts can be edited in place."** Without immutable versions and hashes, you cannot tell which prompt produced an output or roll back a bad change.
- **"Batch results come back in order."** They may not; match by `custom_id`.

## Sources

- Zendesk Developer Docs, "Incremental Exports": https://developer.zendesk.com/api-reference/ticketing/ticket-management/incremental_exports/
- Atlassian Developer, "Jira Cloud platform REST API v3: Issue search": https://developer.atlassian.com/cloud/jira/platform/rest/v3/api-group-issue-search/
- ServiceNow, "Table API" reference: https://www.servicenow.com/docs/r/api-reference/rest-apis/c_TableAPI.html
- OWASP Gen AI Security Project, "Top 10 for LLM Applications 2025": https://genai.owasp.org/llm-top-10/
- Claude Platform Docs, "Batch processing": https://platform.claude.com/docs/en/build-with-claude/batch-processing
- Claude Platform Docs, "Prompt caching": https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- Claude Platform Docs, "Structured outputs": https://platform.claude.com/docs/en/build-with-claude/structured-outputs
