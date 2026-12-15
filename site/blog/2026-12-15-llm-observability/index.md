---
title: "LLM observability: what to trace in an agent run, sampling strategies, and cost attribution per request"
hook: "An agent run is a tree of model calls and tool calls whose cost is driven less by what the user asked than by what the tools returned. Tracing it well means recording the right spans and attributes, sampling so that the failures and expensive runs are always kept, and attributing spend to the tenant, feature and tool that caused it."
domain: "AI infrastructure"
format: deep-dive
tags: [observability, tracing, opentelemetry, agents, cost]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

A web request that misbehaves usually leaves a clear trail: a slow database query, an exception, a timeout on a downstream service. An agent run that misbehaves often does not. It may have made twelve model calls and eleven tool calls, all of which returned successfully, and still produced a wrong answer, taken a harmful action, or cost fifty times the median. Finding out why requires seeing the whole run: what each model call was given, what it decided, which tools it called with which arguments, what they returned, and how all of that accumulated in the context that the next call read.

That is a tracing problem, and the tools of distributed tracing, spans arranged in a tree, attributes on each span, context propagated between services, fit it well. OpenTelemetry now has semantic conventions for generative AI that define standard span types and attribute names for model calls, agent invocations and tool executions. What the conventions do not decide is what to record about content, which traces to keep when volume is high, and how to turn token counts into an answer to the question finance will ask: who and what is this spend for?

This article covers the three: what to trace in an agent run, with the OpenTelemetry GenAI conventions as a vocabulary; how to sample, comparing head and tail sampling on simulated traces; and how to attribute cost per request, per tenant and per tool, including the cost that tool results cause by staying in the context of every later call.

```mermaid
flowchart TD
    R["invoke_agent support-bot"] -->|"child"| C1["chat model: plan"]
    R -->|"child"| T1["execute_tool search_docs"]
    R -->|"child"| C2["chat model: read results"]
    R -->|"child"| T2["execute_tool run_sql"]
    R -->|"child"| C3["chat model: answer"]
    T1 -->|"result enters context"| C2
    T2 -->|"result enters context"| C3
```

*An agent run as a trace: a root agent span with alternating model-call and tool spans, where each tool result becomes input to every later model call.*

## Part 1: What to trace

### The span tree

The natural unit is one trace per agent run, with a root span covering the whole run and a child span for each operation inside it. The OpenTelemetry GenAI conventions, which have moved to their own repository and are still marked as in development, define the main span types:

- **Agent invocation.** An `invoke_agent` span covers one run of an agent, named `invoke_agent {agent name}` where the name is available. It can carry the agent's name and a conversation identifier that groups runs belonging to the same session or thread.
- **Model call.** An inference span covers one call to a model, named `{operation} {model}`, such as `chat model-x`. It records the requested and responded model, request parameters, the finish reasons, and token usage: input tokens, output tokens, and, where the provider reports them, input tokens served from a provider-managed cache.
- **Tool execution.** An `execute_tool` span covers one tool call, named `execute_tool {tool name}`, with the tool's name and type. The conventions also cover agents called as tools, agent skills and command execution, and MCP tool calls can be traced by MCP instrumentation.

Using these names matters less for their own sake than for compatibility: tracing backends and dashboards that understand the conventions can display token usage, model names and tool calls without custom configuration, and traces from different frameworks can be compared.

### Attributes that answer real questions

A span is only as useful as the questions its attributes can answer. For an agent run, the useful ones fall into a few groups.

- **Identity.** Request or run ID, conversation ID, user or tenant ID (or a pseudonymous key for it), feature or product surface, agent name and version, prompt template version. These let you slice by who and what.
- **Model.** Requested model, model actually used (they can differ with routing or aliases), temperature and other parameters, finish reasons. A finish reason of `length` on a call that should have finished naturally is a frequent, silent cause of bad answers.
- **Usage.** Input, output and cached input tokens per call. These are the basis of cost attribution and of context-growth analysis.
- **Tools.** Tool name, success or error, latency, and the size of the result in tokens. Result size is easy to overlook and, as Part 4 shows, drives much of the cost.
- **Outcome.** Whether the run succeeded by whatever check is available: a grader score, a user rating, an escalation, a retry by the user. Without an outcome, traces show what happened but not whether it was right.

### Content: the hard part

The most useful thing to record for debugging is the content itself: the messages sent to the model, the system instructions, the tool arguments and the tool results. It is also the most sensitive. The GenAI conventions make the attributes for input messages, system instructions, tool call arguments and tool call results opt-in, and warn that message attributes are likely to contain sensitive information including user and personal data. They allow instrumentations to filter or truncate messages.

A workable policy separates metadata from content. Record metadata, the span tree, models, token counts, tool names, latencies, errors and outcomes, for every sampled trace. Record content only where it is permitted and needed: in development and staging; for traces selected for debugging, such as failures; with redaction of identifiers and secrets before export; with shorter retention than metadata; and with access restricted to people who need it. Tool arguments deserve particular care, because they are where an agent puts the data it acts on, including anything it read from files or other systems.

```mermaid
flowchart LR
    S["Span data"] -->|"always"| M["Metadata: models, tokens, tools, latency, errors"]
    S -->|"opt-in, where permitted"| C["Content: messages, tool arguments, results"]
    C -->|"redact identifiers and secrets"| R["Redacted content"]
    R -->|"short retention, restricted access"| ST["Debug store"]
    M -->|"long retention"| A["Analytics and cost store"]
```

*Separate metadata, recorded for every sampled trace, from content, captured only where permitted, redacted and kept briefly.*

> **What to remember:** Trace each agent run as a tree: an `invoke_agent` root, `{operation} {model}` spans for model calls with token usage, and `execute_tool {name}` spans for tools, following the OpenTelemetry GenAI conventions. Record identity, model, usage, tool and outcome attributes everywhere; capture message and tool content only where permitted, redacted and with short retention, since the conventions make it opt-in for good reason.

## Part 2: Context propagation and what agents add

### Crossing service boundaries

Agents rarely run in one process. A model call goes to a provider's API or an inference service; a tool may call a database, an internal API or a separate MCP server; a sub-agent may run elsewhere. Distributed tracing links these with context propagation: the trace and parent span IDs travel with each request, in HTTP headers for example, so the receiving service's spans join the same trace. Where a tool is an internal service, propagating context into it lets you see why a tool call was slow, not only that it was.

For tools that cannot propagate context, such as third-party APIs, the `execute_tool` span on the agent's side still records the call's latency, outcome and result size. For model providers, the inference span records what the provider reports: tokens, model, finish reason, and a response ID that can be quoted in a support request.

### Long and asynchronous runs

Agent runs can last minutes or hours, pause for human approval, or resume after a failure. A single trace with a root span open for hours is awkward for most tracing systems, which expect spans to end quickly and may drop or truncate long ones. Two patterns help. Split long runs into one trace per resumable segment and link them by a run ID or OpenTelemetry span links. And record checkpoints as events or short spans, so that progress is visible before the run finishes.

### Streaming and time to first token

Most user-facing model calls stream their output, and for those the total duration of the call is not the latency the user feels. What matters is the time until the first token arrives and the rate after that. Recording the time to first token on each streaming call, as an event or attribute, separates slow starts, usually caused by long prompts, queueing or cold caches, from slow generation. The GenAI metrics conventions include a server-side time-to-first-token metric for this reason. For agents, the user-facing first token often comes only from the final model call, after several tool steps, so the run-level latency to the first visible output is worth recording on the root span as well.

### Multi-agent systems

When agents call other agents, the conventions treat a called agent like a tool, with its own invocation span nested under the caller's tool span, or linked when it runs remotely. The practical goal is that a single view shows the whole tree of work done for one user request, across agents, with token usage rolled up from leaves to root, so that the cost and latency of a sub-agent appear as part of the request that caused them.

> **What to remember:** Propagate trace context into internal tools and sub-agents so their spans join the run's trace; for external tools, the agent-side `execute_tool` span still records latency, outcome and result size. Split very long runs into linked segments, and roll token usage up the tree so sub-agents' costs land on the request that caused them.

## Part 3: Sampling

### Why sample

Agent traces are large. A run with twenty model calls and twenty tool calls produces forty spans with many attributes each, and with content captured, megabytes. At thousands of runs per minute, keeping everything is expensive to store and slow to query, so most systems keep a fraction. The question is which fraction.

### Head sampling

Head sampling decides at the start of a trace whether to keep it, typically by hashing the trace ID against a target rate. The OpenTelemetry sampling documentation describes its strengths: it is simple, it keeps whole traces with no missing spans, and the decision can be made consistently across services from the trace ID alone. Its weakness is that the decision is made before anything interesting has happened. A 5% head sample keeps 5% of failures and 5% of the most expensive runs, which for rare events can mean too few to study.

### Tail sampling

Tail sampling decides after the trace is complete, or nearly so, using what happened in it. The same documentation gives examples: always keep traces containing an error, sample by overall latency, or sample by attributes of spans in the trace. For agents, useful rules are: keep every run that errored, was escalated or was rated poorly by a user; keep the slowest and most expensive runs, say the top 1% by latency and by cost; keep runs that hit unusual conditions, such as a finish reason of `length`, a tool timeout, or more than a set number of steps; and keep a small random baseline of everything else, so that normal behaviour is represented.

The documentation is equally clear about the costs. Tail sampling is harder to implement and operate: the components that implement it must be stateful and buffer large amounts of data until traces complete, can require dozens or hundreds of nodes at high volume, and may have to fall back to simpler sampling if they cannot keep up. The OpenTelemetry Collector provides both a probabilistic sampling processor and a tail sampling processor.

### Head versus tail on simulated traces

The script generates 20,000 simulated agent runs, with a lognormal number of steps, tool calls that occasionally fail, and token counts that grow as tool results accumulate in context. All parameters are assumptions. It then compares a 5% head sample with tail rules that keep every errored run, the slowest 1% and the most expensive 1%, plus a 5% random baseline:

```text
head 5%          keeps  1031 runs (5.2%); error runs kept 55/1082; top-1% cost runs kept 15/201

tail rules + 5%  keeps  2207 runs (11.0%); error runs kept 1082/1082; top-1% cost runs kept 201/201
```

Head sampling keeps 55 of 1,082 errored runs and 15 of the 201 most expensive. Tail sampling keeps all of both, for about twice the storage. For debugging and cost investigation, which are the main uses of agent traces, that is a good trade. Because tail sampling's rules bias which traces are kept, any statistics computed from the kept traces, such as average cost or error rate, must use the baseline sample or weight each trace by its inverse sampling probability.

### Sampling content separately

Metadata and content need not share a sampling rate. A common arrangement keeps span metadata for every trace the tail sampler keeps, but attaches captured content only to a subset: failures and flagged runs in full, and a small fraction of the baseline. Content is the bulk of trace storage and the sensitive part, so sampling it more aggressively cuts both cost and exposure, while the metadata still shows the shape of every kept run. When a problem needs content that was not captured, the fix is usually to raise content sampling for the affected agent version or tenant for a short period, not to capture everything permanently.

### Metrics are not sampled

Sampling applies to traces. Aggregate metrics, such as request counts, token totals per model and tenant, latency histograms and error rates, should be computed from every run, before sampling, and exported as metrics. The GenAI conventions define metrics for token usage and operation duration for this purpose. Cost attribution in particular must use complete data: billing on a 5% sample scaled up will be wrong for small tenants and rare features.

```mermaid
flowchart LR
    RUN["Every agent run"] -->|"all runs"| MET["Metrics: tokens, cost, latency, errors"]
    RUN -->|"decide at start"| HEAD["Head sample: fixed rate"]
    RUN -->|"buffer until complete"| TAIL["Tail sampler"]
    TAIL -->|"error, slow, expensive, flagged"| KEEP["Always keep"]
    TAIL -->|"everything else"| BASE["Small random baseline"]
    HEAD -->|"misses rare events"| STORE["Trace store"]
    KEEP -->|"debugging"| STORE
    BASE -->|"unbiased statistics"| STORE
```

*Compute metrics from every run; for traces, tail rules keep the rare runs that matter, and a random baseline keeps statistics honest.*

> **What to remember:** Head sampling is simple and keeps whole traces, but at 5% it kept only 55 of 1,082 failed runs in the simulation; tail rules plus a 5% baseline kept all failures and all of the most expensive runs for about twice the storage. Tail sampling needs stateful infrastructure. Compute metrics and cost from every run, never from sampled traces.

## Part 4: Cost attribution

### From tokens to dollars

Each model-call span records input, cached input and output tokens. Multiplying by the provider's prices for that model gives the cost of the call; summing over a run gives the cost of the run. Prices differ between input and output tokens and between cached and uncached input, and they change, so the price table should be versioned and applied at export or query time rather than baked into spans. Self-hosted models need a different basis, such as GPU-seconds per call, but the attribution logic is the same.

The simulation uses assumed prices of $3 per million input tokens, $0.30 per million cached input tokens and $15 per million output tokens, and assumes each call can reuse the previous call's prompt from cache.

### Distribution of spend

```text
20000 agent runs, total $2,771.30; median run $0.0991, p99 $0.698
top 1% of runs = 7% of spend; top 10% = 33%
```

The 99th-percentile run costs about seven times the median, and the most expensive 10% of runs account for a third of all spend. In real deployments the tail is often heavier, because a few runs loop, read very large files or call tools that return huge results. That skew is why per-request attribution and tail sampling of expensive runs matter: the average cost per request hides where the money goes.

### By tenant and feature

Attribution by tenant or feature is a sum of run costs grouped by an identity attribute, which is why those attributes should be on the root span of every run:

```text
spend by tenant:
  acme        9967 runs  $ 1,174.31  ($0.1178/run)
  globex      6043 runs  $   838.15  ($0.1387/run)
  initech     1978 runs  $   332.46  ($0.1681/run)
  umbrella    2012 runs  $   426.38  ($0.2119/run)
```

The tenants differ not only in volume but in cost per run: umbrella's runs cost 80% more than acme's. In the simulation, the reason is the tools each tenant's requests tend to use, which leads to the most useful attribution of all.

### By tool: the cost of results that stay in context

A tool call's own cost is usually small. Its real cost is its result, which enters the agent's context and is read again by every later model call in the run. A 20,000-token database result returned at step two of a ten-step run is billed as input up to eight more times, at cached or uncached rates depending on the provider's caching. The script attributes that re-read cost back to the tool that produced the result:

```text
input spend caused by tool results (re-read by later model calls):
  run_sql      $   983.47  (35% of all spend)
  search_docs  $   635.09  (23% of all spend)
  read_file    $   442.89  (16% of all spend)
```

In this simulation, the SQL tool, which sometimes returns very large result sets, is responsible for 35% of all spend, more than any user prompt or model output. That is the explanation for umbrella's higher cost per run: its requests use the SQL tool most. Without per-tool attribution, the natural fixes, such as switching to a cheaper model, would miss the cause. With it, the fix is obvious: limit result sizes, summarize large results before they enter the context, or drop stale tool results from context after they are used.

```mermaid
flowchart TD
    SP["Model-call spans: tokens"] -->|"versioned price table"| CC["Cost per call"]
    CC -->|"sum over run"| RC["Cost per run"]
    RC -->|"group by tenant, feature, agent version"| TEN["Spend by customer and product"]
    TS["Tool spans: result size"] -->|"re-read by later calls"| TC["Cost caused by each tool"]
    TC -->|"explains"| TEN
    RC -->|"top 1 percent"| TAILR["Investigate expensive runs"]
```

*Cost attribution: price each call's tokens, roll up to runs and group by identity, and attribute context growth back to the tools whose results caused it.*

### Acting on the attribution

Once spend is attributed to its causes, the levers are usually clear. Large tool results can be capped, paginated or summarized by a cheap model before they enter the main agent's context. Results that are no longer needed can be dropped from context after use, which is a form of the context management that long-running agents need anyway. Prompt caching only helps if the prefix is stable, so ordering context with fixed instructions first and changing material last increases cache hits; the cached-token attribute shows whether it is working. Runs that exceed a step or token budget can be stopped and escalated rather than allowed to loop. Each of these changes should show up as a measurable shift in per-tool and per-run cost on the dashboards, which closes the loop between observability and optimization.

> **What to remember:** Price each call's input, cached and output tokens with a versioned price table, roll up to runs, and group by tenant and feature. Spend is skewed: the top 10% of simulated runs cost a third of the total. Attribute re-read context back to the tools that produced it: in the simulation, one tool's large results caused 35% of all spend.

## Part 5: Using the data

### Dashboards that answer questions

A few views cover most needs. Cost and token usage over time by model, tenant, feature and agent version, from metrics. Latency percentiles for runs and for each tool. Error and escalation rates by agent version. Distribution of steps per run, which shows when an agent starts looping. Context size at each step, which shows growth from tool results. And a list of the most expensive and slowest recent runs, each linking to its trace.

### Alerts

Alerts should catch problems that users or finance would otherwise report. Useful ones: cost per run or per tenant above a threshold or rising sharply after a deploy; runs exceeding a step or token budget, which usually means a loop; a jump in `length` finish reasons, meaning outputs are being cut off; tool error rates or latencies rising; and a change in the mix of models actually used, which can indicate routing or fallback problems.

### Connecting traces to evaluation

Traces become most valuable when connected to outcomes. Failed or poorly rated runs, kept by tail sampling, are the raw material for new evaluation tasks: each one is a real case where the agent went wrong, with the full context needed to reproduce it. Comparing traces before and after a prompt or model change, grouped by agent version, shows whether the change altered behaviour in the way intended: fewer steps, fewer tool errors, smaller contexts. Offline evaluation tells you whether a change should help; traces tell you whether it did.

### Debugging a single run

For an individual failure, the trace answers a fixed sequence of questions. Did the run end with an error, a cut-off, or a wrong answer? Which model call made the decision that went wrong, and what was in its context at the time? Did a tool return an error, an empty result or a misleading one? Did the context grow so large that important instructions were far back? Content capture, where permitted, is what makes these questions answerable; without it, the trace shows the shape of the failure but not its cause.

```mermaid
flowchart LR
    T["Kept traces"] -->|"failures and low ratings"| E["New eval tasks"]
    T -->|"grouped by agent version"| C["Before and after a change"]
    M["Metrics from all runs"] -->|"thresholds and trends"| A["Alerts: cost, loops, cut-offs, tool errors"]
    A -->|"link to examples"| T
    E -->|"regression suite"| D["Next deploy"]
```

*Metrics drive alerts and dashboards; kept traces feed debugging, version comparisons and new evaluation tasks.*

> **What to remember:** Build views for cost by tenant and version, latency per tool, steps per run and context growth; alert on cost spikes, step budgets, cut-off outputs and tool errors. Turn failed traces into evaluation tasks and compare traces across agent versions to see whether a change did what it was meant to.

## Part 6: Building it

### Instrumentation

Most agent frameworks and model SDKs have OpenTelemetry instrumentation, official or community, that emits GenAI spans. Where they do, enable it and add the identity attributes, tenant, feature, agent version, at the root span. Where they do not, wrap model calls and tool calls in spans manually, following the conventions' names so that the backend recognizes them. Either way, record tool result sizes explicitly, since few instrumentations do by default.

### Pipeline

A typical pipeline exports spans and metrics from the application to an OpenTelemetry Collector, which applies redaction, sampling and routing before sending data to one or more backends. Redaction belongs as early as possible, ideally in the application or the first collector hop, so that content never reaches storage unredacted. Tail sampling runs in a collector tier that can see whole traces, which requires routing all spans of a trace to the same collector instance.

### Choosing a backend

General tracing backends handle the span tree, latency and errors well. LLM-specific observability tools add views for prompts and completions, token and cost dashboards, and links to evaluation. Many accept OpenTelemetry data, so the choice need not be exclusive: the same spans can go to both. What matters more than the tool is that identity attributes, token usage and tool result sizes are recorded consistently from the start, since they cannot be reconstructed later.

### Privacy and retention

Decide in advance which content may be captured, for which environments and tenants, how it is redacted, how long it is kept and who can see it. Customers' contracts and regulations may forbid storing their content at all, in which case traces must rely on metadata and on evaluation runs with synthetic data for debugging. Treat the trace store as a system holding sensitive data, with the same access controls and audit as any other.

> **What to remember:** Use existing OpenTelemetry instrumentation where available, add identity attributes at the root and record tool result sizes explicitly. Redact early, run tail sampling in a collector tier that sees whole traces, and treat the trace store as sensitive. Consistent attributes from day one matter more than the choice of backend.

## Trade-offs and limitations

- **The conventions are still in development.** Attribute names and span structures may change; pin the version you implement and plan for migration.
- **Tail sampling is operationally heavy.** It needs stateful collectors that buffer whole traces and can fall behind at high volume.
- **Content capture conflicts with privacy.** The data most useful for debugging is the most sensitive; some deployments cannot store it at all.
- **Cost attribution depends on accurate token counts and prices.** Provider-reported usage, cache accounting and price changes must be handled carefully, and self-hosted costs need a different basis.
- **Traces show behaviour, not correctness.** Without an outcome signal, a successful-looking trace can hide a wrong answer.
- **The simulation is illustrative.** Step counts, result sizes, prices and error rates are assumptions; the sampling and attribution methods carry over, the numbers do not.

## Common misconceptions or mistakes

- **"Logging the final prompt and response is enough."** An agent's behaviour depends on every intermediate call and tool result; without the span tree, failures cannot be located.
- **"Sample 5% of traces and scale up for cost reports."** Cost and usage must come from complete metrics; sampled traces miss small tenants and rare features.
- **"Head sampling is fine because errors are frequent enough."** In the simulation, 5% head sampling kept 55 of 1,082 failed runs and 15 of 201 most expensive ones.
- **"Cost is driven by the model and the user's prompt."** Tool results that stay in context and are re-read by later calls can dominate spend.
- **"Recording all content is the safe default."** The conventions make content opt-in and warn it likely contains personal data; capture it deliberately and redact it.
- **"Average cost per request is the number to watch."** Spend is skewed; the expensive tail and its causes matter more than the mean.

## Sources

- OpenTelemetry GenAI semantic conventions repository: https://github.com/open-telemetry/semantic-conventions-genai
- GenAI agent and framework spans (`invoke_agent`, `create_agent`): https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md
- GenAI execute tool spans (`execute_tool`): https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md
- GenAI client inference spans (token usage, cached tokens, finish reasons): https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md
- OpenTelemetry documentation, Sampling (head and tail sampling): https://opentelemetry.io/docs/concepts/sampling/
