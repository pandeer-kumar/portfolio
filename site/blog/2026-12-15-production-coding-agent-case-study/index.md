---
title: "How a production coding agent is built: the loop, the tools, the context and the evaluation, from published engineering material"
hook: "Anthropic's SWE-bench agent was a prompt, a bash tool and an edit tool, and it scored 49%. SWE-agent's ablations show that interface details like a 100-line file viewer were worth several points each. This case study follows what the published material says about each layer of a coding agent."
domain: "Production case studies"
format: case-study
tags: [coding-agents, agent-harness, tool-design, context-engineering, swe-bench]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

A coding agent is a language model in a loop with tools: it reads code, runs commands, edits files and checks its work until the task is done. The model does the reasoning; the surrounding software, called the harness or scaffold, decides what the model sees and what it can do. Benchmarks show the harness matters a great deal. The same model can score very differently on the same benchmark depending on how its tools and context are designed.

This case study reconstructs how a production coding agent is built from published engineering material, mostly Anthropic's: the write-up of the agent it built for SWE-bench Verified, its posts on context engineering, and the public documentation for Claude Code, its terminal coding agent. It adds the SWE-agent research paper from Princeton, whose ablation study puts numbers on individual interface decisions. Nothing here comes from private knowledge of any system; every claim about a product is what its makers have published.

The story is organized by layer: the loop, the tools, the context, the control surfaces, and how the result is evaluated. Two small scripts make the key design points concrete: an edit tool that refuses ambiguous edits, and the cost of keeping every tool output in context.

```mermaid
flowchart TD
    U["User task"] -->|"prompt plus project instructions"| M["Model"]
    M -->|"tool call"| H["Harness"]
    H -->|"permission check, hooks"| T["Tools: read, search, edit, bash"]
    T -->|"result, trimmed"| H
    H -->|"append to context, compact if full"| M
    M -->|"final answer when done"| U
    M -->|"delegate a focused task"| S["Subagent with its own context"]
    S -->|"short summary"| M
```

*The parts of a coding agent: the model decides, the harness enforces and manages context, tools act, and subagents absorb exploration that would otherwise fill the main context.*

## Part 1: The loop, kept deliberately simple

The first design decision is how much structure to impose on the model's work. The published answer is: very little.

### A prompt, two tools and a loop

Anthropic's write-up of its SWE-bench Verified agent describes the design philosophy as giving as much control as possible to the model and keeping the scaffolding minimal. The agent had a prompt, a Bash tool for running commands, and an Edit tool for viewing and editing files and directories. It kept sampling until the model decided it was finished or exceeded its 200,000-token context. There were no fixed phases, no hard-coded workflow, no separate planner.

The prompt suggests an approach without enforcing it. It tells the model the repository location and the issue to fix, notes that test files are already handled, and lists five suggested steps: explore the repository, write a script that reproduces the error and run it, edit the source, rerun the script to confirm the fix, and think about edge cases. It ends by saying thorough, long thinking is fine. The model is free to move between these steps in any order.

With that scaffold, the upgraded Claude 3.5 Sonnet scored 49% on SWE-bench Verified, ahead of the previous state of the art at 45%. The same scaffold gave 33% for the earlier Claude 3.5 Sonnet and 22% for Claude 3 Opus, which shows how much of the result belongs to the model.

### The same loop in the product

Claude Code's documentation describes its loop in the same terms. Given a task, the agent works through three phases, gathering context, taking action and verifying results, and the phases blend together: a question may need only the first, a bug fix cycles through all three repeatedly. The model chooses each step based on what it learned from the previous one, chaining dozens of actions together. The documentation calls the layer around the model, which supplies the tools and manages the context, the agentic harness.

The documentation's example for "fix the failing tests" is a sequence any developer would recognize: run the tests, read the failures, search for the relevant source, read it, edit it, run the tests again. The user can interrupt at any point to steer.

### Why minimal structure works

A fixed workflow encodes the designer's guess about how tasks should be solved. A coding task's shape is hard to predict: sometimes the bug is found in one search, sometimes only after reproducing it three ways. A model capable enough to choose its next step does better with freedom to do so, and every hard-coded step is a place where an unusual task can get stuck. The context engineering post states the general principle: as models improve, agent design trends toward letting intelligent models act intelligently with progressively less human curation, and "do the simplest thing that works" remains the best advice.

The cost of freedom is unpredictability in time and tokens. The SWE-bench write-up notes that while one example was solved in 12 steps, many successful runs took hundreds of turns and more than 100,000 tokens. The model is persistent and often finds its way around a problem given enough time, but that can be expensive.

> **What to remember:** The published agents use a minimal loop: a prompt that suggests steps, a few general tools, and sampling until the model says it is done. With that scaffold, Claude 3.5 Sonnet scored 49% on SWE-bench Verified; the cost is runs that can take hundreds of turns.

## Part 2: Tools designed for a model, not a human

If the loop is simple, the effort goes into the tools. The published material treats tool design as interface design for a new kind of user.

### The agent-computer interface

The SWE-agent paper (Yang and colleagues, 2024) introduced the term agent-computer interface (ACI), arguing that language model agents are a new category of user with their own needs, and benefit from interfaces built for them, just as people benefit from IDEs. Its interface replaced the raw Linux shell with a small set of commands for viewing, searching and editing files, with guardrails against common mistakes and concise feedback after every action.

The paper's ablation on 300 SWE-bench Lite tasks with GPT-4 Turbo measures the effect of individual choices. The full interface resolved 18.0% of tasks; a shell-only agent with the same model resolved 11.0%. Individual changes moved the result by several points:

| Design choice | Variant | Resolved |
|---|---|---|
| Edit command | With a linter that rejects edits introducing syntax errors | 18.0% |
| | Without the linter | 15.0% |
| | No edit command (shell only) | 10.3% |
| File viewer | 100 lines at a time | 18.0% |
| | 30 lines at a time | 14.3% |
| | Whole file | 12.7% |
| Search | Summarized results, at most 50 | 18.0% |
| | Iterative, result by result | 12.0% |
| Context | Only the last 5 observations in full | 18.0% |
| | Full history | 15.0% |

Two patterns stand out. More information is not always better: showing the whole file did worse than 100 lines, and keeping every past observation did worse than the last five. And guardrails pay: rejecting a syntactically broken edit and asking again was worth three points. The search tool shows both, refusing to list more than 50 results and asking for a more specific query.

### The edit tool: exact string replacement

Anthropic's SWE-bench write-up reports experimenting with several ways for the model to specify edits, and finding string replacement the most reliable. The model gives an `old_str` and a `new_str`; the replacement happens only if `old_str` occurs exactly once in the file. If it occurs zero times or more than once, the model gets an error message and retries.

The reason is that every alternative has a worse failure mode. Line-number edits break as soon as an earlier edit shifts the lines. Rewriting whole files is slow, costly and invites accidental changes elsewhere in the file. Diffs need exact formatting the model often gets subtly wrong. String replacement fails loudly and safely: an ambiguous or mistaken edit changes nothing, and the error says how to fix it. The script below reproduces the behaviour:

```python
# A string-replacement edit tool that refuses ambiguous edits and says why.
def str_replace(text, old, new):
    n = text.count(old)
    if n == 0:
        return text, "Error: old_str not found. Check whitespace and copy the lines exactly."
    if n > 1:
        lines = [i + 1 for i, l in enumerate(text.split("\n")) if old.split("\n")[0] in l]
        return text, f"Error: old_str appears {n} times (lines {lines}). Include more context to make it unique."
    return text.replace(old, new), "OK: 1 replacement."
```

```text
'    s = 0'                  -> Error: old_str appears 2 times (lines [2, 8]). Include more context to make it unique.
's += x.prices'              -> Error: old_str not found. Check whitespace and copy the lines exactly.
'def total(items):'          -> OK: 1 replacement.
```

The first edit would have changed one of two identical lines, perhaps the wrong one; the tool refuses and points to both. The second has a typo and changes nothing. The third includes the function signature, which makes it unique, and succeeds. The tool spec published with the agent also includes `view`, `create`, `insert` and `undo_edit` commands, marks truncated output, and refuses to `create` a file that already exists.

### Descriptions carry more weight than schemas

The published Bash tool takes a single parameter, the command. Its description does the work. It says the command does not need XML escaping, that there is no internet access but there is a package mirror, that state persists between calls, how to view a line range with `sed`, to avoid commands with very large output, and to run long-lived processes in the background.

The write-up describes how these descriptions were made: the team tested the tools across many tasks to find ways the model misunderstood the spec or fell into pitfalls, then edited the descriptions to prevent them. It argues that tool interfaces for models deserve as much design attention as interfaces for people.

### Error-proofing

A recurring theme is to remove failure modes from the tool rather than warn about them in the prompt. The SWE-bench write-up gives an example: models sometimes got relative file paths wrong after changing directory, so the edit tool was changed to require absolute paths. The mistake became impossible rather than discouraged.

```mermaid
flowchart LR
    M["Model proposes an edit"] -->|"old_str, new_str, absolute path"| C["Count matches in the file"]
    C -->|"exactly one"| A["Apply, report success"]
    C -->|"zero"| E1["Reject: not found, check whitespace"]
    C -->|"two or more"| E2["Reject: ambiguous, add context"]
    E1 -->|"model retries with a corrected string"| M
    E2 -->|"model retries with more context"| M
```

*The edit tool fails safely: a wrong or ambiguous edit changes nothing and comes back with an error that says how to fix it.*

> **What to remember:** Tool design is the main lever: SWE-agent's interface choices moved results by 3 to 7 points each, and less output (100-line views, 50 search results, last 5 observations) beat more. Anthropic's agent edits by unique string replacement, requires absolute paths, and puts its guidance in tool descriptions.

## Part 3: Managing the context window

A coding task can require reading dozens of files and running hundreds of commands. The context window cannot hold all of it, and the published material treats context as the scarce resource to manage.

### Context is finite and degrades

Anthropic's context engineering post states the problem plainly. Studies of retrieval from long contexts have found what it calls context rot: as the number of tokens in the context grows, the model's ability to recall information from it decreases. All models show this, some more gently than others. The post concludes that context has diminishing marginal returns, and every new token spends part of an "attention budget".

The second problem is cost. Every step of the loop sends the whole context to the model again. The script below estimates how quickly a coding session's context grows, with a 3,000-token system prompt, 250 tokens of model output and 1,800 tokens of tool output per step:

```python
# How fast the context fills: keeping every observation vs only the last few.
STEPS, PROMPT, THOUGHT, OBS = 60, 3000, 250, 1800
for n in (10, 30, 60, 100):
    full = PROMPT + n * (THOUGHT + OBS)
    last5 = PROMPT + n * THOUGHT + min(n, 5) * OBS
```

```text
context size (tokens) after n steps:
  step   keep every observation   keep last 5 observations
    10                   23,500                     14,500
    30                   64,500                     19,500
    60                  126,000                     27,000
   100                  208,000                     37,000

input tokens re-read over a 60-step run: every observation 3,931,500, last 5 only 1,159,500 (3.4x)
```

Keeping everything passes a 200,000-token window at about 100 steps, and the total input tokens read over a 60-step run are 3.4 times what they would be if only recent tool outputs were kept. Prompt caching reduces the price of re-reading an unchanged prefix, but not the context rot.

### Just-in-time retrieval instead of pre-loading

One way to keep context small is to avoid loading things until they are needed. The context engineering post describes agents that keep lightweight references, such as file paths, stored queries and links, and load data through tools at the moment they need it. It gives Claude Code as the example: it can analyze large databases by writing targeted queries, storing results and using `head` and `tail`, without ever loading whole data objects into context.

For code, the post describes Claude Code as a hybrid. Project instruction files called CLAUDE.md are placed in context up front, while tools like glob and grep let the model navigate the repository and retrieve files just in time. The post notes this avoids the problems of stale indexes and complex syntax trees: there is no pre-built code index to go out of date; the model searches the current files as they are.

### Compaction

When the context approaches its limit anyway, the agent compacts. The post describes Claude Code's implementation: the message history is passed to the model to summarize, keeping architectural decisions, unresolved bugs and implementation details while discarding redundant tool outputs. The agent continues with the compressed context plus the five most recently accessed files. The product documentation says this happens automatically before the window fills, and that users can also compact on demand with a focus, such as keeping API changes and test commands.

The post warns that the art is in choosing what to keep: overly aggressive compaction loses subtle context whose importance only becomes clear later. It recommends tuning the compaction prompt on real agent traces, first for recall, making sure everything relevant is captured, then for precision. The lightest form of compaction is clearing old tool results: once a tool was called deep in the history, the agent rarely needs to see its raw output again.

### Notes and to-do lists

A second technique is structured note-taking: the agent writes notes to files outside the context and reads them back later. The post gives Claude Code's to-do list as an example, alongside a custom agent maintaining a NOTES.md file. Notes survive compaction intact, because they are re-read from disk rather than summarized, so they are the right place for the task's plan, progress and decisions.

### Subagents as context isolation

The third technique is delegation. A subagent gets a focused task and a clean context window, explores as much as it needs, possibly tens of thousands of tokens, and returns only a condensed summary, often 1,000 to 2,000 tokens according to the post. The main agent's context receives the conclusion and none of the search. The product documentation describes Claude Code delegating independent work to subagents in this way.

```mermaid
sequenceDiagram
    participant M as Main agent context
    participant S as Subagent context
    participant R as Repository
    M->>S: find where retries are configured
    S->>R: grep, read 14 files, run 6 commands
    R-->>S: about 40,000 tokens of output
    S-->>M: 1,500-token summary with file paths
    Note over M: main context grew by the summary only
```

*A subagent spends its own context on exploration and hands back a summary, so the main agent's context grows by the conclusion, not the search.*

> **What to remember:** Context is finite and degrades as it fills, and keeping every tool output multiplies cost. Published techniques: load files just in time with search tools, compact history to a summary plus recently used files, keep notes outside the context, and delegate exploration to subagents that return short summaries.

## Part 4: Control surfaces: instructions, permissions and hooks

A coding agent acts on a real machine with the user's files and credentials, so a production agent needs ways for the user to tell it things and to limit what it does.

### Two kinds of instruction

Claude Code's best-practices documentation divides every instruction into two kinds. Non-deterministic instructions are text the model reads: the prompt, CLAUDE.md, a skill. The model usually follows them but there is no guarantee. Deterministic instructions are configured in the harness and executed every time regardless of what the model decides: a hook, a deny rule, a managed setting.

The distinction is the key design idea. Conventions, preferences and project knowledge belong in text the model reads. Rules that cannot have exceptions, such as never reading a secrets file or always running a check before a commit, belong in the harness, because a model that usually complies is not enough for them.

### Project memory

The documentation lists what the agent can access when started in a directory: the project's files, the terminal, the git state, CLAUDE.md files with project-specific instructions, and an auto memory of learnings saved across sessions, of which the first 200 lines or 25KB load at the start of each session. Sessions are otherwise independent: each starts with a fresh context window. This is the structured-note idea applied across sessions: knowledge persists in files that are loaded deliberately, not in an ever-growing conversation.

The best-practices page describes the information that most often needs to be written down: knowledge the model cannot see from the code, like a deploy process that lives in someone's head, a file that must never be read, a check that must pass before work counts as done, or a budget to stay under.

### Permissions and verification

The documentation's account of a session going wrong is a short list: the agent built something different from what was wanted, broke a rule of the repository, or skipped a step that must always happen. Its central advice is to give the agent a check to run. An agent that can run the tests, the type checker or a reproduction script can verify its own work; one that cannot will report success based on its own judgment.

The SWE-bench write-up shows the same thing from the evaluation side. Because the model cannot see the hidden tests it is graded against, it often believes it has succeeded when it has not, sometimes because it fixed the symptom at the wrong level of abstraction, applying a bandage instead of a deeper refactor. The prompt's instruction to write and rerun a reproduction script is the agent's own substitute for the hidden tests.

```mermaid
flowchart TD
    I["Something the agent should know or do"] -->|"preference, convention, context"| N["Write it in CLAUDE.md or the prompt"]
    I -->|"must hold every time"| D["Enforce in the harness"]
    D -->|"block an action"| R["Deny rule or permission setting"]
    D -->|"run a check at a fixed point"| K["Hook"]
    N -->|"model usually follows"| O["Outcome"]
    R -->|"always applied"| O
    K -->|"always applied"| O
```

*Text instructions guide the model; harness rules bind it. Anything that must never be skipped belongs on the right-hand side.*

### Sessions, checkpoints and parallel work

An agent that edits files needs a way back when it goes wrong. Claude Code's documentation describes two mechanisms. Every message, tool use and result is written to a local session file, which allows a session to be resumed later or forked into a new one that shares its history without changing the original. And the files the agent edits are snapshotted, so changes can be rewound. Together they make an agent's mistakes recoverable in the same way version control makes a person's mistakes recoverable, without requiring the agent to commit after every step.

Parallel work raises a different problem: two agents editing the same checkout overwrite each other. The documentation's answer is to give each session its own directory. Sessions are tied to the directory they run in, and git worktrees create separate directories for separate branches of the same repository, so several sessions can work at once without touching each other's files. This is the same isolation principle as subagents, applied to the filesystem instead of the context window: each unit of work gets its own space, and results are combined deliberately rather than by accident.

The documentation also lists where code can execute: locally on the user's machine with full access to their files and tools, in cloud virtual machines managed by Anthropic or by the user's organization, or locally but controlled from a browser. The choice trades access for isolation. A local session can use everything the developer has set up; a cloud session can run without the user's machine and keeps the agent's actions away from it.

> **What to remember:** Production agents separate instructions the model reads (CLAUDE.md, prompts) from rules the harness enforces (deny rules, hooks). Giving the agent a check it can run is the most effective way to keep it from reporting success it has not verified.

## Part 5: Evaluating the agent

A harness has dozens of design choices, so it needs an evaluation that catches regressions and measures improvements. The published material is frank about how hard that is.

### SWE-bench Verified

SWE-bench tests whether an agent can resolve real GitHub issues from open-source Python repositories. For each task, the agent gets a configured environment and a checkout of the repository from just before the issue was fixed; its change is graded by running the unit tests from the pull request that actually fixed it. SWE-bench Verified is a 500-task subset reviewed by humans to remove tasks that cannot be solved from the issue alone, such as those requiring a specific error message the issue never mentions.

The benchmark measures the whole agent, model and scaffold together, which is both its value and its difficulty: a score reflects the harness as much as the model.

### What goes wrong when running it

The SWE-bench write-up lists the problems the team hit, and they are typical of evaluating any coding agent:

- **Duration and cost.** Many successful runs took hundreds of turns and more than 100,000 tokens. An evaluation suite of 500 such tasks is expensive to run often.
- **Grading errors.** Some failures were not the model's fault: environment setup problems, or install patches applied twice. Fixing these infrastructure issues was necessary to get an accurate score.
- **Hidden tests.** Some failures solved the problem but did not match the original pull request's tests, which feels unfair to the agent but is how the benchmark is defined.
- **Missing capabilities.** The scaffold gave the model no way to view images saved to disk, which made Matplotlib tasks hard to debug and prone to hallucination. A harness limitation showed up as a model failure.

### Evaluating harness changes

The SWE-agent ablation is the model for evaluating a harness: change one interface decision at a time on a fixed task set, keep the model fixed, and compare resolve rates. Its table shows that individually reasonable choices, like showing a whole file or keeping the full history, can each cost several points. Without such an ablation, those choices would look like improvements, because they give the model more information.

Three practical rules follow from the published experience:

1. **Read failed trajectories, not just scores.** The grading errors and the missing image viewer were found by inspecting failed tasks. A score alone would have attributed them to the model.
2. **Measure cost alongside success.** Turns, tokens and time per resolved task matter in production; a change that raises the resolve rate by doubling cost may not be an improvement.
3. **Keep the model fixed when testing the harness, and the harness fixed when testing models.** The SWE-bench numbers across Claude versions used one scaffold for exactly this reason.

```mermaid
flowchart LR
    C["Harness change"] -->|"run on fixed task set, same model"| R["Resolve rate"]
    C -->|"same runs"| K["Turns, tokens, time per task"]
    R -->|"plus"| F["Read failed trajectories"]
    K -->|"plus"| F
    F -->|"infrastructure bug"| X["Fix the environment, rerun"]
    F -->|"real agent failure"| D["Keep or revert the change"]
```

*A harness change is judged on a fixed task set by success, cost and a reading of the failures, because some failures belong to the environment, not the agent.*

> **What to remember:** SWE-bench Verified grades the whole agent on 500 human-reviewed real issues using hidden tests. Running it surfaces cost, grading bugs and harness gaps; evaluate harness changes one at a time with the model fixed, and read failed trajectories, not just scores.

## Trade-offs and limitations

- This case study relies on what the builders have published. Published material describes design intent and selected results; it does not show the full engineering history, the experiments that failed, or how the shipped product differs in detail from the benchmark scaffold.
- The SWE-agent ablation used GPT-4 Turbo on 300 SWE-bench Lite tasks in 2024. Exact point differences will not carry over to newer models, which may need less help from the interface, though the direction of findings like "less output is better" has held up in later published advice.
- SWE-bench measures fixing issues in Python repositories with existing tests. Production coding work includes new features, other languages, ambiguous requirements and code without tests, which the benchmark does not capture.
- The context-growth script assumes fixed token counts per step. Real sessions vary widely; a single large test log can exceed the assumed per-step output many times over.
- Minimal scaffolds trade predictability for flexibility. For tightly specified, repetitive tasks, a fixed workflow can be cheaper and easier to audit than an open-ended loop.

## Common misconceptions or mistakes

- **"Better agents need more elaborate scaffolds."** The published state-of-the-art agent was a prompt and two tools; the gains came from the model and from careful tool design, not orchestration.
- **"Give the model as much information as possible."** SWE-agent's ablations found whole-file views and full histories did worse than 100-line windows and the last five observations.
- **"Instructions in the prompt are enough to enforce rules."** The model usually follows them; rules that must always hold belong in harness-level hooks and deny rules.
- **"A benchmark failure is a model failure."** Inspection of SWE-bench failures found environment bugs, double-applied patches and a missing image viewer among the causes.

## Sources

- Anthropic, "Raising the bar on SWE-bench Verified with Claude 3.5 Sonnet" (2025): https://www.anthropic.com/engineering/swe-bench-sonnet
- Anthropic, "Effective context engineering for AI agents": https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Claude Code documentation, "How Claude Code works": https://code.claude.com/docs/en/how-claude-code-works
- Claude Code documentation, "Best practices for Claude Code": https://code.claude.com/docs/en/best-practices
- Yang et al., "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering" (2024): https://arxiv.org/abs/2405.15793
- Jimenez et al., "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?" (2023): https://arxiv.org/abs/2310.06770
