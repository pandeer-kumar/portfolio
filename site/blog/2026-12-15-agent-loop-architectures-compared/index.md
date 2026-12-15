---
title: "ReAct, plan-and-execute, replanning: what each agent loop costs and how it fails"
hook: "Planning up front cut tokens five-fold on HotpotQA, then scored 17% to ReAct's 32% on WebShop; the difference is whether the next step can be known before the last one runs."
domain: "Agents and harnesses"
format: landscape
tags: [agents, react, planning, llmcompiler, token-cost]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

Every agent has to decide how often it thinks. A ReAct loop calls the model after every tool result. A plan-and-execute agent calls it once to write the whole plan, runs the tools, and calls it once more to answer. A plan-and-replan agent sits in between, writing a plan and revising it when results disagree with it. The choice sets the agent's token bill, its latency, and the way it breaks.

This article compares the three families mechanically. It starts with what each loop does, call by call. It then works out where the tokens go, using the accounting from the ReWOO paper and a small cost model, and checks it against the published measurements for ReWOO, LLMCompiler and a 2026 study of planning horizons. It then goes through how each loop fails, with the error analyses the papers report, and ends with a way to choose.

The short version: planning up front is much cheaper and often just as accurate when the steps can be known before any of them runs, as in multi-hop lookups over a known data source. It falls apart in environments where the next step depends on what the last one revealed. Replanning recovers that adaptivity, and replanning too often turns the agent back into an expensive ReAct loop.

```mermaid
flowchart LR
    R["ReAct: think after every result"] -->|"fewer model calls"| P["Plan-and-execute: think once"]
    P -->|"add a check on results"| X["Plan-and-replan: think when needed"]
    X -->|"replan every step"| R
```

*The three loops differ only in when the model is consulted; replanning after every step brings plan-and-replan back to ReAct.*

## Part 1: Three loops, call by call

Before comparing costs, pin down exactly what each loop sends to the model and when. The names are used loosely in frameworks, so this part defines them by their call pattern.

### ReAct: one model call per tool call

ReAct, from Yao and colleagues (ICLR 2023), interleaves reasoning and acting. The model writes a thought, then an action (a tool call). The harness runs the tool and appends the observation, the tool's output. Then the model is called again with everything so far and writes the next thought and action. The loop ends when the model writes a final answer instead of an action.

```mermaid
flowchart LR
    Q["Question and instructions"] -->|"full history"| M["Model call"]
    M -->|"thought and action"| T["Tool"]
    T -->|"observation appended"| H["History"]
    H -->|"full history again"| M
    M -->|"final answer"| A["Answer"]
```

*Every tool result goes back through the model before the next action is chosen, so the model sees each observation and pays to re-read all of them.*

Two properties follow directly from the diagram. First, the agent adapts at every step: if a search returns nothing useful, the next thought can try another query. Second, there is one model call per tool call, and each call includes the instructions, the examples and the entire history. In the original paper the model was PaLM-540B, prompted with a few hand-written example trajectories rather than fine-tuned.

Today the same pattern is the default loop of most tool-calling agents. Anthropic's guidance describes agents as models using tools based on environmental feedback in a loop, and notes that they can get ground truth from the environment at each step to assess progress. That per-step feedback is exactly the ReAct property.

### Plan-and-execute: one call to plan, one to answer

Plan-and-execute separates deciding what to do from doing it. A planner model call writes the whole sequence of steps first. The steps are then executed, and a final call produces the answer.

The cleanest version is ReWOO ("Reasoning WithOut Observation", Xu and colleagues, 2023). Its planner writes a plan in which each step stores its result in a variable, and later steps refer to earlier results by name. The paper's own example, for a question about a cocktail called The Hennchata, looks like this:

```text
Plan: Search for more information about The Hennchata.
#E1 = Wikipedia[The Hennchata]
Plan: Find out the main ingredient of The Hennchata.
#E2 = LLM[What is the main ingredient of The Hennchata? Given context: #E1]
Plan: Search for more information about the main ingredient.
#E3 = Wikipedia[#E2]
Plan: Find out the cognac house that makes the main ingredient.
#E4 = LLM[What is the name of the cognac house that makes the main ingredient #E2? Given context: #E3]
```

A component called the Worker walks through the plan, substitutes each `#E` variable with the real result of the earlier step, and runs the tool. A third component, the Solver, receives the plans and the evidence together and writes the answer.

```mermaid
flowchart LR
    Q["Question"] -->|"one call"| P["Planner"]
    P -->|"steps with #E variables"| W["Worker"]
    W -->|"tool calls, variables filled in"| T["Tools"]
    T -->|"evidence #E1..#E4"| W
    W -->|"plans plus evidence"| S["Solver"]
    S -->|"one call"| A["Answer"]
```

*The planner never sees an observation; the only model calls are the planner and the solver, plus any tool that is itself a model call.*

The point of the variables is that the plan can express dependencies without seeing results. Step 3 searches for whatever step 2 found, without knowing in advance that the answer is "Hennessy cognac". That is what lets one planning call cover a multi-step task.

LangChain's write-up of these architectures draws the useful distinction. Its simpler plan-and-execute agent, based on the Plan-and-Solve paper and BabyAGI, has no variables, so each step needs a model call to execute it with the earlier results in view. ReWOO's variables remove those calls: a step whose tool is a plain search needs no model at all.

### Plan-and-replan: plan, run, check, revise

Plan-and-replan adds a decision point after execution. After the plan, or part of it, has run, a model call looks at the results and decides whether to answer or to write a new plan for what is left.

LLMCompiler (Kim and colleagues, ICML 2024) is the most developed version. Its planner writes a directed acyclic graph (DAG) of tasks: each task names a tool, its arguments, and which earlier tasks it depends on, written as placeholders such as `$1`. A task fetching unit dispatches each task as soon as its dependencies have finished and substitutes the placeholders with real outputs, without any model call. An executor runs ready tasks in parallel. After execution, a step that LangChain's implementation calls the Joiner decides whether to finish or send the results back to the planner for another round. The paper's text describes the cycle continuing until the desired final result is achieved.

```mermaid
stateDiagram-v2
    [*] --> Planning: question arrives
    Planning --> Executing: task graph written
    Executing --> Deciding: all ready tasks finished
    Deciding --> Planning: results contradict plan, replan
    Deciding --> [*]: enough to answer
```

*Each loop through Planning costs a full planning call; how often the agent takes the replan transition decides whether it costs like plan-and-execute or like ReAct.*

The state diagram makes the key variable visible: the number of times the agent goes from Deciding back to Planning. With zero replans, this is plan-and-execute. With a replan after every task, it is ReAct with extra steps.

A fourth design is worth placing on the same map because it inverts the order. ADaPT ("As-Needed Decomposition and Planning", Prasad and colleagues, NAACL 2024) starts with a ReAct-style executor on the whole task. Only if the executor reports that it failed does a planner split the task into a short plan of 3–5 subtasks joined by "and" or "or", and ADaPT then recurses on each subtask. It plans only when, and only as deeply as, execution needs it.

> **What to remember:** ReAct calls the model after every tool result. Plan-and-execute calls it to plan and to answer, with variables carrying results between steps. Plan-and-replan adds a check that can send the agent back to planning, and the number of replans decides its cost.

## Part 2: Where the tokens go

The cost difference between the loops is not subtle, and the ReWOO paper writes it down precisely. This part derives it, runs a small model of it, and then checks it against measured numbers.

### The accounting

Let *C* be the fixed context sent on every model call: instructions, tool descriptions and examples. Let *Q* be the question. In ReAct, step *j* consists of a thought *T_j*, an action *A_j* and an observation *O_j*. ReWOO's Eq. 1 gives ReAct's total input tokens for *k* steps as, in words, the sum over every call of the fixed context, the question, and every earlier step:

```text
ReAct input  = sum over j = 0..k of [ C + Q + sum over i < j of (T_i + A_i + O_i) ]
ReWOO input  = (C_planner + Q) + (C_solver + Q + sum over j of (P_j + E_j))
```

Read the two lines term by term.

- In ReAct, *C* appears *k* + 1 times, once per call. The history term grows with each step, so the total grows with the square of *k*: the first observation is re-read on every later call.
- In ReWOO, the planner's context appears once and the solver's once. The plans *P_j* and evidence *E_j* are read once, by the solver. The total grows linearly with *k*.

The paper's comment on the first line is that because *C* is usually large (examples are long), ReAct's input grows quadratically and quickly becomes expensive. Note that tools that are themselves model calls, like ReWOO's `LLM[...]` steps, add their own tokens to both designs; the paper counts them.

### A worked cost model

The script below puts numbers on the two formulas and adds plan-and-replan. It assumes 1,500 tokens of fixed context, a 50-token question, 60 tokens per thought and action, 400 per observation, and 40 per plan line. Plan-and-replan is modelled as the plan-and-execute cost plus *r* extra planning calls, each re-reading the question and all evidence gathered so far.

```python
# Input tokens per task for three agent loops, following the accounting in the ReWOO paper.
SYS = 1_500    # instructions, tool descriptions and examples, sent on every planning-type call
Q = 50         # the user's question
STEP = 60      # one thought + tool call written by the model
OBS = 400      # one tool result
PLAN_LINE = 40 # one line of an up-front plan ("#E2 = Search[...]")

def react(k):
    # k tool steps, then one more call to answer; every call re-reads all earlier steps
    return sum(SYS + Q + j * (STEP + OBS) for j in range(k + 1))

def plan_execute(k):
    planner = SYS + Q                       # writes the whole plan once
    solver = SYS + Q + k * (PLAN_LINE + OBS) # reads plan and evidence once
    return planner + solver                  # tools run without model calls in between

def plan_replan(k, replans):
    # each replan re-reads the question, the plan so far and the evidence so far
    done = k / (replans + 1)                 # steps finished between replans
    extra = sum(SYS + Q + (r + 1) * done * (PLAN_LINE + OBS) for r in range(replans))
    return round(plan_execute(k) + extra)

print(f"{'steps':>5} {'ReAct':>8} {'plan-execute':>13} {'replan x1':>10} {'replan x3':>10}")
for k in (3, 5, 10, 20):
    print(f"{k:>5} {react(k):>8,} {plan_execute(k):>13,} {plan_replan(k, 1):>10,} {plan_replan(k, 3):>10,}")
```

It prints:

```text
steps    ReAct  plan-execute  replan x1  replan x3
    3    8,960         4,420      6,630     11,050
    5   16,200         5,300      7,950     13,250
   10   42,350         7,500     11,250     18,750
   20  129,150        11,900     17,850     29,750
```

Walk down the columns. At 5 steps ReAct reads about three times what plan-and-execute reads; at 20 steps, eleven times. The gap widens because ReAct's cost is quadratic in the number of steps and plan-and-execute's is linear.

Now look at the first row's last column. A 3-step task with 3 replans, which means a replan after every step, costs 11,050 tokens: more than ReAct's 8,960. Every replan re-sends the full fixed context and all evidence so far, and the planner's outputs are longer than ReAct's single-action outputs. A planner that replans at every step is a ReAct loop with a more expensive prompt. At 10 or 20 steps, a few replans still leave plan-and-replan far below ReAct, so the occasional replan is cheap insurance. The total is set by how often the agent replans, not by whether it can.

The model ignores prompt caching, which on current APIs bills re-read prefixes at a fraction of the price. Caching narrows ReAct's disadvantage in money, because its calls are append-only and cache well. It does not narrow the latency of one sequential model call per step, and it does not change the number of tokens the model attends over.

### What the papers measured

The ReWOO paper ran both designs on gpt-3.5-turbo across six public benchmarks and one curated document-QA set. On HotpotQA (1,000 multi-hop questions, with Wikipedia search and a model call as tools):

| Loop | Accuracy | Tokens per question | Cost per 1,000 questions |
|---|---|---|---|
| ReAct | 40.8% | 9,795 | $19.59 |
| ReWOO | 42.4% | 1,986 | $3.97 |

That is the "5× token efficiency" in the abstract: 9,795 against 1,986 tokens, with accuracy slightly higher. Averaged over the six public benchmarks, the paper reports 64% fewer tokens and 4.4 points higher accuracy than ReAct. Two caveats from the same table matter. On several benchmarks, prompting the model directly with no tools at all beat both agent designs (TriviaQA: 80.6% direct, against 59.4% ReAct and 66.6% ReWOO), so the comparison is between two agent loops, not between agents and the best possible answer. And the models are from 2023; the absolute numbers say little about current models, while the token ratios follow from the arithmetic above.

LLMCompiler measured against ReAct on GPT-3.5 and LLaMA-2 70B, and adds latency, because its plan is a graph whose independent tasks run in parallel. On HotpotQA, average input tokens per question fell from about 2,900 (ReAct) to 1,300 and latency from 7.1 to 4.0 seconds, at the same accuracy (62.5% against 62.0%). On a movie-recommendation task with many independent lookups, input tokens fell from about 20,000 to 2,800, latency from 20.5 to 5.5 seconds, and accuracy rose from 72.5% to 77.1%. The abstract summarises up to 3.7× faster, 6.7× cheaper and up to about 9% more accurate than ReAct. The ReAct baseline here is the authors' improved prompt (marked † in their tables), because plain ReAct's latency could not be measured cleanly: it looped and stopped early too often.

```mermaid
sequenceDiagram
    participant P as Planner
    participant F as Task fetching unit
    participant T as Tools
    P->>F: task graph: $1 search A, $2 search B, $3 compare $1 and $2
    F->>T: run $1 and $2 at the same time
    T-->>F: results for $1 and $2
    F->>T: run $3 with both results filled in
    T-->>F: result for $3
    F-->>P: all results, to finish or replan
```

*Independent lookups run in parallel and dependent ones wait for their inputs, with no model call between them; ReAct would make three sequential model calls here.*

The diagram shows where the latency win comes from. Tasks `$1` and `$2` do not depend on each other, so they run at once; `$3` waits for both. ReAct would have needed a model call before each of the three tool calls, each waiting for the previous one.

A 2026 study from Megagon Labs ("Do Agents Need to Plan Step-by-Step?", Otani and colleagues) tested the same question on current models with a controlled design. It compared full-horizon planning, which plans everything up front and replans only when execution fails, against single-step planning, which is ReAct-style, on knowledge-base question answering and HotpotQA, varying the depth and breadth of the dependency graph and how forgiving the tools were of imprecise inputs. With GPT-4.1-mini among the backbones, it found no statistical evidence that step-by-step planning was more accurate, while full-horizon planning with lazy replanning used two to three times fewer tokens. The authors limit the claim to well-defined, data-centric tasks and expect step-by-step planning to keep its advantage in exploratory or highly dynamic ones.

> **What to remember:** ReAct's input grows with the square of the step count; planning up front grows linearly. Measured savings were 3–7× in tokens with similar accuracy on lookup-style tasks. Replanning after every step costs more than ReAct.

## Part 3: How each loop fails

Cost is half of the comparison. The other half is which tasks each loop gets wrong, and why. The published error analyses are specific enough to be useful.

### ReAct: loops, early stops and context growth

The ReAct paper hand-labelled 200 HotpotQA trajectories, half from ReAct and half from chain-of-thought (CoT) reasoning without tools. Among ReAct's failures:

| Failure type | ReAct | CoT |
|---|---|---|
| Reasoning error, including failing to recover from repetitive steps | 47% | 16% |
| Search returned nothing useful | 23% | none (no search) |
| Hallucinated facts or reasoning | 0% | 56% |
| Right answer that did not match the label | 29% | 28% |

The table tells two stories. Grounding in search almost eliminated hallucination, ReAct's main advantage. But the largest failure class for ReAct is reasoning errors, which the paper describes as including loops where the model repeats an earlier thought and action and cannot get out. The second largest is a bad search result derailing the trajectory: one uninformative observation, and the next thought builds on nothing.

LLMCompiler's authors saw the same pattern and name two failure cases for ReAct: repetitive invocation of the same function, and early stopping based on partial intermediate results. The second is easy to miss. When the model sees the first of several results it needs, it may answer from that alone, because each call only decides the next step and nothing holds it to a plan that requires all of them.

The third ReAct failure is the context growth from Part 2. Every observation stays in the history, so long runs re-read stale and irrelevant output. That is a cost problem and, past some length, an accuracy problem, because models use long, distractor-heavy contexts less reliably.

### Plan-and-execute: blind plans and impossible plans

Plan-and-execute fails the opposite way. The plan is written before any observation, so it can only be as good as what the planner can foresee.

The ReWOO paper states the limit itself. In ALFWorld, a text environment where an agent must find and manipulate household objects, a planner with no knowledge of the room cannot know where the mug is. It would have to enumerate every possible location in advance, so the authors judge full up-front planning impractical where little is known about the environment before acting.

ADaPT's experiments measure the cost of that blindness. Using GPT-3.5-family models with the same executor for every method:

| Environment | ReAct | Plan-and-execute | ADaPT |
|---|---|---|---|
| ALFWorld (household tasks) | 43.3% | 43.3% | up to 28.3 points higher |
| WebShop (online shopping) | 32.0% | 17.0% | 44.0% |
| TextCraft (crafting recipes) | 19.0% | 27.0% | 52.0% |

WebShop is the clearest case. Buying the right product requires reading search results and product pages before deciding what to click, and a plan written beforehand cannot do that: plan-and-execute scored about half of ReAct. TextCraft is the reverse: crafting recipes decompose cleanly into sub-recipes, so a plan helps, and plan-and-execute beat ReAct. ADaPT, which plans only after the executor fails, beat both on all three.

```mermaid
flowchart TD
    T["Task"] -->|"try directly"| E["Executor, ReAct style"]
    E -->|"reports success"| D["Done"]
    E -->|"reports failure"| P["Planner writes 3 to 5 subtasks"]
    P -->|"each subtask, recursively"| E
```

*Decomposition happens only where execution failed, so easy tasks cost one executor run and hard ones get as many levels of planning as they need, up to a depth limit.*

The diagram shows why ADaPT adapts to both task difficulty and model ability. An executor that can do the whole task never triggers a planner. A weaker one fails, and the planner splits the task into pieces it can do. The success signal is the executor's own judgment, which the authors report closely matched the true reward in their analysis.

### What tool failures do to each

ReWOO's robustness test isolates one failure mode: every tool returns "No evidence found". On HotpotQA, ReAct's accuracy fell by 40.8 points, to zero, and its token use rose by 851 per question as it kept searching. ReWOO fell by 29.2 points and used fewer tokens. The authors' explanation is that ReAct's reasoning is built on observations, so empty observations leave it nothing to stand on, while ReWOO's solver still has the plan's reasoning and can sometimes answer from the model's own knowledge.

Read the number carefully: ReWOO still lost most of its accuracy. Plan-and-execute degrades more gracefully when tools fail, but it does not notice that they failed. It runs the whole plan on empty evidence and answers anyway, while ReAct at least sees each failure as it happens. Whether that is better depends on whether a confidently wrong answer or a wasted run costs more in the application.

The same paper found a failure common to both: extra tools hurt. Adding unneeded tools to the HotpotQA setup lowered accuracy for both loops, and in 17 of 20 inspected failures the agent had misused a tool, such as searching a restaurant directory for a celebrity.

### Plan-and-replan: thrash and stale plans

Replanning fixes plan-and-execute's blindness, and introduces two failure modes of its own. These are this article's analysis, from the mechanics above rather than a published error study.

**Replan thrash.** If the decision step replans whenever any result looks surprising, a noisy environment triggers a replan at almost every step. Part 2's cost model showed the result: more expensive than ReAct, with no gain in adaptivity. The Megagon study's design avoids this by replanning only on execution failure ("lazy" replanning), and found that enough.

**Stale plans.** If the decision step replans too rarely, the agent keeps executing steps whose premises an earlier result already contradicted. A plan to compare two products continues after the first search shows one of them is discontinued. Each step succeeds, so a failure-triggered replan never fires, and the final answer is wrong.

Both come down to the trigger. Replanning on hard failure is cheap and misses silent contradictions; replanning on any surprise catches them and thrashes. A trigger that checks whether a result breaks a stated assumption of the plan sits between the two, at the cost of a model call per check.

> **What to remember:** ReAct fails by looping, stopping early on partial results, and drowning in context. Plan-and-execute fails when the next step depends on what the last one revealed. Plan-and-replan fails by replanning too often (cost) or too rarely (stale plans).

## Part 4: Choosing a loop

The evidence points to one deciding question: can the steps be written down before any of them runs?

### When each loop wins

| Situation | Best fit | Why |
|---|---|---|
| Multi-hop lookups over a known data source | Plan-and-execute with variables | The dependency structure is knowable in advance; tokens fall 3–5× with similar accuracy |
| Many independent lookups | Graph planning with parallel execution | Independent calls run at once; latency drops with the width of the graph |
| Exploration: browsing, shopping, unfamiliar code or environments | ReAct | The next step depends on what was just seen; up-front plans scored half of ReAct on WebShop |
| Long tasks with known phases but unknown details | Plan-and-replan, replanning on failure | Plans the phases, adapts within them, replans rarely |
| Tasks of very uneven difficulty | As-needed decomposition (ADaPT style) | Pays for planning only where execution actually failed |

### The hybrid most coding agents use

Production coding agents rarely fit any one box. The common pattern is a ReAct loop that keeps an explicit plan in its context: a to-do list the model writes early, updates as it works, and checks items off. Manus describes doing exactly this with a `todo.md` file, rewritten at each step so the plan stays at the end of the context, where the model attends to it most. Anthropic's context-engineering guidance mentions Claude Code's to-do list as a form of structured note-taking.

```mermaid
flowchart LR
    T["Task"] -->|"write a short plan"| L["To-do list in context"]
    L -->|"next open item"| R["ReAct steps for that item"]
    R -->|"result"| U["Update the list"]
    U -->|"plan still valid"| L
    U -->|"assumption broken"| W["Rewrite the list"]
    W -->|"revised items"| L
```

*The plan steers the loop without replacing it: each item is executed adaptively, and the plan is rewritten only when a result breaks it.*

This hybrid takes something from each design. It keeps ReAct's per-step adaptivity, so it can explore. The plan protects against early stopping, because unchecked items remain visible, and against drift on long runs. Replanning is a cheap edit to a list rather than a new planning call with a full prompt. It does not get plan-and-execute's token savings, because every step is still a model call; it trades cost for robustness, which is usually the right trade for open-ended tasks.

### What to measure

Whichever loop is chosen, four numbers decide whether it is working, and each catches a failure from Part 3:

1. **Success rate on real tasks**, split by task type, because the right loop differs between lookup tasks and exploratory ones.
2. **Tokens and model calls per task**, which show whether a plan-and-replan agent has drifted into replanning at every step.
3. **Replans per task**, directly. A rising count is thrash; a count stuck at zero on tasks that fail may be stale plans.
4. **Repeated identical tool calls per task**, the signature of a ReAct loop that is stuck.

> **What to remember:** Plan up front when the steps can be known before acting, react step by step when they cannot, and for long open-ended work keep a plan in the context of a ReAct loop. Count replans and repeated calls to catch the failure modes.

## Trade-offs and limitations

- Most of the measurements (ReAct, ReWOO, ADaPT, LLMCompiler) were made on 2022–2023 models with few-shot prompting. Current models follow plans and recover from errors better, which may shrink every gap reported here. The 2026 Megagon study is the main evidence on current models, and it covers only well-defined data-centric tasks.
- The token arithmetic ignores prompt caching. On APIs that bill cached prefixes at a fraction of the price, ReAct's append-only history caches well and its cost disadvantage in money is much smaller than in tokens. Its latency disadvantage, one sequential model call per step, remains.
- Plan-and-execute's savings depend on tools that do not need a model call per step. If every step is an `LLM[...]` call with its own context, the savings shrink toward those of the simple plan-and-execute agent without variables.
- The failure modes of plan-and-replan (thrash, stale plans) are this article's analysis of the mechanism; no paper cited here reports their frequency.
- The benchmarks are narrow: Wikipedia question answering, a simulated shop, a text household, a crafting game. Real agents mix lookup and exploration within one task, which is the case the hybrid in Part 4 is for, and which none of these benchmarks isolates.

## Common misconceptions or mistakes

- **"Planning agents are smarter than ReAct agents."** On WebShop a plan written in advance scored 17% against ReAct's 32%. Planning wins only when the steps can be foreseen.
- **"Replanning makes plan-and-execute as adaptive as ReAct for free."** Each replan re-sends the full context and evidence. Replanning after every step costs more than ReAct, as Part 2's model shows for short tasks.
- **"Plan-and-execute is more robust to tool failures."** It loses less accuracy when tools return nothing, but it also does not notice: it runs the whole plan on empty evidence. ReAct sees each failure as it happens.
- **"Give the agent every tool it might need."** Unneeded tools lowered accuracy for both ReAct and ReWOO, mostly through tool misuse.

## Sources

- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023): https://arxiv.org/abs/2210.03629
- Xu et al., "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models" (2023): https://arxiv.org/abs/2305.18323
- Kim et al., "An LLM Compiler for Parallel Function Calling" (ICML 2024): https://arxiv.org/abs/2312.04511
- Prasad et al., "ADaPT: As-Needed Decomposition and Planning with Language Models" (NAACL 2024 Findings): https://arxiv.org/abs/2311.05772
- Wang et al., "Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models" (ACL 2023): https://arxiv.org/abs/2305.04091
- Otani et al., "Do Agents Need to Plan Step-by-Step? Rethinking Planning Horizon in Data-Centric Tool Calling" (Megagon Labs, 2026): https://arxiv.org/abs/2605.08477
- LangChain, "Plan-and-Execute Agents" (February 2024): https://blog.langchain.com/planning-agents/
- Anthropic, "Building effective agents": https://www.anthropic.com/engineering/building-effective-agents
- Anthropic, "Effective context engineering for AI agents": https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Yichao Ji, "Context Engineering for AI Agents: Lessons from Building Manus": https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
