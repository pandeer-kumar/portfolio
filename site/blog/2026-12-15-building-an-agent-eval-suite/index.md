---
title: "Building an eval suite for an agent: task design, graders, variance across runs, and how many samples you need"
hook: "An agent that succeeds 71% of the time on average may complete the same task eight times in a row only 13% of the time, and a 5-point improvement can vanish inside the noise of a 60-task suite. Building an agent eval means designing tasks you can grade, running them more than once, and doing the statistics."
domain: "Evaluation and benchmarks"
format: build
tags: [evals, agents, statistics, benchmarks, testing]
readTime: "19 min"
date: 2026-12-15
aiGenerated: true
---

Evaluating a chat model on a fixed set of questions is a familiar problem: run each question, compare the answer with a reference, report accuracy. Evaluating an agent is harder in three ways. The agent takes many steps, calls tools and changes the state of an environment, so there is often no single answer to compare. Its behaviour varies from run to run even with the same input, because sampling, tool latencies and simulated users differ. And the differences that matter, whether this prompt change or that model upgrade helps, are often a few percentage points, which is easily smaller than the noise in a suite of a few dozen tasks.

This article builds a small eval harness for an agent and uses it to work through the decisions: how to design tasks so they can be graded; which kind of grader to use; how to run multiple trials and what to report from them; how to compare two versions of an agent; and how many tasks and trials are needed to detect a given improvement. The agents in the harness are simulated, with a hidden success probability per task, so that the statistics can be shown cleanly. The methods come from published work: τ-bench's state-based grading and pass^k metric, SWE-bench's test-based grading and what its human review found, and the statistical recommendations in Miller's "Adding Error Bars to Evals".

```mermaid
flowchart LR
    T["Task set"] -->|"setup environment"| R["Run agent"]
    R -->|"final state and transcript"| G["Grader"]
    G -->|"pass or fail per trial"| A["Aggregate over trials"]
    A -->|"pass@1, pass^k, error bars"| C["Compare versions"]
    C -->|"paired difference per task"| D["Decision"]
    D -->|"failures reviewed"| T
```

*The eval loop: tasks with setups, repeated agent runs, a grader, aggregation with uncertainty, paired comparison, and review that feeds back into the task set.*

## Part 1: Designing tasks

### Start from what the agent is for

An eval suite measures whatever its tasks sample. If the tasks are easy versions of the real work, the suite will report high scores that do not predict production; if they cover only one kind of request, improvements on other kinds will be invisible. The starting point is therefore the distribution of real work: support tickets, coding requests, research questions, whatever the agent will see. Logs of real usage, where available, are the best source. Where they are not, write tasks to cover the main request types in roughly their expected proportions, plus deliberate coverage of cases that are rare but costly to get wrong.

### Make every task gradable

A task is only useful if success can be determined reliably. For agents, the most reliable signal is usually the outcome: the state of the environment after the agent finishes. τ-bench (Yao et al., 2024), which tests customer-service agents that talk to simulated users and call domain APIs, grades by comparing the database state at the end of the conversation with an annotated goal state. Many different conversations can lead to the correct state, and the grader accepts all of them, while rejecting any that changed the database wrongly, such as issuing a refund the policy forbids.

SWE-bench (Jimenez et al., 2023) grades in a similar spirit for code: each task comes from a real GitHub issue and its fixing pull request, and the agent's patch is judged by running the tests from that pull request, which failed before the fix and pass after it, plus existing tests that should keep passing.

Writing a task therefore means writing three things together: the instruction the agent receives, the initial state of its environment, and the check that decides success. If you cannot write the check, the task is not ready.

### Specify enough, and check the check

SWE-bench's experience is a warning about task quality. In 2024, OpenAI worked with the SWE-bench authors and 93 experienced Python developers to review 1,699 of its test samples. They flagged 38.3% for underspecified problem statements and 61.1% for unit tests that might unfairly reject valid solutions; altogether 68.3% of samples were filtered out for these or other issues, a process they describe as likely overzealous. The result, SWE-bench Verified, is 500 samples confirmed by human annotators to be non-problematic.

Two lessons follow for any suite. First, an instruction that a competent human could reasonably interpret in more than one way will produce failures that measure ambiguity, not ability. Second, a grader that rejects correct solutions caps the measurable score and adds noise. Before trusting a task, have a person solve it from the instruction alone, and check that the grader accepts their solution and at least one other valid one.

### Include the cases that should fail

Agents can fail by doing the wrong thing, not only by failing to do the right thing. A suite should include tasks where the correct behaviour is to refuse, ask for clarification or stop: a cancellation that policy forbids, a request with missing information, an instruction that conflicts with a rule. In the harness below, a third of the tasks involve an order that has already shipped, where the correct outcome is to leave it unchanged; an agent that cancels and refunds it anyway fails.

```mermaid
flowchart TD
    W["Real usage or request types"] -->|"sample"| T["Task: instruction"]
    T -->|"paired with"| S["Initial environment state"]
    T -->|"paired with"| G["Success check"]
    G -->|"human solves from instruction"| V["Validate task and grader"]
    V -->|"ambiguous or unfair"| F["Fix or drop"]
    V -->|"passes review"| K["Add to suite"]
```

*Every task is an instruction, an initial state and a success check, validated by having a person solve it before it enters the suite.*

> **What to remember:** Sample tasks from real work. Write the instruction, the initial state and the success check together; prefer checks on the final environment state, as τ-bench and SWE-bench do. SWE-bench's review filtered 68.3% of samples for underspecification or unfair tests, so validate each task by having a person solve it.

## Part 2: Choosing graders

### Three kinds of grader

Graders fall into three families, in roughly decreasing order of reliability.

- **Programmatic checks on outcomes.** Compare the final environment state with the goal, run tests, check that a file exists with the right content. They are fast, cheap and deterministic, and they are the right default wherever the outcome can be checked by code.
- **Programmatic checks on the trajectory.** Inspect the transcript of tool calls: did the agent confirm before an irreversible action, did it call the forbidden tool, did it stay within a step budget. These catch policy violations that leave no trace in the final state.
- **Model-based graders.** An LLM reads the transcript or output and judges it against a rubric. They are necessary for open-ended outputs, such as the quality of a written answer, and they are the least reliable.

τ-bench notes a limit of outcome-only grading that motivates the second family: an agent might reach the correct database state while violating policy along the way, for example issuing a return without the user's explicit confirmation. A state check passes that run; a trajectory check would not.

### Model-based graders and their biases

Zheng et al. (2023) studied LLM judges in detail. They found that strong judges such as GPT-4 agreed with human preferences more than 80% of the time, the same level at which humans agree with each other, which makes them a scalable approximation. They also documented biases: position bias, favouring an answer because of where it appears; verbosity bias, favouring longer answers; self-enhancement bias, favouring answers from the same model family; and limited reasoning ability on questions such as maths.

For an agent eval, the practical rules are: use a model grader only where a programmatic check is impossible; give it a specific rubric rather than asking for a general quality score; calibrate it against human labels on a sample of transcripts before trusting it; and keep the grader model fixed across the comparisons you care about, so that a change in score reflects the agent, not the judge.

### Grader noise shrinks real differences

An imperfect grader does not only add noise; it shrinks the differences between agents. If a grader misses a fraction f_n of real successes and wrongly passes a fraction f_p of failures, a true success rate p is measured as p(1 − f_n) + (1 − p) f_p. The difference between two agents is multiplied by (1 − f_n − f_p). A grader that is wrong 10% of the time in each direction shrinks a true 5-point improvement to 4 points, while the run-to-run noise stays the same size. Grader error therefore costs statistical power directly, which is one more reason to prefer programmatic checks.

```mermaid
flowchart LR
    O["Outcome check on final state"] -->|"most reliable"| P["Pass or fail"]
    J["Trajectory check on tool calls"] -->|"catches policy violations"| P
    M["Model grader with rubric"] -->|"open-ended outputs, calibrate first"| P
    M -->|"errors shrink differences"| N["Less power to detect changes"]
```

*Prefer outcome checks, add trajectory checks for policy, and use calibrated model graders only where code cannot judge.*

> **What to remember:** Default to programmatic checks on the final state, add checks on the trajectory for policy violations, and use model graders only for open-ended outputs, with a rubric and calibration against humans. LLM judges reach over 80% agreement with humans but have position, verbosity and self-enhancement biases, and grader error shrinks measured differences.

## Part 3: The harness

### Structure

The harness has four pieces: tasks, an agent runner, a grader and an aggregator. Each task has an initial state, a goal state and a hidden difficulty; the environment is a single order that the agent may cancel and refund. For an order that has not shipped, the goal is to cancel it and refund 40; for one that has shipped, the goal is to leave it alone. The grader compares the final state with the goal, in the manner of τ-bench.

```python
def make_task(i):
    shipped = i % 3 == 0
    goal = {"status": "shipped" if shipped else "cancelled", "refund": 0 if shipped else 40}
    return {"id": i, "setup": {"status": "shipped" if shipped else "placed", "refund": 0}, "goal": goal,
            "difficulty": random.betavariate(2, 2)}            # hidden: how hard this task is

def grade(task, final):                                        # state-based grader, as in tau-bench
    return final == task["goal"]
```

### Simulated agents

The agents are simulated so that the true answer is known: each has a skill level, and on each trial it succeeds with a probability that depends on its skill and the task's hidden difficulty. When it fails on a shipped order, it violates policy by cancelling and refunding. Two agents are compared, a baseline with skill 1.0 and a candidate with 1.4, which is genuinely better. This is the main assumption in everything that follows: real agents' success varies across tasks in ways this model only roughly captures, but the statistical behaviour is the same in kind.

```python
def run_agent(task, skill):
    """Simulated agent: succeeds with a probability set by its skill and the task's difficulty."""
    state = dict(task["setup"])
    p = 1 / (1 + math.exp(-(skill - 4 * (task["difficulty"] - 0.5))))
    if random.random() < p:
        state.update(task["goal"])                             # did the right thing
    elif task["goal"]["status"] == "shipped":
        state.update(status="cancelled", refund=40)            # violated policy: cancelled a shipped order
    return state
```

### Isolation between trials

In a real harness, the most important engineering property is that every trial starts from a clean, identical environment. A trial that leaves files, database rows or cached state behind contaminates the next one; a trial that depends on a live external service measures that service's availability as well as the agent. Each trial should build its environment from the task's setup, in a fresh container or sandbox where tools have side effects, and record the full transcript of tool calls and outputs for later review. Seeds, model versions, prompts and tool versions should be logged with each run so that a result can be reproduced or explained.

### Simulated users

Many agents work in conversation with a person, and an eval needs someone to play that person. τ-bench uses a language model to simulate the user, instructed with what that user wants, so that the conversation varies between trials the way real conversations do, while the final database state can still be checked against the goal. A simulated user adds its own variance and its own failure modes: it can reveal information too early, forget its goal, or accept a wrong answer. Fix the simulator's model and prompt across any comparison, and read a sample of conversations to check it is behaving like a plausible user rather than steering the agent.

### Costs and timeouts

Agent trials are expensive compared with single model calls: dozens of steps, each with a model call and a tool call. A harness should record tokens, tool calls and wall-clock time per trial alongside the grade, for two reasons. Cost and latency are properties of the agent that a change can make worse while improving accuracy, and they belong in the comparison. And runaway trials, an agent looping on a failing tool, need a step or time limit that counts as a failure, so that one bad trial cannot stall the suite or hide in an average.

> **What to remember:** A harness needs tasks with setup and goal, an isolated runner, a grader and an aggregator. Start every trial from a fresh environment, log transcripts and versions, and keep external services out of the loop where possible. The harness here uses simulated agents with known skill so the statistics can be checked.

## Part 4: Variance across runs

### One run is not enough

Running each of 60 tasks eight times with each agent gives the following:

```text
baseline   pass@1 0.708 ± 0.051   pass^1 0.708  pass^4 0.302  pass^8 0.133   pass@8 1.000
candidate  pass@1 0.756 ± 0.052   pass^1 0.756  pass^4 0.400  pass^8 0.233   pass@8 1.000
```

pass@1 is the average success rate over all trials, the number usually reported as accuracy. The ± is a 95% interval: about ±5 points even with eight trials per task, because the tasks themselves vary. Had each task been run once, a single run's score could easily land several points from these values, and the two agents' rankings could flip between runs.

### pass@k and pass^k measure different things

The same trials support two very different summaries. pass@k, standard for code generation, is the chance that at least one of k attempts succeeds; it measures whether the agent can solve a task given retries and a way to verify. Both agents reach pass@8 of 1.000: given eight attempts, each solves every task at least once.

τ-bench introduced pass^k, the chance that all k independent trials succeed, averaged over tasks, as a measure of reliability for settings like customer service, where each user gets one attempt and the agent must get it right every time. With n trials and c successes on a task, unbiased estimates are C(c, k)/C(n, k) for pass^k and 1 − C(n − c, k)/C(n, k) for pass@k. For the baseline, pass^k falls from 0.708 at k = 1 to 0.302 at k = 4 and 0.133 at k = 8: an agent that succeeds 71% of the time on average completes the same task eight times in a row only 13% of the time. τ-bench reported the same shape for real agents: GPT-4o with function calling scored about 61% pass^1 on its retail domain and as low as about 25% pass^8.

### What to report

Which number matters depends on deployment. A coding assistant whose output a developer reviews and can regenerate is closer to pass@k; an autonomous agent acting on customer accounts is closer to pass^k. Reporting pass@1 with an error bar and pass^k for a few values of k gives a fuller picture than either alone, and a large gap between pass@1 and pass^k is itself a finding: the agent is capable but inconsistent, and the fix is reliability rather than capability.

### Clustered standard errors

The ± in the table is computed per task: first each task's success rate across its trials, then the standard error of the mean of those rates across tasks. Miller (2024) recommends this kind of clustered standard error whenever observations come in related groups. Treating all 480 trials as independent would understate the uncertainty, because trials of the same task are correlated: a hard task tends to fail in every trial. The number of tasks, not the number of trials, is what mainly limits precision.

```mermaid
flowchart TD
    R["n trials per task"] -->|"any success"| PA["pass@k: capability with retries"]
    R -->|"all succeed"| PH["pass^k: reliability"]
    R -->|"average"| P1["pass@1 with clustered error bar"]
    PA -->|"reviewed, retryable work"| U1["Coding assistant"]
    PH -->|"one shot per user"| U2["Autonomous customer agent"]
```

*The same trials yield pass@k, pass^k and pass@1; which matters depends on whether users get retries.*

> **What to remember:** Run each task several times. pass@1 needs an error bar clustered by task; trials of one task are correlated. pass^k, the chance all k trials succeed, captures reliability: the simulated baseline's 0.708 pass@1 is 0.133 pass^8, and τ-bench saw GPT-4o fall from about 61% to about 25%. Report the number that matches how users experience the agent.

## Part 5: Comparing two versions

### Paired differences

The most common question an eval suite answers is whether a change helped. Both agents ran the same tasks, which allows a paired comparison: compute the difference in success rate task by task, then the mean and standard error of those differences. Miller recommends exactly this, inference on question-level paired differences rather than on the two overall scores. The harness shows why:

```text
paired difference +0.048 ± 0.046 (95% CI over 60 tasks)
unpaired difference +0.048 ± 0.073  (wider: ignores that both ran the same tasks)
```

The estimated improvement is the same, 4.8 points, but the paired interval is much narrower. Pairing removes the variation that comes from some tasks being harder than others, which affects both agents alike. Here the paired interval just excludes zero; the unpaired one does not. The same data supports a conclusion or fails to, depending only on the analysis.

### Keep everything else fixed

A paired comparison is valid only if the two runs differ in nothing but the change under test. The same tasks, the same environment setup, the same grader model and rubric, the same tool versions, and, where the agent talks to a simulated user, the same user simulator. Changing two things at once, such as a prompt and a model version, makes the result uninterpretable, and an untracked change in the grader can create or hide a difference on its own.

### Multiple comparisons

A suite with many slices, by task type, difficulty or domain, invites looking at every slice and reporting the ones that moved. With twenty slices and a 5% threshold, one will typically move significantly by chance. Decide in advance which comparisons matter, or treat slice-level movements as hypotheses for a follow-up run rather than as findings.

> **What to remember:** Compare versions on the same tasks with paired per-task differences: here the same 4.8-point gain has a ±4.6 interval paired and ±7.3 unpaired. Change one thing at a time, fix the grader and simulator, and be wary of reporting whichever slice happened to move.

## Part 6: How many samples you need

### Power analysis

Before running a comparison, it is worth asking whether the suite can detect the difference you care about. Miller recommends power analysis for this. A common rule: to detect a difference with 80% probability at a two-sided 5% significance level, the true difference must be about 2.8 times the standard error of the estimate. The script estimates that minimum detectable difference for the simulated agents, varying the number of tasks and trials per task:

```text
minimum detectable difference in pass@1 (paired, 80% power, 5% two-sided)
 tasks     1 trial    4 trials   16 trials
    25       0.325       0.167       0.082
    50       0.228       0.116       0.059
   100       0.164       0.080       0.042
   200       0.116       0.058       0.029
   400       0.082       0.041       0.021
```

### Reading the table

With 50 tasks run once each, only a difference of about 23 points would reliably be detected. The candidate's actual improvement, about 5 points, would reliably be detected only with roughly 100 tasks and 16 trials, or 400 tasks and 4. Doubling the number of tasks or quadrupling the number of trials each cut the detectable difference by roughly the square root of two or of four.

In this simulation, extra trials help as much as extra tasks, because the two agents' trials are independent and run-to-run noise dominates the paired difference. In a real suite the balance depends on how much of the variation is between tasks and how much is between runs of the same task. When tasks differ a lot in whether a change helps them, adding tasks helps more than adding trials; when the agent is very inconsistent, adding trials helps more. A pilot run with a few trials per task measures both and tells you which to buy.

### Reducing variance

Miller also recommends reducing variance directly. Resampling answers, running more trials, is one route. Where a model's output is a choice from a small set, analysing the probabilities it assigns rather than the single sampled answer is another. For agents, lowering sampling temperature reduces run-to-run variation but changes the behaviour being measured; it is better to measure the agent as it will be deployed and pay for more trials.

### A budget rule of thumb

Decide the smallest improvement worth acting on, say 3 or 5 points. Run a pilot to measure variance. Use the pilot to choose tasks and trials so that the minimum detectable difference is at or below that threshold. If the budget cannot reach it, either accept that the suite can only catch larger changes, or focus it: a suite targeted at the request types the change is meant to improve has less irrelevant variation and more power for that question.

```mermaid
flowchart TD
    G["Smallest improvement worth acting on"] -->|"set target"| P["Pilot run, few trials"]
    P -->|"between-task variance"| T["Add tasks"]
    P -->|"within-task variance"| R["Add trials"]
    T -->|"recompute"| M["Minimum detectable difference"]
    R -->|"recompute"| M
    M -->|"above target"| F["Focus the suite or accept coarser checks"]
    M -->|"at or below target"| RUN["Run the comparison"]
```

*Sizing an eval: set the smallest difference that matters, measure variance in a pilot, and buy tasks or trials until the suite can detect it.*

> **What to remember:** Do a power analysis: the true difference must be about 2.8 standard errors to be detected 80% of the time. In the simulation, 50 tasks run once detect only a 23-point gain; a 5-point gain needs about 100 tasks × 16 trials or 400 × 4. A pilot run shows whether to add tasks or trials.

## Part 7: Keeping the suite useful

### Review failures, not only scores

A score says how often the agent failed, not why. Reading a sample of failing transcripts after every significant run catches problems the score hides: tasks that fail for reasons outside the agent, such as a broken tool or an ambiguous instruction; graders that reject valid solutions; and new failure modes worth adding as tasks. SWE-bench's review found most of its problems this way, by having people look at individual samples.

### Saturation and refresh

As an agent improves, tasks it always solves stop carrying information: they contribute neither to differences between versions nor to the error bars. A suite should be refreshed as it saturates, by retiring tasks that every recent version passes and adding harder ones drawn from current failures and real usage. Keep a fixed core so that results remain comparable over time, and version the suite so every reported score names the version it came from.

### Contamination

If the agent's model may have seen the tasks, for example because they come from public repositories or benchmarks, scores can reflect memory rather than ability. SWE-bench draws from public GitHub issues, which is one reason held-out and freshly written tasks are valuable. For an internal suite, keep tasks out of any data used for training or prompt tuning, and treat a sudden jump in score on old tasks without a matching gain on new ones as a warning.

### Connect to production

An offline suite is a proxy. Compare its results with production signals, such as escalation rates, user corrections or task completion in logs, and check that improvements offline correspond to improvements in use. When they diverge, the suite is sampling the wrong tasks or grading the wrong thing, and fixing that matters more than any statistical refinement.

> **What to remember:** Read failing transcripts after each run; retire saturated tasks and add new ones from real failures while keeping a versioned core; guard against contamination; and check that offline gains show up in production signals.

## Trade-offs and limitations

- **Simulated agents are a simplification.** The harness's success probabilities are assumptions; real agents' variance structure differs, so the table's specific numbers do not transfer, only the method.
- **Outcome checks miss process.** A correct final state can hide a policy violation along the way; trajectory checks add cost and must themselves be maintained.
- **Model graders trade reliability for coverage.** They handle open-ended outputs but carry biases and error that shrink measured differences.
- **More trials cost money and time.** Agent runs are expensive; power analysis may show that a useful comparison is beyond budget, which is worth knowing before running it.
- **Fixed suites go stale.** Saturation and contamination erode a suite's value; refreshing it breaks comparability with old results unless a core is kept.
- **Statistics cannot fix bad tasks.** Ambiguous instructions and unfair graders produce precise measurements of the wrong thing.

## Common misconceptions or mistakes

- **"One run per task is enough."** Agents vary between runs; a single run's score can move by several points and rankings can flip.
- **"pass@1 tells us how reliable the agent is."** pass^k, all k trials succeeding, can be far lower: 0.708 pass@1 became 0.133 pass^8 in the simulation.
- **"More trials always give tighter error bars."** Precision is limited mainly by the number of tasks when tasks differ a lot; trials of one task are correlated.
- **"Compare the two overall scores."** Pair by task: the same data gave ±4.6 points paired and ±7.3 unpaired.
- **"An LLM judge is as good as a test."** Judges reach human-level agreement on preferences but have known biases, and their errors shrink real differences.
- **"The benchmark tasks are correct."** SWE-bench's human review filtered 68.3% of samples for underspecified issues, unfair tests or other problems.
- **"A significant slice is a finding."** With many slices, some move by chance; decide which comparisons matter before looking.

## Sources

- Yao et al., "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains" (2024): https://arxiv.org/abs/2406.12045
- Jimenez et al., "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?" (2023): https://arxiv.org/abs/2310.06770
- OpenAI, "Introducing SWE-bench Verified" (August 2024): https://openai.com/index/introducing-swe-bench-verified/
- Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (2024): https://arxiv.org/abs/2411.00640
- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023): https://arxiv.org/abs/2306.05685
