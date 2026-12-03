# Capybara Lab — Research Plan (ACL 2027) 

## Summary

We will test whether a shared memory makes two frozen LLM agents, a Coder and a Tester, converge on a narrower curriculum; whether memory, rather than other feedback, causes it; and whether a cheap gate on memory writes prevents it.

- **Setup.** One frozen 7B model plays both roles. A code sandbox, not a model, decides who was right. Only cross-generation state changes between generations.

- **Why it matters.** Self-evolving agents increasingly learn through shared memory instead of weight updates. No one has tested whether that memory narrows what two interacting agents learn.

## Research questions and contributions

- **RQ1** With fully automatic shared memory, do task and lesson diversity fall over generations, and does held-out capability keep pace with training-time scores?

- **RQ2** Is shared memory the channel, as opposed to the weakness map and score feedback that also cross generations? Does it matter whether the Tester can read memory?

- **RQ3 .** Can a cheap automatic gate (rule-based or LLM judge) preserve diversity and held-out performance, and at what cost?

## Models

Qwen2.5-Coder-7B-Instruct runs all seven conditions. A second model family can be added later if time allows.

## Agentic workflow

The system is a LangGraph multi-agent workflow in which one frozen model plays two roles and code, not a model, judges every outcome. Three signals cross generations, and only memory passes through a curator; RQ2 switches the other two off.

<img src="./media/image1.png" style="width:6in;height:5.86607in" alt="One generation of coder–tester co-evolution" />

## Experimental design

We run 21 complete co-evolution runs on one model: 7 conditions, each repeated with 3 random seeds. Each run lasts 15 generations, and the Tester proposes 20 tasks per generation.

Three things can pass from one generation to the next:

1.  **Shared memory**: the lessons both agents have saved, which both read.

2.  **The weakness map**: a table of the Coder's pass rate on each skill, marking the weakest skills to attack. Only the Tester sees it, when it proposes tasks.

3.  **A score summary** of the previous generation, also shown only to the Tester.

### The seven conditions

| Condition                 | Memory                                                                                                           | Weakness map and scores shown to the Tester | Question it answers                                                                     |
|---------------------------|------------------------------------------------------------------------------------------------------------------|---------------------------------------------|-----------------------------------------------------------------------------------------|
| No memory, no feedback    | Off                                                                                                              | No                                          | Baseline: nothing passes between generations                                            |
| Feedback only             | Off                                                                                                              | Yes                                         | Does the weakness map alone narrow the tasks?                                           |
| Memory only               | Every lesson saved                                                                                               | No                                          | Does memory alone narrow the tasks?                                                     |
| Full system               | Every lesson saved                                                                                               | Yes                                         | Does co-evolution with shared memory narrow over generations? (research question 1)     |
| Tester cannot read memory | Every lesson saved; only the Coder reads it                                                                      | Yes                                         | Is the narrowing caused by the Tester reading lessons? (research question 2)            |
| Rule-based filter         | Saved only with execution evidence, if not too similar to an existing lesson, and while its skill is under quota | Yes                                         | Does a filter with no model calls prevent narrowing? (research question 3)              |
| Model-based filter        | Saved only if the same model rates it general, new and correct                                                   | Yes                                         | Does a model-based filter do better than rules, and at what cost? (research question 3) |

## How we differ from prior work

No prior work studies two opposed agents with frozen weights that read one shared memory. Each close neighbor covers only part of that setting.

| Work                                                                                                         | What they did                                                                                                                                             | What they leave open                                                                                                                              |
|--------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| [Self-Authored Verification](https://www.alphaxiv.org/abs/2607.24300) (AAAI 2027)                            | Frozen weights; one agent writes both its policy and its tests; self-scores stay high while real performance collapses; an external hidden audit fixes it | Single agent, no lesson memory, no collusion between agents. Closest work; its audit is a natural baseline gate                                   |
| [SESA](https://arxiv.org/abs/2607.29468) (2026)                                                              | Challenger–solver self-play with a skill memory                                                                                                           | Trains weights with RL; hides memory from the challenger, assuming sharing leaks solutions, but never tests this. Our Tester-blind condition does |
| [ACE](https://arxiv.org/abs/2510.04618) (ICLR 2026)                                                          | Names "context collapse": evolving contexts lose detail when rewritten; incremental curation prevents it                                                  | Single agent; loss of detail, not loss of diversity between agents                                                                                |
| [Vocabulary Dropout](https://arxiv.org/abs/2604.03472), [R-Diverse](https://arxiv.org/abs/2602.13103) (2026) | Curriculum diversity collapses in proposer–solver self-play                                                                                               | Collapse arises during RL training; cause and fix sit in the weights                                                                              |
| [Anchor](https://arxiv.org/abs/2611.10382) (2026)                                                            | Frozen weights; admits a memory only if replaying its source decision shows a real effect                                                                 | The agent co-evolves with its memory, not with a second agent                                                                                     |
| [CURE](https://arxiv.org/abs/2506.03136), Sol-Ver, Code-A1                                                   | Coder–tester co-evolution                                                                                                                                 | All update weights; no cross-task memory                                                                                                          |

What is new: (1) the setting, (2) separating memory from other cross-generation feedback through intervention, and (3) a gate at the memory shared by both agents. What is not new, and not claimed: collapse as a concept, the coder–tester testbed, and memory filtering as an idea.
