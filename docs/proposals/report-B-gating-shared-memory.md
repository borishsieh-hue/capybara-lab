# Master's Report Proposal B — Gating Shared Memory

Nov 30, 2026 · @boris

**Proposed title:** Gating Shared Memory in Self-Evolving Agents: Design and Cost Trade-offs of Memory Curation

**Student:** Chitse Chiang · **Course:** INF 398R, Spring 2027 · **Supervising faculty:** Professor Abhijit Mishra · **Second reader:** Professor Chan Young Park

## Topic

This report asks how to decide which lessons a self-evolving agent should save to memory, and what each way of deciding costs. Agents that learn without weight updates write lessons to a memory and retrieve them later. Saving every lesson risks filling memory with duplicates and narrow or wrong lessons, while checking every lesson costs model calls, time, or human effort.

I study this in coder–tester co-evolution, where one frozen model plays a Tester and a Coder that share memory and a code sandbox judges every outcome. The report addresses two questions:

1.  Which memory gates preserve task diversity and real capability, compared with saving every lesson?

2.  How do the gates trade effectiveness against cost, and how should their settings be chosen?

## Research methods

I design and compare four memory gates against saving every lesson, each run for 15 generations of 20 tasks with 3 random seeds:

| Gate               | How it decides whether a lesson is saved                              | Cost per lesson       |
|--------------------|-----------------------------------------------------------------------|-----------------------|
| Rule-based filter  | Execution evidence, similarity to existing lessons, a per-skill quota | No model calls        |
| Model-based filter | The same model rates generality, novelty and correctness              | One model call        |
| Replay check       | Saved only if replaying the decision it came from changes the outcome | Extra replay calls    |
| Hidden-test audit  | Saved only if it does not lower performance on a hidden problem set   | Extra evaluation runs |

- **Settings sweep.** For the rule-based filter, vary the similarity threshold and the per-skill quota to find the settings that keep diversity highest at the lowest rejection of useful lessons.

- **Measures.** Diversity of tasks and lessons, real capability on held-out LiveCodeBench problems, and cost per lesson in tokens and wall-clock time.

- **Gate accuracy.** Compare each gate's accept and reject decisions with 100 hand-labeled lessons to see which kinds of lessons each gate lets through.

- **System design.** Document the agentic workflow: roles, tools, state machine, sandbox and how the gate plugs into the memory path.

## Tentative timeline

| When          | Milestone                                                   |
|---------------|-------------------------------------------------------------|
| December 2026 | Implement the rule-based and model-based filters            |
| January 2027  | Implement the replay check and hidden-test audit; main runs |
| February 2027 | Settings sweep, cost measurement and gate-accuracy analysis |
| March 2027    | Full draft to supervising faculty and second reader         |
| April 2027    | Revisions; poster abstract and poster session               |
| May 2027      | Final report (at least 10,000 words) submitted              |

## Relation to the joint project

This report is part of a joint research project with Cheng-Chin (Boris) Hsieh, whose companion report studies whether and why shared memory narrows what the agents learn. The testbed was built jointly, and some experimental runs are shared between the two reports. This report is responsible for the design, implementation and evaluation of the memory gates and for the system architecture. Both reports will cite the co-authored paper that combines the results.
