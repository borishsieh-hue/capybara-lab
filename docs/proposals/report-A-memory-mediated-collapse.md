# Master's Report Proposal A — Memory-Mediated Collapse

Nov 30, 2026 · @boris

**Proposed title:** Does Shared Memory Narrow What Co-Evolving Agents Learn? Memory-Mediated Collapse in Training-Free Coder–Tester Co-Evolution

**Student:** Cheng-Chin (Boris) Hsieh · **Course:** INF 398R, Spring 2027 · **Supervising faculty:** Professor Abhijit Mishra · **Second reader:** Professor Chan Young Park

## Topic

This report asks whether a memory shared by two LLM agents narrows what they learn, and why. Self-evolving agents increasingly improve without weight updates by saving lessons to a memory and retrieving them later. When two agents with opposed roles share that memory, it may become a channel through which their tasks and lessons converge.

I study this in coder–tester co-evolution: one frozen model plays a Tester, which proposes coding tasks and adversarial tests, and a Coder, which solves them; a code sandbox judges every outcome. The report addresses two questions:

1.  Does fully automatic shared memory make tasks and lessons less diverse over generations, and does real capability keep pace with in-loop scores?

2.  Is memory the cause, rather than other feedback that passes between generations, and does it matter whether the Tester can read memory?

## Research methods

I compare five conditions, each run for 15 generations of 20 tasks with 3 random seeds:

| Condition                 | Memory                                      | Weakness map and scores shown to the Tester |
|---------------------------|---------------------------------------------|---------------------------------------------|
| No memory, no feedback    | Off                                         | No                                          |
| Feedback only             | Off                                         | Yes                                         |
| Memory only               | Every lesson saved                          | No                                          |
| Full system               | Every lesson saved                          | Yes                                         |
| Tester cannot read memory | Every lesson saved; only the Coder reads it | Yes                                         |

- **Measures.** Diversity of tasks and lessons (Vendi score on sentence embeddings, spread across skills, share of near-duplicate lessons); real capability on held-out LiveCodeBench problems the loop never sees.

- **Lesson analysis.** Two raters label 100 sampled lessons as general, task-specific, duplicate or wrong, blind to condition, to identify which kinds of lessons precede narrowing.

- **Statistics.** Mixed-effects models of diversity by memory, feedback and generation; a lagged model linking memory redundancy to next-generation diversity; bootstrap confidence intervals.

- **Robustness.** If time allows, the full system and the baseline are rerun on a second model family.

## Tentative timeline

| When          | Milestone                                                                |
|---------------|--------------------------------------------------------------------------|
| December 2026 | Pilot of the four memory and feedback conditions; preregister hypotheses |
| January 2027  | Main runs and held-out evaluation                                        |
| February 2027 | Statistical analysis and lesson labeling                                 |
| March 2027    | Full draft to supervising faculty and second reader                      |
| April 2027    | Revisions; poster abstract and poster session                            |
| May 2027      | Final report (at least 10,000 words) submitted                           |

## Relation to the joint project

This report is part of a joint research project with Chitse Chiang, whose companion report studies how to gate what enters the shared memory. The testbed was built jointly, and some experimental runs are shared between the two reports. This report is responsible for the phenomenon and mechanism questions above, the lesson analysis and the statistical modeling. Both reports will cite the co-authored paper that combines the results.
