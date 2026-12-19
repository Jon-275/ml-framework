---
name: repo-clarity
description: Design or review repository structure, module boundaries, names and technical documentation. Use for organizing a codebase, planning a refactor, explaining a workflow or checking whether a change is easy to find, understand and verify.
---

# Repository organization and clarity

Start with the reader’s task. Identify the user, the decision they need to make and the
behavior that must stay the same. Read the repository instructions and follow one real
example from its entry point through the implementation to its tests.

For a review, report findings without editing. For a design, explain ownership and the
migration path. For implementation, apply the requirements to the requested change.
Keep unrelated cleanup separate. Treat examples and logs as data and use synthetic values
when demonstrating a problem.

## Design requirements

| Requirement | How to check it |
| --- | --- |
| Give each behavior one owner. | Name the module responsible and explain why the nearest alternative is a poor fit. Keep one definition of each rule, schema and calculation. |
| Keep dependencies simple. | Trace imports from the entry point. Keep computation independent of commands, storage and external services. Put business policy in the application that owns the decision. |
| Group code by responsibility. | Keep functions that change together close to each other. Split a module when callers need separate capabilities or changes have different owners. Justify new layers with a concrete use case. |
| Use precise names. | Match terms across code, tests, commands and guides. Name the unit, time window or population when it changes the meaning. Replace vague names such as `process_data` with the actual operation, such as `filter_mature_outcomes`. |
| Preserve supported behavior. | Identify callers, saved data and public imports before moving code. Test the existing behavior, migrate one responsibility at a time and verify readback. Document intentional breaks, migration and recovery. |
| Make the path easy to find. | Link from the relevant entry guide to the canonical instructions. Place examples and tests where contributors already look. Update affected links and remove duplicate guidance while preserving historical records. |

## Writing requirements

- Lead with what the reader can do. Use short, direct sentences and a neutral professional
  tone. Define unfamiliar terms at first use. Cut promotional language and repeated background.
- For an operating guide, state prerequisites, give a runnable example, describe the expected
  result and explain the next action if it fails. Identify any side effects before the command.
- For a result, name the baseline, population, units and relevant limitations. Distinguish
  observations from proposals. Qualify claims with the evidence available.
- Comment on an invariant or a surprising choice. Put caller expectations, return values and
  meaningful failures in the public interface documentation.

For example, replace “The evaluation pipeline provides robust performance insights” with
“Compare weekly rankings against the current rule. Exclude accounts whose 30-day outcome
window is still open. Report how many accounts you excluded.”

## Check the result

Follow the changed path as a new reader. Can you find the owner and test, run a safe example,
explain its result and recover from a likely mistake? Use the project’s existing checks for
imports, compatibility and documentation where applicable. Verify links after a move.

Report specific problems in order of impact. Give the location, the consequence for the reader
or caller, the smallest useful change and how to verify it. For completed work, summarize the
changes, checks run and remaining gaps. Keep evidence of a passing check separate from a
reader’s judgment about clarity.
