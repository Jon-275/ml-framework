# Review cost and verification

Keep the [verification workflow](../../../.github/workflows/verify.yml).
Run focused tests in each worktree, combine related work within the size
limit and check the combined source locally before requesting remote review.
Keep the required checks on each PR and each merge. No remote jobs were
requested for this local roadmap.

## Historical cost

Each row is one successful `check` job on December 19, 2026 UTC. The
retained all-attempt job records show attempt 1 only. One submitted
revision per PR gave two review rounds across the two PRs. Each merge
had the same Git tree as its submitted revision. These are elapsed job
seconds. Queue time, billing, dependency graph updates and local work
are outside this measure.

| PR | Event | Run | Commit | Tree | Start to finish UTC | Seconds |
| --- | --- | --- | --- | --- | --- | ---: |
| 15 | PR | 50545289511 | 81d93cf9ec | 4c7fe39bd19e | 22:02:18–22:08:39 | 381 |
| 15 | main | 50545970896 | 713b34cff7 | 4c7fe39bd19e | 22:09:00–22:14:33 | 333 |
| 16 | PR | 50547390761 | f194dc0737 | 786a2af0a744 | 22:22:53–22:30:07 | 434 |
| 16 | main | 50548162329 | 31461ca949 | 786a2af0a744 | 22:30:45–22:37:55 | 430 |

The [release record](../README.md) counts 714 seconds through publication.
Record maintenance added 864, giving 1,578 across four jobs. Subtracting
both main jobs would remove 763 seconds in this sample. This calculation
assumes equivalent environments and trust. The records establish neither.
Two pairs cannot predict future cost.

## Reuse decision

| Change or failure | Required response |
| --- | --- |
| Base moved or resulting tree differs | Reconcile the base, check the actual combined source and refresh review. |
| Lock, workflow, actions or permission changes | Recreate the environment and verify under the new definition. |
| Runner image, interpreter, tool versions or external inputs differ or are unknown | Treat results as distinct. A matching tree alone cannot establish equivalence. |
| A check failed, stopped, timed out or was skipped | Keep the attempt. Diagnose it and require a complete successful run on the corrected revision. |
| Identical inputs with successful checks | Keep both gates. Any future reuse needs separate review of provenance, event trust and required status behavior. |

PR concurrency can cancel superseded work. Main revisions run independently.
Record the revision, tree, event, attempts and elapsed job seconds on every
future round. Review all replies before the next push. The earlier size
exception was specific to the 1.0 integration.
