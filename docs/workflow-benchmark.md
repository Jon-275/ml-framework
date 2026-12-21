# Compare two measured workflow revisions

The source-only renewal check captures one revision. It cannot establish a
resource change or support a capacity recommendation. Use
`scripts.benchmark_workflow.compare(plan, records, expected_digest)` for paired
observations from one controlled platform. The function checks observations
offline and never launches an experiment. The [synthetic protocol
test](../tests/test_workflow_62.py) demonstrates the record format.

Before measuring, have the operator retain the digest of the approved
`workflow-pairs/1` plan independently. Pin both Git revisions, the seed, the
machine, OS, power, filesystem, Python, lock and thread controls. For each
workload, pin the input and result identities, the matched phases and any
candidate-only phases. Label different work separately. Every matched phase
needs equivalent inputs and outputs. Keep cold process startup separate.

On the idle reference machine, collect records in `paired_order(plan)` order.
Use a fresh process for each cold call and one dedicated process per revision
for warm reuse within each cell. Retain both warmups and all 20 measured
pairs in each mode. Record process-tree peak RSS, elapsed and CPU time,
temporary and output bytes, threads, warnings and retries. Include observed
minimum available memory and scratch space. The comparison requires complete
measurements and verifies the pinned order. The operator remains responsible
for collecting and retaining the reviewed raw observations.

For the reference rehearsal, enforce a 600 second deadline, 4 GiB process-tree
limit, one compute thread, 1 GiB temporary budget and 25% memory headroom.
Reserve at least 2 GiB or the estimated scratch requirement, whichever is
larger. Abort the workload immediately on a breach or failed integrity check.
After two comparable failures, stop scaling and investigate.

Review the paired median ratio and median absolute deviation alongside both
p50 and p95 values. Investigate time increases above 15% at the median or
25% at p95 and memory or storage increases above 20%. A missing baseline or
zero denominator leaves the ratio unavailable. A partial matrix lists the
missing workloads. A complete matrix still requires independent review of
the measurements and host before publishing any operating guidance.
