# Build territories and assign accounts

A sales manager needs to cover every eligible account, protect existing
relationships and keep workloads within available hours. A drawn boundary
alone cannot tell the manager whether anyone can serve the territory.

Use the [source checkout](install.md#run-the-examples-from-source) for
this local exercise. The allocation example lives in the repository.
It uses synthetic accounts and a disposable receiver. It makes no CRM changes.

## Start with the market

Choose one effective period and a cutoff for the information you may use.
Keep account IDs, sites, eligible sellers, required skills, current owners,
work minutes and potential in consistent units. Record exclusions and
unknown values separately. A missing potential is different from zero.

1. Group sites that must share an owner. If territories must be connected,
   record which sites are neighbors.
2. Remove forbidden assignments. Apply protected ownership, regional
   restrictions, skills and any approved exceptions for that period.
3. Construct candidate boundaries. Check for an eligible seller for each
   territory, then verify the assignments together. Include specialist
   time when checking capacity.
4. Compare the current assignment with feasible alternatives. Review
   uncovered groups and moved relationships before comparing balance.

## Why an even split can fail

Four sites form a chain, A — B — C — D. Each needs 60 minutes. Two sellers,
X and Y, each have 180 minutes. A requires X and B requires Y. C and D
can use either seller. Each seller covers one connected territory.

| Boundary | Result |
| --- | --- |
| AB / CD | A and B require different sellers in the same territory. |
| ABC / D | The same conflict remains. |
| A / BCD | X covers A in 60 minutes. Y covers B, C and D in 180 minutes. |

If Y loses one hour, total capacity is still 300 minutes for 240 minutes
of work. Yet X cannot reach C or D from A without crossing B. At least
one site must wait. Keep it in the exception queue and review staffing
or the boundary rule. [See the two coverage cases](../tests/test_joint_allocation.py).

## Decide whether a swap is worth the disruption

In a separate example, each seller has 120 minutes. Every account needs
60 minutes. A must stay with X. Potential is measured in synthetic units.

| Account | Potential | Current owner | Proposed owner |
| --- | ---: | --- | --- |
| A | 9 | X | X |
| B | 7 | X | Y |
| C | 3 | Y | Y |
| D | 1 | Y | X |

One transfer would overload its recipient. Two transfers exchange B and D.
Potential changes from 16 and 4 to 10 and 10. Both sellers still use
120 of 120 minutes. The move affects $(7+1)/20=40\%$ of potential even
though each seller’s total changes by only six units.

### Measure load and balance separately

For seller $j$, divide assigned service minutes $M_j$ by available
minutes $C_j$. Peak utilization is the highest ratio across serving
sellers. For a fully covered market with known potential, compare each
primary owner’s share of potential with their share of primary capacity.
Here $V_j$ is the potential assigned to owner $j$.

$$
U_{\max}=\max_j\frac{M_j}{C_j},\qquad
D=\max_j\left|\frac{V_j}{\sum_k V_k}-\frac{C_j}{\sum_k C_k}\right|
$$

Here peak utilization stays at 1. The largest gap falls from
$|16/20-120/240|=0.30$ to zero. That is a 30 percentage point reduction
in imbalance. Coverage stays at four. The example supplies no estimate
of increased sales.

Run this in the project Python environment from the repository root.

```python
from dataclasses import replace
from examples.allocation.client import sample
from examples.allocation.joint import search

for limit in (1, 2):
    result = search(replace(sample(), max_moves=limit)).joint
    print(limit, result.rows, result.moves, result.peak, result.deviation)
```

With one move allowed, expect zero moves and a gap of `3/10`. With two
allowed, expect two moves and a gap of `0`. The search checks complete
coverage first. The default then favors balance over disruption among
otherwise comparable feasible results. With `continuity_first=True`,
retaining owners takes precedence over balance.

## Rehearse the change and undo it

```sh
.venv/bin/python -m examples.allocation.client
```

Expect `{"counts":{"suppressed":4},"generations":[1,2],"restored":true}`.
The [client](../examples/allocation/client.py) checks the draft and
applies the swap at generation 1. A separate inverse restores the original
owners at generation 2. The aggregate omits individual categories below
the five-account reporting threshold. The temporary database is removed
when the example ends.

For a review, retain the exact starting assignment, proposed changes,
affected owners, constraints and approval. If a reply is lost, look up
the operation before retrying. Stop if the market, approval or current
generation differs. Never overwrite an intervening decision to force a
reversal.

The exhaustive example targets small markets. For a large market, report
the queue and capacity violations alongside the search limit. A search
that stops early cannot certify the best assignment or prove that complete
coverage is impossible.

[Compare outreach priorities](decisions.md) · [User guide](README.md)
