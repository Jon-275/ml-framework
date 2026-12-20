# Rehearse and reverse an ownership change

Use this source example to check a small synthetic plan in a private local workspace. It tests whether assignment records survive a round trip. It provides no estimate of sales lift or permission to update a CRM.

## Run the disposable client

Use Python 3.12 and the repository's locked dependencies. The following commands create the local environment and a temporary SQLite receiver. The example deletes that receiver when it exits. No external service is contacted by the example.

```sh
uv sync --locked
.venv/bin/python -m examples.allocation.client
```

Expect `{"counts":{"suppressed":4},"generations":[1,2],"restored":true}`. Generation 1 applies the swap. Generation 2 restores the previous owners. Replaying the original request returns its first receipt and leaves generation 2 current. The four accounts fall below the five-account reporting threshold for individual action categories.

The [fixture](../examples/allocation/client.py) starts with A and B on X and C and D on Y. Each seller has 120 service minutes and each site needs 60. A is protected. The synthetic potential totals start at 16 and 4 units. With one move the balance cannot improve at full coverage. With two moves B and D exchange owners and the totals become 10 and 10. This changes the owner of 8 of 20 potential units.

## Inspect the restricted evidence

Keep the following results private. The example retains the frozen inputs, including the prior owners, separately from the transmission.

```python
from examples.allocation.client import pack, read, sample

scenario = sample()
data = pack(scenario, "swap", 0)
checked = read(scenario, data, "swap", 0)
assert checked.diff.moved_potential == 8
assert len(checked.reasons) == 4
assert [r.potential for r in checked.balances.sellers.rows] == [10, 10]
```

The proposed `allocation-reference-v1` JSON manifest binds the proposal, prior revision, expected generation, effective interval, cutoff, input controls, policy, method and every table. The exhaustive reference uses no random seed. The reader reproduces the complete winning plan against a trusted scenario and checks canonical bytes. The sender cannot establish authority by recomputing digests.

- [Input controls](../examples/allocation/inputs.py) use exact text IDs, integer currency units, integer service minutes and UTC half-open intervals. Split changes at effective boundaries before freezing a decision.
- [Joint search](../examples/allocation/joint.py) compares boundary-first repair with joint search for tiny one-primary-per-book cases. [Balance](../examples/allocation/balance.py) reports primary workload and potential shares. [Coverage](../examples/allocation/roles.py) includes temporary and specialist service. Credit allocations use 10,000 basis points per allocated account.
- [Draft readback](../examples/allocation/plan.py) checks protected accounts, linked sites, capacity, memberships and exceptions. A partial draft can diagnose a gap. The client rejects it for simulation approval.
- [Receiver operations](../examples/allocation/proposal.py) compare the exact prior revision, owners and local authority label under a transaction. The trusted operator controls these simulated approvals. A replacement requires fresh review. A reversal needs the verified prior draft and the exact current operation.

## Resolve a refusal

Preserve the earlier receiver. Use a **new directory** for each rehearsal, including after changes to the draft database schema. There is no upgrade path for these disposable databases. If the exchange differs, compare the expected generation, scope and missing tables, then regenerate from the original reviewed inputs. If a reply was lost, reopen by operation or proposal before retrying the same request. An intervening change blocks the inverse. Review the latest generation separately.

Run the [client tests](../tests/test_client_allocation.py) and [reversal tests](../tests/test_plan_reversal.py) to reproduce the acceptance and refusal cases.

```sh
.venv/bin/python -m pytest -q tests/test_client_allocation.py tests/test_plan_reversal.py
```

For a different experiment, the [private source controls](roadmap/public-inputs.md) describe the pinned CRM extract. Only the account-frequency pattern is reused by the [market example](../examples/allocation/market.py). Staffing, workload, potential and ownership remain synthetic. Review the [scenario matrix](roadmap/next-generation/scenarios.csv) before changing a decision rule.
