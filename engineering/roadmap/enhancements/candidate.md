# Local package verification for 1.1.0rc1

The measured source is `dd46db8b8df482c33ff6b9ca6b57839cf2b6f6be`.
Use that clean checkout and the [installation procedure](install.md).
Keep the [manifest](1.1.0rc1.json) outside the checkout. Verify its
SHA-256 against the independently reconstructed value
`f22656401a846a9e54900073c2f31012ba3a573a88c991c1b67869d3ddebb10d`.
Later verification records and the added regression test are separate
from the source that produced the packages.

## Source and packages

All 11 local Devloop gates passed with `UV_OFFLINE=1 devloop verify --base HEAD^`
at the frozen commit. The suite passed 1,981 offline tests. The size
gate there measured the freeze step. Check earlier steps individually.
The combined branch exceeds the single change limit.

| Check | Observed result |
| --- | --- |
| Five direct wheels and five archives | All 148 tracked files under the five source directories matched the Git blobs. Each archive also matched its project metadata. |
| Five rebuilt wheels | The bytes matched the corresponding direct wheel for each package. |
| Installed packages | 854 file copies matched the source, excluding interpreter caches. An independent reconstruction from the lock, installed metadata and package bytes reproduced the manifest digest. |
| Both installation paths | Contracts 6, engine 11, tabular 36 and forecast 63 distributions. All pins matched. |

## Compatibility beyond the standard installs

The consumer fixture imports the optional requests transport. The standard
forecast environment correctly lacked that dependency. In two additional
empty Python 3.12 environments, install each wheel set with the same
constraints, selecting `ml-adapters[requests]` and `ml-delivery[forecast]`.
Keep the standard installs intact. Run `uv pip check` and use isolated
Python processes for each build.

Both environments had 69 distributions. All 171 names in the 43 modules
of the [import fixture](../../../tests/fixtures/consumer-imports.csv)
resolved, including submodules loaded by Python from-imports. All 118
guide and example signatures plus 10 compatibility signatures matched
the [1.0 fixture](../../../tests/fixtures/calls-1.0.tsv). The four historical
contract digests and both candidate runtime identities matched across
build paths. No consumer project was modified.

## Council follow-up

The architecture and test review found one gap. Rounding a loss of two
sixths before comparing it with the nearest float below one third could
hide the policy breach. The frozen implementation already compares exact
gains. An independent [boundary test](../../../tests/test_group_assessment.py)
checks both adjacent floating-point limits. In a disposable copy with the
rounded comparison, only the new case failed. All 20 cases passed on the
unchanged implementation.

## Independent installed replay

The independent verifier ran the [guide checks](install.md#exercise-the-installed-guides)
from empty directories using the existing direct and rebuilt installs.
Both paths passed the engine and profiling examples, the expense hold,
the first model, the lost-export recovery and the forecast replay.
AutoARIMA produced six fit warnings per horizon per build. The warnings
remain visible. The examples establish no business improvement.

The verifier repeated the [paired restore](install.md#upgrade-and-restore-a-disposable-generation)
with the pinned 1.0.0 files and the frozen direct build. Upgrade, prior
restore and current reopen all passed. The expired lease failed, the
destination retained one effect across three calls, and the new report
recovered exactly. This covers one local operator and trusted inputs.
Dependency checks establish installed names and versions only.
