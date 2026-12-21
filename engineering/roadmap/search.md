# Freeze a model search before fitting

Use this M15a design to agree on a comparison before anyone sees scores.
The application owner chooses the population, metric, baseline and budget.
The operator records those choices with the source revision, data and
runtime identities, ordered parameters, complete keys, eligibility times
and fold membership. Keep identifying records in the
[private workspace](trust.md). Freeze the record before dispatch.

## Separate selection from later evidence

Use a target-free roster to plan the outer split. Remove gaps and copy
only retained fit observations into development. A trial receives only
its training features and labels and its validation features. A separate
scorer compares predictions to development labels. Give neither one
a reader, workspace or reference to the reserved data. Refit all
[transformations](../history.md#compare-the-three-training-paths)
inside each fold. Whole-panel training and calibration helpers inspect
rows outside a trial. Keep them out of the search.

Reserve later observations for [calibration](../monitoring.md#check-calibration-on-later-outcomes)
where applicable and the [final comparison](inference.md). If any trial
sees reserved information, stop, preserve the evidence, discard the
selection and obtain a fresh final cohort.

## Frozen synthetic plan

This single-operator exercise uses the engine at `67e4319` on Python
3.12.16 with the locked dependencies and scikit-learn 1.9.1. Run serially
with one numerical thread. The split seed is 42. The grid and solver
are deterministic. The identities below cover different inputs. Split
membership alone cannot identify changed feature values or labels.

| Input | SHA-256 |
| --- | --- |
| Dependency lock | `65bbce22ecd9aa780c6947a3d03caaf2640b1dfde410c78663e40e7e43680784` |
| Local runtime | `b3a873ca116f4dbc3f07b5d55dc61a03f035a5b42fdda41953a16735ab55def1` |
| Roster split | `c6aa8485cffb5509365655b5491c43f6b9840c37ac0ed10c07723282ca26f0cf` |
| Development table and schema | `a0ff4edd4efa1d257c831d5d529578b669a709380b60361e37c13823280ec574` |
| Starting ridge contract | `a337ca5a3328169a272327d0458efe2d9fbd41ee3b0ac1bf8fba166522dced34` |

The `search-roster` has one observation at midnight UTC per day.
Period 0 is January 1, 2026. The timestamp `at` is the whole key.
The last period is 19. Reserve 20% each for validation and final
review, with a two-period label horizon. Development comprises 0–10,
gaps are 11 and 15, validation is 12–14 and final is 16–19.

Only development has model data. In `search-panel`, the sole feature
`x` and target `y` are floating-point period numbers. The feature is
known at the observation time. The outcome matures 36 hours later.
Require every training label strictly before the first validation
instant of its fold. Score both folds when all six labels are mature,
before period 12. All ranges include their endpoints.

| Fold | Fit | Gap | Score |
| --- | --- | --- | --- |
| 1 | 0–3 | 4 | 5–7 |
| 2 | 0–6 | 7 | 8–10 |

Use the published ridge contract with solver `lsqr`. Prepend the
[search space](../../packages/ml_framework/src/ml_framework/search_space.py)
default to the two-point grid. Map only `estimator__alpha` to the contract
parameter `alpha`. Dispatch 1.0, 0.001 and 100.0 in that order.

Minimize mean absolute error in target units across all six validation
keys. Give each key equal weight. Compare with each fold's training
median. Use unrounded scores. Exact ties go to the earlier candidate in
the frozen list, regardless of completion order. Missing, duplicate,
unexpected or nonfinite results disqualify the entire candidate.
Withhold selection if none qualify.

For an independent check let m be the training mean and n the training
count. Standardization gives the one-feature ridge prediction
`m + (x − m) × n / (n + alpha)`. Require every prediction and error
to match within absolute tolerance 1e−12, with zero relative tolerance.

## Account for every start

Allow at most three starts, one per candidate and two fits per start.
The full exercise has 60 elapsed seconds from first dispatch. Charge
each start before work. Failures, interruptions and timeouts consume a
slot. Never launch at or after the deadline. Withhold late results.
Report completed, failed, interrupted and timed-out starts separately
with the number of unused slots. Do not replace a failed candidate.

A restart must preserve consumed starts and elapsed time. Stop on a
changed plan, runtime, fold or input. Retain the original ledger and
restore the reviewed inputs. Use a separate frozen plan for a changed
experiment. M15b covers durable resumption and M15c covers the final
read.

## Reproduce the engineering review

After syncing the locked checkout, run
`devloop tasks verify --task search-budget`. The [rehearsal](../../tests/test_search_design.py)
uses synthetic data in memory. It creates no trial ledger and does not
read a live workspace. Check the aggregate errors below before treating
the run as a match.

On December 19, 2026 UTC, the local engineering review froze this plan
at `b1423e9` before fitting. All 127 focused checks passed at `92ecdea`.
Three candidates completed in six fits before the deadline. There were
no failed, interrupted, late or unused starts in the numerical run.
All 18 predictions matched the formula. The median baseline error
was 5.25. The table rounds to nine decimal places.

| Start | Alpha | Mean absolute error |
| --- | ---: | ---: |
| 1 | 1.0 | 0.825000000 |
| 2 | 0.001 | 0.000990870 |
| 3 | 100.0 | 4.967199856 |

Start 2 ranked first on development data. The source recorded 11
development reads and zero reserved reads. The test observed the
training and prediction keys at each pipeline call. An intentional
reserved read in a separate control raised an error. Changed keys and
changed development values stopped the exercise. Simulated failures
and deadlines checked slot accounting separately.

Review found that the table digest sorts observations before hashing.
A source could return the right rows in the wrong order and move a future
observation into training. The rehearsal now verifies the exact timestamp
sequence before fitting. It also checks every returned error against its
key. Both fault injections failed after the repair. The three original
scores were unchanged.

This checks the design under a trusted local runtime. It cannot establish
isolation from arbitrary code, termination of an overlong fit, recovery
after process loss or performance on new observations.

## Resume a development search

M15b adds a [private delivery module](../../packages/ml_delivery/src/ml_delivery/selection.py)
for serial temporal Ridge regression. Specify the built-in `lsqr` solver
and distinct alpha values. Use a trusted host and a private local directory
per experiment. The operator supplies
only the ordered development table, one row per timestamp. Remove unrelated
frame metadata and check all labels before freezing. Keep reserved
data out of the process. Retain the source, lock file, outer roster,
reviewed plan and its pin separately.

1. Build a `Plan` with the ordered model contracts, number of folds,
   seed, label availability times, scoring cutoff, source, dependency lock
   and outer split digests, and total seconds. Each configuration gets
   one start. Supply a strictly later availability time for every label.
2. Call `freeze(plan, rows)` before fitting. Keep its returned pin. It
   binds the plan, current runtime, development table, ordered keys and
   reconstructed purged folds. The operator must verify the supplied
   source, lock and outer split identities separately.
3. Call `run(directory, plan, rows, pin)` once. The worker holds the
   local job and coordinator locks and replaces `search.json` atomically.
   Treat predictions in that file as private. Allow time for fitting
   and storage. A running estimator can overrun the deadline. Late
   predictions cannot win.
4. After interruption, wait for the worker to exit. Call the same
   function with `resume=True`. An unfinished start becomes interrupted.
   The original deadline includes downtime. Preserve the ledger on a
   missing file, clock reversal, digest mismatch or invalid result.
   Restore the reviewed inputs and consistent directory together.
   Never start over in place to regain slots.

Review `attempts` in zero-based plan order, including all failed,
interrupted and timed-out starts. Check `unused` and the training-median
baseline. The reader recomputes each saved mean absolute error and
derives the winning contract from eligible scores. If `winner` is
`None`, withhold selection. An integrity check cannot authenticate
the writer or detect restoration of an entire earlier directory.

### Reproduce process loss

Run `devloop tasks verify --task bounded-search` with Python 3.12 and
the locked checkout. The [tests](../../tests/test_search_resume.py)
use temporary directories, real ridge fits and separate simulated
failures. The automated run at `a36b824` on December 19, 2026 UTC
reproduced the 18 M15a predictions within 1e−12 and baseline 5.25.

| Forced process exit before fitting | Completed | Interrupted | Winning alpha |
| --- | ---: | ---: | ---: |
| None | 3 | 0 | 0.001 |
| Start 1 | 2 | 1 | 0.001 |
| Start 2 | 2 | 1 | 1.0 |

All three runs had zero failures, timeouts and unused starts. Reopening
the recovered results required no fits. With a simulated restart exactly
60 seconds after a charged first start, one interruption and two unused
slots left no winner. Separate checks exercised competing callers,
damaged records and failed writes on either side of replacement.
The clock and filesystem must be trusted. The search has no authority
to read final outcomes or release a model. M15c covers final evaluation.

The follow-up at `a794ed1` repeated the drill and tightened admission.
A seed for temporal splits cannot control a stochastic estimator. A
factory can also change behavior without changing its fingerprint.
The search therefore rejects both, along with paused models, duplicate
effective alpha values, missing targets and integer labels that would
lose precision on conversion. The timeout test now crosses the deadline
on the last prediction. A late result still earns no score.

At `2b42a31`, all 19 restart tests passed. Use a plain column index
without extra metadata. Supply native integer or floating labels up to
binary64 precision. Text, Decimal, boolean and missing labels are refused.
This prevents distinct labels from sharing a pin after rounding and keeps
unused category metadata out of training.

## Audit the selected model once

Run `devloop tasks verify --task final-selection` in the locked checkout
with Python 3.12. The [automated drill](../../tests/test_final_selection.py)
uses a disposable synthetic cohort. It binds one ticket to the selected
model and assessment plan, checks the exact development ledger and spends
the ticket under lock before the fit or any request for outcomes.

On December 19, 2026 UTC, the ten cases at `d3eda12` passed. One fit and
one batch read covered periods 16 through 19. With alpha 0.001 the mean
absolute error was 0.00113626 versus 12.5 for the development median.
All four rows belong to one series. The two-unit minimum blocked inference.

Retries after a lost acknowledgment read the existing receipt. Competing
callers could not start a second fit. Failure during fitting, reading,
checking keys or saving the result left a spent ticket. Without a valid
receipt the drill withheld the result on every retry. The development
ledger stayed unchanged. Use fresh outcomes for a new selection.

The ticket belongs to this drill. The assessment function receives
outcomes from its caller and cannot stop earlier access. The exercise
assumes a trusted workspace with no restoration of an unspent ticket.
It gives no evidence of production access controls or model readiness.

At `de897f1`, all 11 cases passed. The drill now counts calls at the
estimator and verifies that a directory sync failure prevents both the
fit and the read, including on retry.
