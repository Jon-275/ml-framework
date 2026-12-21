# Read an analysis report

Start with the question at the top of the report. Then check what the model
was compared with, how much it improved and how much evidence supports that
improvement. A successful run means the analysis finished. The verdict tells
you what the evidence supports.

## Find the report

After [running and verifying the renewal model](workflow.md#run-locally-and-verify),
look at `details.locators` in the verified result. The paths start at the
workspace you passed to `--workspace`. Open `report.md` to read the analysis.
Use `report.json` for the underlying values and the identifiers needed to
match the report to the run. In Python, `verified.report().markdown` returns
the text of the verified report.

| Section | What to check |
| --- | --- |
| Decision summary | Which method is favored, what is missing and what to do next. |
| Data and design | Population, dates, outcome, baseline and the counts used at each stage. |
| Performance | Candidate and baseline values, direction, gain, minimum gain and uncertainty. |
| Diagnostics and risk | Warnings, thin samples, excluded groups and reasons a value is unavailable. |
| Action and reproducibility | Permitted use and the saved identifiers for reopening this result. |

## Work through the renewal example

The [YAML walkthrough](workflow.md) asks whether today's activity helps rank
tomorrow's renewals. The baseline assigns every account the training renewal
rate. It ties every pair, so its area under the receiver operating characteristic
curve (ROC AUC) is 0.5. A larger AUC means the model more often ranks an
account that renews above one that does not.

| Validation result | Value | How to read it |
| --- | ---: | --- |
| Accounts | 300 | Each account contributes one observation in this example. |
| Smaller outcome group | 145 | Both outcome groups clear the required count of 100. |
| Model AUC | 0.8610 | The model orders about 86% of unlike pairs correctly, giving half credit for ties. |
| Baseline AUC | 0.5000 | The constant score carries no ordering information. |
| Gain | 0.3610 | Subtract the baseline AUC from the model AUC. |
| One-sided 95% lower bound on gain | 0.3258 | Compare this conservative estimate with the required gain of 0.0200. |

The report uses 1,000 resamples. It keeps each account's observations together
and compares both methods on the same sampled accounts. The lower bound clears
the minimum and the sample meets the support rule. The verdict is **eligible
for review**. The 300 audit observations remain unused.

An AUC of 0.8610 does not mean that 86.10% of accounts will renew. It also
cannot tell you whether contacting an account changes the outcome.

## Read the units and direction

For a metric where higher is better, gain equals candidate minus baseline.
For an error where lower is better, reverse the subtraction. In the
[expense example](compare.md#measure-expense-error), an error of $5 falls
to $2. The gain is $3 per business. Only six independent businesses contributed
data, so the decision stays on hold even though the gain exceeds the $1 target.

Small errors can appear in scientific notation. If a model assigns probability
0.99 to an event that occurs, its squared error is

$$
(0.99-1)^2 = 0.0001 = 1.0 \times 10^{-4}.
$$

A JSON value of `1e-4` means the same thing. Use the full value when checking a
threshold. The displayed figures above are rounded for reading. A blank or
withheld value is unknown and must never be counted as zero.

## Choose the next step

| Verdict | Next step |
| --- | --- |
| `eligible_for_review` | Check the assumptions and cost of a wrong decision before using the result. |
| `retain_baseline` | Keep the reference method. Inspect the gain and its lower bound before revising the model. |
| `blocked` | Read the blockers. Correct missing evidence, inadequate support or data issues before comparing again. |
| `unavailable` | Check what the run was asked to do. A batch without labels can produce scores without measuring accuracy. |

[Review a shift](monitor.md) · [Record a final evaluation](audit.md) · [Recover a workspace](workflow-recovery.md)
