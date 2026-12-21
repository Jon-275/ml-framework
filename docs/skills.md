# Use an AI assistant with a local project

Use these instructions when you want to ask a question in chat and keep the
model, input rows and saved results on your machine. You can also do the same
work directly in [Python, Jupyter or the terminal](workflow.md).

## Choose a skill

| Skill | Example request |
| --- | --- |
| `ml-design` | Draft a renewal ranking model using only information available today. Show me the baseline before fitting. |
| `ml-check-data` | Check the renewal data for duplicates and late features. How many accounts remain in each split? |
| `ml-run` | Run the approved design once and give me the request and run IDs. |
| `ml-score` | Use my saved classifier to score the approved batch without refitting. |
| `ml-analyze` | Explain the gain and its lower bound. Which checks could change the verdict? |
| `ml-compare` | Compare my two expense estimates on the same businesses. Is the sample large enough? |
| `ml-report` | Recreate the report from the saved analysis. |
| `ml-monitor` | Compare this batch with the validation reference. Did inputs or scores shift? |
| `ml-verify` | Verify the saved run and report before I rely on the figures. |

## Check the local setup

The project includes templates for Codex, Claude Code and Google Antigravity
with Gemini. Codex and both Antigravity clients share `.agents/skills`.
Claude Code uses `.claude/skills`. Use one project directory you control.

From the source checkout, set `project` to the absolute path of your private
project. With the clients closed, preview the files for your chosen clients.
This example lists all four. Omit the names you do not use.

```sh
.venv/bin/ml-skills plan --project "$project" --hosts codex,claude,app,agy
```

Check the proposed paths and resolve any duplicate names. To install only the
reviewed files, replace `PLAN_ID` with the identifier returned by the preview.

```sh
.venv/bin/ml-skills apply --project "$project" --plan-id PLAN_ID
.venv/bin/ml-skills verify --project "$project"
```

Verification checks local files. Open your client separately to check which
skills it recognizes. To remove the installed files, preview the same selection
with `--remove` and apply the resulting plan ID.

## Keep data local

The templates explain what to request. To execute a request, the client also
needs a local broker that limits which files and operations it may use. If you
have not connected one, run the [walkthrough](workflow.md) directly. Do not
paste row data, saved models or recovery credentials into chat.

After a disconnect, look up the original request ID before starting another
run. Check the verified report for the actual verdict and its limits.
