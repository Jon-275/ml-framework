# Run and review a renewal model

Can activity observed today help rank accounts by whether they renew tomorrow?
Use one synthetic project to check the data, fit a model, compare it with the
training renewal rate and reopen the same evidence from Python or Jupyter.
A favorable validation result permits review only.

## Prepare the files

Use the [source setup](install.md#run-the-examples-from-source) or an isolated
installation of the delivery package with the notebook extra. For the commands
below, start at the checkout root with a fresh private directory. Keep the
variables in one shell. For an installed copy, set `bin` to the absolute path
of that environment's executable directory.

```sh
bin="$PWD/.venv/bin"
tool="$bin/ml-delivery"
w=work/design
d="$w/decisions/renewal-review"
"$tool" --workspace "$w" init --example renewal-review --rows 1500
"$tool" --workspace "$w" workflow draft --template renewal --output "$d/model.yaml" --request-id example1
"$tool" --workspace "$w" workflow validate "$d/model.yaml"
"$tool" --workspace "$w" workflow preview "$d/model.yaml"
```

The saved draft uses JSON syntax, which is valid YAML. Keep identifiers and UTC
timestamps quoted. Use simple filenames relative to the draft. Neither validation
nor preview opens the CSV. Check the 24-hour horizon, observation time, label
delivery time and availability of each feature. The example fixes logistic
regression at a limit of 300 iterations.

See [how to choose a model and edit the settings](design.md).

## Inspect the source

Run the data check only after approving access to the CSV.

```sh
"$tool" --workspace "$w" workflow --json check-data "$d/model.yaml"
```

Look for **1,500 accepted and zero rejected**. The proposed split uses 900
training, 300 validation and 300 reserved audit observations. An exit code of
zero can accompany `data_valid: false`. Resolve the grouped issues before fitting.
The workflow rejects both copies of an ambiguous key. The
[ten-row example](data.md#catch-two-common-errors) therefore has seven accepted
and three rejected rows, including the late feature.

## Run locally and verify

Move into the example directory for the rest of the guide. Keep the workspace
and request ID fixed across clients. Use the same private workspace to recover a
lost reply, including when a notebook kernel stops.

```sh
cd "$d"
work=work/renewal
"$tool" --workspace "$work" workflow --json run model.yaml --request-id renewal01
"$tool" --workspace "$work" workflow --json status --request-id renewal01
```

Save the returned `run_id`. Replace `RUN_ID` with that value.

```sh
"$tool" --workspace "$work" workflow --json verify --run-id RUN_ID
```

Verification checks the recorded inputs, prediction panel, analysis and
presentation. Read the validation gain, its lower bound, support and any
blockers before the verdict. The audit outcomes remain reserved. Ranking
performance alone cannot establish the effect of contacting accounts.

Follow the [worked report](reports.md) to check the figures and decide what to do next.

### Python

Start the environment's Python interpreter in the example directory. Repeating
the unchanged request reopens the run. To recover after the source moves,
start with `Workflow.open` and use the stored request ID.

```python
from ml_delivery import Workflow

design = Workflow.load("model.yaml", workspace="work/renewal")
design.validate().require_valid()
inspection = design.check_data().require_valid()
print(inspection.details["split_counts"])
result = design.run(request_id="renewal01").require_success()

session = Workflow.open(workspace="work/renewal")
known = session.status(request_id="renewal01").require_success()
verified = session.verify(run_id=known.require_run_id()).require_success()
print(verified.decision)
print(verified.report().markdown)
```

### Jupyter

Copy the [renewal notebook](../examples/notebooks/renewal.ipynb) beside
`model.yaml`. The installed package also includes the cleared notebook.

```sh
"$bin/python" -c 'from importlib.resources import files; from pathlib import Path; Path("renewal.ipynb").open("xb").write(files("ml_delivery").joinpath("notebooks", "renewal.ipynb").read_bytes())'
"$bin/jupyter" notebook renewal.ipynb
```

Select the same environment's kernel. Run the cells in order with
`choice = "local"`. Confirm the run ID, report ID and verdict match the CLI.
After restarting the kernel, the **Reconnect** cell verifies the saved result
without reading the original CSV. For inspection and editing alone use the
[starter notebook](../examples/notebooks/start.ipynb).

The edit changes only the iteration limit to 400. Confirm the difference and
use a fresh request ID for this new configuration. Reusing `renewal01` with
changed inputs returns a conflict. Check the original status before retrying.

## Queue the edit

After the notebook writes `revised.yaml`, return to the example directory in
the same shell. Submission freezes the approved inputs. A separate local worker
must process the queue. In this fresh workspace the worker takes the one job.

```sh
"$tool" --workspace "$work" workflow --json preview revised.yaml --against model.yaml
"$tool" --workspace "$work" workflow --json submit revised.yaml --request-id job02
"$tool" --workspace "$work" workflow --json worker --once
```

Replace `JOB_ID` with the value from submission. A wait timeout leaves the job
intact. Check its state before starting any new work.

```sh
"$tool" --workspace "$work" workflow --json wait --job-id JOB_ID --timeout 60
```

## Follow up

Use the [monitoring notebook](monitor.md) to score a later batch without
outcomes and inspect changes in the input and score distributions. Monitoring
alone cannot tell you whether accuracy changed.

See [the nine assistant skills](skills.md) for examples and local access requirements. Installing
the instructions grants no permissions. Keep customer rows, labels, models
and private recovery files out of chat. No step here activates a model.
