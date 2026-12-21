# Check a renewal design before fitting

Use this checkout with the [source setup](install.md#run-the-examples-from-source).
The example asks whether activity known at observation time can improve tomorrow’s
renewal ranking. It checks the design and the source data. It stops
before training, scheduling or release.

## Create the example

Start at the repository root. Use an unused private directory and keep
the variables in the same shell. The first command prepares 1,500
synthetic accounts. The second saves a draft beside the generated CSV.

```sh
tool=.venv/bin/ml-delivery
w=work/design
d="$w/decisions/renewal-review"
"$tool" --workspace "$w" init --example renewal-review --rows 1500
"$tool" --workspace "$w" workflow draft --template renewal --output "$d/model.yaml" --request-id example1
```

The draft uses JSON syntax, which is valid YAML. You can add comments
when writing a new YAML file. Keep identifiers and UTC timestamps quoted.
Use simple filenames in the same directory. A file cannot grant access.
Keep private recovery records alongside the saved draft. If a reply is
lost, repeat the identical request. A name conflict stops the write.

## Review settings and authorize inspection

```sh
"$tool" --workspace "$w" workflow validate "$d/model.yaml"
"$tool" --workspace "$w" workflow preview "$d/model.yaml"
```

Check the 24-hour horizon, the outcome date and the availability of each
feature at observation time. The example uses logistic regression with
a limit of 300 iterations and compares against training prevalence. Neither command
opens the CSV. A missing provider or different installed version stops
validation. The data check currently supports renewal classification.

Only after approving the source, run the inspection.

```sh
"$tool" --workspace "$w" workflow --json check-data "$d/model.yaml"
```

Expect **1,500 accepted and zero rejected**. Look for 900 training,
300 validation and 300 reserved audit records. These counts are
provisional. They show how the data would be split. They say nothing
about the accuracy of predictions.

Use `workflow --json` for scripts. Exit 2 means the operation failed.
An inspection can return exit 0 with `data_valid` false. In that case
review the grouped issues before proceeding. The workflow rejects both
copies of an ambiguous key. On the [ten-row example](data.md#catch-two-common-errors)
that means seven accepted and three rejected, including the late feature.
The separate `inspect-data` command counts the first copy as valid.

## Edit in Jupyter

Copy the [starter notebook](../examples/notebooks/start.ipynb) into the
example directory and open it with the project kernel. Use the source
environment or the delivery package with its notebook extra.

```sh
cp examples/notebooks/start.ipynb "$d/start.ipynb"
.venv/bin/jupyter notebook "$d/start.ipynb"
```

Read the cells in order. The last cell saves a new draft with a
400-iteration limit. Check that only this setting changed and that the
printed configuration ID matches the CLI result.

```sh
"$tool" --workspace "$w" workflow --json preview "$d/revised.yaml" --against model.yaml
```

For the same check in Python, start in the example directory.

```python
from ml_delivery import Workflow

design = Workflow.load("model.yaml", workspace="work")
design.validate().require_valid()
checked = design.check_data().require_valid()
print(checked.details["split_counts"])
```

## Use an authorized assistant

The local skill bundle includes design and inspection instructions.
A host needs a restricted operator broker before it can invoke either
operation. A successful installation alone grants no permissions.
If a broker is unavailable, use the local workflow above. Never send
raw customer rows, labels or private files into a chat. Run the
[training example](data.md#train-on-a-larger-file) separately if needed.
