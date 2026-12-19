# Check a reserved cohort before local activation

For binary classification and regression, select `"lifecycle": "active"` in the **contract before fitting** to require a second test. This name requests the stricter local release path. Only the registry can say which artifact is active. Use the verified baseline returned by [freeze-reference](binary-demo.md). Retain the original draft and write a separate contract. Review the policy and source before running it.

```sh
set -eu
w=$(mktemp -d)
m=models/synthetic-renewal/logistic-regression.json
p=models/synthetic-renewal/policy.json
ml-delivery --workspace "$w" prepare-demo
ml-delivery --workspace "$w" run --model "$m" --policy "$p" --snapshot synthetic-v1-1500-7-db --run-id draft
ml-delivery --workspace "$w" freeze-reference --model "$m" --policy "$p" --run-id draft > "$w/development.json"
python - "$w" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
model = json.loads((root / "development.json").read_text())
model["lifecycle"] = "active"
(root / "review.json").write_text(json.dumps(model))
PY
ml-delivery --workspace "$w" run --model "$w/review.json" --policy "$p" --snapshot synthetic-v1-1500-7-db --run-id final
ml-delivery --workspace "$w" activate --model "$w/review.json" --policy "$p" --run-id final
ml-delivery --workspace "$w" active-model --model-id synthetic-renewal
```

Read `activated` and `active` first. The original `decision` describes validation. If validation clears the policy, the same fitted artifacts and policy must also pass on `holdout`. Check `holdout.decision`, event counts, gain and lower bound. A losing comparison consumes the reserved observations and leaves the registry pointer unchanged. A transaction failure commits neither claims nor release. Retry an interrupted request with the same operation ID. A new operation needs unused data.

The control database tracks observations by dataset ID and full primary key across runs in this workspace. Preserve those identities. Keep the database and journal files with the workspace. For random and entity splits, reserved entities must be absent from both models’ training and validation data. See the [separate validation rules](entity-evidence.md). Temporal splits can use earlier observations of the same entities. The source owner must verify historical availability and label maturity. A local check cannot detect outside tuning, relabeled data, or an independent evaluation in another workspace. Avoid inspecting audit labels or tuning on the score export.

Existing `development` demos still use validation alone. Once a reserved comparison is recorded for the model, development contracts cannot replace it. Legacy active tabular receipts can be inspected, but missing reserved evidence stops governed use of those active contracts. Rehearse a fresh release in a separate workspace before upgrading. Forecasting retains its existing rolling backtest. No local activation authorizes customer actions.

If the reserved classification sample contains only one class, the receipt records `only_one_class` without assigning a score. A blocked holdout causes scheduled activation to report failure. When a model has reserved review history, rollback can restore only a verified active contract with reserved evidence. If the previous release is a development model, suspend automated use and prepare a qualified replacement.
