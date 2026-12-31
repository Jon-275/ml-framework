# Security policy

Report a suspected vulnerability through [GitHub private reporting](https://github.com/Jon-275/ml-framework/security/advisories/new).
If the form is unavailable, use the contact address on the
[maintainer’s profile](https://github.com/Jon-275). Keep sensitive details
out of public issues and pull requests.

Include the package version, operating system, impact and the smallest
example that reproduces the problem using synthetic data. Remove keys,
personal details, local paths, model files and workspace contents.

Security reviews focus on the current patch of the 1.5 series. Run one
trusted writer per local workspace. Treat model files, plugins and job
providers as executable code. Use an isolated environment and keep
backups. See [workspace safety](docs/operations.md).

## Dependency advisories

The supported install excludes [LightGBM](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5)
and [Pillow](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
CatBoost and Prophet also stay outside the install because their plotting
dependencies bring in Pillow. Never load untrusted model files.

Create a fresh environment when upgrading. Keep old models and their
evidence separate. If an active model uses an unavailable provider, use a
new model ID with a matching policy or start in a separate workspace.
Validate the replacement and obtain approval before redirecting jobs.
The old ID cannot be scored or replaced in place while that model is active.
For tabular data, evaluate XGBoost or random forest with training-only
preprocessing. For forecasts, compare AutoETS or AutoARIMA with seasonal
naive over the same dates. Review errors and recalibrate before promotion.

Keep experimental providers in a separate environment. Review the full
dependency tree and audit the lock before testing one. Only a reviewed
release can restore a blocked provider to the built-in catalog.
