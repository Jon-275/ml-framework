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

The tabular tools install [LightGBM](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5).
Train models locally and never load an untrusted model or checkpoint.
The plotting dependencies also install [Pillow](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
Avoid running ImageMath expressions on untrusted inputs. Review both
advisories before using these packages in a shared environment.
