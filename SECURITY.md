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
