# Contributing

Start with a small example that shows what you expected and what happened.
Use synthetic data and remove private details from logs. Follow the
[security policy](SECURITY.md) for vulnerabilities.

1. Fork the repository and create a branch from main.
2. Set up Python 3.12 and uv using the [source instructions](docs/install.md).
   Use the branch you created for development.
3. Add a test that reproduces the issue. Keep business policy in the
   application that uses the framework.
4. Run the checks below and follow the [engineering guide](engineering/README.md)
   for schema changes, package builds and installed examples.
5. Open a pull request explaining the problem, the change and how you
   tested it. Include any impact on saved workspaces.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked python -m pytest -q -m 'not network'
```
