# ml-contracts

Typed, versioned definitions for datasets, forecasting, models and accuracy-led promotion policy. No database driver or ML algorithm dependency. `ml_contracts.sqlite.connect_sqlite` is the one way the workspace packages open SQLite (standard library `sqlite3`: busy timeout, foreign keys, WAL for writable files, a read-only mode).

`ml-contracts validate model examples/contracts/electricity-model.json`

The command validates structure and semantic consistency, not data contents, artifact authenticity or deployment. Draft contracts can validate while their activation requirements are incomplete. `ml-contracts schema model` prints JSON Schema; Python validators additionally enforce cross-field rules.
