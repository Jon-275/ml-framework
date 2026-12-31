# Changes

## 1.5.2

- Removed LightGBM, CatBoost and Prophet from the installed providers.
  This also removes the Pillow dependency. See the [upgrade guidance](SECURITY.md#dependency-advisories).
- Retained historical identifiers and blocked execution under an unsupported provider.
- Added the type marker to the reporting wheel.

## 1.5.1

- Fixed portability issues in forecast checks and workspace restore validation.
- Raised the minimum PyArrow version to 26.0.1 for the Brotli decoder fix.
- Included the Apache 2.0 license and attribution in each wheel and source archive.
- Matched the delivery package to the scikit-learn version in its renewal template.
- Added download checks and installation instructions for all six packages.

For a fresh start, [run the renewal example](README.md#try-a-renewal-model).
Before upgrading, stop workers, back up the workspace and keep the environment
that created it. Install all six packages together in a fresh environment.
Test recovery on a copy before resuming work.
