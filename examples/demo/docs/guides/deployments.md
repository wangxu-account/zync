# Deployments

Lumen is embedded in your own process, so "deploying" mostly means publishing a
new build of the CLI and the service that wraps it.

## Environments

| Environment | Purpose              | Embedding endpoint         | Retention |
| ----------- | -------------------- | -------------------------- | --------- |
| dev         | Experiments          | local Ollama               | 7 days    |
| staging     | Release candidates   | internal gateway           | 30 days   |
| production  | Customer traffic     | internal gateway, canaried | 13 months |

## Health checks

Expose a `/healthz` endpoint that checks three things before returning `200`:

- the workspace manifest can be opened for reading;
- the vector index reports at least one row;
- the last successful sync is newer than the alert threshold.

A failed embedding provider should return `503` with a short reason. Do not
include tokens or document text in the response body.

## Rollback procedure

Every deployment keeps the previous release directory. To roll back, point the
`current` symlink at the previous directory, restart the service and run
`lumen verify` to confirm the index still matches the manifest.
