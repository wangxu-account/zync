# Authentication

Lumen talks to the embedding endpoint with either a personal token or a service
account. Never put tokens directly into `workspace.toml`.

## Personal access tokens

Create a token in the web console under **Settings -> Access tokens**. Store it
in the environment variable named by `api_key_env` (by default `LUMEN_TOKEN`).
Tokens shown in the console are only visible once; rotate any token you suspect
has leaked.

## Service accounts

For scheduled indexing jobs, use a service account instead of a personal token.
Service accounts can be limited to a single workspace and to read-only source
folders. Grant the `embeddings:invoke` role and nothing else.

## Rotating a token

1. Create the replacement token and export it next to the old one.
2. Run `lumen doctor` to confirm the new token works.
3. Update the secret in your CI or deployment system.
4. Revoke the previous token in the web console.
5. Run `lumen index` once to confirm nothing else broke.
