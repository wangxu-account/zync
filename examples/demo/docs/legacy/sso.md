# Legacy SSO notes

Single sign-on was removed in release 2.0. This page is kept so that older
deployments can still find the migration steps.

## Why it was removed

The old SSO flow stored a shared signing key next to the workspace data. That
made key rotation slow and meant a copied workspace could impersonate users to
the identity provider. The new OIDC integration replaced it and is documented
in the deployment guide.

## Migration checklist

- Create an OIDC application with the redirect URI from `lumen auth show`.
- Export the legacy users with `lumen auth export --format csv`.
- Import the CSV during the first OIDC login window.
- Remove the old signing key from the secret store.
