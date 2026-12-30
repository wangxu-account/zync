# On-call runbook

This runbook is for the person holding the pagers. Follow it in order and write
down timestamps as you go; the postmortem is much easier with a timeline.

## Before you start

Confirm which workspace is alerting and whether the latest deployment changed
the embedding model, the chunking settings or the vector table. Those three
changes all invalidate the index and require a rebuild before normal syncs can
continue.

## Triage checklist

1. Open the dashboard and note the error rate for the last thirty minutes.
2. Check whether the embedding provider answers a manual request.
3. Run `lumen verify` on the affected workspace and inspect the report.
4. If vectors are missing, run `lumen repair`; if the configuration changed,
   coordinate a rebuild window with the workspace owner.
5. Post a short status update in the incident channel.

## Escalation

Escalate to the platform team if the provider is unavailable, if `repair` does
not converge after two attempts, or if more than one workspace is affected.
Include the workspace name, the snapshot id you rolled back to and the exact
error message in the escalation.
