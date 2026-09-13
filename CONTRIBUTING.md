# Contributing

## Workflow

1. Create a short-lived branch: `feat/*`, `fix/*`, `exp/*`, or `docs/*`.
2. Keep one experiment hypothesis per pull request.
3. Run the synthetic tests and privacy audit locally.
4. Open a pull request; do not push directly to `main`.
5. Obtain at least one review from another team member.
6. Squash merge after checks pass and conversations are resolved.

## Pull-request content

Include the hypothesis, configuration changes, aggregate metrics, limitations,
and rollback plan. Do not paste sample-level results, filenames, labels, images,
predictions, checkpoints, access details, or secrets.

## Experiment naming

Use a stable identifier such as `E004` in the branch, configuration, pull
request, and aggregate experiment registry. Tag important merged states as
`exp-e004-v1`.

## Security

Read [DATA_POLICY.md](DATA_POLICY.md). A reviewer must reject any change that
weakens data isolation or privacy-audit rules without explicit administrator
approval.
