# Collaboration and Branch Policy

## Current GitHub plan

The repository is a private repository owned by the `bbxuanex` personal
account. GitHub Free personal repositories do not expose server-side protected
branch rules, and personal-repository collaborators receive write access. The
following local and human controls therefore apply until the repository is
moved to an organization plan that supports private branch protection.

## Required workflow

- Work on short-lived branches and open pull requests into `main`.
- The repository owner merges after a second-person review and passing checks.
- `.githooks/pre-push` blocks ordinary direct pushes to `main` locally.
- An emergency owner push requires the explicit local override
  `AIC_ALLOW_MAIN_PUSH=1` and must be documented in a follow-up issue.
- Never force-push, delete `main`, or rewrite history.
- Do not use private forks as a data-sharing mechanism; local clones remain
  under the collaborator's control after access is removed.

## Access lifecycle

Invite only registered team members. Record the invite and removal dates in the
team's private roster, remove former members promptly, and rotate any exposed
credential immediately. Never include roster details in this repository.

## Upgrade path

If strict server-side enforcement becomes necessary, transfer the repository to
an organization with an eligible plan. Then enable a ruleset requiring one
approval, CODEOWNERS approval, the synthetic CI check, conversation resolution,
linear history, and no force-push/delete.
