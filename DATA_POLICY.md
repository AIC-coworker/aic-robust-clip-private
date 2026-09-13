# Competition Data Policy

## Rule

Competition data is restricted to the competition and must not be disclosed,
redistributed, or used for unrelated purposes. GitHub is not an approved data
store, including private repositories and Git LFS.

## Never commit or upload

- training or test images, archives, labels, class folders, or filename lists;
- feature caches, nearest-neighbor indexes, trust scores, split indexes, or
  other sample-level derived data;
- checkpoints, pretrained weights, predictions, submissions, or containers
  embedding any of these files;
- screenshots containing competition images or sample identifiers;
- data-bearing logs, notebooks, Actions artifacts, caches, Releases, issue
  attachments, or pull-request attachments;
- credentials, private machine paths, remote-access details, or access tokens.

Do not use Git LFS as an exception. LFS uploads the protected object to GitHub.

## Allowed

- source code and synthetic-data tests;
- portable configuration without real local paths or credentials;
- aggregate experiment metrics that contain no sample identifiers;
- documentation describing the method and reproducible setup.

## Required controls

1. Keep the repository private during the competition.
2. Keep the Git worktree physically separate from the private data workspace.
3. Run `python scripts/privacy_audit.py --staged` before every commit.
4. Review `git diff --cached --name-only` and the audit output before pushing.
5. Treat a blocked audit as a security event; never bypass it with `git add -f`.
6. If protected content enters a commit, stop all pushes and notify the
   repository administrator. Removing the file in a later commit is not enough;
   the object remains in history.

## Access

Grant repository access only to registered team members. Remove access when a
member leaves and remember that existing local clones cannot be revoked.

Last rules review: 2026-09-13.
