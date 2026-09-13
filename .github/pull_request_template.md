## Hypothesis

<!-- What single claim does this change test? -->

## Changes

<!-- Summarize code/config changes. -->

## Aggregate results

| Metric | Before | After |
| --- | ---: | ---: |
| Noisy validation accuracy | | |
| Macro accuracy | | |

## Validation

- [ ] Synthetic/unit tests pass.
- [ ] `python scripts/privacy_audit.py --staged` passes.
- [ ] No competition image, label, filename, feature, checkpoint, prediction,
      submission, sample-level record, credential, or machine access detail is
      included.
- [ ] Validation/test data was not used to fit trust, thresholds, or models.
- [ ] Limitations and rollback plan are documented.

## Rollback

<!-- Name the commit/config to restore. -->
