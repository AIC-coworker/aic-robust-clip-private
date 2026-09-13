# AIC Robust CLIP (Private Competition Repository)

Private team repository for a reproducible noisy-label fine-grained image
classification pipeline based on the official CLIP ViT-B/32 backbone.

## Confidentiality

This repository contains source code only. Competition datasets, filenames,
labels, image-derived feature caches, checkpoints, predictions, submissions,
sample-level metrics, and machine access details must never be committed,
uploaded to GitHub Releases, attached to issues, or stored in Actions artifacts
or caches. See [DATA_POLICY.md](DATA_POLICY.md).

Keep this repository private for the duration of the competition. Do not change
its visibility without a fresh rules review and explicit team approval.

## Local layout

The Git worktree and private competition workspace must be separate:

```text
<code-root>/                    # this repository
<private-root>/
  data/                         # official competition data; local only
  models/                       # official CLIP weights; local only
  artifacts/                    # features, checkpoints, predictions; local only
  .cache/                       # local model cache
```

Set the private root before running data-dependent commands:

```powershell
$env:AIC_PRIVATE_ROOT = "<absolute-private-workspace-path>"
```

Do not commit the real value. `.env.example` documents the variable only; the
project does not load `.env` files automatically.

## Development

```powershell
python -m pip install -r requirements-lock.txt
python tests\test_paths.py
python tests\test_robust_components.py
python scripts\privacy_audit.py --tree
```

Core commands:

```powershell
python scripts\cache_features.py --split train
python scripts\train_robust_head.py --config configs\robust_head.yaml
python scripts\predict_robust_head.py --config configs\robust_head.yaml
```

Use a short-lived branch and pull request for every change. Record only
aggregate experiment metrics; never paste dataset samples or sample identifiers
into commits, issues, pull requests, or logs.

See [COLLABORATION.md](COLLABORATION.md) for the current personal-account
workflow and its GitHub Free enforcement limitation.

## Current method

Stage 1 uses normalized CLIP image features, a cosine classifier, classwise
robust prototype scoring, two spherical prototypes per class, and conservative
soft trust weighting. The CLIP image encoder remains frozen in this stage.

No open-source license is granted while the competition is active.
