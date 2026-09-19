# Aggregate Experiment Registry

Only aggregate metrics are allowed here. Never add sample identifiers, images,
predictions, trust-score rows, or split indexes.

| ID | Date | Method | Best epoch | Noisy-val accuracy | Macro accuracy | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| E000 | 2026-09-10 | Frozen CLIP + linear head | - | 0.605542 | - | baseline |
| E001 | 2026-09-12 | Cosine head | 32 | 0.697521 | 0.697457 | ablation |
| E002 | 2026-09-12 | Cosine + aggressive trust | 38 | 0.688770 | 0.688581 | rejected |
| E003 | 2026-09-12 | Cosine + conservative trust | 32 | 0.699757 | 0.699638 | stage-1 canonical |
| E004 | 2026-09-18 | LoRA (last-2 q/v) + same-view frozen anchor + trust | 8 | 0.704618 | 0.704519 | stage-2 canonical |
| E005 | 2026-09-18 | last-6 blocks unfreeze + layer-wise lr + RandAugment/Erasing | 8 | 0.763734 | 0.763467 | stage-3 canonical, official 64.08 |
| E006 | 2026-09-18 | native 320 adaptation (interpolated pos-emb) | 4 | 0.789791 | 0.789609 | stage-4 |
| E007 | 2026-09-18 | native 320 + 6-view TTA | 4 | 0.796889 | 0.796695 | stage-4 canonical, official 69.6399 |
| E008 | 2026-09-18 | full-data refit (100%) + EMA + 6-view TTA | 4 | n/a | n/a | stage-5, no independent val, official 72.5237 |
| E009 | 2026-09-18 | native 384 adaptation (12x12 patches) | 5 | 0.793486 | 0.793114 | stage-6, marginal gain over 320 |
| E010 | 2026-09-18 | kNN retrieval-head fusion on 384 | 5 | 0.793972 | 0.793633 | rejected (+0.0008 only) |

These figures use a fixed stratified noisy-label validation split and are not
official leaderboard scores or clean-label accuracy estimates.

E008 trains on 100% of the training data (including the former validation
split), so it has no independent local metric; its epoch budget is fixed in
advance and its quality is judged only by the official score.

E010 shows that fusing a frozen-feature kNN retrieval head with the cosine
head gives no meaningful gain, so retrieval-based heads are not pursued.
