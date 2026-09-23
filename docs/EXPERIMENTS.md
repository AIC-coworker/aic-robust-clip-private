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
| E009 | 2026-09-18 | native 384 adaptation (12x12 patches) | 5 | 0.793486 | 0.793114 | stage-6, marginal over 320 |
| E010 | 2026-09-18 | kNN retrieval-head fusion on 384 | 5 | 0.793972 | 0.793633 | rejected (+0.0008 only) |
| E011 | 2026-09-19 | last-8 blocks @ native 384 | 3 | 0.798542 | 0.798238 | stage-7 model |
| E012 | 2026-09-19 | last8@384 full-data refit + EMA + 6-view TTA | 4 | n/a | n/a | stage-7 submit, official 74.3942 |
| E013 | 2026-09-19 | last-10 blocks @ 384 | 3 | 0.797375 | 0.797152 | rejected (below last8) |
| E014 | 2026-09-20 | last8 @ native 448 | 1 | 0.793777 | 0.793429 | rejected (below 384) |
| E015 | 2026-09-20 | last8@384 + cosine LR decay polish | 4 | 0.809237 | 0.809019 | stage-8 recipe |
| E016 | 2026-09-20 | cosine recipe full-data refit + EMA + TTA | 4 | n/a | n/a | stage-8 submit (v1.9) |
| E017 | 2026-09-20 | R1 static-weight ablation, floor=1.0 (no trust) | 4 | 0.809820 | 0.809629 | R1 ablation |
| E018 | 2026-09-20 | R1 static-weight ablation, floor=0.75 | 4 | 0.810112 | 0.809900 | R1 range 0.0009 < 0.2pp gate |

These figures use a fixed stratified noisy-label validation split and are not
official leaderboard scores or clean-label accuracy estimates.

The `refit` rows (E008, E012, E016) train on 100% of the data including the
former validation split, so they have no independent local metric; their epoch
budget is fixed in advance and their quality is judged only by the official
score.

E010 shows that fusing a frozen-feature kNN retrieval head with the cosine
head gives no meaningful gain, so retrieval-based heads are not pursued.

R1 (E003 canonical weighting vs E017 no-weighting vs E018 weak-weighting)
differs only in the sample-weight floor; the spread is ~0.0009, below the
0.2pp engineering gate, so static trust weighting shows no reliable benefit on
the strong model.

Validation isolation note: the development chain (last6@320 -> last6@384 ->
last8@384) shares one fixed 90/10 stratified split (same train indices), and
the held-out split never enters training or trust estimation.
