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

These figures use a fixed stratified noisy-label validation split and are not
official leaderboard scores or clean-label accuracy estimates.
