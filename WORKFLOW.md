# Working on the final report

How we write `finalreport.ipynb` together without merge conflicts. The outline itself lives in [REPORT_PLAN.md](REPORT_PLAN.md).

## Rules

- **One owner per section notebook.** Only the owner commits to it; ask the owner, or open a PR, for changes.
- **Sections live in their own notebooks** (folder **?**, e.g. `report/`). A build script stitches them into `finalreport.ipynb`, which nobody edits by hand.
- **Every section runs on its own.** It starts with the shared setup cell (tag it `setup`). Tag scratch cells `draft` so the build script drops them.
- **Shared code goes in `.py` modules** (`src/ryan/patchtst.py`, `pretrain.py`, `token_designs.py`, `src/ian/*.py`), not in notebooks.
- **Data:** synthetic data by default. Real data only where it adds something a reader can follow.
- **Final run:** one person executes the whole report once, right before submitting (**who? when?**).

## Terminology (decide once, use everywhere)

| Term | Meaning | Notes |
|---|---|---|
| look-back $L$, horizon $T$, channels $M$ | | |
| patch length $P$, stride $S$, patches $N$ | | $N = \lfloor (L-P)/S \rfloor + 2$ with end padding |
| channel-independent | | |
| channel-mixing by time step | | Nie et al.'s "channel-mixing" |
| channel-mixing by patch | | the design in Ian's animation |
| skill score | | |

## Material we already have

| What | Where | Data |
|---|---|---|
| Sliding-window animation | `src/ryan/01_time_series_basics.ipynb` | CSU weather |
| IMS vs DMS diagram and experiment | `src/ryan/01_time_series_basics.ipynb` | CSU weather |
| Splits schematic, shift histograms, NLinear/RevIN comparison | `src/ryan/02_splits_and_shift.ipynb` | ETTh1, CSU, Weather |
| Patching animation, 42-patch figure, normalized patch shapes | `src/ryan/03_patches.ipynb` | CSU temperature |
| PatchTST diagram, parameter table | `src/ryan/03_patches.ipynb` | |
| Attention maps per head, ablations | `src/ryan/03_patches.ipynb` | CSU weather (trained model) |
| Token-design animation and attention-cost table | `src/ryan/04_channel_independence.ipynb` | synthetic |
| Linear and transformer channel-mixing experiments | `src/ryan/04_channel_independence.ipynb` | synthetic |
| Channel-mixing animation | `src/ian/patch_tst_weather.ipynb` | CSU weather |
| Synthetic experiments: shift, multiple periods, dilation, RevIN ablations | `src/ian/synthetic_noise.ipynb` | synthetic |
| Masking animation, pretraining results, robustness | `src/ryan/05_self_supervised.ipynb` | synthetic |
| Model ladder: Linear → vanilla transformer → NLinear/DLinear → PatchTST | `src/ryan/experiments/02_model_ladder.ipynb` | synthetic, ETTh2, Weather |
| Channel predictability, look-back and data-size sweeps | `src/ryan/experiments/01_channel_predictability.ipynb` | CSU, ETTh1 |

### Attention cost: where it currently is

- `03_patches`: the 42-patch figure (112,896 vs 1,764 attention scores, 64× fewer) and Nie et al., Table 1 (up to 22× faster training)
- `04_channel_independence`: the token-design table (cost grows with $M$ for independence, with $M^2$ for mixing by patch)
- Ian's Traffic runs: channel subsampling forced by GPU memory, epoch times at $L = 336$ vs $512$
