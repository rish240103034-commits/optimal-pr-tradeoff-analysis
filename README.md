# The Optimality–Stability–Robustness Trilemma of Optimal Precision–Recall Rankings

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Citation](https://img.shields.io/badge/citation-CITATION.cff-blue.svg)](CITATION.cff)

Empirical and theoretical analysis extending Piérard, Deliège, & Van Droogenbroeck (CVPR 2026), *"What Is the Optimal Ranking Score Between Precision and Recall? We Can Always Find It and It Is Rarely $F_1$."*

> **Core Finding:** Adapting $\beta^*$ to a leaderboard itself satisfies a sharp **optimality–stability–robustness trilemma**. Because every conflicting pair casts a vote for $\beta^*$, the unweighted pair-median rule is statistically unstable under new submissions, has an exact asymptotic breakdown point capped at $1 - 1/\sqrt{2} \approx 29.3\%$ (under 9% on sparse leaderboards like MTEB), and is vulnerable to strategic attacks using a runner-up's own degraded copies or threshold sweeps. Even naive defenses backfire: Pareto-front filtering stops off-front spam (0%) but *increases* threshold-sweep attack success (61.7% vs. 50.8%), and entry-normalized weighting raises the global breakdown point yet *increases* targeted degraded-copy attack success at $n=20$ (60.0% vs. 47.5%).

![Optimality–Stability–Robustness Trilemma](results/hero_trilemma.png)

---

## Repository Structure

```text
optimal-pr-tradeoff-analysis/
├── code/
│   ├── tradeoff_experiments.py   # MTEB: structure (isometry), breakdown, and attack
│   ├── experiments.py            # CADA-RRE reproduction + E1–E4 synthetic experiments
│   ├── unified_eval.py           # Unified 6-rule benchmark & hero trilemma figure
│   ├── adaptive_attack.py        # Exact winner-flip cost, deterministic sweeps, & shrink phase transition
│   ├── extended_research.py      # Prevalence, scaling, CNN epochs, lambda sweep, & tau matrix
│   ├── deep_research.py          # Real multi-checkpoint attack, dominated paradox, transfer, & estimators
│   ├── run_multiclass_cifar.py   # 3 additional CIFAR-10 vision tasks (auto, airsea, animals) + real-logit attack
│   ├── run_imagenet_pool.py      # 18 pretrained ImageNet-1K models (ConvNeXt, Swin-T, ViT-B/16) on Imagenette2-160
│   ├── joint_attack.py           # Joint multi-dummy coordinate-ascent optimization attack vs. greedy
│   ├── train_cnn_grid.py         # CIFAR-10 one-vs-rest CNN grid (--save_preds for paired bootstrap)
│   ├── analyze_cnn.py            # CNN leaderboard analysis + paired test-image bootstrap
│   ├── extract_mteb.py           # Rebuild MTEB CSV from embeddings-benchmark/results (CC0)
│   └── download_cada.sh          # Fetch CADA-RRE.json from the upstream CVPR 2026 repo
├── data/
│   └── mteb_pair_precision_recall.csv   # 823 models across 3 MTEB text-pair tasks (CC0)
├── results/
│   ├── hero_trilemma.png         # 3-panel Optimality–Stability–Robustness figure
│   ├── winner_flip_and_shrink.png# Exact winner-flip cost & shrink(lambda) phase transition
│   ├── winner_flip_table.csv     # Exact k_flip vs k_bd across real leaderboards
│   ├── winner_flip_summary.txt   # Full output of adaptive_attack.py
│   ├── unified_table.csv         # Cross-leaderboard rule comparison table
│   ├── unified_summary.txt       # Full output of unified_eval.py
│   ├── cada_experiments.txt      # CADA-RRE (E1) + synthetic (E2–E4) outputs
│   ├── cnn_runs.csv              # 54 CNN configs × 10 epochs on CIFAR-10 (cat vs. rest, RTX 2050)
│   ├── cnn_summary.txt           # Epoch-10 analysis and epoch-drift summary
│   ├── cnn_leaderboard.png       # CNN PR scatter + optimal beta* vs. epoch
│   ├── extended_summary.txt      # Full output of extended_research.py
│   ├── extended_tables.json      # Machine-readable extended results
│   ├── fig_prevalence_scaling.png# Class prevalence sweep & sample-size scaling
│   ├── fig_shrink_lambda_sweep.png # Full shrinkage lambda sweep
│   ├── fig_cnn_epoch_dynamics.png# Per-epoch beta* and winner-flip cost on CNN-CIFAR10
│   ├── deep_summary.txt          # Full output of deep_research.py
│   ├── deep_tables.json          # Machine-readable deep research results
│   ├── fig_deep_insights.png     # Dominated paradox, transfer & estimator shootout
│   ├── multiclass_runs.csv       # 54 additional GPU CNNs across auto, airsea, and animals
│   ├── multiclass_summary.txt    # Full output of run_multiclass_cifar.py
│   ├── multiclass_tables.json    # Machine-readable multi-task vision results
│   ├── fig_multiclass_vision.png # 4-task vision comparison, paired CI ratios, k_bd vs k_flip
│   ├── joint_attack_summary.txt  # Full output of joint_attack.py
│   ├── joint_attack_tables.json  # Machine-readable greedy vs joint attack results
│   ├── fig_joint_attack.png      # Greedy vs joint coordinate-ascent attack bar chart
│   ├── imagenet_pool_runs.csv    # 18 pretrained ImageNet-1K models across springer, vehicles, manmade
│   ├── imagenet_pool_summary.txt # Full output of run_imagenet_pool.py
│   ├── imagenet_pool_tables.json # Machine-readable ImageNet-18 results
│   ├── imagenet_threshold_sweep.json # Threshold-sweep conflict collapse data
│   └── fig_imagenet_modern_vision.png # Strong-model paradox: conflict collapse & k_bd = 1-3
├── paper/
│   ├── MANIT_Bhopal_Research_Paper.pdf  # Compiled 13-page IEEE manuscript (MANIT Bhopal)
│   ├── paper_full.html           # Full 13-page HTML/KaTeX source
│   ├── main.tex                  # Synced IEEE conference LaTeX manuscript (matches current results)
│   └── references.bib            # Verified BibTeX references
├── docs/
│   └── paper_strengthening.md    # Formal propositions, proof sketches, tables, & next steps
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Key Results Summary

### Real Leaderboards: Optimality & Breakdown Point

| Leaderboard | $n$ | Conflict $p$ | Breakdown `plain` ($k$, %) | Limit $1-\frac{1}{\sqrt{1+p}}$ | Breakdown `entry` ($k$, %) | `plain` $\beta^*$ ($\Omega$) | `pareto` $\beta^*$ ($\Omega$) | `shrink0.5` $\beta^*$ ($\Omega$) | `F1` ($\Omega$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CADA-RRE** | 15 | 0.41 | 3 (**16.7%**) | 15.8% | 5 (25.0%) | 0.426 (0.988) | 0.302 (0.709) | 0.603 (0.826) | 1.000 (0.663) |
| **CNN-CIFAR10 (ep10)** | 54 | 0.77 | 18 (**25.0%**) | 24.9% | 21 (28.0%) | 0.953 (1.000) | 1.533 (0.800) | 0.979 (0.992) | 1.000 (0.982) |
| **MTEB Sprint** | 282 | 0.20 | 27 (**8.7%**) | 8.7% | 63 (18.3%) | 0.851 (1.000) | 0.813 (0.977) | 0.911 (0.967) | 1.000 (0.921) |
| **MTEB SemEval15** | 262 | 0.21 | 27 (**9.3%**) | 9.1% | 61 (18.9%) | 1.351 (1.000) | 4.415 (0.571) | 1.190 (0.937) | 1.000 (0.851) |
| **MTEB URLCorpus** | 279 | 0.31 | 41 (**12.8%**) | 12.7% | 71 (20.3%) | 1.031 (1.000) | 5.659 (0.525) | 1.018 (0.993) | 1.000 (0.983) |

### Optimality vs. Stability vs. Strategic Attack (Synthetic Binormal)

| Rule | Mean $\Omega$ ($n=50$) | Reversal Prob. ($n=50$, 1 new entry) | Attack: Degraded ($k \le 5$) | Attack: Threshold Sweeps ($k \le 5$) |
| :--- | :---: | :---: | :---: | :---: |
| `plain` (Piérard et al.) | **1.000** | 87.7% | 47.5% | 50.8% |
| `pareto` (Pareto-front median) | 0.804 | 14.0% | **0.0%** | **61.7%** |
| `entry` ($w_{ij} = 1/(d_i d_j)$) | 0.980 | 78.3% | **60.0%** | 40.0% |
| `shrink0.5` (prior-shrunk) | 0.980 | 75.3% | 27.5% | 36.7% |
| `frozen-half` (fixed ref. pool) | 0.946 | **0.0%** | **0.0%** | **0.0%** |
| `F1` (fixed $\beta=1$) | 0.948 | **0.0%** | **0.0%** | **0.0%** |

### Exact Winner-Flip Cost & Shrinkage Phase Transition

![Exact Winner-Flip Cost and Shrinkage Boundedness](results/winner_flip_and_shrink.png)

Flipping **only the #1 winner** takes far fewer sybil entries than full breakdown: **1 dummy (5.3%)** lets #3 win CNN-CIFAR10, **2 dummies (11.8%)** let #7 jump to #1 on CADA-RRE, and **3 dummies (1.1%)** flip the winner of the 282-model MTEB Sprint leaderboard. Furthermore, `rule_shrink(λ)` exhibits a sharp phase transition at $\lambda = 1/2$: under $5\times$ flooding, $\lambda \in \{0.3, 0.4\}$ explode to $\beta^* > 3 \times 10^{10}$, while $\lambda = 0.6$ stays capped at `2.50` (theoretical cap `2.52`) and $\lambda = 0.7$ at `1.80` (theoretical cap `1.81`).

See [`docs/paper_strengthening.md`](docs/paper_strengthening.md) for the formal propositions (isometry, single-entry reversal bound, exact breakdown point, shrinkage phase transition), proof sketches, and extended analysis.

### Deep Research Highlights (Multi-Checkpoint Attack, Paradox, Transfer & Estimators)

![Dominated-Entry Paradox, Cross-Generation Transfer, and Estimator Shootout](results/fig_deep_insights.png)

- **Real Honest-Team Multi-Checkpoint Attack (CNN-CIFAR10):** Uploading a model's own 9 earlier training epochs lets **3 real challengers** overtake #1 — including **#4 becoming the new #1** ($\beta^*: 1.018 \to 1.252$, 16 reversals).
- **Dominated-Entry Paradox:** A single strictly dominated model reverses honest pairs **80.7%** of the time ($n=50$), reverses a Pareto-frontier pair **9.7–11.7%** of the time, and flips the #1 winner **1.0–2.7%** of the time.
- **Cross-Generation Transfer:** Static frozen $\beta^*$ decays as future models improve ($0.902 \to 0.567$), whereas live bounded shrinkage (`shrink0.6`) beats both frozen $\beta^*$ and $F_1$ across every generation.
- **Estimator Shootout ($2\times$ sybil flood):** `trimmed10`, `trimmed25`, `log-mean`, and `entry` all blow up past $3 \times 10^{10}$, while `clip-log-mean` (`3.853`), `shrink0.5` (`3.784`), and `shrink0.6` (`2.428`) stay strictly bounded below $\beta = 4$.

### Multi-Task Real Vision Benchmark (108 RTX 2050 CNNs) & Joint Attack

![Multi-Task Real Vision Benchmark](results/fig_multiclass_vision.png)

| Task (Classes) | $\pi_+$ | $n$ | $p$ | `plain` $\beta^*$ | $F_1$ $\Omega$ | `shrink0.6` $\Omega$ | Paired / Indep. CI | $k_{\text{bd}}$ (%) | $k_{\text{flip}}$ (%) | Real-Logit Attack |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`cat`** ({3}, hard) | 0.10 | 54 | 0.77 | 0.953 | 0.982 | **0.991** | **1.47×** (36*) | 18 (25.0%) | 6 (10.0%) | — |
| **`auto`** ({1}, easy) | 0.10 | 18 | 0.71 | **1.424** | 0.815 | **0.898** | **1.18×** | 6 (25.0%) | 2 (10.0%) | none |
| **`airsea`** ({0,8}) | 0.20 | 18 | 0.74 | **1.719** | 0.739 | **0.845** | 0.95× | 6 (25.0%) | 3 (14.3%) | none |
| **`animals`** ({2–7}) | 0.60 | 18 | 0.83 | **0.470** | 0.665 | **0.831** | 0.92× | 7 (28.0%) | **1 (5.3%)** | **#3 beats #1 (1/3 tasks)** |

![Greedy vs. Joint Coordinate-Ascent Optimization Attack](results/fig_joint_attack.png)

- **Joint coordinate ascent (`joint_attack.py`, 200 trials, 95% Wilson CIs):** Joint optimization adds only `+1` to `+5` wins out of 200 over greedy (`plain`: `46.0% [39.2%, 52.9%]`, `entry`: `39.5% [33.0%, 46.4%]`, `shrink0.5`: `30.0% [24.1%, 36.7%]`). With non-overlapping 95% CIs, `pareto` (**`66.0% [59.2%, 72.2%]`**) is significantly *worse* than `plain`, and `shrink0.6` (**`27.5% [21.8%, 34.1%]`**) is significantly *better* than both.

### Modern Pretrained ImageNet-1K Pool (The Strong-Model Paradox)

![Modern Pretrained ImageNet-18 Pool](results/fig_imagenet_modern_vision.png)

Evaluating **18 pretrained ImageNet-1K architectures** (`AlexNet`, `ResNet-18/34/50`, `DenseNet-121`, `MobileNetV2/V3`, `EfficientNet-B0/B1`, `RegNet`, `ConvNeXt-Tiny`, `Swin-T`, `ViT-B/16`) on **3,925 real ImageNet validation images** (Imagenette2-160) uncovers **the strong-model paradox**:
- High inter-model consensus collapses conflict share to $p \in [0.00, 0.275]$ (zero conflicts on `springer` for all thresholds $\ge 0.05$).
- Where conflicts persist, $\beta^*$ plunges to `0.022–0.261` ($F_1$ optimality hits its theoretical floor **`0.500`**).
- Directly confirming **Corollary 1**, just **1 single dummy (`5.3%`)** breaks the entire 18-model ImageNet leaderboard on both `vehicles` (`thr=0.30`, `p=0.065`) and `manmade` (`thr=0.50`, `p=0.020`).

---

## Setup & Reproduction

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Fetch CADA-RRE.json (not bundled; upstream repo has no explicit license)
sh code/download_cada.sh

# 3. Reproduce CADA-RRE & synthetic E1–E4 experiments
python code/experiments.py data/CADA-RRE.json

# 4. Reproduce MTEB structure, breakdown, and attack experiments
python code/tradeoff_experiments.py data/mteb_pair_precision_recall.csv structure
python code/tradeoff_experiments.py data/mteb_pair_precision_recall.csv breakdown
python code/tradeoff_experiments.py data/mteb_pair_precision_recall.csv attack

# 5. Reproduce the unified benchmark, summary tables, and hero figure
python code/unified_eval.py

# 6. Reproduce exact winner-flip costs, deterministic sweeps, & shrink(lambda) phase transition
python code/adaptive_attack.py

# 7. Reproduce prevalence sweep, scaling, CNN epoch dynamics, lambda sweep, & tau matrix
python code/extended_research.py

# 8. Reproduce real multi-checkpoint attack, dominated paradox, transfer, & estimator shootout
python code/deep_research.py

# 9. Reproduce joint multi-dummy coordinate-ascent optimization attack
python code/joint_attack.py

# 10. (GPU recommended) Run 3 additional CIFAR-10 binary vision tasks with 100% paired predictions
python code/run_multiclass_cifar.py --epochs 8 --n_configs 18

# 11. (GPU recommended) Run 18 modern pretrained ImageNet-1K models on Imagenette2-160
python code/run_imagenet_pool.py

# 12. (Optional, GPU recommended) Train the CIFAR-10 CNN grid with paired test predictions
pip install torch
python code/train_cnn_grid.py --epochs 10 --max_configs 54 --save_preds results/preds.npz
python code/analyze_cnn.py results/cnn_runs.csv results/preds.npz
```

### Conventions & Data Caveats
- Coordinates: $x = \text{FP}/\text{TP} = (1-\text{Pr})/\text{Pr}$, $y = \text{FN}/\text{TP} = (1-\text{Re})/\text{Re}$. $F_\beta$ ranks by $x + \beta^2 y$ (smaller is better). Entries with $\text{TP} = 0$ are dropped.
- **MTEB Caveat:** `mteb_pair_precision_recall.csv` (sourced from [`embeddings-benchmark/results`](https://github.com/embeddings-benchmark/results), CC0, commit `2a9d4f4`) reports precision and recall at each model's own $F_1$-optimal threshold. Use it as a *structural and adversarial stress test*, not as evidence about whether $F_1$ is optimal on un-tuned leaderboards.
- **CADA-RRE:** Fetched via `code/download_cada.sh` from [`pierard/cvpr-2026-optimal-tradeoff-precision-recall`](https://github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall).

---

## Contributing & License
This project is open source and **contributions are welcome!** See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) to get started, or open an issue using our [templates](.github/ISSUE_TEMPLATE/).

Code in this repository is released under the [MIT License](LICENSE). Third-party datasets retain their respective licenses (MTEB: CC0). If you use this work in research, please use GitHub's **Cite this repository** button ([`CITATION.cff`](CITATION.cff)).
