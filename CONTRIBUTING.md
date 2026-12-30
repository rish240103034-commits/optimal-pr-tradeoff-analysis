# Contributing to `optimal-pr-tradeoff-analysis`

Thank you for your interest in contributing! This repository is open source under the [MIT License](LICENSE), and contributions of all kinds are welcome—new real-world leaderboards, stronger theoretical bounds, adaptive attacks, robust ranking rules, bug fixes, and documentation improvements.

## Ways to Contribute

1. **Add an un-tuned real leaderboard** (especially non-vision domains, imbalanced binary tasks, or benchmarks with multiple thresholds per model).
2. **Add or improve ranking rules** (e.g., new weighting, shrinkage, or reference-pool strategies) and evaluate them on the same Optimality–Stability–Robustness axes in `code/unified_eval.py`.
3. **Strengthen attacks or proofs** (e.g., optimization-based threshold sweeps, formal breakdown bounds for weighted rules).
4. **Extend the CNN benchmark** (e.g., complete the 54-config CIFAR-10 grid with `--save_preds results/preds.npz`, or add additional classes/datasets).
5. **Report bugs or documentation gaps** using the [issue templates](.github/ISSUE_TEMPLATE/).

## Getting Started

```bash
git clone https://github.com/rish240103034-commits/optimal-pr-tradeoff-analysis.git
cd optimal-pr-tradeoff-analysis
pip install -r requirements.txt
```

Fetch `CADA-RRE.json` (not redistributed here because the upstream repo has no explicit license):

```bash
sh code/download_cada.sh
```

## Pull Request Checklist

Before opening a PR:
- Verify your script runs cleanly from the repository root (`python code/unified_eval.py`, `python code/tradeoff_experiments.py ...`, etc.).
- Keep raw large datasets (`.tar.gz`, `.npz`, model checkpoints) out of git—update `.gitignore` if needed and provide a download script.
- Respect third-party dataset licenses; note any pre-selection caveats (like MTEB's $F_1$-tuned thresholds) clearly in your PR and `README.md`.
- Keep changes focused, include reproducible commands and random seeds, and briefly summarize the impact on results.

## Citation

If you use this code or analysis in academic work, please cite it using the **Cite this repository** button on GitHub (backed by [`CITATION.cff`](CITATION.cff)) and credit the original CVPR 2026 paper by Piérard, Deliège, and Van Droogenbroeck.
