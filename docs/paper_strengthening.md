# Strengthening the Optimal Precision–Recall Ranking Paper

> **Proposed Thesis:** *Data-dependent optimal $F_\beta^*$ rankings (Piérard et al., CVPR 2026) satisfy an **Optimality–Stability–Robustness Trilemma**: because every conflicting pair casts a vote for $\beta^*$, the metric is statistically unstable under new submissions, has an asymptotic breakdown point capped at $1 - 1/\sqrt{2} \approx 29.3\%$ (far below the classic 50% median), and is manipulable via a runner-up's own degraded copies or threshold sweeps.*

![Optimality–Stability–Robustness Trilemma](../results/hero_trilemma.png)

---

## 1. Formal Theoretical Results

Using coordinates $x_i = \text{FP}_i / \text{TP}_i = (1 - \text{Pr}_i) / \text{Pr}_i$ and $y_i = \text{FN}_i / \text{TP}_i = (1 - \text{Re}_i) / \text{Re}_i$ (for $\text{TP}_i > 0$), $F_\beta$ ranks models by $s_c(i) = x_i + c y_i$ (smaller is better), where $c = \beta^2 > 0$. Two entries $i, j$ conflict iff $\Delta x_{ij}\Delta y_{ij} < 0$, and swap order at cost ratio $\theta_{ij} = -\Delta x_{ij}/\Delta y_{ij} > 0$.

### Proposition 1 (Swap-Point Isometry & Median-Voter Equivalence)
Let $\Theta = \{\theta_1 \le \dots \le \theta_m\}$ be the multiset of swap points of all $m$ conflicting pairs, with empirical CDF $\hat{F}_\Theta(c) = \frac{1}{m}\sum_{k=1}^m \mathbf{1}[\theta_k < c]$. Then:
1. For any $0 < a \le b$, the normalized Kendall distance along the $F_\beta$ path between $c=a$ and $c=b$ equals $\hat{F}_\Theta(b) - \hat{F}_\Theta(a)$ (exact isometry).
2. Because all pairwise rankings along $c$ are single-peaked on the 1D chain of swap points, the **majority ranking** under *any* distribution over $c > 0$ equals the ranking at the **median voter's** cost ratio $c_{\text{med}}$.

*Verified empirically:* Across all three MTEB tasks (`SprintDuplicateQuestions`, `TwitterSemEval2015`, `TwitterURLCorpus`), max isometry error is $\le 6 \times 10^{-17}$ and **0 pairs** disagree between majority vote and median voter (`code/tradeoff_experiments.py structure`).

### Proposition 2 (Worst-Case Single-Entry Reversal Bound)
Suppose a single new entry $\pi_{n+1}$ is added to a leaderboard of $n$ honest entries with $m$ conflicting pairs, creating $r \le n$ new conflicting pairs. Let $c$ and $c'$ be the unweighted pair medians before and after insertion. Then the number of reversed honest pairs satisfies:
$$\operatorname{rev}(\pi_{1:n};\, c, c') \le \lfloor r / 2 \rfloor.$$
*Proof sketch:* Adding $r$ values to a sorted list of $m$ values shifts the median index by at most $\lfloor r/2 \rfloor$ honest elements in $\Theta$. Each honest element crossed flips exactly one conflicting honest pair (ignoring ties). $\square$

*Verified empirically:* **0 bound violations** across all uniform and binormal trials (`results/cada_experiments.txt` and `results/unified_summary.txt`).

### Proposition 3 (Exact & Asymptotic Breakdown Point of Pair-Median $\beta^*$)
Let a leaderboard contain $n$ honest entries with $m = p \binom{n}{2}$ conflicting pairs ($p \in (0, 1]$ is the conflict share). An adversary injecting $k$ dummy entries can push $\beta^*$ past every honest swap point (e.g., placing dummies near "predict everything positive" so they conflict with all $n$ honest entries and each other at arbitrarily large $\theta$) iff:
$$k n + \binom{k}{2} \ge m.$$
In the large-leaderboard limit ($n \to \infty$ at fixed $p$), solving $k^2 + 2kn - pn^2 = 0$ yields the exact asymptotic breakdown fraction:
$$\lim_{n \to \infty} \frac{k^*}{n + k^*} = 1 - \frac{1}{\sqrt{1 + p}} \;\le\; 1 - \frac{1}{\sqrt{2}} \approx 29.3\%.$$

---

## 2. Empirical Summary

Full machine-readable output: [`results/unified_table.csv`](../results/unified_table.csv) and [`results/unified_summary.txt`](../results/unified_summary.txt).

| Leaderboard | $n$ | Conflict $p$ | Breakdown `plain` ($k$, %) | Limit $1-\frac{1}{\sqrt{1+p}}$ | Breakdown `entry` ($k$, %) | `plain` $\beta^*$ ($\Omega$) | `pareto` $\beta^*$ ($\Omega$) | `entry` $\beta^*$ ($\Omega$) | `shrink0.5` $\beta^*$ ($\Omega$) | `F1` ($\Omega$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CADA-RRE** | 15 | 0.41 | 3 (**16.7%**, sim 3) | 15.8% | 5 (25.0%) | 0.426 (0.988) | 0.302 (0.709) | 0.426 (0.965) | 0.603 (0.826) | 1.000 (0.663) |
| **CNN-CIFAR10 (ep10)** | 18 | 0.80 | 6 (**25.0%**, sim 6) | 25.4% | 7 (28.0%) | 1.018 (1.000) | 1.260 (0.861) | 0.815 (0.967) | 1.012 (0.992) | 1.000 (0.992) |
| **MTEB Sprint** | 282 | 0.20 | 27 (**8.7%**, sim 27) | 8.7% | 63 (18.3%) | 0.851 (1.000) | 0.813 (0.977) | 0.694 (0.893) | 0.911 (0.967) | 1.000 (0.921) |
| **MTEB SemEval15** | 262 | 0.21 | 27 (**9.3%**, sim 27) | 9.1% | 61 (18.9%) | 1.351 (1.000) | 4.415 (0.571) | 1.447 (0.969) | 1.190 (0.937) | 1.000 (0.851) |
| **MTEB URLCorpus** | 279 | 0.31 | 41 (**12.8%**, sim 41) | 12.7% | 71 (20.3%) | 1.031 (1.000) | 5.659 (0.525) | 1.022 (0.995) | 1.018 (0.993) | 1.000 (0.983) |

### Why Naive Defenses Backfire
- **`pareto`** stops spam off the front (**0.0%**), but makes threshold-sweep flooding *easier* (**61.7%** vs. 50.8%) and collapses optimality on MTEB SemEval15 (`0.571`) and URLCorpus (`0.525`).
- **`entry`** doubles the global breakdown point on MTEB (8.7% → 18.3%), yet increases targeted degraded-copy attack success at $n=20$ (**60.0%** vs. 47.5%) because low-conflict dummies receive higher pair weight $1/(d_i d_j)$.
- **Practical fix (`frozen-half` / pre-registered reference pool):** Compute $\beta^*$ *once* on a fixed baseline pool and freeze it for all future submissions — **0% reversal rate, 0% attack surface**, and **~0.95 mean optimality** ($n=50$).

---

## 3. Recommended Next Steps
1. Run the full 54-config CIFAR-10 grid on GPU/Colab with `--save_preds results/preds.npz` and compute the true paired test-image bootstrap CI via `code/analyze_cnn.py`.
2. Add 1–2 more CIFAR-10 classes across prevalences and sweep multiple decision thresholds.
3. Add an un-tuned real benchmark (e.g., CDnet 2014's 53 leaderboards from Piérard et al.).
4. Write formal breakdown proofs for `rule_entry` and boundedness of `rule_shrink`.
