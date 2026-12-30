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

### Proposition 4 (Sharp Phase Transition of Prior Shrinkage at $\lambda = 1/2$)
Consider `rule_shrink(λ)`, which takes the weighted median of empirical pair swap points (total weight $1-\lambda$) mixed with a fixed continuous prior $F_{\text{prior}}$ on $[c_{\min}, c_{\max}]$ (total weight $\lambda \in (0,1)$). Under arbitrary adversarial sybil flooding ($k \to \infty$):
1. **If $\lambda < 1/2$:** total empirical weight exceeds $1/2$, so the adversary can drive $\beta^* \to \infty$ or $\beta^* \to 0^+$ (**unbounded**).
2. **If $\lambda = 1/2$:** for every *finite* $k$, $\beta^*$ remains strictly inside $(c_{\min}, c_{\max})$ whenever honest pairs contribute positive mass in that interval, reaching the prior boundary only in the limit $k \to \infty$.
3. **If $\lambda > 1/2$:** for *every* $k \ge 0$ and *every* adversary,
   $$F_{\text{prior}}^{-1}\!\left(1 - \frac{1}{2\lambda}\right) \;\le\; c^* \;\le\; F_{\text{prior}}^{-1}\!\left(\frac{1}{2\lambda}\right).$$

*Proof sketch:* In the worst case an adversary pushes all empirical weight $1-\lambda$ above $c_{\max}$. The weighted median then lies at cumulative prior mass $1/2 - 0 = 1/2$ measured from below, requiring $\lambda F_{\text{prior}}(c^*) = 1/2$ when $\lambda > 1/2$ (and similarly from below for the lower bound). $\square$

---

## 2. Exact Winner-Flip Cost & Shrinkage Phase Transition

Computed via [`code/adaptive_attack.py`](../code/adaptive_attack.py) (full outputs in [`results/winner_flip_table.csv`](../results/winner_flip_table.csv) and [`results/winner_flip_summary.txt`](../results/winner_flip_summary.txt)).

![Exact Winner-Flip Cost and Shrinkage Boundedness](../results/winner_flip_and_shrink.png)

Flipping **only the #1 winner** (crossing a single challenger swap point $\theta_{wc}$ rather than all of $\Theta$) requires *dramatically* fewer sybil entries than full breakdown:

| Leaderboard | $n$ | $k_{\text{bd}}$ (% field) | $k_{\text{flip}}$ (% field) | Winning Challenger | Direction | $\beta^*$ → Threshold | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-CIFAR10 (ep10)** | 18 | 6 (25.0%) | **1 (5.3%)** | **#3** jumps to #1 | low ($\beta \downarrow$) | 1.018 → 0.769 | Yes |
| **CADA-RRE** | 15 | 3 (16.7%) | **2 (11.8%)** | **#7** jumps to #1 | low ($\beta \downarrow$) | 0.426 → 0.302 | Yes |
| **MTEB Sprint** | 282 | 27 (8.7%) | **3 (1.1%)** | #2 jumps to #1 | high ($\beta \uparrow$) | 0.851 → 0.924 | Yes |
| **MTEB SemEval15** | 262 | 27 (9.3%) | 17 (6.1%) | #2 jumps to #1 | high ($\beta \uparrow$) | 1.351 → 2.631 | Yes |
| **MTEB URLCorpus** | 279 | 41 (12.8%) | — | *Winner dominates top-10* | — | 1.031 | — |

### Verification of Proposition 4 (MTEB Sprint, log-uniform prior $\beta \in [0.25, 4.0]$)

| $\lambda$ | $k/n = 0.1$ | $k/n = 0.5$ | $k/n = 1.0$ | $k/n = 2.0$ | $k/n = 5.0$ | Theoretical Cap |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.3** | 1.83 | $1.97 \times 10^{10}$ | $2.29 \times 10^{10}$ | $2.75 \times 10^{10}$ | $5.35 \times 10^{10}$ | **Unbounded** |
| **0.4** | 1.61 | $1.11 \times 10^{10}$ | $1.92 \times 10^{10}$ | $2.29 \times 10^{10}$ | $3.19 \times 10^{10}$ | **Unbounded** |
| **0.5** | 1.45 | 2.81 | 3.40 | 3.75 | 3.94 | Boundary $\beta < 4.00$ |
| **0.6** | 1.32 | 2.03 | 2.28 | 2.42 | **2.50** | $\beta \le \mathbf{2.52}$ |
| **0.7** | 1.22 | 1.59 | 1.71 | 1.77 | **1.80** | $\beta \le \mathbf{1.81}$ |

### Deterministic Threshold-Sweep Attack ($n=20$, $k \le 5$, 150-point ROC curve, 100 trials)
- `pareto`: **63.0%** overtake rate (worst!)
- `entry`: **48.0%**
- `plain`: **44.0%**
- `shrink0.5`: **36.0%**
- `shrink0.6`: **28.0%**

---

## 3. Unified Cross-Leaderboard Summary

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

## 4. Recommended Next Steps
1. Run the full 54-config CIFAR-10 grid on GPU/Colab with `--save_preds results/preds.npz` and compute the true paired test-image bootstrap CI via `code/analyze_cnn.py`.
2. Add 1–2 more CIFAR-10 classes across prevalences and sweep multiple decision thresholds.
3. Add an un-tuned real benchmark (e.g., CDnet 2014's 53 leaderboards from Piérard et al.).
