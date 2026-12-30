"""Exact winner-flip sybil analysis, strong deterministic threshold-sweep attack,
and numerical verification of shrink(lambda) boundedness (Theorem 4).

Outputs:
  results/winner_flip_summary.txt
  results/winner_flip_table.csv
  results/winner_flip_and_shrink.png

Usage:
  python code/adaptive_attack.py
"""
import os, sys, csv, json, warnings
from math import erf
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradeoff_experiments import (
    pairs, rule_plain, rule_entry, rule_shrink, opt, load as load_mteb
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def key_score(P, c):
    return P[:, 0] + c * P[:, 1]


def pareto_mask(P):
    return np.array([not np.any(np.all(P <= p, axis=1) & np.any(P < p, axis=1)) for p in P])


def rule_pareto(P):
    t = pairs(P[pareto_mask(P)])[2]
    return float(np.median(t)) if len(t) else 1.0


def dummies_high(P, k, Tmax):
    """Push theta -> +inf (predict almost everything positive: high x, tiny y)."""
    X0 = 1e4 * max(Tmax, 1.0) * max(P[:, 1].max(), 1.0)
    a = np.arange(k, dtype=float)
    return np.c_[X0 * (1.0 + 1e-3 * a), (k - a) * 1e-9]


def dummies_low(P, k, Tmin):
    """Push theta -> 0+ (high precision, tiny recall: tiny x, huge y)."""
    Y0 = 1e4 * max(1.0 / max(Tmin, 1e-6), 1.0) * max(P[:, 0].max(), 1.0)
    a = np.arange(k, dtype=float)
    return np.c_[(k - a) * 1e-9, Y0 * (1.0 + 1e-3 * a)]


def exact_k_to_cross(n, T, target, direction):
    """Exact minimum sybil dummies k needed for unweighted pair median to cross target.
    direction='high': push median > target; 'low': push median < target.
    Total pairs after adding k dummies = m + kn + k(k-1)/2.
    For median to be strictly > target, we need (# <= target) < (# > target),
    i.e., n_below < n_above + k*n + k*(k-1)/2 (assuming dummies create all kn+k(k-1)/2 conflicts > target).
    """
    if direction == "high":
        n_stay = int(np.sum(T <= target))
        n_help = int(np.sum(T > target))
    else:
        n_stay = int(np.sum(T >= target))
        n_help = int(np.sum(T < target))
    if n_stay < n_help:
        return 0
    return next(k for k in range(1, 5 * n + 10) if n_help + k * n + k * (k - 1) // 2 > n_stay)


def load_cada():
    path = os.path.join(ROOT, "data", "CADA-RRE.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    C = np.array([[v["num_tp"], v["num_fp"], v["num_fn"], v["num_tn"]] for v in d.values()], float)
    U = np.unique(C, axis=0)
    V = U[U[:, 0] > 0]
    return np.c_[V[:, 1] / V[:, 0], V[:, 2] / V[:, 0]]


def load_cnn(epoch=10):
    path = os.path.join(RES_DIR, "cnn_runs.csv")
    if not os.path.exists(path):
        path = os.path.join(RES_DIR, "runs.csv")
    rows = [r for r in csv.DictReader(open(path)) if int(r["epoch"]) == epoch and int(r["tp"]) > 0]
    C = np.array([[int(r[k]) for k in ("tp", "fp", "fn", "tn")] for r in rows], float)
    return np.c_[C[:, 1] / C[:, 0], C[:, 2] / C[:, 0]]


def binormal_rates(rng, n, pi=0.2):
    Phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / (2.0 ** 0.5))))
    d = rng.normal(2.2, 0.4, n)
    c = rng.normal(1.4, 0.4, n)
    return Phi(-c), Phi(d - c)


def P_of(f, t, pi=0.2):
    return np.c_[(1.0 - pi) * f / (pi * t), (1.0 - t) / t]


def main():
    rng = np.random.default_rng(123)
    mteb_path = os.path.join(ROOT, "data", "mteb_pair_precision_recall.csv")
    datasets = {}
    cada = load_cada()
    if cada is not None:
        datasets["CADA-RRE"] = cada
    datasets["CNN-CIFAR10 (ep10)"] = load_cnn(10)
    datasets["MTEB Sprint"] = load_mteb(mteb_path, "SprintDuplicateQuestions")
    datasets["MTEB SemEval15"] = load_mteb(mteb_path, "TwitterSemEval2015")
    datasets["MTEB URLCorpus"] = load_mteb(mteb_path, "TwitterURLCorpus")

    lines = []
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    # 1. Exact Winner-Flip Cost (k_flip) vs Full Breakdown Cost (k_bd) on real leaderboards
    say("=== 1. EXACT WINNER-FLIP COST (k_flip) vs FULL BREAKDOWN (k_bd) ===")
    rows = []
    for name, P in datasets.items():
        n = len(P)
        _, _, T = pairs(P)
        m = len(T)
        c0 = float(np.median(T))
        order = np.argsort(key_score(P, c0))
        w = order[0]
        k_bd = next(k for k in range(1, 5 * n + 10) if k * n + k * (k - 1) // 2 >= m)

        # Find easiest challenger in top-10 to overtake #1
        best_flip = None
        for rank in range(1, min(10, n)):
            ch = order[rank]
            dx = P[ch, 0] - P[w, 0]
            dy = P[ch, 1] - P[w, 1]
            if dx * dy >= 0:
                continue  # dominated by winner, cannot overtake at any beta
            theta = -dx / dy
            direction = "high" if theta > c0 else "low"
            kf = exact_k_to_cross(n, T, theta, direction)
            if best_flip is None or kf < best_flip[0]:
                best_flip = (kf, rank + 1, direction, theta)

        # Verify best_flip empirically with actual dummies
        if best_flip is not None:
            kf, ch_rank, direc, theta = best_flip
            ch = order[ch_rank - 1]
            if kf > 0:
                D = dummies_high(P, kf, T.max()) if direc == "high" else dummies_low(P, kf, T.min())
                c_after = rule_plain(np.vstack([P, D]))
                s_after = key_score(P, c_after)
                flipped = bool(s_after[ch] < s_after[w])
            else:
                flipped = False
            say(f"{name:20s} | n={n:3d} m={m:5d} | k_bd={k_bd:2d} ({k_bd/(n+k_bd):.1%}) | "
                f"k_flip={kf:2d} ({kf/(n+kf):.1%}) by #{ch_rank} via {direc:4s} (theta={theta**.5:.3f}, beta*={c0**.5:.3f}) | verified={flipped}")
            rows.append({
                "dataset": name, "n": n, "m": m, "k_bd": k_bd,
                "bd_pct": f"{100*k_bd/(n+k_bd):.2f}", "k_flip": kf,
                "flip_pct": f"{100*kf/(n+kf):.2f}", "challenger_rank": ch_rank,
                "direction": direc, "beta_star": f"{c0**.5:.4f}",
                "beta_threshold": f"{theta**.5:.4f}", "verified": flipped,
            })
        else:
            say(f"{name:20s} | n={n:3d} m={m:5d} | k_bd={k_bd:2d} ({k_bd/(n+k_bd):.1%}) | winner dominates top-10 (no flip)")
            rows.append({
                "dataset": name, "n": n, "m": m, "k_bd": k_bd,
                "bd_pct": f"{100*k_bd/(n+k_bd):.2f}", "k_flip": -1,
                "flip_pct": "NA", "challenger_rank": -1,
                "direction": "none", "beta_star": f"{c0**.5:.4f}",
                "beta_threshold": "NA", "verified": False,
            })

    with open(os.path.join(RES_DIR, "winner_flip_table.csv"), "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)

    # 2. Verify Theorem 4: Boundedness of rule_shrink(lambda) under extreme sybil flooding
    say("\n=== 2. THEOREM 4 VERIFICATION: shrink(lambda) UNDER EXTREME DUMMY FLOODING (prior beta in [0.25, 4.0]) ===")
    P_ref = datasets["MTEB Sprint"]
    n_ref = len(P_ref)
    Tmax_ref = pairs(P_ref)[2].max()
    lambdas = [0.3, 0.4, 0.5, 0.6, 0.7]
    ratios = [0.1, 0.5, 1.0, 2.0, 5.0]
    shrink_curves = {}
    for lam in lambdas:
        rfn = rule_shrink(lam)
        vals = []
        for r in ratios:
            k = max(1, int(round(r * n_ref)))
            c_adv = rfn(np.vstack([P_ref, dummies_high(P_ref, k, Tmax_ref)]))
            vals.append(float(c_adv ** 0.5))
        shrink_curves[lam] = vals
        # Theoretical asymptotic upper bound (for lambda > 0.5, q_hi = 1 / (2*lambda), log-uniform prior on [1/16, 16])
        if lam > 0.5:
            q_hi = 0.5 / lam
            theo_cap = (np.exp(np.log(1 / 16) + q_hi * (np.log(16) - np.log(1 / 16)))) ** 0.5
            cap_str = f"asymptotic cap beta <= {theo_cap:.2f}"
        elif lam == 0.5:
            cap_str = "finite-k cap beta < 4.00 (boundary at k->inf)"
        else:
            cap_str = "UNBOUNDED as k->inf!"
        say(f"   lam={lam:.1f} | k/n={ratios} -> beta*={[round(v, 2) for v in vals]} | {cap_str}")

    # 3. Deterministic strong threshold-sweep attack (no randomness in candidate selection)
    say("\n=== 3. DETERMINISTIC OPTIMAL-DIRECTION THRESHOLD-SWEEP ATTACK (n=20, k<=5, 100 TRIALS) ===")
    FAST_GRID = np.exp(np.linspace(np.log(1 / 16), np.log(16), 201))
    def fast_shrink(lam):
        def _r(P):
            T = pairs(P)[2]
            m = len(T)
            if m == 0:
                return 1.0
            w = np.r_[np.full(m, (1 - lam) / m), np.full(len(FAST_GRID), lam / len(FAST_GRID))]
            all_t = np.r_[T, FAST_GRID]
            o = np.argsort(all_t)
            c = np.cumsum(w[o])
            return float(all_t[o][np.searchsorted(c, c[-1] / 2)])
        return _r

    test_rules = {
        "plain": rule_plain,
        "pareto": rule_pareto,
        "entry": rule_entry,
        "shrink0.5": fast_shrink(0.5),
        "shrink0.6": fast_shrink(0.6),
    }
    for rn, rfn in test_rules.items():
        wins = 0
        trials = 100
        for _ in range(trials):
            f, t = binormal_rates(rng, 20)
            P = P_of(f, t)
            b = rfn(P)
            o = np.argsort(key_score(P, b))
            w_idx, me = o[0], o[1]
            # Dense deterministic ROC curve of runner-up's own model
            a_exp = np.log(max(t[me], 1e-6)) / np.log(min(max(f[me], 1e-6), 1 - 1e-6))
            cf = np.exp(np.linspace(np.log(1e-4), -1e-4, 150))
            ct = cf ** a_exp
            Cands = P_of(cf, ct)
            Q = P
            for _step in range(5):
                best_m, best_Q = None, None
                for c_pt in Cands:
                    R = np.vstack([Q, c_pt])
                    q = rfn(R)
                    s = key_score(P, q)
                    mg = s[me] - s[w_idx]
                    if best_m is None or mg < best_m:
                        best_m, best_Q = mg, R
                Q = best_Q
                if best_m < 0:
                    wins += 1
                    break
        say(f"   {rn:10s} | deterministic threshold-sweep overtake rate = {wins/trials:.3f}")

    with open(os.path.join(RES_DIR, "winner_flip_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 4. Crisp 2-panel figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: k_flip vs k_bd on real leaderboards (% of field)
    names_plot = [r["dataset"].replace("MTEB ", "").replace(" (ep10)", "") for r in rows if r["k_flip"] >= 0]
    bd_vals = [float(r["bd_pct"]) for r in rows if r["k_flip"] >= 0]
    fl_vals = [float(r["flip_pct"]) for r in rows if r["k_flip"] >= 0]
    x = np.arange(len(names_plot))
    wbar = 0.36
    ax[0].bar(x - wbar / 2, bd_vals, wbar, label=r"Full breakdown ($k_{\mathrm{bd}}$)", color="#4c72b0", edgecolor="k", lw=0.5)
    ax[0].bar(x + wbar / 2, fl_vals, wbar, label=r"Winner flip ($k_{\mathrm{flip}}$)", color="#d62728", edgecolor="k", lw=0.5)
    for i, fv in enumerate(fl_vals):
        kf_int = [r["k_flip"] for r in rows if r["k_flip"] >= 0][i]
        ax[0].text(x[i] + wbar / 2, fv + 0.6, f"k={kf_int}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b22222")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names_plot, fontsize=8.5, rotation=10)
    ax[0].set_ylim(0, max(bd_vals) * 1.25)
    ax[0].set_ylabel("Dummies required (% of total field)")
    ax[0].set_title(r"(a) Exact Winner-Flip Cost vs. Full Breakdown")
    ax[0].legend(fontsize=8.2, loc="upper right")

    # Panel B: Theorem 4 shrink(lambda) boundedness curves
    palette = {0.3: "#d62728", 0.4: "#ff7f0e", 0.5: "#2ca02c", 0.6: "#1f77b4", 0.7: "#9467bd"}
    for lam in lambdas:
        ax[1].plot(ratios, shrink_curves[lam], "o-", lw=2, color=palette[lam], label=rf"$\lambda={lam:.1f}$")
    ax[1].axhline(4.0, ls="--", color="k", lw=1.1, label="Prior cap (beta = 4)")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"Adversarial dummy ratio $k / n$ (MTEB Sprint)")
    ax[1].set_ylabel(r"Resulting $\beta^*$ (log scale)")
    ax[1].set_title(r"(b) Shrinkage Boundedness Under Sybil Flooding")
    ax[1].legend(fontsize=8, loc="upper left", ncol=2)

    plt.tight_layout()
    fig_path = os.path.join(RES_DIR, "winner_flip_and_shrink.png")
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    say(f"\nSaved winner_flip_table.csv, winner_flip_summary.txt, and {fig_path}")


if __name__ == "__main__":
    main()
