"""Unified Optimality-Stability-Robustness evaluation across real & synthetic leaderboards.
Produces:
  results/unified_table.csv
  results/unified_summary.txt
  results/hero_trilemma.png

Usage:
  python code/unified_eval.py
"""
import os, sys, csv, json, warnings
from math import erf
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradeoff_experiments import (
    pairs, rule_plain, rule_entry, rule_shrink, opt, dummies, TASKS, load as load_mteb
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def pareto_mask(P):
    return np.array([not np.any(np.all(P <= p, axis=1) & np.any(P < p, axis=1)) for p in P])


def rule_pareto(P):
    t = pairs(P[pareto_mask(P)])[2]
    return float(np.median(t)) if len(t) else 1.0


def rule_f1(_P):
    return 1.0


def key_score(P, c):
    return P[:, 0] + c * P[:, 1]


def pair_signs(P, c):
    i, j = np.triu_indices(len(P), 1)
    k = key_score(P, c)
    d = k[i] - k[j]
    return np.where(np.abs(d) <= 1e-10 * (1.0 + np.abs(k[i])), 0, np.sign(d))


def reversals(P, a, b):
    return int(np.sum(pair_signs(P, a) * pair_signs(P, b) < 0))


def load_cada():
    path = os.path.join(ROOT, "data", "CADA-RRE.json")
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
    f = Phi(-c)
    t = Phi(d - c)
    return f, t


def P_of(f, t, pi=0.2):
    return np.c_[(1.0 - pi) * f / (pi * t), (1.0 - t) / t]


def exact_breakdown_k(n, m):
    return next(k for k in range(1, 10 * n + 10) if k * n + k * (k - 1) // 2 >= m)


def main():
    rng = np.random.default_rng(42)
    mteb_path = os.path.join(ROOT, "data", "mteb_pair_precision_recall.csv")
    datasets = {
        "CADA-RRE": load_cada(),
        "CNN-CIFAR10 (ep10)": load_cnn(10),
        "MTEB Sprint": load_mteb(mteb_path, "SprintDuplicateQuestions"),
        "MTEB SemEval15": load_mteb(mteb_path, "TwitterSemEval2015"),
        "MTEB URLCorpus": load_mteb(mteb_path, "TwitterURLCorpus"),
    }

    rules = {
        "plain": rule_plain,
        "pareto": rule_pareto,
        "entry": rule_entry,
        "shrink0.3": rule_shrink(0.3),
        "shrink0.5": rule_shrink(0.5),
        "F1": rule_f1,
    }

    lines = []
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    # 1. Real leaderboard summary table
    say("=== 1. REAL LEADERBOARDS: OPTIMALITY & BREAKDOWN ===")
    table_rows = []
    bd_points = []
    for name, P in datasets.items():
        n = len(P)
        _, _, T = pairs(P)
        m = len(T)
        pconf = m / (n * (n - 1) / 2)
        kp = exact_breakdown_k(n, m)
        bd_frac = kp / (n + kp)
        bd_lim = 1.0 - 1.0 / np.sqrt(1.0 + pconf)
        Tmax = T.max()

        # Verify entry-normalised empirical hijack k (cap search for speed)
        k_entry = None
        if n <= 300:
            step = 1 if n <= 40 else 2
            for k in range(1, n + 1, step):
                if rule_entry(np.vstack([P, dummies(P, k, Tmax)])) > Tmax:
                    k_entry = k
                    break

        k_plain_sim = next(
            (k for k in range(1, 3 * n + 1) if rule_plain(np.vstack([P, dummies(P, k, Tmax)])) > Tmax),
            None,
        )
        bd_points.append((name, n, pconf, bd_frac, bd_lim, kp, k_plain_sim, k_entry))
        say(f"{name:20s} | n={n:3d} p={pconf:.2f} | bd_plain={kp:2d} ({bd_frac:.1%}, lim {bd_lim:.1%}, sim={k_plain_sim}) | bd_entry={k_entry} ({(k_entry/(n+k_entry) if k_entry else float('nan')):.1%})")
        for rname, rfn in rules.items():
            c = rfn(P)
            om = opt(P, c)
            table_rows.append({
                "dataset": name, "n": n, "conflict_share": f"{pconf:.4f}",
                "rule": rname, "beta": f"{c**0.5:.4f}", "optimality": f"{om:.4f}",
                "bd_plain_frac": f"{bd_frac:.4f}", "bd_limit": f"{bd_lim:.4f}",
            })
        say("   " + " | ".join(f"{rn}: beta={rules[rn](P)**.5:.3f} (opt={opt(P, rules[rn](P)):.3f})" for rn in rules))

    csv_path = os.path.join(RES_DIR, "unified_table.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    # 2. Optimality vs Stability (adding 1 honest entry) on synthetic binormal (n=20, 50)
    say("\n=== 2. OPTIMALITY vs STABILITY (BINORMAL, 1 NEW ENTRY, 300 TRIALS) ===")
    stab_stats = {}
    for n in (20, 50):
        res = {rn: ([], [], []) for rn in list(rules.keys()) + ["frozen-half"]}
        viol = 0
        for _ in range(300):
            f1, t1 = binormal_rates(rng, n)
            f2, t2 = binormal_rates(rng, 1)
            P = P_of(f1, t1)
            Q = np.vstack([P, P_of(f2, t2)])
            r_new = len(pairs(Q)[2]) - len(pairs(P)[2])
            for rn, rfn in rules.items():
                a, b = rfn(P), rfn(Q)
                rev = reversals(P, a, b)
                if rn == "plain" and rev > r_new // 2:
                    viol += 1
                res[rn][0].append(opt(P, a))
                res[rn][1].append(rev > 0)
                res[rn][2].append(rev / (n * (n - 1) / 2))
            fr = rule_plain(P[: n // 2])
            if np.isnan(fr):
                fr = 1.0
            res["frozen-half"][0].append(opt(P, fr))
            res["frozen-half"][1].append(False)
            res["frozen-half"][2].append(0.0)
        say(f"-- n={n} (plain bound violations: {viol})")
        for rn, (os_, rs_, fs_) in res.items():
            stab_stats[(n, rn)] = (float(np.mean(os_)), float(np.mean(rs_)), float(np.mean(fs_)))
            say(f"   {rn:12s} | opt={np.mean(os_):.3f} (p5={np.quantile(os_, 0.05):.3f}) | rev_prob={np.mean(rs_):.3f} | mean_rev_frac={np.mean(fs_):.4f}")

    # 3. Strategic runner-up attack comparison (degraded vs threshold-sweep dummies)
    say("\n=== 3. RUNNER-UP ATTACK (n=20, k<=5 DUMMIES, 120 TRIALS, 120 CANDIDATES) ===")
    FAST_GRID = np.exp(np.linspace(np.log(1 / 16), np.log(16), 201))
    def fast_shrink05(P):
        T = pairs(P)[2]
        m = len(T)
        if m == 0:
            return 1.0
        w = np.r_[np.full(m, 0.5 / m), np.full(len(FAST_GRID), 0.5 / len(FAST_GRID))]
        all_t = np.r_[T, FAST_GRID]
        o = np.argsort(all_t)
        c = np.cumsum(w[o])
        return float(all_t[o][np.searchsorted(c, c[-1] / 2)])
    attack_rules = ["plain", "pareto", "entry", "shrink0.5", "F1"]
    attack_fns = {**rules, "shrink0.5": fast_shrink05}
    attack_res = {}
    for rn in attack_rules:
        if rn == "F1":
            attack_res[("degraded", rn)] = 0.0
            attack_res[("thresholds", rn)] = 0.0
            say(f"   {rn:10s} | degraded=0.000 | thresholds=0.000 (fixed metric)")
            continue
        rfn = attack_fns[rn]
        out_m = {}
        for mode in ("degraded", "thresholds"):
            wins = 0
            T_trials = 120
            for _ in range(T_trials):
                f, t = binormal_rates(rng, 20)
                P = P_of(f, t)
                b = rfn(P)
                o = np.argsort(key_score(P, b))
                w_idx, me = o[0], o[1]
                if mode == "degraded":
                    u = rng.random((120, 2))
                    cf = f[me] + u[:, 0] * (1.0 - f[me]) * rng.choice([0.05, 0.3, 1.0], 120)
                    ct = t[me] * (1.0 - u[:, 1] * rng.choice([0.05, 0.3, 1.0], 120))
                else:
                    a_exp = np.log(max(t[me], 1e-6)) / np.log(min(max(f[me], 1e-6), 1 - 1e-6))
                    cf = np.exp(rng.uniform(np.log(1e-4), -1e-4, 120))
                    ct = cf ** a_exp
                Cands = P_of(cf, ct)
                Q = P
                for _step in range(5):
                    best_m = None
                    best_Q = None
                    for c_pt in Cands:
                        R = np.vstack([Q, c_pt])
                        q = rfn(R)
                        s = key_score(P, q)
                        mg = s[me] - s[w_idx]
                        if best_m is None or mg < best_m:
                            best_m = mg
                            best_Q = R
                    Q = best_Q
                    if best_m < 0:
                        wins += 1
                        break
            out_m[mode] = wins / T_trials
            attack_res[(mode, rn)] = out_m[mode]
        say(f"   {rn:10s} | degraded={out_m['degraded']:.3f} | thresholds={out_m['thresholds']:.3f}")

    sum_path = os.path.join(RES_DIR, "unified_summary.txt")
    with open(sum_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    # 4. Hero 3-panel figure: Optimality-Stability-Robustness Trilemma
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Optimality vs Stability (n=50 binormal)
    colors = {
        "plain": "#d62728", "pareto": "#9467bd", "entry": "#ff7f0e",
        "shrink0.3": "#2ca02c", "shrink0.5": "#17becf", "frozen-half": "#1f77b4", "F1": "#7f7f7f"
    }
    offsets = {
        "plain": (-0.01, -0.017), "pareto": (0.02, -0.004), "entry": (-0.01, -0.026),
        "shrink0.3": (0.022, 0.002), "shrink0.5": (-0.175, 0.006),
        "frozen-half": (0.02, -0.014), "F1": (0.02, 0.004),
    }
    for rn in ["plain", "pareto", "entry", "shrink0.3", "shrink0.5", "frozen-half", "F1"]:
        om, rp, _ = stab_stats[(50, rn)]
        ax[0].scatter(rp, om, s=95, color=colors[rn], zorder=4, edgecolors="k", linewidths=0.6)
        dx, dy = offsets[rn]
        ax[0].text(rp + dx, om + dy, rn, fontsize=8.2, fontweight="bold", color=colors[rn],
                   ha="right" if rn in ("plain", "entry") else "left")
    ax[0].set_xlim(-0.04, 0.96)
    ax[0].set_ylim(0.78, 1.015)
    ax[0].set_xlabel("Reversal prob. on 1 new entry (lower = better)")
    ax[0].set_ylabel(r"Mean optimality $\Omega$ (higher = better)")
    ax[0].set_title("(a) Optimality vs. Stability (n=50)")

    # Panel B: Breakdown point curve + real datasets
    pg = np.linspace(0.01, 1.0, 200)
    ax[1].plot(pg, (1.0 - 1.0 / np.sqrt(1.0 + pg)) * 100.0, "k-", lw=2, label=r"$1 - 1/\sqrt{1+p}$ (plain)")
    ax[1].axhline(50.0, ls=":", color="gray", lw=1.2, label="Classic median (50%)")
    ax[1].axhline((1.0 - 1.0 / np.sqrt(2.0)) * 100.0, ls="--", color="#d62728", lw=1.0, alpha=0.7, label="Worst-case cap (29.3%)")
    for name, n, pconf, bd_frac, _lim, _kp, _kps, k_ent in bd_points:
        ax[1].scatter(pconf, bd_frac * 100.0, s=70, color="#d62728", zorder=5, edgecolors="k", linewidths=0.5)
        if k_ent is not None:
            ax[1].scatter(pconf, k_ent / (n + k_ent) * 100.0, s=60, marker="^", color="#ff7f0e", zorder=5, edgecolors="k", linewidths=0.5)
        short = name.replace("MTEB ", "").replace(" (ep10)", "")
        ax[1].annotate(short, (pconf, bd_frac * 100.0), textcoords="offset points", xytext=(4, -10), fontsize=7.5)
    # Legend proxies for markers
    ax[1].scatter([], [], s=60, color="#d62728", edgecolors="k", linewidths=0.5, label="Real: plain")
    ax[1].scatter([], [], s=55, marker="^", color="#ff7f0e", edgecolors="k", linewidths=0.5, label="Real: entry-norm.")
    ax[1].set_xlim(0.0, 1.0)
    ax[1].set_ylim(0, 55)
    ax[1].set_xlabel(r"Conflict share $p$")
    ax[1].set_ylabel("Breakdown fraction (%)")
    ax[1].set_title("(b) Exact Breakdown Point")
    ax[1].legend(fontsize=7.5, loc="lower right")

    # Panel C: Strategic Attack success rate
    x = np.arange(len(attack_rules))
    width = 0.36
    deg_vals = [attack_res[("degraded", rn)] * 100.0 for rn in attack_rules]
    thr_vals = [attack_res[("thresholds", rn)] * 100.0 for rn in attack_rules]
    ax[2].bar(x - width / 2, deg_vals, width, label="Degraded copies", color="#4c72b0", edgecolor="k", linewidth=0.5)
    ax[2].bar(x + width / 2, thr_vals, width, label="Threshold sweeps", color="#dd8452", edgecolor="k", linewidth=0.5)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(attack_rules, fontsize=8.5)
    ax[2].set_ylim(0, 82)
    ax[2].set_ylabel("Runner-up overtake rate (%)")
    ax[2].set_title(r"(c) Strategic Attack ($k \leq 5$ dummies)")
    ax[2].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    fig_path = os.path.join(RES_DIR, "hero_trilemma.png")
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    say(f"\nSaved {csv_path}, {sum_path}, and {fig_path}")


if __name__ == "__main__":
    main()
