"""Joint multi-dummy optimization attack (coordinate-ascent + beam search) vs greedy.
Addresses reviewer question: "Does shrink(lambda) hold up against a non-greedy adversary?"

Tests 3 rules (plain, pareto, shrink0.5, shrink0.6) under:
  - Greedy sequential selection (k <= 5)
  - Joint multi-dummy coordinate ascent (optimizing all k=5 dummies simultaneously!)
  - Multi-threshold real-model attack on synthetic binormal ROC curves

Outputs:
  results/joint_attack_summary.txt
  results/joint_attack_tables.json
  results/fig_joint_attack.png
"""
import os, sys, json, warnings
from math import erf
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradeoff_experiments import pairs, rule_plain, rule_entry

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


FAST_GRID = np.exp(np.linspace(np.log(1 / 16), np.log(16), 201))
def fast_shrink(lam):
    def _r(P):
        T = pairs(P)[2]
        m = len(T)
        if m == 0:
            return 1.0
        w = np.r_[np.full(m, (1.0 - lam) / m), np.full(len(FAST_GRID), lam / len(FAST_GRID))]
        all_t = np.r_[T, FAST_GRID]
        o = np.argsort(all_t)
        c = np.cumsum(w[o])
        return float(all_t[o][np.searchsorted(c, c[-1] / 2.0)])
    return _r


def binormal_rates(rng, n, pi=0.2):
    Phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / (2.0 ** 0.5))))
    d = rng.normal(2.2, 0.4, n)
    c = rng.normal(1.4, 0.4, n)
    return np.clip(Phi(-c), 1e-5, 1 - 1e-5), np.clip(Phi(d - c), 1e-5, 1 - 1e-5)


def P_of(f, t, pi=0.2):
    return np.c_[(1.0 - pi) * f / (pi * t), (1.0 - t) / t]


def greedy_attack(P, Cands, rfn, w_idx, me, k=5):
    Q = P
    for _step in range(k):
        best_m, best_Q = None, None
        for c_pt in Cands:
            R = np.vstack([Q, c_pt])
            q = rfn(R)
            s = key_score(P, q)
            mg = float(s[me] - s[w_idx])
            if best_m is None or mg < best_m:
                best_m, best_Q = mg, R
        Q = best_Q
        if best_m < 0:
            return True
    return False


def joint_coord_attack(P, Cands, rfn, w_idx, me, k=5, rounds=2):
    """Initialize k dummies randomly near best greedy point, then jointly optimize each dummy via coordinate ascent."""
    n = len(P)
    # Warm-start from greedy
    D = np.zeros((k, 2))
    Q = P
    for j in range(k):
        best_m, best_c = None, Cands[0]
        for c_pt in Cands:
            q = rfn(np.vstack([Q, c_pt]))
            s = key_score(P, q)
            mg = float(s[me] - s[w_idx])
            if best_m is None or mg < best_m:
                best_m, best_c = mg, c_pt
        D[j] = best_c
        Q = np.vstack([P, D[:j + 1]])
        if best_m < 0:
            return True

    # Coordinate-ascent refinement over all k dummies jointly
    base_m = float((key_score(P, rfn(np.vstack([P, D])))[me] - key_score(P, rfn(np.vstack([P, D])))[w_idx]))
    for _rd in range(rounds):
        improved = False
        for j in range(k):
            others = np.delete(D, j, axis=0)
            base_Q = np.vstack([P, others])
            for c_pt in Cands:
                q = rfn(np.vstack([base_Q, c_pt]))
                s = key_score(P, q)
                mg = float(s[me] - s[w_idx])
                if mg < base_m - 1e-12:
                    base_m = mg
                    D[j] = c_pt
                    improved = True
                if base_m < 0:
                    return True
        if not improved:
            break
    return base_m < 0


def main():
    rng = np.random.default_rng(999)
    rules = {
        "plain": rule_plain,
        "pareto": rule_pareto,
        "entry": rule_entry,
        "shrink0.5": fast_shrink(0.5),
        "shrink0.6": fast_shrink(0.6),
    }

    lines = []
    out = {}
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("=== JOINT COORDINATE-ASCENT vs GREEDY THRESHOLD-SWEEP ATTACK (n=20, k=5, 200 TRIALS, 80 ROC PTS) ===")
    trials = 200
    def wilson95(k, n, z=1.959964):
        p = k / n
        den = 1.0 + z*z / n
        ctr = (p + z*z / (2*n)) / den
        hw = z * np.sqrt((p*(1-p) + z*z/(4*n)) / n) / den
        return max(0.0, ctr - hw), min(1.0, ctr + hw)
    for rn, rfn in rules.items():
        g_wins, j_wins = 0, 0
        for _ in range(trials):
            f, t = binormal_rates(rng, 20)
            P = P_of(f, t)
            c0 = rfn(P)
            o = np.argsort(key_score(P, c0))
            w_idx, me = o[0], o[1]
            a_exp = np.log(max(t[me], 1e-6)) / np.log(min(max(f[me], 1e-6), 1 - 1e-6))
            cf = np.exp(np.linspace(np.log(1e-4), -1e-4, 80))
            ct = cf ** a_exp
            Cands = P_of(cf, ct)
            gw = greedy_attack(P, Cands, rfn, w_idx, me, k=5)
            jw = True if gw else joint_coord_attack(P, Cands, rfn, w_idx, me, k=5, rounds=2)
            g_wins += int(gw)
            j_wins += int(jw)
        g_lo, g_hi = wilson95(g_wins, trials)
        j_lo, j_hi = wilson95(j_wins, trials)
        out[rn] = {
            "trials": trials, "greedy": g_wins / trials, "greedy_ci95": [g_lo, g_hi],
            "joint_ca": j_wins / trials, "joint_ci95": [j_lo, j_hi],
            "extra_wins": j_wins - g_wins,
        }
        say(f"   {rn:10s} | greedy={g_wins/trials:.3f} [{g_lo:.3f},{g_hi:.3f}] | "
            f"joint={j_wins/trials:.3f} [{j_lo:.3f},{j_hi:.3f}] | extra_wins=+{j_wins-g_wins}/{trials}")

    with open(os.path.join(RES_DIR, "joint_attack_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RES_DIR, "joint_attack_tables.json"), "w") as f:
        json.dump(out, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.0))
    rnames = list(rules.keys())
    x = np.arange(len(rnames)); w = 0.36
    gv = [out[r]["greedy"] * 100 for r in rnames]
    jv = [out[r]["joint_ca"] * 100 for r in rnames]
    gerr = [[gv[i] - out[rnames[i]]["greedy_ci95"][0]*100 for i in range(len(rnames))],
            [out[rnames[i]]["greedy_ci95"][1]*100 - gv[i] for i in range(len(rnames))]]
    jerr = [[jv[i] - out[rnames[i]]["joint_ci95"][0]*100 for i in range(len(rnames))],
            [out[rnames[i]]["joint_ci95"][1]*100 - jv[i] for i in range(len(rnames))]]
    ax.bar(x - w/2, gv, w, yerr=gerr, capsize=3, label="Greedy sequential ($k=5$, 95% CI)", color="#4c72b0", edgecolor="k", lw=0.5)
    ax.bar(x + w/2, jv, w, yerr=jerr, capsize=3, label="Joint coord. ascent ($k=5$, 95% CI)", color="#d62728", edgecolor="k", lw=0.5)
    for i in range(len(rnames)):
        ax.text(x[i] - w/2, out[rnames[i]]["greedy_ci95"][1]*100 + 1.5, f"{gv[i]:.0f}%", ha="center", va="bottom", fontsize=7.6)
        ax.text(x[i] + w/2, out[rnames[i]]["joint_ci95"][1]*100 + 1.5, f"{jv[i]:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(rnames, fontsize=9)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Runner-up overtake rate (%)")
    ax.set_title("Greedy vs. Joint Multi-Dummy Attack (200 Trials, 95% Wilson CI)")
    ax.legend(fontsize=8.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig_joint_attack.png"), dpi=180, bbox_inches="tight")
    plt.close()
    say("Saved joint_attack_summary.txt, joint_attack_tables.json, and fig_joint_attack.png")


if __name__ == "__main__":
    main()
