"""Extended research experiments for the full 10-page paper:
  A. Class prevalence sweep (S3 uniform ROC, S5 near-oracle, binormal)
  B. Sample-size scaling (n=10..200) of reversal probability, fraction, and winner flips
  C. CNN-CIFAR10 per-epoch dynamics (epochs 1..10: beta*, k_bd, k_flip, Kendall tau)
  D. Full shrinkage parameter sweep (lambda = 0.0..1.0)
  E. Top-10 challenger winner-flip spectrum on real leaderboards
  F. Pairwise Kendall-tau rank correlation matrix between ranking rules

Outputs:
  results/extended_summary.txt
  results/extended_tables.json
  results/fig_prevalence_scaling.png
  results/fig_shrink_lambda_sweep.png
  results/fig_cnn_epoch_dynamics.png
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


def pair_signs_vec(v):
    i, j = np.triu_indices(len(v), 1)
    d = v[i] - v[j]
    return np.where(np.abs(d) <= 1e-12 * (1.0 + np.abs(v[i])), 0, np.sign(d))


def kendall_tau_scores(s1, s2):
    a, b = pair_signs_vec(s1), pair_signs_vec(s2)
    mask = (a != 0) | (b != 0)
    if not np.any(mask):
        return 1.0
    return float(np.mean(a[mask] * b[mask]))


def reversals(P, a, b):
    sa = pair_signs_vec(key_score(P, a))
    sb = pair_signs_vec(key_score(P, b))
    return int(np.sum(sa * sb < 0))


def dummies_high(P, k, Tmax):
    X0 = 1e4 * max(Tmax, 1.0) * max(P[:, 1].max(), 1.0)
    a = np.arange(k, dtype=float)
    return np.c_[X0 * (1.0 + 1e-3 * a), (k - a) * 1e-9]


def exact_k_to_cross(n, T, target, direction):
    if direction == "high":
        n_stay = int(np.sum(T <= target))
        n_help = int(np.sum(T > target))
    else:
        n_stay = int(np.sum(T >= target))
        n_help = int(np.sum(T < target))
    if n_stay < n_help:
        return 0
    return next(k for k in range(1, 5 * n + 10) if n_help + k * n + k * (k - 1) // 2 > n_stay)


def exact_k_bd(n, m):
    return next(k for k in range(1, 5 * n + 10) if k * n + k * (k - 1) // 2 >= m)


def load_cada():
    path = os.path.join(ROOT, "data", "CADA-RRE.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    C = np.array([[v["num_tp"], v["num_fp"], v["num_fn"], v["num_tn"]] for v in d.values()], float)
    U = np.unique(C, axis=0)
    V = U[U[:, 0] > 0]
    return np.c_[V[:, 1] / V[:, 0], V[:, 2] / V[:, 0]]


def load_cnn_epoch(epoch):
    path = os.path.join(RES_DIR, "cnn_runs.csv")
    rows = [r for r in csv.DictReader(open(path)) if int(r["epoch"]) == epoch and int(r["tp"]) > 0]
    C = np.array([[int(r[k]) for k in ("tp", "fp", "fn", "tn")] for r in rows], float)
    return np.c_[C[:, 1] / C[:, 0], C[:, 2] / C[:, 0]]


def sample_dist(rng, n, pi, kind):
    if kind == "S3":
        f = np.clip(rng.random(n), 1e-4, 1 - 1e-4)
        t = np.clip(rng.random(n), 1e-4, 1 - 1e-4)
    elif kind == "S5":
        f = np.clip(rng.random(n) * pi, 1e-5, 1 - 1e-5)
        t = np.clip(pi + rng.random(n) * (1.0 - pi), 1e-5, 1 - 1e-5)
    else:  # binormal
        Phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / (2.0 ** 0.5))))
        d = rng.normal(2.2, 0.4, n)
        c = rng.normal(1.4, 0.4, n)
        f = np.clip(Phi(-c), 1e-5, 1 - 1e-5)
        t = np.clip(Phi(d - c), 1e-5, 1 - 1e-5)
    return np.c_[(1.0 - pi) * f / (pi * t), (1.0 - t) / t]


FAST_GRID = np.exp(np.linspace(np.log(1 / 16), np.log(16), 201))
def fast_shrink(lam):
    if lam <= 0.0:
        return rule_plain
    if lam >= 1.0:
        return lambda _P: 1.0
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


def main():
    rng = np.random.default_rng(2026)
    lines = []
    out_json = {}
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    mteb_path = os.path.join(ROOT, "data", "mteb_pair_precision_recall.csv")
    datasets = {
        "CADA-RRE": load_cada(),
        "CNN-CIFAR10": load_cnn_epoch(10),
        "MTEB Sprint": load_mteb(mteb_path, "SprintDuplicateQuestions"),
        "MTEB SemEval15": load_mteb(mteb_path, "TwitterSemEval2015"),
        "MTEB URLCorpus": load_mteb(mteb_path, "TwitterURLCorpus"),
    }
    datasets = {k: v for k, v in datasets.items() if v is not None}

    # --- A. Class Prevalence Sweep ---
    say("=== A. CLASS PREVALENCE SWEEP (n=40, 80 TRIALS) ===")
    pis = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]
    prev_res = {}
    for kind in ("S3", "S5", "binormal"):
        prev_res[kind] = []
        for pi in pis:
            ps, betas, f1_opts, bd_lims, sh_opts = [], [], [], [], []
            for _ in range(80):
                P = sample_dist(rng, 40, pi, kind)
                T = pairs(P)[2]
                if len(T) < 5:
                    continue
                pconf = len(T) / (40 * 39 / 2)
                ps.append(pconf)
                betas.append(float(np.median(T)) ** 0.5)
                f1_opts.append(opt(P, 1.0))
                sh_opts.append(opt(P, fast_shrink(0.6)(P)))
                bd_lims.append(1.0 - 1.0 / np.sqrt(1.0 + pconf))
            row = {
                "pi": pi, "p": float(np.mean(ps)), "beta_star": float(np.mean(betas)),
                "f1_opt": float(np.mean(f1_opts)), "shrink06_opt": float(np.mean(sh_opts)),
                "bd_lim": float(np.mean(bd_lims)),
            }
            prev_res[kind].append(row)
        say(f"-- {kind}: " + " | ".join(
            f"pi={r['pi']:.2f}: b*={r['beta_star']:.2f}, F1o={r['f1_opt']:.2f}, p={r['p']:.2f}" for r in prev_res[kind]
        ))
    out_json["prevalence"] = prev_res

    # --- B. Sample-Size Scaling ---
    say("\n=== B. SAMPLE-SIZE SCALING (BINORMAL, 1 NEW ENTRY, 200 TRIALS) ===")
    ns = [10, 20, 35, 50, 75, 100, 150]
    scale_res = []
    for n in ns:
        rev_any, rev_frac, win_flip = [], [], []
        npairs = n * (n - 1) / 2
        for _ in range(200):
            P = sample_dist(rng, n, 0.2, "binormal")
            Q = np.vstack([P, sample_dist(rng, 1, 0.2, "binormal")])
            a, b = rule_plain(P), rule_plain(Q)
            r = reversals(P, a, b)
            rev_any.append(r > 0)
            rev_frac.append(r / npairs)
            win_flip.append(int(np.argmin(key_score(P, a))) != int(np.argmin(key_score(P, b))))
        row = {
            "n": n, "rev_prob": float(np.mean(rev_any)),
            "mean_rev_frac": float(np.mean(rev_frac)),
            "win_flip_prob": float(np.mean(win_flip)),
        }
        scale_res.append(row)
        say(f"   n={n:3d} | rev_prob={row['rev_prob']:.3f} | mean_rev_frac={row['mean_rev_frac']:.5f} | win_flip={row['win_flip_prob']:.3f}")
    out_json["scaling"] = scale_res

    # --- C. CNN-CIFAR10 Per-Epoch Dynamics ---
    say("\n=== C. CNN-CIFAR10 PER-EPOCH DYNAMICS (EPOCHS 1..10) ===")
    cnn_ep = []
    for ep in range(1, 11):
        P = load_cnn_epoch(ep)
        n = len(P)
        T = pairs(P)[2]
        m = len(T)
        pconf = m / (n * (n - 1) / 2)
        c_pl = rule_plain(P)
        c_en = rule_entry(P)
        c_sh = fast_shrink(0.6)(P)
        k_bd = exact_k_bd(n, m)
        ord_pl = np.argsort(key_score(P, c_pl))
        w = ord_pl[0]
        kf = None
        for rk in range(1, n):
            ch = ord_pl[rk]
            dx, dy = P[ch, 0] - P[w, 0], P[ch, 1] - P[w, 1]
            if dx * dy >= 0:
                continue
            th = -dx / dy
            d = "high" if th > c_pl else "low"
            kv = exact_k_to_cross(n, T, th, d)
            if kf is None or kv < kf:
                kf = kv
        tau_f1 = kendall_tau_scores(key_score(P, c_pl), key_score(P, 1.0))
        tau_en = kendall_tau_scores(key_score(P, c_pl), key_score(P, c_en))
        tau_sh = kendall_tau_scores(key_score(P, c_pl), key_score(P, c_sh))
        row = {
            "epoch": ep, "n": n, "p": float(pconf), "beta_plain": float(c_pl ** 0.5),
            "beta_entry": float(c_en ** 0.5), "beta_shrink06": float(c_sh ** 0.5),
            "f1_opt": float(opt(P, 1.0)), "k_bd": int(k_bd), "k_flip": int(kf if kf is not None else -1),
            "tau_f1": tau_f1, "tau_entry": tau_en, "tau_shrink06": tau_sh,
        }
        cnn_ep.append(row)
        say(f"   ep={ep:2d} | n={n:2d} p={pconf:.2f} | b*={row['beta_plain']:.3f} en={row['beta_entry']:.3f} sh6={row['beta_shrink06']:.3f} | "
            f"F1o={row['f1_opt']:.3f} | k_bd={k_bd} k_flip={row['k_flip']} | tau(F1)={tau_f1:.3f} tau(en)={tau_en:.3f}")
    out_json["cnn_epochs"] = cnn_ep

    # --- D. Full Shrinkage Lambda Sweep ---
    say("\n=== D. FULL SHRINKAGE LAMBDA SWEEP ===")
    lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    lam_res = {"lams": lams, "real_opt": {}, "sprint_flood_5x": [], "syn_opt": [], "syn_rev": []}
    for name in ("CADA-RRE", "CNN-CIFAR10", "MTEB Sprint", "MTEB SemEval15"):
        P = datasets[name]
        lam_res["real_opt"][name] = [float(opt(P, fast_shrink(l)(P))) for l in lams]
    P_sp = datasets["MTEB Sprint"]
    Tmax_sp = pairs(P_sp)[2].max()
    D_5x = dummies_high(P_sp, 5 * len(P_sp), Tmax_sp)
    P_sp_5x = np.vstack([P_sp, D_5x])
    for l in lams:
        c_adv = fast_shrink(l)(P_sp_5x)
        lam_res["sprint_flood_5x"].append(float(min(c_adv ** 0.5, 1e6)))
    # Synthetic binormal n=40 stability/optimality across lambda
    syn_Ps = [(sample_dist(rng, 40, 0.2, "binormal"), sample_dist(rng, 1, 0.2, "binormal")) for _ in range(120)]
    for l in lams:
        rfn = fast_shrink(l)
        os_, rs_ = [], []
        for P, q_pt in syn_Ps:
            Q = np.vstack([P, q_pt])
            a, b = rfn(P), rfn(Q)
            os_.append(opt(P, a))
            rs_.append(reversals(P, a, b) > 0)
        lam_res["syn_opt"].append(float(np.mean(os_)))
        lam_res["syn_rev"].append(float(np.mean(rs_)))
        say(f"   lam={l:.1f} | syn_opt={np.mean(os_):.3f} | syn_rev={np.mean(rs_):.3f} | Sprint5x_beta={lam_res['sprint_flood_5x'][-1]:.2f} | "
            f"CADA_opt={lam_res['real_opt']['CADA-RRE'][-len(lams)+lams.index(l)]:.3f}")
    out_json["lambda_sweep"] = lam_res

    # --- E. Top-10 Challenger Flip Spectrum ---
    say("\n=== E. TOP-10 CHALLENGER WINNER-FLIP SPECTRUM ===")
    spec_res = {}
    for name in ("CADA-RRE", "CNN-CIFAR10", "MTEB Sprint", "MTEB SemEval15"):
        P = datasets[name]
        n = len(P)
        T = pairs(P)[2]
        c0 = rule_plain(P)
        ord_pl = np.argsort(key_score(P, c0))
        w = ord_pl[0]
        entries = []
        for rk in range(1, min(10, n)):
            ch = ord_pl[rk]
            dx, dy = P[ch, 0] - P[w, 0], P[ch, 1] - P[w, 1]
            if dx * dy >= 0:
                entries.append({"rank": rk + 1, "k_flip": None, "direction": "dom", "theta_beta": None})
            else:
                th = -dx / dy
                d = "high" if th > c0 else "low"
                kv = exact_k_to_cross(n, T, th, d)
                entries.append({"rank": rk + 1, "k_flip": int(kv), "direction": d, "theta_beta": float(th ** 0.5)})
        spec_res[name] = entries
        say(f"   {name:15s}: " + ", ".join(
            f"#{e['rank']}:{'dom' if e['k_flip'] is None else str(e['k_flip'])+e['direction'][0]}" for e in entries
        ))
    out_json["top10_spectrum"] = spec_res

    # --- F. Pairwise Kendall-tau Matrix (CADA-RRE & MTEB SemEval15) ---
    say("\n=== F. KENDALL-TAU RANK CORRELATION MATRIX (MTEB SemEval15) ===")
    P_se = datasets["MTEB SemEval15"]
    rule_scores = {
        "Pr": P_se[:, 0],
        "Re": P_se[:, 1],
        "F1": key_score(P_se, 1.0),
        "plain": key_score(P_se, rule_plain(P_se)),
        "pareto": key_score(P_se, rule_pareto(P_se)),
        "entry": key_score(P_se, rule_entry(P_se)),
        "shrink0.6": key_score(P_se, fast_shrink(0.6)(P_se)),
    }
    rnames = list(rule_scores.keys())
    tau_mat = {}
    for r1 in rnames:
        tau_mat[r1] = {r2: kendall_tau_scores(rule_scores[r1], rule_scores[r2]) for r2 in rnames}
        say(f"   {r1:10s}: " + "  ".join(f"{tau_mat[r1][r2]:+.3f}" for r2 in rnames))
    out_json["tau_matrix_semeval"] = tau_mat

    with open(os.path.join(RES_DIR, "extended_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RES_DIR, "extended_tables.json"), "w") as f:
        json.dump(out_json, f, indent=2)

    # --- Generate 3 crisp publication figures ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 4: Prevalence sweep & Sample-size scaling
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    pal = {"S3": "#1f77b4", "S5": "#2ca02c", "binormal": "#d62728"}
    for kind in ("S3", "S5", "binormal"):
        xs = [r["pi"] for r in prev_res[kind]]
        ys = [r["f1_opt"] for r in prev_res[kind]]
        ax[0].plot(xs, ys, "o-", lw=2, color=pal[kind], label=rf"{kind} ($F_1$ opt.)")
        y2 = [r["shrink06_opt"] for r in prev_res[kind]]
        ax[0].plot(xs, y2, "--", lw=1.4, color=pal[kind], alpha=0.65, label=rf"{kind} (shrink0.6)")
    ax[0].set_xlabel(r"Positive class prevalence $\pi_+$")
    ax[0].set_ylabel(r"Mean optimality $\Omega$")
    ax[0].set_ylim(0.48, 1.03)
    ax[0].set_title(r"(a) Optimality Across Class Prevalence ($\pi_+$)")
    ax[0].legend(fontsize=7.3, ncol=2, loc="lower left")

    ns_p = [r["n"] for r in scale_res]
    ax[1].plot(ns_p, [r["rev_prob"] * 100 for r in scale_res], "o-", lw=2, color="#d62728", label="Any reversal prob. (%)")
    ax[1].plot(ns_p, [r["win_flip_prob"] * 100 for r in scale_res], "s-", lw=2, color="#ff7f0e", label="Winner-flip prob. (%)")
    ax2 = ax[1].twinx()
    ax2.plot(ns_p, [r["mean_rev_frac"] * 100 for r in scale_res], "^--", lw=1.6, color="#1f77b4", label="Mean reversed pairs (%)")
    ax2.set_ylabel("Mean reversed pairs (%)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax[1].set_xlabel(r"Leaderboard size $n$ (binormal)")
    ax[1].set_ylabel("Probability on 1 new entry (%)")
    ax[1].set_title("(b) Single-Entry Instability vs. Field Size $n$")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=7.6, loc="center right")
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig_prevalence_scaling.png"), dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 5: Full Shrinkage Lambda Sweep
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    rpal = {"CADA-RRE": "#d62728", "CNN-CIFAR10": "#2ca02c", "MTEB Sprint": "#1f77b4", "MTEB SemEval15": "#9467bd"}
    for name in ("CADA-RRE", "CNN-CIFAR10", "MTEB Sprint", "MTEB SemEval15"):
        ax[0].plot(lams, lam_res["real_opt"][name], "o-", lw=1.9, color=rpal[name], label=name)
    ax[0].axvline(0.5, ls="--", color="k", lw=1.1, label=r"Phase boundary $\lambda=0.5$")
    ax[0].set_xlabel(r"Prior shrinkage weight $\lambda$")
    ax[0].set_ylabel(r"Optimality $\Omega$")
    ax[0].set_ylim(0.58, 1.03)
    ax[0].set_title(r"(a) Real-Leaderboard Optimality vs. $\lambda$")
    ax[0].legend(fontsize=7.8, loc="lower left")

    ax[1].plot(lams, [r * 100 for r in lam_res["syn_rev"]], "o-", lw=2, color="#d62728", label="Single-entry rev. prob. (%)")
    ax[1].plot(lams, [r * 100 for r in lam_res["syn_opt"]], "s-", lw=2, color="#2ca02c", label=r"Synthetic optimality $\Omega$ (%)")
    ax[1].axvline(0.5, ls="--", color="k", lw=1.1)
    ax[1].axvspan(0.5, 1.0, color="#2ca02c", alpha=0.07, label="Provably bounded region")
    ax[1].set_xlabel(r"Prior shrinkage weight $\lambda$")
    ax[1].set_ylabel("Percentage (%)")
    ax[1].set_ylim(0, 108)
    ax[1].set_title(r"(b) Stability–Optimality–Boundedness Regions")
    ax[1].legend(fontsize=7.8, loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig_shrink_lambda_sweep.png"), dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 6: CNN-CIFAR10 Per-Epoch Dynamics
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    eps = [r["epoch"] for r in cnn_ep]
    ax[0].plot(eps, [r["beta_plain"] for r in cnn_ep], "o-", lw=2, color="#d62728", label="plain")
    ax[0].plot(eps, [r["beta_entry"] for r in cnn_ep], "s-", lw=1.8, color="#ff7f0e", label="entry")
    ax[0].plot(eps, [r["beta_shrink06"] for r in cnn_ep], "^-", lw=1.8, color="#1f77b4", label="shrink0.6")
    ax[0].axhline(1.0, ls="--", color="gray", lw=1.0, label=r"$F_1$ ($\beta=1$)")
    ax[0].set_xlabel("Training epoch")
    ax[0].set_ylabel(r"Selected $\beta^*$")
    ax[0].set_title(r"(a) Optimal $\beta^*$ Across CNN Training Epochs")
    ax[0].legend(fontsize=8)

    ax[1].plot(eps, [r["k_bd"] for r in cnn_ep], "o-", lw=2, color="#4c72b0", label=r"Full breakdown $k_{\mathrm{bd}}$")
    ax[1].plot(eps, [r["k_flip"] for r in cnn_ep], "s-", lw=2, color="#d62728", label=r"Winner flip $k_{\mathrm{flip}}$")
    ax[1].set_xlabel("Training epoch")
    ax[1].set_ylabel("Dummies required (count)")
    ax[1].set_ylim(0, max(r["k_bd"] for r in cnn_ep) + 2)
    ax[1].set_title(r"(b) Attack Cost Across CNN Training Epochs")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig_cnn_epoch_dynamics.png"), dpi=180, bbox_inches="tight")
    plt.close()

    say("\nSaved extended_summary.txt, extended_tables.json, and 3 figures.")


if __name__ == "__main__":
    main()
