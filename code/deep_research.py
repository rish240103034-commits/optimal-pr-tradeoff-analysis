"""Deep research experiments adding genuinely novel, practical findings:
  1. Honest-Team Multi-Checkpoint Attack on REAL CNN-CIFAR10 (submitting earlier epochs!)
  2. Non-Monotonicity / Dominated-Entry Paradox (a strictly dominated model flipping #1/#2!)
  3. Distribution-Shift Transfer of Frozen beta* (Gen1 -> Gen2/Gen3 stronger models & CNN ep2/3/5 -> ep10)
  4. Alternative Robust Estimators (log-mean, trimmed-10%, clipped-log) vs plain/shrink/frozen

Outputs:
  results/deep_summary.txt
  results/deep_tables.json
  results/fig_deep_insights.png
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


def pair_signs_vec(v):
    i, j = np.triu_indices(len(v), 1)
    d = v[i] - v[j]
    return np.where(np.abs(d) <= 1e-12 * (1.0 + np.abs(v[i])), 0, np.sign(d))


def kendall_tau_scores(s1, s2):
    a, b = pair_signs_vec(s1), pair_signs_vec(s2)
    mask = (a != 0) | (b != 0)
    return float(np.mean(a[mask] * b[mask])) if np.any(mask) else 1.0


def reversals(P, a, b):
    return int(np.sum(pair_signs_vec(key_score(P, a)) * pair_signs_vec(key_score(P, b)) < 0))


def dummies_high(P, k, Tmax):
    X0 = 1e4 * max(Tmax, 1.0) * max(P[:, 1].max(), 1.0)
    a = np.arange(k, dtype=float)
    return np.c_[X0 * (1.0 + 1e-3 * a), (k - a) * 1e-9]


def rule_log_mean(P):
    T = pairs(P)[2]
    return float(np.exp(np.mean(np.log(np.maximum(T, 1e-30))))) if len(T) else 1.0


def rule_trimmed(frac=0.10):
    def _r(P):
        T = np.sort(pairs(P)[2])
        m = len(T)
        if m == 0:
            return 1.0
        k = int(np.floor(frac * m))
        Ts = T[k: m - k] if m - 2 * k >= 1 else T
        return float(np.median(Ts))
    return _r


def rule_clipped_log_mean(bound=np.log(16.0)):
    def _r(P):
        T = pairs(P)[2]
        if len(T) == 0:
            return 1.0
        lt = np.clip(np.log(np.maximum(T, 1e-30)), -bound, bound)
        return float(np.exp(np.mean(lt)))
    return _r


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


def binormal_sample(rng, n, d_mean=2.2, d_sd=0.4, c_mean=1.4, c_sd=0.4, pi=0.2):
    Phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / (2.0 ** 0.5))))
    d = rng.normal(d_mean, d_sd, n)
    c = rng.normal(c_mean, c_sd, n)
    f = np.clip(Phi(-c), 1e-5, 1 - 1e-5)
    t = np.clip(Phi(d - c), 1e-5, 1 - 1e-5)
    return np.c_[(1.0 - pi) * f / (pi * t), (1.0 - t) / t]


def load_cnn_all():
    rows = list(csv.DictReader(open(os.path.join(RES_DIR, "cnn_runs.csv"))))
    by_ep = {}
    by_id = {}
    for r in rows:
        tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
        if tp <= 0:
            continue
        ep = int(r["epoch"])
        rid = r["run_id"]
        pt = np.array([fp / tp, fn / tp], float)
        by_ep.setdefault(ep, []).append((rid, pt))
        by_id.setdefault(rid, []).append((ep, pt))
    return by_ep, by_id


def load_cada():
    path = os.path.join(ROOT, "data", "CADA-RRE.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    C = np.array([[v["num_tp"], v["num_fp"], v["num_fn"], v["num_tn"]] for v in d.values()], float)
    U = np.unique(C, axis=0)
    V = U[U[:, 0] > 0]
    return np.c_[V[:, 1] / V[:, 0], V[:, 2] / V[:, 0]]


def main():
    rng = np.random.default_rng(777)
    lines = []
    out_json = {}
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    # ---------------------------------------------------------------
    # 1. Honest-Team Multi-Checkpoint Attack on REAL CNN-CIFAR10
    # ---------------------------------------------------------------
    say("=== 1. HONEST-TEAM MULTI-CHECKPOINT ATTACK ON REAL CNN-CIFAR10 ===")
    by_ep, by_id = load_cnn_all()
    ep10 = by_ep[10]
    names10 = [x[0] for x in ep10]
    P10 = np.array([x[1] for x in ep10])
    c0 = rule_plain(P10)
    s0 = key_score(P10, c0)
    ord10 = np.argsort(s0)
    w_idx = ord10[0]
    w_name = names10[w_idx]
    say(f"Baseline ep10: n={len(P10)}, beta*={c0**.5:.3f}, winner=#1 {w_name}")

    ckpt_results = []
    for rk in range(1, min(10, len(ord10))):
        idx = ord10[rk]
        rid = names10[idx]
        # Earlier real epochs of this EXACT model
        earlier = [pt for ep, pt in by_id[rid] if ep < 10]
        if not earlier:
            continue
        Q = np.vstack([P10, np.array(earlier)])
        c_new = rule_plain(Q)
        s_new = key_score(P10, c_new)
        new_rank = int(np.sum(s_new < s_new[idx])) + 1
        beat_w = bool(s_new[idx] < s_new[w_idx])
        revs = reversals(P10, c0, c_new)
        ckpt_results.append({
            "orig_rank": rk + 1, "run_id": rid, "added_ckpts": len(earlier),
            "beta_after": float(c_new ** 0.5), "new_rank": new_rank,
            "beat_winner": beat_w, "reversals": revs,
        })
        say(f"   #{rk+1:2d} ({rid:20s}) adds {len(earlier)} earlier epochs -> beta*={c_new**.5:.3f}, "
            f"revs={revs:2d}, new_rank=#{new_rank}, beats_winner={beat_w}")
    out_json["checkpoint_attack"] = ckpt_results

    # ---------------------------------------------------------------
    # 2. Non-Monotonicity / Dominated-Entry Paradox
    # ---------------------------------------------------------------
    say("\n=== 2. DOMINATED-ENTRY PARADOX (ADDING STRICTLY DOMINATED MODELS) ===")
    paradox_res = []
    for n in (15, 25, 50):
        any_rev, front_rev, win_flip, dominated_cnt = [], [], [], []
        for _ in range(300):
            P = binormal_sample(rng, n)
            pm = pareto_mask(P)
            fidx = np.where(pm)[0]
            # Construct a strictly dominated model: worse than winner AND dominated by at least one entry
            w_pt = P[np.argmin(key_score(P, rule_plain(P)))]
            # Random weak entry dominated by median-quality entry (interior weak model)
            base = P[rng.integers(0, n)]
            dom_pt = base + rng.uniform(0.05, 0.8, 2)
            # Confirm it is strictly dominated
            is_dom = bool(np.any(np.all(P <= dom_pt, axis=1) & np.any(P < dom_pt, axis=1)))
            if not is_dom:
                continue
            dominated_cnt.append(1)
            Q = np.vstack([P, dom_pt])
            a, b = rule_plain(P), rule_plain(Q)
            r_all = reversals(P, a, b)
            any_rev.append(r_all > 0)
            if len(fidx) >= 2:
                r_fr = reversals(P[fidx], a, b)
                front_rev.append(r_fr > 0)
            win_flip.append(int(np.argmin(key_score(P, a))) != int(np.argmin(key_score(P, b))))
        row = {
            "n": n, "any_rev": float(np.mean(any_rev)),
            "front_rev": float(np.mean(front_rev)),
            "win_flip": float(np.mean(win_flip)),
        }
        paradox_res.append(row)
        say(f"   n={n:2d} | 1 dominated entry: any_rev={row['any_rev']:.3f} | "
            f"PARETO_FRONT_rev={row['front_rev']:.3f} | winner_flip={row['win_flip']:.3f}")
    out_json["dominated_paradox"] = paradox_res

    # ---------------------------------------------------------------
    # 3. Distribution-Shift Transfer of Frozen beta*
    # ---------------------------------------------------------------
    say("\n=== 3. DISTRIBUTION-SHIFT TRANSFER OF FROZEN beta* (GEN1 -> STRONGER FUTURE GENS) ===")
    d_levels = [1.8, 2.2, 2.6, 3.0, 3.4]
    transfer_res = {"d_levels": d_levels, "frozen_gen1": [], "F1": [], "shrink06": [], "beta_gen1": []}
    for dm in d_levels:
        fg, f1o, sh6, bg = [], [], [], []
        for _ in range(150):
            P_gen1 = binormal_sample(rng, 30, d_mean=1.8, c_mean=1.4, pi=0.2)
            P_fut = binormal_sample(rng, 40, d_mean=dm, c_mean=1.4, pi=0.2)
            b_g1 = rule_plain(P_gen1)
            bg.append(float(b_g1 ** 0.5))
            fg.append(opt(P_fut, b_g1))
            f1o.append(opt(P_fut, 1.0))
            sh6.append(opt(P_fut, fast_shrink(0.6)(P_fut)))
        transfer_res["frozen_gen1"].append(float(np.mean(fg)))
        transfer_res["F1"].append(float(np.mean(f1o)))
        transfer_res["shrink06"].append(float(np.mean(sh6)))
        transfer_res["beta_gen1"].append(float(np.mean(bg)))
        say(f"   future d={dm:.1f} | frozen(Gen1 d=1.8)={np.mean(fg):.3f} | F1={np.mean(f1o):.3f} | shrink0.6={np.mean(sh6):.3f}")
    out_json["transfer_synthetic"] = transfer_res

    # Real temporal transfer on CNN-CIFAR10: freeze at epoch e -> eval on epoch 10
    say("   -- Real CNN temporal transfer (freeze at epoch e -> evaluate on epoch 10):")
    cnn_transfer = []
    for e_fr in (1, 2, 3, 5, 7, 9):
        Pe = np.array([x[1] for x in by_ep[e_fr]])
        c_fr = rule_plain(Pe)
        om10 = opt(P10, c_fr)
        tau10 = kendall_tau_scores(key_score(P10, c0), key_score(P10, c_fr))
        cnn_transfer.append({"freeze_ep": e_fr, "beta_frozen": float(c_fr ** 0.5), "opt_ep10": om10, "tau_ep10": tau10})
        say(f"      freeze ep={e_fr} (beta={c_fr**.5:.3f}) -> ep10 opt={om10:.3f}, tau(ep10 plain)={tau10:.3f}")
    out_json["transfer_cnn"] = cnn_transfer

    # ---------------------------------------------------------------
    # 4. Alternative Robust Estimators Under Sybil Flooding
    # ---------------------------------------------------------------
    say("\n=== 4. ROBUST ESTIMATOR COMPARISON (CLEAN OPT & 2x SYBIL FLOODING, MTEB SPRINT) ===")
    P_sp = load_mteb(os.path.join(ROOT, "data", "mteb_pair_precision_recall.csv"), "SprintDuplicateQuestions")
    Tmax_sp = pairs(P_sp)[2].max()
    P_sp_2x = np.vstack([P_sp, dummies_high(P_sp, 2 * len(P_sp), Tmax_sp)])
    estimators = {
        "plain": rule_plain,
        "trimmed10": rule_trimmed(0.10),
        "trimmed25": rule_trimmed(0.25),
        "log-mean": rule_log_mean,
        "clip-log-mean": rule_clipped_log_mean(np.log(16.0)),
        "entry": rule_entry,
        "shrink0.5": fast_shrink(0.5),
        "shrink0.6": fast_shrink(0.6),
    }
    est_res = {}
    for nm, fn in estimators.items():
        b_clean = float(fn(P_sp) ** 0.5)
        o_clean = float(opt(P_sp, b_clean ** 2))
        b_flood = float(fn(P_sp_2x) ** 0.5)
        est_res[nm] = {"beta_clean": b_clean, "opt_clean": o_clean, "beta_flood_2x": b_flood}
        say(f"   {nm:14s} | clean beta={b_clean:.3f} (opt={o_clean:.3f}) | 2x-flood beta={b_flood:.3e}")
    out_json["estimators"] = est_res

    with open(os.path.join(RES_DIR, "deep_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RES_DIR, "deep_tables.json"), "w") as f:
        json.dump(out_json, f, indent=2)

    # ---------------------------------------------------------------
    # Hero 3-panel figure: fig_deep_insights.png
    # ---------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Dominated-entry paradox
    ns_p = [r["n"] for r in paradox_res]
    x = np.arange(len(ns_p)); w = 0.27
    ax[0].bar(x - w, [r["any_rev"] * 100 for r in paradox_res], w, label="Any honest pair", color="#4c72b0", edgecolor="k", lw=0.5)
    ax[0].bar(x, [r["front_rev"] * 100 for r in paradox_res], w, label="Pareto-frontier pair", color="#dd8452", edgecolor="k", lw=0.5)
    ax[0].bar(x + w, [r["win_flip"] * 100 for r in paradox_res], w, label="Winner (#1) flip", color="#d62728", edgecolor="k", lw=0.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"n={n}" for n in ns_p])
    ax[0].set_ylim(0, 100)
    ax[0].set_ylabel("Probability (%)")
    ax[0].set_title("(a) Dominated-Entry Paradox")
    ax[0].legend(fontsize=7.6, loc="upper left")

    # Panel B: Frozen Gen1 Transfer under skill shift
    ax[1].plot(d_levels, transfer_res["frozen_gen1"], "o-", lw=2, color="#1f77b4", label="Frozen (Gen 1, d=1.8)")
    ax[1].plot(d_levels, transfer_res["F1"], "s--", lw=1.8, color="#7f7f7f", label=r"Fixed $F_1$")
    ax[1].plot(d_levels, transfer_res["shrink06"], "^-", lw=1.8, color="#2ca02c", label="shrink0.6 (live)")
    ax[1].set_xlabel(r"Future model skill $d$ (Gen 1 = 1.8)")
    ax[1].set_ylabel(r"Mean optimality $\Omega$ on future field")
    ax[1].set_ylim(0.75, 1.02)
    ax[1].set_title("(b) Cross-Generation Transfer")
    ax[1].legend(fontsize=7.8, loc="lower left")

    # Panel C: Estimator flood comparison (2x sybil flooding, log scale)
    enms = ["plain", "trimmed10", "trimmed25", "log-mean", "clip-log-mean", "shrink0.5", "shrink0.6"]
    evals = [est_res[k]["beta_flood_2x"] for k in enms]
    ecolors = ["#d62728" if v > 10 else ("#2ca02c" if v < 4 else "#ff7f0e") for v in evals]
    ex = np.arange(len(enms))
    ax[2].bar(ex, evals, color=ecolors, edgecolor="k", lw=0.5)
    ax[2].set_yscale("log")
    ax[2].axhline(4.0, ls="--", color="k", lw=1.0, label="Prior cap (beta=4)")
    ax[2].set_xticks(ex)
    ax[2].set_xticklabels(["plain", "trim10", "trim25", "log-μ", "clip-μ", "shr0.5", "shr0.6"], fontsize=7.6, rotation=15)
    ax[2].set_ylabel(r"Resulting $\beta^*$ under $2\times$ flooding (log)")
    ax[2].set_title(r"(c) Estimator Robustness ($2\times$ Sybil Flood)")
    ax[2].legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    fig_path = os.path.join(RES_DIR, "fig_deep_insights.png")
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close()
    say(f"\nSaved deep_summary.txt, deep_tables.json, and {fig_path}")


if __name__ == "__main__":
    main()
