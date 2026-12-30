"""Multi-task, multi-prevalence CIFAR-10 vision benchmark on GPU with 100% paired predictions.
Trains 18 diverse CNN configs across 3 additional binary vision tasks spanning 3 prevalences:
  - auto    : class {1} (automobile, easy, pi+ = 0.10)
  - airsea  : classes {0,8} (airplane+ship, moderate, pi+ = 0.20)
  - animals : classes {2,3,4,5,6,7} (animals vs vehicles, high, pi+ = 0.60)
Also logs per-image test probabilities for ALL 18 models per task so we get:
  - 100% PAIRED test-image bootstrap CIs vs independent approx. CIs
  - Real-logit multi-threshold attack (no synthetic ROC assumption!)
  - Cross-prevalence real-vision comparison alongside cat (54 configs, pi+ = 0.10)

Outputs:
  results/multiclass_runs.csv
  results/multiclass_summary.txt
  results/multiclass_tables.json
  results/fig_multiclass_vision.png
  results/preds_<task>.npz  (gitignored raw predictions)
"""
import argparse, csv, itertools, json, os, random, sys, time, warnings
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradeoff_experiments import pairs, rule_plain, rule_entry, rule_shrink, opt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def cifar10(root):
    import tarfile, pickle, urllib.request
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, "cifar-10-batches-py")
    tgz = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.isdir(folder):
        if not os.path.exists(tgz):
            print("downloading CIFAR-10...", flush=True)
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root)

    def read(names):
        X, Y = [], []
        for nm in names:
            d = pickle.load(open(os.path.join(folder, nm), "rb"), encoding="bytes")
            X.append(d[b"data"])
            Y += d[b"labels"]
        return torch.tensor(np.concatenate(X).reshape(-1, 3, 32, 32)).float() / 255.0, torch.tensor(Y)

    return read([f"data_batch_{i}" for i in range(1, 6)]), read(["test_batch"])


def make_cnn(depth, width):
    layers, c = [], 3
    for d in range(depth):
        w = width * (2 ** d)
        layers += [nn.Conv2d(c, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
        c = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 1))


@torch.no_grad()
def predict_probs(model, x, dev):
    model.eval()
    out = []
    for i in range(0, len(x), 1000):
        out.append(torch.sigmoid(model(x[i:i + 1000].to(dev)).squeeze(1)))
    return torch.cat(out).cpu().numpy()


def counts_at(probs, y_bool, thr=0.5):
    pred = probs > thr
    tp = int((pred & y_bool).sum())
    fp = int((pred & ~y_bool).sum())
    fn = int((~pred & y_bool).sum())
    tn = int((~pred & ~y_bool).sum())
    return tp, fp, fn, tn


def key_score(P, c):
    return P[:, 0] + c * P[:, 1]


def exact_k_bd(n, m):
    return next(k for k in range(1, 5 * n + 10) if k * n + k * (k - 1) // 2 >= m)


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


def pareto_mask(P):
    return np.array([not np.any(np.all(P <= p, axis=1) & np.any(P < p, axis=1)) for p in P])


def rule_pareto(P):
    t = pairs(P[pareto_mask(P)])[2]
    return float(np.median(t)) if len(t) else 1.0


def analyze_task(task_name, probs_mat, y_bool, rng):
    """Run full paired/indep bootstrap, breakdown, winner-flip, and REAL-logit threshold attack."""
    n_models, N_test = probs_mat.shape
    C = np.array([counts_at(probs_mat[i], y_bool, 0.5) for i in range(n_models)], float)
    ok = C[:, 0] > 0
    C = C[ok]
    pm = probs_mat[ok]
    P = np.c_[C[:, 1] / C[:, 0], C[:, 2] / C[:, 0]]
    n = len(P)
    T = pairs(P)[2]
    m = len(T)
    pconf = m / (n * (n - 1) / 2)
    c0 = float(np.median(T))
    pi_pos = float(y_bool.mean())

    # 1. Paired vs Independent test-image bootstrap (100% model coverage!)
    preds_bin = pm > 0.5
    S_ind, S_pair = [], []
    for _ in range(400):
        Cs = np.array([np.random.default_rng(int(rng.integers(1 << 30))).multinomial(N_test, c / N_test) for c in C], float)
        Cs[:, 0] = np.maximum(Cs[:, 0], 0.5)
        S_ind.append(rule_plain(np.c_[Cs[:, 1] / Cs[:, 0], Cs[:, 2] / Cs[:, 0]]))

        idx = rng.integers(0, N_test, N_test)
        yb = y_bool[idx]
        Pb = preds_bin[:, idx]
        tp = (Pb & yb[None, :]).sum(1).astype(float)
        fp = (Pb & ~yb[None, :]).sum(1).astype(float)
        fn = (~Pb & yb[None, :]).sum(1).astype(float)
        okb = tp > 0
        if okb.sum() >= 2:
            S_pair.append(rule_plain(np.c_[fp[okb] / tp[okb], fn[okb] / tp[okb]]))

    ci_ind = np.sqrt(np.nanquantile(S_ind, [0.025, 0.975]))
    ci_pair = np.sqrt(np.nanquantile(S_pair, [0.025, 0.975]))
    width_ratio = float((ci_pair[1] - ci_pair[0]) / max(ci_ind[1] - ci_ind[0], 1e-9))

    # 2. Breakdown & exact winner flip
    k_bd = exact_k_bd(n, m)
    ord_pl = np.argsort(key_score(P, c0))
    w_idx = ord_pl[0]
    best_flip = None
    for rk in range(1, min(10, n)):
        ch = ord_pl[rk]
        dx, dy = P[ch, 0] - P[w_idx, 0], P[ch, 1] - P[w_idx, 1]
        if dx * dy >= 0:
            continue
        th = -dx / dy
        direc = "high" if th > c0 else "low"
        kv = exact_k_to_cross(n, T, th, direc)
        if best_flip is None or kv < best_flip[0]:
            best_flip = (kv, rk + 1, direc, float(th ** 0.5))

    # 3. REAL-LOGIT multi-threshold attack (100% honest neural-network thresholds!)
    thr_grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95]
    real_thr_flips = []
    for rk in range(1, min(6, n)):
        ch = ord_pl[rk]
        extra = []
        for thr in thr_grid:
            tp, fp, fn, _ = counts_at(pm[ch], y_bool, thr)
            if tp > 0:
                extra.append([fp / tp, fn / tp])
        if extra:
            Q = np.vstack([P, np.array(extra)])
            c_new = rule_plain(Q)
            s_new = key_score(P, c_new)
            beat = bool(s_new[ch] < s_new[w_idx])
            real_thr_flips.append({"rank": rk + 1, "added": len(extra), "beta_after": float(c_new ** 0.5), "beat_winner": beat})

    return {
        "task": task_name, "n": n, "pi_pos": pi_pos, "p": float(pconf),
        "beta_plain": float(c0 ** 0.5), "beta_pareto": float(rule_pareto(P) ** 0.5),
        "beta_entry": float(rule_entry(P) ** 0.5), "beta_shrink06": float(rule_shrink(0.6)(P) ** 0.5),
        "f1_opt": float(opt(P, 1.0)), "pareto_opt": float(opt(P, rule_pareto(P))),
        "entry_opt": float(opt(P, rule_entry(P))), "shrink06_opt": float(opt(P, rule_shrink(0.6)(P))),
        "ci_indep": [float(ci_ind[0]), float(ci_ind[1])],
        "ci_paired": [float(ci_pair[0]), float(ci_pair[1])],
        "ci_width_ratio": width_ratio,
        "k_bd": int(k_bd), "bd_pct": float(100 * k_bd / (n + k_bd)),
        "k_flip": int(best_flip[0]) if best_flip else -1,
        "flip_pct": float(100 * best_flip[0] / (n + best_flip[0])) if best_flip else None,
        "flip_challenger": int(best_flip[1]) if best_flip else -1,
        "flip_dir": best_flip[2] if best_flip else "none",
        "real_thr_attack": real_thr_flips,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"d:\Manit Internship\optimal_tradeoff_pack_v2\pack\data\cifar")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--n_configs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} epochs={a.epochs} n_configs={a.n_configs}", flush=True)
    (xtr, ytr), (xte, yte) = cifar10(a.data)
    mean = xtr.mean((0, 2, 3), keepdim=True)
    std = xtr.std((0, 2, 3), keepdim=True)
    xtr = ((xtr - mean) / std).to(dev)
    xte = (xte - mean) / std
    yte_np = yte.numpy()

    tasks = {
        "auto": [1],                    # easy, pi+ = 0.10
        "airsea": [0, 8],               # moderate, pi+ = 0.20
        "animals": [2, 3, 4, 5, 6, 7],  # balanced-high, pi+ = 0.60
    }

    # Diverse stratified architecture pool
    all_grid = list(itertools.product([2, 3, 4], [8, 16, 32], [1e-3, 5e-3], [1.0, 3.0, 9.0]))
    random.Random(a.seed).shuffle(all_grid)
    grid = all_grid[:a.n_configs]

    csv_path = os.path.join(RES_DIR, "multiclass_runs.csv")
    csv_f = open(csv_path, "w", newline="")
    cw = csv.writer(csv_f)
    cw.writerow(["task", "run_id", "depth", "width", "lr", "pos_weight", "tp", "fp", "fn", "tn", "precision", "recall", "f1"])

    rng = np.random.default_rng(2026)
    summaries = []
    lines = []
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    for tname, pos_classes in tasks.items():
        ytr_b = torch.isin(ytr, torch.tensor(pos_classes)).float().to(dev)
        yte_b = np.isin(yte_np, pos_classes)
        t0_task = time.time()
        say(f"\n=== TRAINING TASK: {tname} (classes={pos_classes}, pi+={yte_b.mean():.2f}) ===")
        probs_list = []
        run_ids = []
        for k, (depth, width, lr, pw) in enumerate(grid):
            # Scale pos_weight naturally for high-prevalence task
            pw_eff = pw if yte_b.mean() < 0.5 else (1.0 / pw if pw > 1.0 else 1.0)
            rid = f"d{depth}_w{width}_lr{lr}_pw{pw}"
            torch.manual_seed(a.seed * 100 + k)
            model = make_cnn(depth, width).to(dev)
            opt_t = torch.optim.Adam(model.parameters(), lr=lr)
            lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw_eff, device=dev))
            for _ep in range(a.epochs):
                model.train()
                perm = torch.randperm(len(xtr), device=dev)
                for i in range(0, len(xtr), a.batch):
                    b = perm[i:i + a.batch]
                    xb = xtr[b]
                    flip = torch.rand(len(b), device=dev) < 0.5
                    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
                    loss = lossf(model(xb).squeeze(1), ytr_b[b])
                    opt_t.zero_grad()
                    loss.backward()
                    opt_t.step()
            pr_vec = predict_probs(model, xte, dev)
            tp, fp, fn, tn = counts_at(pr_vec, yte_b, 0.5)
            pr = tp / (tp + fp) if tp + fp else 0.0
            re = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
            cw.writerow([tname, rid, depth, width, lr, pw, tp, fp, fn, tn, f"{pr:.6f}", f"{re:.6f}", f"{f1:.6f}"])
            csv_f.flush()
            probs_list.append(pr_vec.astype(np.float16))
            run_ids.append(rid)
        probs_mat = np.stack(probs_list, axis=0).astype(np.float32)
        np.savez_compressed(os.path.join(RES_DIR, f"preds_{tname}.npz"), y=yte_b.astype(np.uint8), probs=probs_list, run_ids=np.array(run_ids))
        res = analyze_task(tname, probs_mat, yte_b, rng)
        summaries.append(res)
        say(f"[{tname}] done in {time.time()-t0_task:.0f}s | n={res['n']} p={res['p']:.2f} | "
            f"beta*={res['beta_plain']:.3f} F1_opt={res['f1_opt']:.3f} shrink06_opt={res['shrink06_opt']:.3f} | "
            f"CI indep=[{res['ci_indep'][0]:.3f},{res['ci_indep'][1]:.3f}] vs PAIRED=[{res['ci_paired'][0]:.3f},{res['ci_paired'][1]:.3f}] ({res['ci_width_ratio']:.2f}x) | "
            f"k_bd={res['k_bd']} ({res['bd_pct']:.1f}%) k_flip={res['k_flip']} (#{res['flip_challenger']} {res['flip_dir']})")
        flips = [x for x in res["real_thr_attack"] if x["beat_winner"]]
        say(f"   REAL-LOGIT multi-threshold attack winners: {flips if flips else 'none'}")

    csv_f.close()
    with open(os.path.join(RES_DIR, "multiclass_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RES_DIR, "multiclass_tables.json"), "w") as f:
        json.dump(summaries, f, indent=2)

    # Plot 3-panel multi-class vision figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # Add cat (full 54 configs) as reference bar
    t_names = ["cat (54)", "auto (18)", "airsea (18)", "animals (18)"]
    b_stars = [0.953] + [r["beta_plain"] for r in summaries]
    f1_opts = [0.982] + [r["f1_opt"] for r in summaries]
    sh_opts = [0.992] + [r["shrink06_opt"] for r in summaries]
    x = np.arange(len(t_names))
    w = 0.28
    ax[0].bar(x - w/2, f1_opts, w, label=r"$F_1$ optimality $\Omega$", color="#7f7f7f", edgecolor="k", lw=0.5)
    ax[0].bar(x + w/2, sh_opts, w, label=r"shrink0.6 $\Omega$", color="#2ca02c", edgecolor="k", lw=0.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels(t_names, fontsize=8.2)
    ax[0].set_ylim(0.5, 1.06); ax[0].set_ylabel(r"Optimality $\Omega$")
    ax[0].set_title(r"(a) Real Vision Tasks Across $\pi_+$")
    ax[0].legend(fontsize=7.8, loc="lower left")

    # Panel B: Paired vs Independent bootstrap CI width ratio
    ci_names = [r["task"] for r in summaries] + ["cat (36*)"]
    ratios = [r["ci_width_ratio"] for r in summaries] + [1.47]
    cx = np.arange(len(ci_names))
    ax[1].bar(cx, ratios, color="#d62728", edgecolor="k", lw=0.5)
    ax[1].axhline(1.0, ls="--", color="k", lw=1.0, label="Equal width (1.0x)")
    for i, rv in enumerate(ratios):
        ax[1].text(cx[i], rv + 0.04, f"{rv:.2f}x", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax[1].set_xticks(cx); ax[1].set_xticklabels(ci_names, fontsize=8.5)
    ax[1].set_ylim(0, max(ratios) * 1.25)
    ax[1].set_ylabel("Paired / Indep. 95% CI width")
    ax[1].set_title("(b) True Paired Bootstrap CI Expansion")
    ax[1].legend(fontsize=7.8, loc="upper left")

    # Panel C: k_bd vs k_flip (%) across real vision tasks
    bd_p = [25.0] + [r["bd_pct"] for r in summaries]
    fl_p = [10.0] + [r["flip_pct"] if r["flip_pct"] is not None else 0.0 for r in summaries]
    ax[2].bar(x - w/2, bd_p, w, label=r"Full breakdown $k_{\mathrm{bd}}$", color="#4c72b0", edgecolor="k", lw=0.5)
    ax[2].bar(x + w/2, fl_p, w, label=r"Winner flip $k_{\mathrm{flip}}$", color="#d62728", edgecolor="k", lw=0.5)
    ax[2].set_xticks(x); ax[2].set_xticklabels(t_names, fontsize=8.2)
    ax[2].set_ylim(0, max(bd_p) * 1.25)
    ax[2].set_ylabel("Dummies required (% of field)")
    ax[2].set_title("(c) Breakdown vs. Winner Flip (Vision)")
    ax[2].legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig_multiclass_vision.png"), dpi=180, bbox_inches="tight")
    plt.close()
    say("\nSaved multiclass_runs.csv, multiclass_summary.txt, multiclass_tables.json, and fig_multiclass_vision.png")


if __name__ == "__main__":
    main()
