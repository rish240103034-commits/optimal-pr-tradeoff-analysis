"""Modern Pretrained ImageNet-1K Model Pool Benchmark (Non-CIFAR, CVPR-Grade).
Runs pure GPU inference (zero training) across 18 diverse pretrained TorchVision architectures
(CNNs, MobileNets, EfficientNets, RegNets, ConvNeXt, ViT-B/16, Swin-T) on Imagenette2-160
(3,925 real ImageNet-1K validation images across 10 official ImageNet synsets).

Evaluates 3 binary ImageNet tasks spanning low, moderate, and high prevalence:
  - springer : synset n02102040 (idx 217, English springer dog, pi+ ~ 0.10)
  - vehicles : synsets garbage_truck (569) + gas_pump (571) (pi+ ~ 0.20)
  - manmade  : 7 man-made/object synsets vs 3 natural/sport/fish/dog (pi+ ~ 0.70)

Every model produces 100% PAIRED per-image softmax probabilities P(y in Target),
enabling:
  - Exact paired vs independent test-image bootstrap CIs (100% model coverage!)
  - Exact breakdown k_bd vs winner-flip k_flip
  - Real-softmax multi-threshold attack (no synthetic ROC assumptions!)

Outputs:
  results/imagenet_pool_runs.csv
  results/imagenet_pool_summary.txt
  results/imagenet_pool_tables.json
  results/fig_imagenet_modern_vision.png
"""
import csv, json, os, sys, tarfile, time, urllib.request, warnings
import numpy as np
import torch
import torchvision
import torchvision.models as tvm
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradeoff_experiments import pairs, rule_plain, rule_entry, rule_shrink, opt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(ROOT, "data", "imagenette")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Imagenette2-160 official synset -> ImageNet-1K class index
SYNSET_TO_IDX = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

MODEL_SPECS = [
    ("alexnet",             tvm.alexnet,             tvm.AlexNet_Weights.DEFAULT),
    ("squeezenet1_1",       tvm.squeezenet1_1,       tvm.SqueezeNet1_1_Weights.DEFAULT),
    ("shufflenet_v2_x1_0",  tvm.shufflenet_v2_x1_0,  tvm.ShuffleNet_V2_X1_0_Weights.DEFAULT),
    ("mobilenet_v2",        tvm.mobilenet_v2,        tvm.MobileNet_V2_Weights.DEFAULT),
    ("mobilenet_v3_small",  tvm.mobilenet_v3_small,  tvm.MobileNet_V3_Small_Weights.DEFAULT),
    ("mobilenet_v3_large",  tvm.mobilenet_v3_large,  tvm.MobileNet_V3_Large_Weights.DEFAULT),
    ("googlenet",           tvm.googlenet,           tvm.GoogLeNet_Weights.DEFAULT),
    ("resnet18",            tvm.resnet18,            tvm.ResNet18_Weights.DEFAULT),
    ("resnet34",            tvm.resnet34,            tvm.ResNet34_Weights.DEFAULT),
    ("resnet50",            tvm.resnet50,            tvm.ResNet50_Weights.DEFAULT),
    ("densenet121",         tvm.densenet121,         tvm.DenseNet121_Weights.DEFAULT),
    ("efficientnet_b0",     tvm.efficientnet_b0,     tvm.EfficientNet_B0_Weights.DEFAULT),
    ("efficientnet_b1",     tvm.efficientnet_b1,     tvm.EfficientNet_B1_Weights.DEFAULT),
    ("regnet_x_400mf",      tvm.regnet_x_400mf,      tvm.RegNet_X_400MF_Weights.DEFAULT),
    ("regnet_y_400mf",      tvm.regnet_y_400mf,      tvm.RegNet_Y_400MF_Weights.DEFAULT),
    ("convnext_tiny",       tvm.convnext_tiny,       tvm.ConvNeXt_Tiny_Weights.DEFAULT),
    ("swin_t",              tvm.swin_t,              tvm.Swin_T_Weights.DEFAULT),
    ("vit_b_16",            tvm.vit_b_16,            tvm.ViT_B_16_Weights.DEFAULT),
]


def ensure_imagenette():
    val_dir = os.path.join(DATA_DIR, "imagenette2-160", "val")
    if os.path.isdir(val_dir):
        return val_dir
    tgz = os.path.join(DATA_DIR, "imagenette2-160.tgz")
    if not os.path.exists(tgz):
        url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
        print(f"Downloading Imagenette2-160 (~94 MB) from {url} ...", flush=True)
        urllib.request.urlretrieve(url, tgz)
    print("Extracting Imagenette2-160...", flush=True)
    with tarfile.open(tgz) as t:
        t.extractall(DATA_DIR)
    return val_dir


def key_score(P, c):
    return P[:, 0] + c * P[:, 1]


def counts_at(probs, y_bool, thr):
    pred = probs > thr
    tp = int((pred & y_bool).sum())
    fp = int((pred & ~y_bool).sum())
    fn = int((~pred & y_bool).sum())
    tn = int((~pred & ~y_bool).sum())
    return tp, fp, fn, tn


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


def analyze_task(task_name, probs_mat, y_bool, model_names, thr, rng):
    n_models, N_test = probs_mat.shape
    C = np.array([counts_at(probs_mat[i], y_bool, thr) for i in range(n_models)], float)
    ok = C[:, 0] > 0
    C = C[ok]
    pm = probs_mat[ok]
    names = [m for m, o in zip(model_names, ok) if o]
    P = np.c_[C[:, 1] / C[:, 0], C[:, 2] / C[:, 0]]
    n = len(P)
    T = pairs(P)[2]
    m = len(T)
    if m == 0:
        return {
            "task": task_name, "threshold": thr, "n": n, "pi_pos": float(y_bool.mean()),
            "p": 0.0, "m": 0, "winner": names[0],
            "beta_plain": 1.0, "beta_entry": 1.0, "beta_shrink06": 1.0,
            "f1_opt": 1.0, "entry_opt": 1.0, "shrink06_opt": 1.0,
            "ci_indep": [1.0, 1.0], "ci_paired": [1.0, 1.0], "ci_width_ratio": 1.0,
            "k_bd": 0, "bd_pct": 0.0, "k_flip": -1, "flip_pct": None,
            "flip_challenger": -1, "flip_dir": "none", "real_softmax_flips": [],
        }, names, C
    pconf = m / (n * (n - 1) / 2)
    c0 = float(np.median(T))

    # Paired vs Independent test-image bootstrap (100% model coverage!)
    preds_bin = pm > thr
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
    ratio = float((ci_pair[1] - ci_pair[0]) / max(ci_ind[1] - ci_ind[0], 1e-9))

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

    # Real-softmax multi-threshold attack
    thr_grid = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95]
    real_flips = []
    for rk in range(1, min(6, n)):
        ch = ord_pl[rk]
        extra = []
        for t in thr_grid:
            if abs(t - thr) < 1e-6:
                continue
            tp, fp, fn, _ = counts_at(pm[ch], y_bool, t)
            if tp > 0:
                extra.append([fp / tp, fn / tp])
        if extra:
            c_new = rule_plain(np.vstack([P, np.array(extra)]))
            s_new = key_score(P, c_new)
            if bool(s_new[ch] < s_new[w_idx]):
                real_flips.append({"rank": rk + 1, "model": names[ch], "beta_after": float(c_new ** 0.5)})

    return {
        "task": task_name, "threshold": thr, "n": n, "pi_pos": float(y_bool.mean()),
        "p": float(pconf), "m": int(m), "winner": names[w_idx],
        "beta_plain": float(c0 ** 0.5),
        "beta_entry": float(rule_entry(P) ** 0.5),
        "beta_shrink06": float(rule_shrink(0.6)(P) ** 0.5),
        "f1_opt": float(opt(P, 1.0)),
        "entry_opt": float(opt(P, rule_entry(P))),
        "shrink06_opt": float(opt(P, rule_shrink(0.6)(P))),
        "ci_indep": [float(ci_ind[0]), float(ci_ind[1])],
        "ci_paired": [float(ci_pair[0]), float(ci_pair[1])],
        "ci_width_ratio": ratio,
        "k_bd": int(k_bd), "bd_pct": float(100 * k_bd / (n + k_bd)),
        "k_flip": int(best_flip[0]) if best_flip else -1,
        "flip_pct": float(100 * best_flip[0] / (n + best_flip[0])) if best_flip else None,
        "flip_challenger": int(best_flip[1]) if best_flip else -1,
        "flip_dir": best_flip[2] if best_flip else "none",
        "real_softmax_flips": real_flips,
    }, names, C


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    val_dir = ensure_imagenette()
    base_ds = ImageFolder(val_dir)
    # Map local folder index -> ImageNet-1K index
    local_to_in = np.array([SYNSET_TO_IDX[c] for c in base_ds.classes])
    y_in = local_to_in[np.array(base_ds.targets)]

    tasks = {
        "springer": ([217], 0.30),
        "vehicles": ([569, 571], 0.30),
        "manmade":  ([482, 491, 497, 566, 569, 571, 574], 0.50),
    }

    cache_path = os.path.join(RES_DIR, "imagenet_probs.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        loaded_names = list(z["names"])
        probs_by_task = {t: z[t] for t in tasks}
        print(f"Loaded cached Imagenette predictions for {len(loaded_names)} models!", flush=True)
    else:
        print(f"device={dev} | images={len(base_ds)} | models={len(MODEL_SPECS)}", flush=True)
        probs_by_task = {t: [] for t in tasks}
        loaded_names = []
        for mname, fn, weights in MODEL_SPECS:
            t0 = time.time()
            print(f"Running {mname} ...", end=" ", flush=True)
            model = fn(weights=weights).to(dev).eval()
            tf = weights.transforms()
            ds = ImageFolder(val_dir, transform=tf)
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=(dev == "cuda"))
            all_p = {t: [] for t in tasks}
            with torch.no_grad():
                for xb, _ in loader:
                    logits = model(xb.to(dev))
                    probs = torch.softmax(logits, dim=1)
                    for t, (idxs, _thr) in tasks.items():
                        all_p[t].append(probs[:, idxs].sum(dim=1).cpu().numpy())
            for t in tasks:
                probs_by_task[t].append(np.concatenate(all_p[t]).astype(np.float32))
            loaded_names.append(mname)
            del model
            if dev == "cuda":
                torch.cuda.empty_cache()
            print(f"done ({time.time()-t0:.1f}s)", flush=True)
        np.savez_compressed(cache_path, names=np.array(loaded_names), **{t: np.stack(probs_by_task[t], axis=0) for t in tasks})
        print(f"Cached raw probabilities to {cache_path}", flush=True)

    # Save CSV + analyze every task
    csv_path = os.path.join(RES_DIR, "imagenet_pool_runs.csv")
    csv_f = open(csv_path, "w", newline="")
    cw = csv.writer(csv_f)
    cw.writerow(["task", "threshold", "model", "tp", "fp", "fn", "tn", "precision", "recall", "f1"])

    rng = np.random.default_rng(2026)
    summaries = []
    lines = []
    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    for tname, (idxs, thr) in tasks.items():
        y_bool = np.isin(y_in, idxs)
        pm = np.array(probs_by_task[tname])
        res, names, C = analyze_task(tname, pm, y_bool, loaded_names, thr, rng)
        for nm, c in zip(names, C):
            tp, fp, fn, tn = map(int, c)
            pr = tp / (tp + fp) if tp + fp else 0.0
            re = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
            cw.writerow([tname, thr, nm, tp, fp, fn, tn, f"{pr:.6f}", f"{re:.6f}", f"{f1:.6f}"])
        summaries.append(res)
        say(f"\n[{tname}] pi+={res['pi_pos']:.2f} n={res['n']} p={res['p']:.2f} thr={thr} winner={res['winner']}")
        say(f"   beta*: plain={res['beta_plain']:.3f} | entry={res['beta_entry']:.3f} | shrink0.6={res['beta_shrink06']:.3f}")
        say(f"   opt  : F1={res['f1_opt']:.3f} | entry={res['entry_opt']:.3f} | shrink0.6={res['shrink06_opt']:.3f}")
        say(f"   CI   : indep=[{res['ci_indep'][0]:.3f},{res['ci_indep'][1]:.3f}] vs PAIRED=[{res['ci_paired'][0]:.3f},{res['ci_paired'][1]:.3f}] ({res['ci_width_ratio']:.2f}x)")
        say(f"   atk  : k_bd={res['k_bd']} ({res['bd_pct']:.1f}%) | k_flip={res['k_flip']} (#{res['flip_challenger']} {res['flip_dir']}) | real_softmax_flips={res['real_softmax_flips']}")

    csv_f.close()
    with open(os.path.join(RES_DIR, "imagenet_pool_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RES_DIR, "imagenet_pool_tables.json"), "w") as f:
        json.dump(summaries, f, indent=2)

    # 3-panel CVPR figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.2))
    tnames = [r["task"] for r in summaries]
    x = np.arange(len(tnames))
    w = 0.28

    ax[0].bar(x - w/2, [r["f1_opt"] for r in summaries], w, label=r"$F_1$ optimality $\Omega$", color="#7f7f7f", edgecolor="k", lw=0.5)
    ax[0].bar(x + w/2, [r["shrink06_opt"] for r in summaries], w, label=r"shrink0.6 $\Omega$", color="#2ca02c", edgecolor="k", lw=0.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{r['task']}\n(pi+={r['pi_pos']:.2f})" for r in summaries], fontsize=8.5)
    ax[0].set_ylim(0.5, 1.08); ax[0].set_ylabel(r"Optimality $\Omega$")
    ax[0].set_title("(a) ImageNet-18 Pretrained Pool")
    ax[0].legend(fontsize=7.8, loc="lower left")

    ratios = [r["ci_width_ratio"] for r in summaries]
    ax[1].bar(x, ratios, color="#d62728", edgecolor="k", lw=0.5)
    ax[1].axhline(1.0, ls="--", color="k", lw=1.0, label="Equal width (1.0x)")
    for i, rv in enumerate(ratios):
        ax[1].text(x[i], rv + 0.03, f"{rv:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax[1].set_xticks(x); ax[1].set_xticklabels(tnames, fontsize=8.8)
    ax[1].set_ylim(0, max(max(ratios) * 1.28, 1.35))
    ax[1].set_ylabel("Paired / Indep. 95% CI width")
    ax[1].set_title("(b) True Paired Bootstrap CI Ratio")
    ax[1].legend(fontsize=7.8, loc="upper left")

    bd_p = [r["bd_pct"] for r in summaries]
    fl_p = [r["flip_pct"] if r["flip_pct"] is not None else 0.0 for r in summaries]
    ax[2].bar(x - w/2, bd_p, w, label=r"Full breakdown $k_{\mathrm{bd}}$", color="#4c72b0", edgecolor="k", lw=0.5)
    ax[2].bar(x + w/2, fl_p, w, label=r"Winner flip $k_{\mathrm{flip}}$", color="#d62728", edgecolor="k", lw=0.5)
    ax[2].set_xticks(x); ax[2].set_xticklabels(tnames, fontsize=8.8)
    ax[2].set_ylim(0, max(bd_p) * 1.28)
    ax[2].set_ylabel("Dummies required (% of field)")
    ax[2].set_title("(c) Breakdown vs. Winner Flip (ImageNet)")
    ax[2].legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig_imagenet_modern_vision.png"), dpi=180, bbox_inches="tight")
    plt.close()
    print("\nSaved imagenet_pool_runs.csv, imagenet_pool_summary.txt, imagenet_pool_tables.json, and fig_imagenet_modern_vision.png", flush=True)


if __name__ == "__main__":
    main()
