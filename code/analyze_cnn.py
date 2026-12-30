"""Apply the optimal-tradeoff analysis to the CNN leaderboard written by train_cnn_grid.py.
  python code/analyze_cnn.py results/runs.csv                      # analyses the last epoch + epoch drift
  python code/analyze_cnn.py results/runs.csv results/preds.npz    # also runs TRUE paired test-image bootstrap
"""
import sys, os, csv, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradeoff_experiments import pairs, rule_plain, rule_entry, rule_shrink, opt, dummies
path = sys.argv[1]; rows = list(csv.DictReader(open(path)))
epochs = sorted({int(r["epoch"]) for r in rows}); last = epochs[-1]
rng = np.random.default_rng(0)
def entries(ep):
    R = [r for r in rows if int(r["epoch"]) == ep and int(r["tp"]) > 0]
    C = np.array([[int(r[k]) for k in ("tp", "fp", "fn", "tn")] for r in R], float); return R, C
def xy(C): return np.c_[C[:, 1] / C[:, 0], C[:, 2] / C[:, 0]]       # FP/TP, FN/TP
out = []
def say(s=""): print(s); out.append(s)

R, C = entries(last); P = xy(C); n = len(P); N = C[0].sum(); prior = (C[0, 0] + C[0, 2]) / N
i, j, T = pairs(P); m = len(T); pconf = m / (n * (n - 1) / 2); b = np.median(T)
say(f"epoch {last}: {n} classifiers (TP>0), positives {prior:.1%}, conflict share p={pconf:.2f}")
say(f"optimal beta* = {b**.5:.3f}  (F1 is beta=1)   optimality of F1 = {opt(P, 1.0):.3f}  (1 = optimal, 0.5 = worst)")
say(f"swap-point quantile of F1: {np.mean(T < 1):.2f}  (0.5 would mean F1 is the optimal tradeoff)")
B = [rule_plain(P[rng.integers(0, n, n)]) for _ in range(1000)]
say("95%% interval for beta*, resampling classifiers: [%.3f, %.3f]" % tuple(np.sqrt(np.nanquantile(B, [.025, .975]))))
S = []
for _ in range(500):   # test-set resampling; classifiers share the test set, so this ignores their correlation
    Cs = np.array([np.random.default_rng(rng.integers(1 << 30)).multinomial(int(N), c / N) for c in C], float); Cs[:, 0] = np.maximum(Cs[:, 0], .5)
    S.append(rule_plain(xy(Cs)))
say("95%% interval for beta*, resampling test images (indep. approx): [%.3f, %.3f]" % tuple(np.sqrt(np.nanquantile(S, [.025, .975]))))
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    z = np.load(sys.argv[2]); y_true = z["y"].astype(bool)
    keys = [k for k in z.files if k not in ("y", "thresholds")]
    preds = np.stack([(z[k].astype(np.float32) > 0.5) for k in keys], axis=0)  # (n_models, N_test)
    N_test = len(y_true); Sp = []
    for _ in range(500):
        idx = rng.integers(0, N_test, N_test)
        yb = y_true[idx]; Pb = preds[:, idx]
        tp = (Pb & yb[None, :]).sum(1).astype(float)
        fp = (Pb & ~yb[None, :]).sum(1).astype(float)
        fn = (~Pb & yb[None, :]).sum(1).astype(float)
        ok = tp > 0
        if ok.sum() >= 2:
            Sp.append(rule_plain(np.c_[fp[ok] / tp[ok], fn[ok] / tp[ok]]))
    say("95%% interval for beta*, PAIRED test-image bootstrap (%d models): [%.3f, %.3f]" % (len(keys), *tuple(np.sqrt(np.nanquantile(Sp, [.025, .975])))))
say("rules: plain %.3f | entry-normalised %.3f | shrink0.5 %.3f  (optimality %.3f / %.3f / %.3f)" % (
    b**.5, rule_entry(P)**.5, rule_shrink(.5)(P)**.5, opt(P, b), opt(P, rule_entry(P)), opt(P, rule_shrink(.5)(P))))
kp = next(k for k in range(1, 5 * n) if k * n + k * (k - 1) / 2 >= m); Tmax = T.max()
k1 = next((k for k in range(1, 3 * n) if rule_plain(np.vstack([P, dummies(P, k, Tmax)])) > Tmax), None)
say(f"breakdown: {kp} dummy entries ({kp/(n+kp):.1%} of the field) suffice to push beta* past every honest swap point (simulated: {k1})")
F1 = 2 / (2 + P[:, 0] + P[:, 1]); o = np.argsort(-F1); top = P[o[:min(20, n)]]; I, J = np.triu_indices(len(top), 1)
for q in (.5, .25, .1):
    bq = rule_plain(P[o[:max(int(q * n), 4)]]); k = lambda c: top[:, 0] + c * top[:, 1]
    rev = np.sum(np.sign(np.round(k(b)[I] - k(b)[J], 12)) * np.sign(np.round(k(bq)[I] - k(bq)[J], 12)) < 0)
    say(f"beta* from top {q:.0%} of the field: {bq**.5:.3f} -> reorders {rev}/{len(I)} of the top-{len(top)} pairs")
say("\nbeta* by training epoch (does the 'optimal' tradeoff move as models train?)")
bs = []
for ep in epochs:
    Re, Ce = entries(ep); Pe = xy(Ce); be = rule_plain(Pe); bs.append(be**.5)
    say(f"  epoch {ep:2d}: n={len(Pe):2d}  beta*={be**.5:.3f}  F1-optimality={opt(Pe, 1.0):.3f}")
os.makedirs("results", exist_ok=True); open("results/summary.txt", "w").write("\n".join(out))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pr = C[:, 0] / (C[:, 0] + C[:, 1]); re = C[:, 0] / (C[:, 0] + C[:, 2]); g = np.linspace(.01, 1, 300); lvl = float(np.quantile(F1, .75)); fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(re, pr, s=14); 
    for beta, lab, st in ((1, "F1", "--"), (b**.5, f"F_beta*, beta*={b**.5:.2f}", "-")):
        bb = beta**2 / (1 + beta**2); den = 1 / lvl - bb / g                    # 1/F = (1-b)/Pr + b/Re
        ax[0].plot(g[den > 0], ((1 - bb) / den)[den > 0], st, label=lab)
    ax[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="recall", ylabel="precision", title=f"CNN leaderboard, isometrics at F={lvl:.2f}"); ax[0].legend()
    ax[1].plot(epochs, bs, "o-"); ax[1].axhline(1, ls="--", c="gray"); ax[1].set(xlabel="epoch", ylabel="optimal beta*", title="optimal tradeoff vs training epoch")
    plt.tight_layout(); plt.savefig("results/cnn_leaderboard.png", dpi=150); say("saved results/cnn_leaderboard.png")
except Exception as e: print("plot skipped:", e)