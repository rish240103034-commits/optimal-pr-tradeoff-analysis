"""Train a grid of small CNNs on CIFAR-10 one-vs-rest and log confusion counts after every epoch.
Each (config, epoch) row is one 'classifier' on a leaderboard, evaluated on the 10k CIFAR-10 test images at logit>0 (threshold 0.5).

  python code/train_cnn_grid.py --dry_run                      # 20 s sanity check, random data, no download
  python code/train_cnn_grid.py --epochs 1 --max_configs 6     # step 9: 1-epoch smoke test
  python code/train_cnn_grid.py --epochs 10                    # step 10: full grid, 54 configs x 10 epochs
Needs: pip install torch numpy matplotlib   (GPU used automatically if present; Colab GPU recommended)"""
import argparse, itertools, csv, os, time, random
import numpy as np, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--target", type=int, default=3, help="positive class (CIFAR-10 index; 3 = cat, a hard class)")
p.add_argument("--max_configs", type=int, default=54)
p.add_argument("--train_frac", type=float, default=1.0, help="fraction of the 50k training images to use (speed)")
p.add_argument("--batch", type=int, default=256)
p.add_argument("--out", default="results/runs.csv")
p.add_argument("--save_preds", default="", help="optional .npz path saving per-image test probabilities for paired bootstrap")
p.add_argument("--thresholds", default="0.5", help="comma-separated decision thresholds to log (e.g. 0.25,0.5,0.75)")
p.add_argument("--data", default="data/cifar")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--dry_run", action="store_true")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

# --- cifar loader (no torchvision needed)
def cifar10(root):
    import urllib.request, tarfile, pickle
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, "cifar-10-batches-py"); tgz = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.isdir(folder):
        if not os.path.exists(tgz):
            print("downloading CIFAR-10 (170 MB) ..."); urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        with tarfile.open(tgz) as t: t.extractall(root)
    def read(names):
        X, Y = [], []
        for n in names:
            d = pickle.load(open(os.path.join(folder, n), "rb"), encoding="bytes"); X.append(d[b"data"]); Y += d[b"labels"]
        X = torch.tensor(np.concatenate(X).reshape(-1, 3, 32, 32)).float() / 255
        return X, torch.tensor(Y)
    return read([f"data_batch_{i}" for i in range(1, 6)]), read(["test_batch"])
# --- end cifar loader

def load_data():
    if a.dry_run:
        g = torch.Generator().manual_seed(0)
        return (torch.randn(2000, 3, 32, 32, generator=g), torch.randint(0, 10, (2000,), generator=g),
                torch.randn(1000, 3, 32, 32, generator=g), torch.randint(0, 10, (1000,), generator=g))
    (xtr, ytr), (xte, yte) = cifar10(a.data)
    m = xtr.mean((0, 2, 3), keepdim=True); s = xtr.std((0, 2, 3), keepdim=True)
    return (xtr - m) / s, ytr, (xte - m) / s, yte

def make_cnn(depth, width):
    layers, c = [], 3
    for d in range(depth):
        w = width * 2 ** d
        layers += [nn.Conv2d(c, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
        c = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 1))

@torch.no_grad()
def predict_probs(model, x):
    model.eval(); probs = []
    for i in range(0, len(x), 1000):
        probs.append(torch.sigmoid(model(x[i:i + 1000].to(dev)).squeeze(1)))
    return torch.cat(probs).cpu()

def counts_at(probs, y, thr=0.5):
    pred = probs > thr; yb = y.bool()
    tp = int((pred & yb).sum()); fp = int((pred & ~yb).sum()); fn = int((~pred & yb).sum()); tn = int((~pred & ~yb).sum())
    return tp, fp, fn, tn

xtr, ytr, xte, yte = load_data()
ytr_b, yte_b = (ytr == a.target).float(), (yte == a.target).float()
if a.train_frac < 1:
    idx = torch.randperm(len(xtr))[: int(a.train_frac * len(xtr))]; xtr, ytr_b = xtr[idx], ytr_b[idx]
xtr, ytr_b = xtr.to(dev), ytr_b.to(dev)
print(f"device={dev} train={len(xtr)} test={len(xte)} positives in test={int(yte_b.sum())} ({yte_b.mean():.1%})")

grid = list(itertools.product([2, 3, 4], [8, 16, 32], [1e-3, 5e-3], [1.0, 3.0, 9.0]))   # depth, width, lr, pos_weight
random.Random(a.seed).shuffle(grid); grid = grid[: a.max_configs]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
done = set()
if os.path.exists(a.out):
    done = {r["run_id"] for r in csv.DictReader(open(a.out)) if int(r["epoch"]) == a.epochs}
new = not os.path.exists(a.out)
fh = open(a.out, "a", newline=""); w = csv.writer(fh)
if new: w.writerow("run_id depth width lr pos_weight epoch tp fp fn tn precision recall f1".split())

thresholds = [float(t) for t in a.thresholds.split(",") if t.strip()]
saved_probs = {}
for k, (depth, width, lr, pw) in enumerate(grid):
    run_id = f"d{depth}_w{width}_lr{lr}_pw{pw}"
    if run_id in done: continue
    torch.manual_seed(a.seed * 1000 + k)
    model = make_cnn(depth, width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), a.batch):
            b = perm[i:i + a.batch]; xb = xtr[b]
            flip = torch.rand(len(b), device=dev) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)       # random horizontal flip
            loss = lossf(model(xb).squeeze(1), ytr_b[b])
            opt.zero_grad(); loss.backward(); opt.step()
        probs = predict_probs(model, xte)
        tp, fp, fn, tn = counts_at(probs, yte_b, 0.5)
        pr = tp / (tp + fp) if tp + fp else 0.0; re = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
        w.writerow([run_id, depth, width, lr, pw, ep, tp, fp, fn, tn, f"{pr:.6f}", f"{re:.6f}", f"{f1:.6f}"]); fh.flush()
        if a.save_preds and ep == a.epochs:
            saved_probs[run_id] = probs.numpy().astype(np.float16)
    print(f"[{k + 1}/{len(grid)}] {run_id} epoch {a.epochs}: P={pr:.3f} R={re:.3f} F1={f1:.3f} ({time.time() - t0:.0f}s)")
fh.close(); print("saved", a.out)
if a.save_preds and saved_probs:
    os.makedirs(os.path.dirname(a.save_preds) or ".", exist_ok=True)
    np.savez_compressed(a.save_preds, y=yte_b.numpy().astype(np.uint8), thresholds=np.array(thresholds, dtype=np.float32), **saved_probs)
    print("saved paired test predictions to", a.save_preds)