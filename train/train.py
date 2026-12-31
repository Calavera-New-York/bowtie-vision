"""Train the bow-tie grader on pose-normalised stones.

Inputs (all produced by the Go tool and the grading sheets):
  --canon PREFIX   PREFIX.bin / PREFIX.jsonl from `bowtie canon`
  --labels FILE    JSON {stone id: {grader: "0".."3" or "X", ...}}
  --rows FILE      optional JSONL of catalogue rows (id, shape) for reporting
Output:
  --out FILE       model weights as JSON, read by the Go scorer

The target is the mean of the graders' grades (0..3), so a stone the graders
split on sits between two grades instead of being forced into one. A second
output says whether the stone can be graded at all (graders marked it X).
"""
import argparse, json, math, random, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

W, H = 48, 96            # pose-normalised grid
CW, CH = 112, 160        # colour crop
INPUT = "canon"          # canon | crop
WIDTHS = (16, 32, 64, 96)
AUX = None                # per-stone span, darkness, thickness targets
AUX_W = 0.0               # weight of the attribute losses (0 = off)

def load(args):
    idx = [json.loads(l) for l in open(args.canon + ".jsonl")]
    raw = np.fromfile(args.canon + ".bin", dtype=np.uint8).reshape(len(idx), 2, H, W)
    crops = np.memmap(args.canon + ".rgb", dtype=np.uint8, mode="r", shape=(len(idx), CH, CW, 3)) if INPUT == "crop" else None
    labels = json.load(open(args.labels))
    rows = {}
    if args.rows:
        for l in open(args.rows):
            r = json.loads(l); rows[r["id"]] = r
    X, Y, G, ids, per, A = [], [], [], [], [], []
    for i, m in enumerate(idx):
        lab = labels.get(m["id"])
        if not lab: continue
        vals = [v for v in lab.values()]
        nums = [int(v.split(":")[0]) for v in vals if v != "X"]
        gradable = len(nums) / len(vals)
        if 0 < gradable < 1 and len(vals) == 2: continue      # graders split on gradable: ambiguous, skip
        X.append(prep(raw[i]) if INPUT == "canon" else prep_crop(crops[i])); ids.append(m["id"])
        Y.append(float(np.mean(nums)) if nums else 0.0); G.append(1.0 if nums else 0.0)
        per.append(nums)
        # span / darkness / thickness from the passes that recorded them ("G:S:D:T"); NaN when none did
        attrs = [[int(t) for t in v.split(":")[1:]] for v in vals if v.count(":") == 3]
        A.append(np.mean(attrs, 0) if attrs else [np.nan] * 3)
    global AUX
    AUX = np.array(A, np.float32)
    return np.stack(X), np.array(Y, np.float32), np.array(G, np.float32), ids, per

def prep(a):
    """luminance / stone's typical brightness, outside the outline = 1; plus the outline mask."""
    L, M = a[0].astype(np.float32), a[1].astype(np.float32)
    inside = L[M > 0]
    typ = max(float(np.median(inside)) if inside.size else 128.0, 1.0)
    x = np.clip(L / typ, 0, 2) * M + (1 - M)
    return np.stack([x, M])

def prep_crop(a):
    """colour crop as 3 planes, roughly zero-centred."""
    return (np.asarray(a, np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.25

class Net(nn.Module):
    def __init__(s, ch=(16, 32, 64, 96)):
        super().__init__()
        c, layers = (2 if INPUT == "canon" else 3), []
        for o in ch:
            layers += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        s.f = nn.Sequential(*layers)
        s.fc1, s.fc2 = nn.Linear(c, 48), nn.Linear(48, 5)   # grade, gradable logit, span, darkness, thickness
        s.drop = nn.Dropout(0.3)
    def forward(s, x):
        x = s.f(x).mean((2, 3))
        return s.fc2(s.drop(F.relu(s.fc1(x))))     # [:,0] grade 0..3, [:,1] gradable logit

def augment(x):
    if INPUT == "crop":
        if random.random() < 0.5: x = x.flip(3)
        if random.random() < 0.5: x = x.flip(2)
        b = x.shape[0]
        gain = 1 + 0.12 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
        x = x * gain + 0.15 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
        return torch.roll(x, (random.randint(-4, 4), random.randint(-3, 3)), (2, 3))
    if random.random() < 0.5: x = x.flip(3)
    if random.random() < 0.5: x = x.flip(2)
    b = x.shape[0]
    gain = 1 + 0.12 * (torch.rand(b, 1, 1, device=x.device) * 2 - 1)
    lum = (x[:, 0] - 1) * gain + 1 + 0.04 * (torch.rand(b, 1, 1, device=x.device) * 2 - 1)
    lum = lum * x[:, 1] + (1 - x[:, 1])
    x = torch.stack([lum, x[:, 1]], 1)
    dy, dx = random.randint(-3, 3), random.randint(-2, 2)
    return torch.roll(x, (dy, dx), (2, 3))

def fit(X, Y, G, tr, dev, epochs, seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    net = Net(WIDTHS).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    steps = epochs * math.ceil(len(tr) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    Xt, Yt, Gt = (torch.tensor(a[tr]).to(dev) for a in (X, Y, G))
    At = torch.tensor(AUX[tr]).to(dev); Am = (~torch.isnan(At)).float(); At = torch.nan_to_num(At)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr), 64):
            b = perm[i:i + 64]
            out = net(augment(Xt[b]))
            g = Gt[b]
            loss = (F.smooth_l1_loss(out[:, 0], Yt[b], reduction="none") * g).sum() / g.sum().clamp(min=1) \
                 + 0.5 * F.binary_cross_entropy_with_logits(out[:, 1], g)
            if AUX_W > 0:
                m = Am[b] * g[:, None]
                loss = loss + AUX_W * (F.smooth_l1_loss(out[:, 2:5], At[b], reduction="none") * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net

@torch.no_grad()
def predict(net, X, dev):
    net.eval()
    xs = torch.tensor(X).to(dev)
    out = sum(net(v) for v in (xs, xs.flip(3), xs.flip(2), xs.flip(2).flip(3))) / 4   # the four mirror images
    return out[:, 0].cpu().numpy(), torch.sigmoid(out[:, 1]).cpu().numpy()

def to_grade(v): return np.clip(np.floor(v + 0.5), 0, 3).astype(int)

def report(name, pred, per):
    """Agreement of the model with individual graders, next to the graders' agreement with each other."""
    m_ex = m_w1 = n = 0; g_ex = g_w1 = gn = 0
    cm = np.zeros((4, 4), int)
    for p, nums in zip(pred, per):
        for v in nums:
            n += 1; m_ex += p == v; m_w1 += abs(p - v) <= 1; cm[v][p] += 1
        if len(nums) >= 2:
            gn += 1; g_ex += nums[0] == nums[1]; g_w1 += abs(nums[0] - nums[1]) <= 1
    print(f"{name}: model vs a grader: same grade {m_ex/n:.3f}, within one {m_w1/n:.3f}   "
          f"| grader vs grader: same {g_ex/max(gn,1):.3f}, within one {g_w1/max(gn,1):.3f}   (n={len(pred)})")
    return cm

def export(net, path, meta):
    """Fold batch-norm into the convolutions and write plain arrays."""
    net = net.cpu().eval(); layers = []
    mods = list(net.f)
    for i in range(0, len(mods), 4):
        conv, bn = mods[i], mods[i + 1]
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight * s[:, None, None, None]
        b = bn.bias - bn.running_mean * s
        layers.append({"out": w.shape[0], "in": w.shape[1], "w": [round(float(v), 6) for v in w.detach().flatten()],
                       "b": [round(float(v), 6) for v in b.detach()]})
    d = {"conv": layers,
         "fc1": {"w": [round(float(v), 6) for v in net.fc1.weight.detach().flatten()], "b": [round(float(v), 6) for v in net.fc1.bias.detach()]},
         "fc2": {"w": [round(float(v), 6) for v in net.fc2.weight.detach().flatten()], "b": [round(float(v), 6) for v in net.fc2.bias.detach()]},
         **meta}
    json.dump(d, open(path, "w"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--rows"); ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--dump", help="write held-out predictions here (JSON)")
    ap.add_argument("--input", default="canon", choices=["canon", "crop"], help="pose-normalised grid, or the colour crop")
    ap.add_argument("--aux", type=float, default=0.0, help="weight for also learning span, darkness and thickness")
    ap.add_argument("--frac", type=float, default=1.0, help="train on this fraction of each fold's training stones (learning curve)")
    ap.add_argument("--widths", default="16,32,64,96", help="channels per convolution stage")
    args = ap.parse_args()
    global WIDTHS, INPUT, AUX_W; AUX_W = args.aux; WIDTHS = tuple(int(x) for x in args.widths.split(',')); INPUT = args.input
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    X, Y, G, ids, per = load(args)
    n = len(ids)
    print(f"{n} stones, {int(G.sum())} gradable; grade mean {Y[G>0].mean():.2f}; device {dev}")
    order = np.random.RandomState(0).permutation(n)
    pv, pg = np.zeros(n, np.float32), np.zeros(n, np.float32)
    if args.folds > 1:
        for k in range(args.folds):
            te = order[k::args.folds]; tr = np.setdiff1d(order, te)
            tr = np.random.RandomState(k).permutation(tr)[:int(len(tr) * args.frac)]
            a = b = 0
            for e in range(args.ensemble):
                net = fit(X, Y, G, tr, dev, args.epochs, seed=100 * k + e)
                v, g = predict(net, X[te], dev); a = a + v / args.ensemble; b = b + g / args.ensemble
            pv[te], pg[te] = a, b
            print(f"fold {k+1}/{args.folds} done", flush=True)
        gr = G > 0
        cm = report("held-out (cross-validated)", to_grade(pv[gr]), [p for p, g in zip(per, gr) if g])
        print("rows = grader's grade, columns = model's grade\n", cm)
        both = [(to_grade(np.array([v]))[0], p) for v, p, g in zip(pv, per, gr) if g and len(p) >= 2 and p[0] == p[1]]
        print(f"where both graders agree ({len(both)} stones): model matches {np.mean([a == p[0] for a, p in both]):.3f}, "
              f"within one {np.mean([abs(a - p[0]) <= 1 for a, p in both]):.3f}")
        mae = np.abs(pv[gr] - Y[gr]).mean()
        print(f"mean absolute error vs graders' mean {mae:.3f} grades")
        print(f"SUMMARY same={np.mean([to_grade(np.array([v]))[0] == y for v, p, g in zip(pv, per, gr) if g for y in p]):.4f} agree_subset={np.mean([a == p[0] for a, p in both]):.4f} mae={mae:.4f}")
        tp = ((pg > 0.5) & (G > 0)).sum(); 
        print(f"gradable head: accuracy {((pg > 0.5) == (G > 0)).mean():.3f}; of {int((G==0).sum())} ungradable, flagged {int(((pg<=0.5)&(G==0)).sum())}; of {int(G.sum())} gradable, wrongly flagged {int(((pg<=0.5)&(G>0)).sum())}")
        if args.dump:
            json.dump({i: [float(v), float(g)] for i, v, g in zip(ids, pv, pg)}, open(args.dump, "w"))
    if args.out:
        nets = [fit(X, Y, G, np.arange(n), dev, args.epochs, seed=999 + e) for e in range(args.ensemble)]
        members = []
        for net in nets:
            v, g = predict(net, X[:40], dev)
            members.append((v, g))
            export(net, args.out + ".part", {"w": W if INPUT == "canon" else CW, "h": H if INPUT == "canon" else CH, "input": INPUT, "trained_on": n})
            members[-1] = (members[-1], json.load(open(args.out + ".part")))
        json.dump([m[1] for m in members], open(args.out, "w"))
        import os; os.remove(args.out + ".part")
        v = np.mean([m[0][0] for m in members], 0)
        json.dump({i: float(x) for i, x in zip(ids[:40], v)}, open(args.out + ".check", "w"))
        print("wrote", args.out)

if __name__ == "__main__":
    main()
