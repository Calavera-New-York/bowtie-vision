"""Train the grader on stills and on 360 frame strips together.

  python train/train_strip.py --canon data/canon,data/canon_spin --labels data/labels.json \\
         --strips data/strips.json [--norm p90] [--dump cv.json] [--out internal/bowtie/model.json]

One network, two answers:
  per frame   severity of the bow-tie in that photo (as train.py), gradable, span/darkness/thickness
  per stone   severity as the stone turns, and persistence, from the frames of its 360 pooled together

Crops come from `bowtie canon`; a 360 frame's id is "<stone id>_<offset>" (offset in frames from the still).
strips.json: {"grades": {id: {pass: "G:P" | "X"}}, "ranks": [[id, ...least severe first], ...]}.
The per-stone target is a score fitted to both the graders' absolute grades and their within-sheet rankings.
"""
import argparse, json, math, random, itertools, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

CW, CH = 112, 160
OFFS = (-20, -10, 0, 10, 20)
NORM = ""

def load_crops(prefixes):
    where = {}
    for p in prefixes:
        idx = [json.loads(l) for l in open(p + ".jsonl")]
        mm = np.memmap(p + ".rgb", dtype=np.uint8, mode="r", shape=(len(idx), CH, CW, 3))
        for i, m in enumerate(idx):
            where.setdefault(m["id"], (mm, i, m))
    return where

def fit_scores(grades, ranks, steps=400):
    """One score per stone on the 0..3 scale that agrees with the absolute grades and the rankings."""
    ids = [i for i, g in grades.items() if any(v != "X" for v in g.values())]
    pos = {i: k for k, i in enumerate(ids)}
    mean = torch.tensor([np.mean([int(v.split(":")[0]) for v in grades[i].values() if v != "X"]) for i in ids], dtype=torch.float32)
    win, lose = [], []
    for order in ranks:
        o = [pos[i] for i in order if i in pos]
        for a, b in itertools.combinations(range(len(o)), 2):
            lose.append(o[a]); win.append(o[b])
    z = mean.clone().requires_grad_(True)
    if win:
        win, lose = torch.tensor(win), torch.tensor(lose)
        opt = torch.optim.Adam([z], 0.02)
        for _ in range(steps):
            loss = ((z - mean) ** 2).sum() + 0.15 * F.softplus(-3.0 * (z[win] - z[lose])).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return {i: float(v) for i, v in zip(ids, z.detach().clamp(-0.4, 3.4))}

class Net(nn.Module):
    def __init__(s, ch):
        super().__init__()
        c, layers = 3, []
        for o in ch:
            layers += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        s.f = nn.Sequential(*layers)
        s.fc1, s.fc2 = nn.Linear(c, 48), nn.Linear(48, 5)
        s.fc3 = nn.Linear(96, 3)          # per stone: severity as it turns, persistence, gradable logit
        s.drop = nn.Dropout(0.3)
    def forward(s, x, owner, slot, n):
        """x: frames [M,3,H,W]; frame m is slot[m] (0..4) of stone owner[m], of n stones.
        -> per-frame outputs laid out [n,5,5] (zeros where a frame is missing) and per-stone outputs [n,3]"""
        h = F.relu(s.fc1(s.f(x).mean((2, 3))))        # >= 0, so zero padding never wins the max
        flat = owner * 5 + slot
        hp = torch.zeros(n * 5, 48, device=x.device).index_copy(0, flat, h).view(n, 5, 48)
        cnt = torch.zeros(n * 5, device=x.device).index_fill(0, flat, 1.0).view(n, 5).sum(1).clamp(min=1)
        stone = s.fc3(s.drop(torch.cat([hp.sum(1) / cnt[:, None], hp.max(1).values], 1)))
        frame = torch.zeros(n * 5, 5, device=x.device).index_copy(0, flat, s.fc2(s.drop(h))).view(n, 5, 5)
        return frame, stone

def highlight(frames):
    """per frame: 90th percentile of integer luminance over the middle of the crop (the p90 exposure reference)"""
    mid = frames[:, :, CH // 5:CH * 4 // 5, CW // 4:CW * 3 // 4].astype(np.int32).sum(4) // 3
    flat = np.sort(mid.reshape(mid.shape[0], mid.shape[1], -1), 2)
    return np.maximum(flat[:, :, int(math.ceil(0.9 * flat.shape[2])) - 1], 1).astype(np.float32)

def prep(u8, top):
    """uint8 [M,H,W,3] on device (+ each frame's highlight level) -> float planes"""
    x = u8.float()
    if NORM == "p90":
        x = (x / top[:, None, None, None]).clamp(max=1.5)
    else:
        x = x / 255.0
    return (x.permute(0, 3, 1, 2) - 0.5) / 0.25

def augment(x):
    b = x.shape[0]
    if random.random() < 0.5: x = x.flip(3)
    if random.random() < 0.5: x = x.flip(2)
    v = (x * 0.25 + 0.5).clamp(min=0)
    v = v ** torch.exp(0.3 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1))
    v = v * (1 + 0.08 * (torch.rand(b, 3, 1, 1, device=x.device) * 2 - 1))
    if NORM != "p90":
        v = v * (1 + 0.3 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1))
    x = (v + 0.04 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) - 0.5) / 0.25
    return torch.roll(x, (random.randint(-4, 4), random.randint(-3, 3)), (2, 3))

class Data:
    pass

def load(args):
    where = load_crops(args.canon.split(","))
    labels = json.load(open(args.labels))
    st = json.load(open(args.strips)) if args.strips else {"grades": {}, "ranks": []}
    z = fit_scores(st["grades"], st["ranks"])
    d = Data(); d.ids = []; frames = []; mask = []
    Y, G, A, HS, Z, P, ZG, HZ, d.per, d.zper = [], [], [], [], [], [], [], [], [], []
    for i in sorted(set(labels) | set(st["grades"])):
        if i not in where: continue
        lab = labels.get(i, {}); vals = list(lab.values())
        nums = [int(v.split(":")[0]) for v in vals if v != "X"]
        has_still = bool(vals) and not (0 < len(nums) < len(vals) and len(vals) == 2)
        sg = st["grades"].get(i, {}); svals = list(sg.values())
        snums = [int(v.split(":")[0]) for v in svals if v != "X"]
        has_strip = bool(svals) and (len(snums) == len(svals) or len(snums) == 0)
        if not has_still and not has_strip: continue
        fr = np.zeros((5, CH, CW, 3), np.uint8); mk = np.zeros(5, bool)
        for k, off in enumerate(OFFS):
            key = i if off == 0 else f"{i}_{off}"
            if key in where and (off == 0 or has_strip or args.all_frames):
                mm, j, meta = where[key]
                if off != 0:
                    # same test as the strip sheets: a turned frame must still look like this stone
                    a0 = where[i][2].get("aspect") or 0
                    if meta.get("cropped") or not a0 or abs((meta.get("aspect") or 0) / a0 - 1) > 0.3: continue
                fr[k] = mm[j]; mk[k] = True
        frames.append(fr); mask.append(mk); d.ids.append(i)
        Y.append(float(np.mean(nums)) if nums else 0.0); G.append(1.0 if nums else 0.0); HS.append(float(has_still))
        attrs = [[int(x) for x in v.split(":")[1:4]] for v in vals if v != "X" and v.count(":") == 3]
        A.append(np.mean(attrs, 0) if attrs else [np.nan] * 3)
        Z.append(z.get(i, 0.0)); ZG.append(1.0 if snums else 0.0); HZ.append(float(has_strip))
        P.append(float(np.mean([int(v.split(":")[1]) for v in svals if v != "X"])) if snums else 0.0)
        d.per.append(nums if has_still else []); d.zper.append(snums if has_strip else [])
    d.frames = np.stack(frames); d.mask = np.stack(mask); d.top = highlight(d.frames)
    f32 = lambda a: np.array(a, np.float32)
    d.Y, d.G, d.A, d.HS, d.Z, d.P, d.ZG, d.HZ = map(f32, (Y, G, A, HS, Z, P, ZG, HZ))
    d.ranks = st["ranks"]
    return d

def batch_frames(Ft, Mt, Tt, b, train):
    m = Mt[b]
    sel = m.nonzero()                       # [M,2]: (row in batch, frame slot)
    x = prep(Ft[b][sel[:, 0], sel[:, 1]], Tt[b][sel[:, 0], sel[:, 1]])
    return (augment(x) if train else x), sel[:, 0], sel[:, 1]

def fit(d, tr, dev, epochs, seed, widths, aux_w):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    net = Net(widths).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    bs = 64
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * math.ceil(len(tr) / bs))
    T = lambda a: torch.tensor(a[tr]).to(dev)
    Ft, Mt, Tt = T(d.frames), T(d.mask), T(d.top)
    Y, G, HS, Z, P, ZG, HZ = (T(a) for a in (d.Y, d.G, d.HS, d.Z, d.P, d.ZG, d.HZ))
    At = T(d.A); Am = (~torch.isnan(At)).float(); At = torch.nan_to_num(At)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr), bs):
            b = perm[i:i + bs]
            x, owner, slot = batch_frames(Ft, Mt, Tt, b, True)
            frame, stone = net(x, owner, slot, len(b))
            still = frame[:, 2]
            g = G[b] * HS[b]
            loss = (F.smooth_l1_loss(still[:, 0], Y[b], reduction="none") * g).sum() / g.sum().clamp(min=1) \
                 + 0.5 * (F.binary_cross_entropy_with_logits(still[:, 1], G[b], reduction="none") * HS[b]).sum() / HS[b].sum().clamp(min=1)
            if aux_w > 0:
                m = Am[b] * g[:, None]
                loss = loss + aux_w * (F.smooth_l1_loss(still[:, 2:5], At[b], reduction="none") * m).sum() / m.sum().clamp(min=1)
            zg = ZG[b] * HZ[b]
            if HZ[b].sum() > 0:
                loss = loss + (F.smooth_l1_loss(stone[:, 0], Z[b], reduction="none") * zg).sum() / zg.sum().clamp(min=1) \
                     + 0.5 * (F.smooth_l1_loss(stone[:, 1], P[b], reduction="none") * zg).sum() / zg.sum().clamp(min=1) \
                     + 0.25 * (F.binary_cross_entropy_with_logits(stone[:, 2], ZG[b], reduction="none") * HZ[b]).sum() / HZ[b].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net

@torch.no_grad()
def predict(net, d, te, dev):
    """-> still outputs [n,5] (frame 0 = the still) and stone outputs [n,3], averaged over the four mirror images"""
    net.eval()
    Ft, Mt, Tt = (torch.tensor(a[te]).to(dev) for a in (d.frames, d.mask, d.top))
    S, Z = [], []
    for i in range(0, len(te), 64):
        b = torch.arange(i, min(i + 64, len(te)), device=dev)
        x, owner, slot = batch_frames(Ft, Mt, Tt, b, False)
        fs = zs = 0
        for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3)):
            frame, stone = net(v, owner, slot, len(b))
            fs = fs + frame[:, 2] / 4
            zs = zs + stone / 4
        S.append(fs.cpu().numpy()); Z.append(zs.cpu().numpy())
    return np.concatenate(S), np.concatenate(Z)

def to_grade(v): return np.clip(np.floor(np.asarray(v) + 0.5), 0, 3).astype(int)

def pair_agreement(score, ranks):
    """share of ranked pairs that a score orders the same way as the graders did"""
    ok = n = 0
    for order in ranks:
        o = [score[i] for i in order if i in score]
        for a, b in itertools.combinations(range(len(o)), 2):
            n += 1; ok += (o[b] > o[a]) + 0.5 * (o[b] == o[a])
    return ok / max(n, 1), n

def export(net, path, meta):
    net = net.cpu().eval(); layers = []
    mods = list(net.f)
    r = lambda t: [round(float(v), 6) for v in t.detach().flatten()]
    for i in range(0, len(mods), 4):
        conv, bn = mods[i], mods[i + 1]
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        layers.append({"out": conv.weight.shape[0], "in": conv.weight.shape[1], "w": r(conv.weight * s[:, None, None, None]), "b": r(bn.bias - bn.running_mean * s)})
    return {"conv": layers, "fc1": {"w": r(net.fc1.weight), "b": r(net.fc1.bias)}, "fc2": {"w": r(net.fc2.weight), "b": r(net.fc2.bias)},
            "fc3": {"w": r(net.fc3.weight), "b": r(net.fc3.bias)}, **meta}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon", required=True, help="comma-separated crop sets from `bowtie canon`")
    ap.add_argument("--labels", required=True); ap.add_argument("--strips"); ap.add_argument("--out"); ap.add_argument("--dump")
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--widths", default="16,32,64,96,128"); ap.add_argument("--aux", type=float, default=0.3)
    ap.add_argument("--norm", default="", choices=["", "p90"])
    ap.add_argument("--all-frames", action="store_true", help="feed 360 frames of stones that have no strip grades too")
    args = ap.parse_args()
    global NORM; NORM = args.norm
    widths = tuple(int(x) for x in args.widths.split(","))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    d = load(args); n = len(d.ids)
    print(f"{n} stones: {int(d.HS.sum())} with still grades, {int(d.HZ.sum())} with strip grades, {len(d.ranks)} rankings; device {dev}", flush=True)
    if args.folds > 1:
        order = np.random.RandomState(0).permutation(n)
        S, Zp = np.zeros((n, 5), np.float32), np.zeros((n, 3), np.float32)
        for k in range(args.folds):
            te = order[k::args.folds]; tr = np.setdiff1d(order, te)
            net = fit(d, tr, dev, args.epochs, 100 * k, widths, args.aux)
            S[te], Zp[te] = predict(net, d, te, dev)
            print(f"fold {k+1}/{args.folds} done", time.strftime("%H:%M:%S"), flush=True)
        # stills, as train.py reports them
        gs = (d.G > 0) & (d.HS > 0)
        same = np.mean([to_grade(v) == y for v, p, g in zip(S[:, 0], d.per, gs) if g for y in p])
        both = [(to_grade(v), p) for v, p, g in zip(S[:, 0], d.per, gs) if g and len(p) >= 2 and p[0] == p[1]]
        print(f"STILL same={same:.4f} agree_subset={np.mean([a == p[0] for a, p in both]):.4f} mae={np.abs(S[gs, 0] - d.Y[gs]).mean():.4f} (n={int(gs.sum())})")
        # strips
        gz = (d.ZG > 0) & (d.HZ > 0)
        if gz.sum():
            zs = np.mean([to_grade(v) == y for v, p, g in zip(Zp[:, 0], d.zper, gz) if g for y in p])
            gg = [(p[0] == p[1]) for p, g in zip(d.zper, gz) if g and len(p) >= 2]
            print(f"STRIP grade: model vs a grader same={zs:.4f} | grader vs grader same={np.mean(gg):.4f} (n={int(gz.sum())})")
            sc_strip = {i: float(v) for i, v, g in zip(d.ids, Zp[:, 0], gz) if g}
            sc_still = {i: float(v) for i, v, g in zip(d.ids, S[:, 0], gz) if g}
            a, np_ = pair_agreement(sc_strip, d.ranks); b, _ = pair_agreement(sc_still, d.ranks)
            print(f"STRIP order: pairs ordered as the graders ranked them: 360 head {a:.4f} | still-only head {b:.4f} ({np_} pairs)")
            pm = np.abs(Zp[gz, 1] - d.P[gz]).mean()
            print(f"STRIP persistence mean abs error {pm:.3f}; gradable accuracy {np.mean(((Zp[:, 2] > 0) == (d.ZG > 0))[d.HZ > 0]):.3f}")
        if args.dump:
            json.dump({i: {"still": [float(x) for x in S[k]], "strip": [float(x) for x in Zp[k]]} for k, i in enumerate(d.ids)}, open(args.dump, "w"))
    if args.out:
        net = fit(d, np.arange(n), dev, args.epochs, 999, widths, args.aux)
        m = export(net, args.out, {"w": CW, "h": CH, "input": "crop", "norm": NORM, "trained_on": n})
        json.dump([m], open(args.out, "w"))
        S, Zp = predict(net, d, np.arange(min(n, 40)), "cpu")   # export moved the net to the CPU; reference outputs for the Go parity check
        json.dump({"ids": d.ids[:40], "still": S.tolist(), "strip": Zp.tolist()}, open(args.out + ".check", "w"))
        print("wrote", args.out)

if __name__ == "__main__":
    main()
