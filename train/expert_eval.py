"""Compare a gemologist's grades with the model and with the LLM panel.

  python train/expert_eval.py --grades out/expert_kit/grades.csv --manifest out/expert_kit/sheets/manifest.json \\
         --labels data/labels.json --pred cv.json

grades.csv: sheet, tile, grade (0-3 or X), as filled in by the expert. --pred is the held-out prediction dump
from train.py / train_strip.py, so the model is judged on stones it was not trained on.
"""
import argparse, csv, json
import numpy as np
ap = argparse.ArgumentParser()
for k in ("grades", "manifest", "labels", "pred"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
man, lab, pred = (json.load(open(p)) for p in (a.manifest, a.labels, a.pred))
exp = {}
for sheet, tile, g in list(csv.reader(open(a.grades)))[1:]:
    if g.strip() != "" and sheet in man and 1 <= int(tile) <= len(man[sheet]):
        exp[man[sheet][int(tile) - 1]] = g.strip().upper()
def value(p): return p["still"][0] if isinstance(p, dict) else p[0]
rows = []
for i, g in exp.items():
    if g == "X" or i not in pred: continue
    panel = [int(v.split(":")[0]) for v in lab.get(i, {}).values() if v != "X"]
    if panel: rows.append((int(g), float(np.clip(np.floor(value(pred[i]) + 0.5), 0, 3)), float(np.mean(panel)), panel))
e, m, p = (np.array([r[k] for r in rows]) for k in range(3))
print(f"{len(rows)} stones graded by the expert (of {len(exp)} filled in)")
print(f"model vs expert:        same grade {np.mean(m == e):.3f}, within one {np.mean(abs(m - e) <= 1):.3f}")
print(f"LLM consensus vs expert: same grade {np.mean(np.floor(p + 0.5) == e):.3f}, within one {np.mean(abs(np.floor(p + 0.5) - e) <= 1):.3f}")
print(f"one LLM pass vs expert:  same grade {np.mean([x == r[0] for r in rows for x in r[3]]):.3f}")
print(f"expert minus model, mean: {np.mean(e - m):+.2f} grades (positive = the expert is harsher)")
cm = np.zeros((4, 4), int)
for x, y in zip(e, m): cm[int(x)][int(y)] += 1
print("rows = expert, columns = model\n", cm)
