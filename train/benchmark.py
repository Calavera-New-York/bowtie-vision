"""Benchmark held-out model predictions against LLM grader consensus.

  python train/benchmark.py --labels data/labels.json --pred cv_predictions.json [--stones data/stones.jsonl] [--detailed]

For every stone with at least four numeric grades, each grader in turn is held
out and compared with the consensus of the others (the rounded mean of their
grades). The model is compared with exactly the same consensus, so the two rows
are directly comparable: how well does one more LLM grading pass agree with the
panel, and how well does the model. The graders are LLM passes, not people.

The model's value is rounded to the nearest grade here. That is the baseline, not
the grade the binary reports; --detailed adds both policies side by side.
"""
import argparse, collections, json
from policy import nearest as rnd, report

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--stones")
ap.add_argument("--detailed", action="store_true", help="also compare the grade policies class by class")
a = ap.parse_args()
lab = json.load(open(a.labels)); pred = json.load(open(a.pred))
rows = {}
if a.stones:
    for l in open(a.stones):
        r = json.loads(l); rows[r["id"]] = r

def bench(ids, name):
    h = collections.Counter(); m = collections.Counter(); n = 0
    cm = [[0] * 4 for _ in range(4)]
    for i in ids:
        nums = [int(x.split(":")[0]) for x in lab[i].values() if x != "X"]
        if len(nums) < 4 or i not in pred: continue
        p = rnd(pred[i][0])
        for k, g in enumerate(nums):
            others = nums[:k] + nums[k + 1:]
            c = rnd(sum(others) / len(others))
            n += 1
            h["same"] += g == c; h["within"] += abs(g - c) <= 1
            m["same"] += p == c; m["within"] += abs(p - c) <= 1
        cm[rnd(sum(nums) / len(nums))][p] += 1
    if n == 0: return
    print(f"{name:22s} stones {sum(map(sum, cm)):5d} | a grader vs the panel: same {h['same']/n:.3f} within one {h['within']/n:.3f}"
          f" | model vs the panel: same {m['same']/n:.3f} within one {m['within']/n:.3f}")
    return cm

cm = bench(list(lab), "all")
if cm is None:
    print("insufficient data: no stone with at least four numeric grades has a prediction")
else:
    print("rows = panel consensus, columns = model"); [print("   ", r) for r in cm]
    for g, row in enumerate(cm):
        if sum(row): print(f"   panel grade {g}: model agrees on {row[g]/sum(row):.3f} of {sum(row)}")
if rows:
    for sh in ("OVAL", "PEAR", "MARQUISE", "RADIANT", "CUSHION"):
        bench([i for i in lab if rows.get(i, {}).get("shape") == sh], sh)
    bench([i for i in lab if rows.get(i, {}).get("labGrown")], "lab-grown")
    bench([i for i in lab if i in rows and not rows[i].get("labGrown")], "natural")
if a.detailed:
    print(report(lab, pred))
