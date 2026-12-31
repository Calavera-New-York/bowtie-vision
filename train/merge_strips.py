"""Merge strip-sheet grading passes (protocol 3) into one file.

  python train/merge_strips.py --out data/strips.json  sheets_dir:'grades/A*.json':passname ...

Each sheets_dir holds the manifest.json written by `bowtie strips`; each grades file maps a sheet's file name to
{"grades": ["G:P" | "X", ...], "rank": [row numbers, least severe first]}. Existing contents of --out are kept.
Output: {"grades": {stone id: {pass: "G:P" | "X"}}, "ranks": [[stone ids, least severe first], ...]}
"""
import argparse, glob, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("passes", nargs="+")
a = ap.parse_args()
d = json.load(open(a.out)) if os.path.exists(a.out) else {"grades": {}, "ranks": []}
bad = sheets = 0
for spec in a.passes:
    sdir, pattern, name = spec.split(":")
    man = json.load(open(os.path.join(sdir, "manifest.json")))
    for path in sorted(glob.glob(pattern)):
        for sheet, v in json.load(open(path)).items():
            ids = man.get(sheet)
            g = v.get("grades") if isinstance(v, dict) else None
            if ids is None or g is None or len(g) != len(ids) or any(x != "X" and x.count(":") != 1 for x in g):
                bad += 1; continue
            sheets += 1
            for i, x in zip(ids, g):
                d["grades"].setdefault(i, {})[name] = x
            rank = [r for r in v.get("rank", []) if isinstance(r, int) and 1 <= r <= len(ids) and g[r - 1] != "X"]
            if len(set(rank)) == len(rank) and len(rank) >= 2:
                d["ranks"].append([ids[r - 1] for r in rank])
json.dump(d, open(a.out, "w"))
print(f"{sheets} sheets merged, {bad} rejected; {len(d['grades'])} stones, {len(d['ranks'])} rankings")
