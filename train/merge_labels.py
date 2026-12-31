"""Merge graded sheets into the label file the trainer reads.

  python train/merge_labels.py --labels data/labels.json  SHEETDIR:GRADES.json[:name] ...

Each SHEETDIR was written by `bowtie sheets` (it holds manifest.json); each
GRADES.json maps sheet file name -> list of grades ("0".."3" or "X") in tile
order, as described in data/RUBRIC.md. `name` identifies the grader or pass
(default: the sheet directory's name). Existing labels are kept; a pass with
the same name for the same stone is overwritten.
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
ap.add_argument("passes", nargs="+")
a = ap.parse_args()
labels = json.load(open(a.labels)) if os.path.exists(a.labels) else {}
for spec in a.passes:
    parts = spec.split(":")
    sheetdir, pattern = parts[0], parts[1]
    name = parts[2] if len(parts) > 2 else os.path.basename(os.path.normpath(sheetdir))
    manifest = json.load(open(os.path.join(sheetdir, "manifest.json")))
    grades = {}
    for f in sorted(glob.glob(pattern)):
        grades.update(json.load(open(f)))
    added = 0
    for sheet, ids in manifest.items():
        g = grades.get(sheet)
        if g is None or len(g) != len(ids):
            print(f"skipped {sheet}: {'no grades' if g is None else f'{len(g)} grades for {len(ids)} tiles'}")
            continue
        for stone, grade in zip(ids, g):
            labels.setdefault(stone, {})[name] = str(grade).upper()
            added += 1
    print(f"{name}: {added} grades")
json.dump(labels, open(a.labels, "w"))
print(f"{len(labels)} stones labelled in {a.labels}")
