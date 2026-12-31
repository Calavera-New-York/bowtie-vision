"""Grade policies (network value on 0..3 -> grade) and the metrics to compare them.

Used by benchmark.py. A policy is applied to model predictions only: the panel
consensus is always the rounded mean of the LLM graders' grades.
"""
import math

GRADES = ("none", "slight", "moderate", "severe")
SEVERE = 3

# netCuts in internal/bowtie/score.go; both are tested against
# internal/bowtie/testdata/grade_cuts.json.
PRODUCTION_CUTS = (0.5, 1.4, 2.3)

def nearest(v):
    """The benchmark's baseline: round half up, clipped to 0..3."""
    return max(0, min(3, math.floor(v + 0.5)))

def production(v):
    """The grade the binary reports: a value on a cut takes the higher grade.
    Go clips to 0..3 first, which cannot change the grade with cuts inside that range."""
    return sum(v >= c for c in PRODUCTION_CUTS)

POLICIES = (("nearest (baseline)", nearest), ("production", production))

def consensus(grades):
    return nearest(sum(grades) / len(grades))

def numeric(passes):
    """A stone's numeric grades; "X" (ungradable) passes are left out."""
    return [int(v.split(":")[0]) for v in passes.values() if v != "X"]

def metrics(pairs):
    """Metrics for (reference grade, predicted grade) pairs. None means undefined."""
    cm = [[0] * 4 for _ in range(4)]
    for ref, p in pairs:
        cm[ref][p] += 1
    n = len(pairs)
    classes = []
    for g in range(4):
        tp, support, predicted = cm[g][g], sum(cm[g]), sum(row[g] for row in cm)
        classes.append({
            "support": support,
            "precision": tp / predicted if predicted else None,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (support + predicted) if support + predicted else None,
        })
    f1 = [c["f1"] for c in classes if c["support"]]   # macro: classes the reference contains
    return {
        "n": n,
        "exact": sum(r == p for r, p in pairs) / n if n else None,
        "within_one": sum(abs(r - p) <= 1 for r, p in pairs) / n if n else None,
        "confusion": cm,
        "classes": classes,
        "macro_f1": sum(f1) / len(f1) if f1 else None,
        "severe_fp": sum(p == SEVERE and r != SEVERE for r, p in pairs),
        "severe_fn": sum(r == SEVERE and p != SEVERE for r, p in pairs),
    }

def leave_one_out(stones):
    """One comparison per grade: (consensus of the other graders, held-out grade, model value)."""
    return [(consensus(g[:k] + g[k + 1:]), g[k], v) for g, v in stones for k in range(len(g))]

def eligible(labels, pred, min_grades):
    """(grades, model value) for stones with enough numeric grades and a prediction,
    plus the number that had enough grades but no prediction."""
    stones, missing = [], 0
    for i, passes in labels.items():
        g = numeric(passes)
        if len(g) < min_grades:
            continue
        if i in pred:
            stones.append((g, pred[i][0]))
        else:
            missing += 1
    return stones, missing

def _num(v):
    return "n/a" if v is None else f"{v:.3f}"

def table(title, pairs):
    if not pairs:
        return [f"  {title}", "    insufficient data: nothing to compare"]
    m = metrics(pairs)
    out = [f"  {title}",
           f"    exact {_num(m['exact'])}  within one {_num(m['within_one'])}  macro F1 {_num(m['macro_f1'])}"
           f"  severe false positives {m['severe_fp']}  severe false negatives {m['severe_fn']}",
           f"    {'reference / predicted':22s}" + "".join(f"{g:>10s}" for g in GRADES)
           + f"{'precision':>11s}{'recall':>8s}{'F1':>8s}{'support':>9s}"]
    for g, row, c in zip(GRADES, m["confusion"], m["classes"]):
        out.append(f"    {g:22s}" + "".join(f"{x:10d}" for x in row)
                   + f"{_num(c['precision']):>11s}{_num(c['recall']):>8s}{_num(c['f1']):>8s}{c['support']:9d}")
    return out

def report(labels, pred):
    """The detailed comparison of every policy, as text."""
    stones, missing = eligible(labels, pred, 4)
    loo = leave_one_out(stones)
    out = ["", "graders: independent LLM grading passes, not people",
           "macro F1: unweighted mean F1 over the grades the reference contains",
           "", "LEAVE-ONE-GRADER-OUT",
           "unit: one comparison per numeric grade; reference: consensus of the stone's other LLM graders",
           f"stones with at least 4 numeric grades: {len(stones)} evaluated, {missing} without a prediction (excluded);"
           f" comparisons: {len(loo)}"]
    out += table("the held-out LLM grader (no policy)", [(c, g) for c, g, _ in loo])
    for name, policy in POLICIES:
        out += table(f"model, {name}", [(c, policy(v)) for c, _, v in loo])
    for k in (4, 2):
        stones, missing = eligible(labels, pred, k)
        out += ["", f"STONE-LEVEL CONSENSUS, at least {k} numeric grades",
                "unit: one stone; reference: consensus of all its LLM graders",
                f"stones: {len(stones)} evaluated, {missing} without a prediction (excluded)"]
        for name, policy in POLICIES:
            out += table(f"model, {name}", [(consensus(g), policy(v)) for g, v in stones])
    return "\n".join(out)
