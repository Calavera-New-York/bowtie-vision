# Bowtie Vision

Grades bow-tie severity on elongated diamonds (oval, pear, marquise, radiant,
cushion) from the photos already in the catalogue database. One Go binary, the grader compiled
in, no model server and no per-stone API cost. The same photo always gets the
same grade.

## How it grades

1. **Find the stone** against the photo's own backdrop; drop stand lines,
   tweezers and cast shadows; take the outline.
2. **Normalise the pose**: an upright, true-proportion, full-colour crop of the
   stone on a fixed 112x160 canvas, so rotation, zoom and framing are gone.
3. **Normalise the exposure**: the crop is divided by its own highlight level
   (the 90th percentile of brightness over the stone), so a darker or brighter
   exposure of the same stone reads the same.
4. **Grade** with a small convolutional network (five 3x3 convolutions, about
   196,000 weights, `internal/bowtie/model.json`). It outputs a severity on a
   continuous 0-3 scale, the probability that the photo can be graded at all,
   and the bow-tie's span, darkness and thickness. The crop and its three mirror
   images are averaged.
5. **Report** a 0-100 score, a grade (none / slight / moderate / severe), a
   confidence, `span` / `darkness` / `thickness` (each 0-3, defined in
   `data/RUBRIC2.md`), and `status`: `ok`, or `review` with a reason.

### The 360 verdict (`spin`)

A bow-tie that brightens as the stone is rocked is harmless; one that stays
dark in every position is the defect. When the still is a frame of the 360
(`run -tilt`), or when you pass the frames yourself (`score -turned`), the
frames about 14 and 28 degrees either side are read together with the still by
a second head of the same network, trained on graders who saw the same five
frames. The result gains:

```json
"spin": {"score": 53.2, "grade": "moderate", "persistence": 1.68, "frames": 5}
```

`grade` is the severity with the turn taken into account, `persistence` runs
from 0 (never there) to 3 (there in every frame at full strength). It needs at
least four usable frames; the still's own grade is always reported unchanged
beside it.

### The heat-map

`bowtie score -heatmap dir photo.jpg` also writes `dir/photo.png`: the upright
crop with the pixels that drove the grade painted yellow to red (integrated
gradients against a flat, featureless stone). The paint scales with the grade,
so a clean stone stays unpainted. It is for checking what the model looked at,
and costs about 4 s a stone; the grade does not depend on it.

### Fallback

If the still cannot be graded, neighbouring frames and then a sweep of the
turn are tried. A grade obtained that way is marked `from_360` with reduced
confidence.

## The training data

6,164 diamonds from the live catalogue (4,160 lab-grown, 2,004 natural;
1,775 oval, 1,759 marquise, 1,393 pear, 646 cushion, 591 radiant), graded by
independent passes of a frontier vision LLM from numbered full-resolution sheets: 20,268
grades in all (`data/labels.json`). 3,610 stones have four or five grades, the
rest two.

Two protocols were used. The first (`data/RUBRIC.md`) asks for a grade. The
second (`data/RUBRIC2.md`) follows the vocabulary of GIA's 2024 fancy-shape
research: the grader records span, darkness and thickness, derives the grade
from explicit rules, and calibrates on a sheet of anchor stones
(`data/anchors/`). Graders agree with each other equally often under both
(72% same grade, 99% within one), so the model trains on the average of all of
a stone's grades.

Of all grades: 27% none, 40% slight, 23% moderate, 2% severe, 8% not gradable
(rose and portrait cuts, opaque black stones, extreme close-ups). The last wave
was chosen to be rich in likely-moderate and likely-severe stones, cushions and
naturals, so these shares are not the catalogue's.

A third protocol (`data/RUBRIC3.md`) covers the 360. 1,899 stones were shown as
strips of five frames, seven stones to a sheet, each sheet graded twice in a
different order. For each stone the grader gives a grade that takes the turn
into account and a persistence, and then **ranks the sheet's stones** from
least to most severe (`data/strips.json`: 3,798 strip grades, 544 rankings).
Ranking is the more repeatable judgement: two graders order a pair of stones
the same way 84% of the time by ranking, against 72-74% when the order is read
off their absolute grades. The model trains on a per-stone value fitted to both
the grades and the rankings. 370 of these stones were picked from 4,500 newly
pulled ones as likely severe or uncertain. Bow-ties that stay severe through
the turn are rare: 14 of the 3,798 strip grades.

## How accurate it is

There is no objective bow-tie grade; the yardstick is a panel of expert
graders. For each of 3,382 stones with four or more grades, each grader in turn
is compared with the consensus of the others, and the model is compared with
the same consensus. Model figures are on stones it was not trained on (3-fold
cross-validation). `train/benchmark.py` reproduces this.

| Against the panel (one photo) | same grade | within one grade |
|---|---|---|
| One more LLM grading pass | 73.1% | 99.5% |
| **The model** | **78.0%** | **99.9%** |

By group, model / single grader, same grade as the panel: oval 77.7 / 71.0,
pear 78.3 / 71.5, marquise 78.5 / 74.6, radiant 79.4 / 79.0, cushion
68.7 / 62.3, lab-grown 78.3 / 72.4, natural 76.4 / 76.5.

The previous model, without exposure normalisation, scored 79.9% on this
benchmark (5-fold). Like for like, normalisation costs about one point of
agreement and buys the stability shown below; the rest of the gap is the
smaller training folds.

On all 5,451 stones with at least two grades, with the grade cut-offs now in the
binary, the model matches the graders' consensus on 78% of none, 81% of slight,
72% of moderate and 60% of severe stones. Severe is the hardest grade: it is
rare, and the graders themselves most often split between moderate and severe.

| From the 360 strip (1,787 held-out stones) | |
|---|---|
| Model gives the same grade as a grader | 74.8% |
| Two graders give the same grade | 72.1% |
| Pairs ordered as the graders ranked them, 360 head | 82.6% |
| The same, from the still alone | 79.4% |
| The same, one grader against another | 83.6% |

Persistence is off by 0.33 on its 0-3 scale on average, and the "gradable"
output agrees with the graders on 97.7% of strips.

**Exposure.** The same photos were re-exposed in software and re-graded. Share
of stones whose grade changed (5-fold, like for like, 6,125 stones):

| | 25% darker | 25% brighter | gamma 0.75 | gamma 1.33 | warm cast |
|---|---|---|---|---|---|
| No normalisation | 11.9% | 16.5% | 17.6% | 13.9% | 13.2% |
| Normalised | 0.1% | 8.7% | 9.3% | 7.8% | 3.3% |

The shipped model, on 1,200 stones: 0.2 / 12.2 / 12.8 / 8.1 / 5.2%, moving the
0-3 value by 0.1 or less on average. Brightening clips highlights and a gamma
change is a contrast change, so neither is fully removed.

Confidence is measured: the grade matches the consensus 55% of the time when
the model's value sits on a boundary between two grades and 92% when it sits
well inside one. **Rank and filter on the 0-100 score**, which does not jump at
a boundary, and treat the grade as a label for it.

## Coverage and speed

On 879 catalogue diamonds that have a 360 video: 85% graded (749 from the
still, 2 from the 360), 12% not gradable for the reasons the graders gave, 3%
with no usable photo.

About 0.2 s of CPU per stone on a laptop core, photo decoding included. A run
is limited by photo downloads in practice. 300,000 stones a month is roughly
17 CPU-hours.

## Limits

- **Fallback grades from a sweep of the 360, without a gradable still, are weak.** A bow-tie changes with viewing angle.
  On 160 graded stones, grading from the 360 alone gave a result for 54% and
  matched the still-based grade 51% of the time (96% within one). It is a
  flagged fallback only.
- **Camera rigs are normalised for exposure only.** The bow-tie is the
  camera's own reflection, so a close lens darkens it, and no software
  correction removes that. Checking it needs the same stones photographed on
  two rigs, which the catalogue does not have.
- **The 360 verdict needs the still to be a frame of the 360** (about a
  quarter of the stones sampled here), and at least four of the five frames to show the
  whole stone at a similar outline.
- **Persistent severe bow-ties are nearly absent from the training strips**
  (14 grades), so the spin head's "severe" rests on very few examples.
- **No human expert has graded these stones yet.** `train/expert_eval.py`
  compares a gemologist's grades of a 270-stone kit with the model and with the
  LLM panel; until that is done, "accuracy" means agreement with the panel.
- **Stones whose still is an ordinary photo** can only use the 360 when run
  against the database (the frame token is in `diamonds.extra`) with `BOWTIE_SPIN_HOST` set. That path is unit-tested but has not run on real rows.
- **Antique and old-mine cushions** with large dark panels were the graders'
  least consistent calls; expect the same of the model.
- **Coloured gemstones** should be left out with `-exclude-feeds`; the model is
  trained on diamonds.
- The labels are a vision LLM's reading of the rubric. If your gemologist grades
  differently, grade a few hundred sheets and retrain.

## Use

```sh
go install github.com/Calavera-New-York/bowtie-vision/cmd/bowtie@latest   # or, from a clone:
go build -o bin/bowtie ./cmd/bowtie

bowtie score -ratio 1.45 photo.jpg ...         # local photos, JSON per line
bowtie score -heatmap heat photo.jpg ...       # plus heat/photo.png: where the grade came from
bowtie score -turned a.jpg,b.jpg,c.jpg,d.jpg still.jpg   # plus the 360 verdict from frames either side
bowtie spin  -ratio 1.45 <frame or viewer URL>  # one stone from its 360, frame by frame

psql "$DATABASE_URL" -f schema.sql             # once: creates bowtie_scores
bowtie run -with-video -dry-run -max 500       # score, write nothing
bowtie run -with-video                         # every pending stone that has a 360
bowtie run -with-video -tilt                   # the same, plus the 360 verdict (4 more downloads each)
bowtie run                                     # every pending elongated diamond
```

`run` is incremental: it skips stones already scored by the current model on
the current photo, so it can follow every feed sync. Results go to
`bowtie_scores` (see `schema.sql`), never to `diamonds`.

Environment:

- `DATABASE_URL` — the catalogue database (`run`, `export`).
- `BOWTIE_SPIN_HOST` — base URL that serves 360 frames as
  `<host>/<token>/<n>.jpg`. Needed only to reach the 360 of a stone whose still
  is an ordinary photo; stills that are spin frames work without it.
- `BOWTIE_EXCLUDE_FEEDS` — comma-separated feed names to skip (same as
  `-exclude-feeds`).

## Retraining

```sh
# 1. grading sheets: lines of  id <TAB> photo path <TAB> certificate ratio
bowtie sheets -list stones.tsv -dir sheets_a -seed 1 -tolerance 0.6 -include-cropped
bowtie sheets -list stones.tsv -dir sheets_b -seed 2 -tolerance 0.6 -include-cropped
# 2. grade every sheet twice against data/RUBRIC2.md and data/anchors/anchors.png;
#    each pass writes JSON  {"sheet_0001.png": ["2:2:3:1","0:0:0:0","X",...], ...}
python train/merge_labels.py --labels data/labels.json sheets_a:grades_a.json:v2a sheets_b:grades_b.json:v2b
# 3. 360 strips: lines of  id <TAB> frame paths in turning order (still in the middle)
bowtie strips -list frames.tsv -dir strips_a -seed 1
bowtie strips -list frames.tsv -dir strips_b -seed 2
#    grade against data/RUBRIC3.md; each pass writes JSON
#    {"strip_0001.png": {"grades": ["2:1","0:0","X",...], "rank": [3,1,7,...]}, ...}
python train/merge_strips.py --out data/strips.json strips_a:grades_a.json:s3a strips_b:grades_b.json:s3b
# 4. crops (stills and frames), then train (PyTorch; reports held-out agreement) and benchmark
bowtie canon -list stones.tsv -out data/canon
bowtie canon -list frames_flat.tsv -out data/canon_spin     # frame ids are <stone id>_<offset>
python train/train_strip.py --canon data/canon,data/canon_spin --labels data/labels.json \
       --strips data/strips.json --norm p90 --epochs 40 --folds 3 --dump cv.json --out internal/bowtie/model.json
python train/benchmark.py --labels data/labels.json --pred cv.json --stones data/stones.jsonl
go build -o bin/bowtie ./cmd/bowtie            # the new grader is compiled in
# 5. check Go against PyTorch: a directory with model.json, model.json.check and parity.bin
BOWTIE_PARITY=dir go test ./internal/bowtie -run TestParity -v
```

`train/train.py` is the earlier stills-only trainer; its `--norm` and
`--stress` flags produced the exposure table above.

`go test ./...` checks that the grader is deterministic and gives the same
answer for a photo turned upside down, and that the 360 frame handling is
right, and that the heat-map's backward pass matches finite differences. Go and
PyTorch outputs match to six decimal places.

## Layout

- `internal/vision` — decode, outline, pose normalisation, upright crops
- `internal/bowtie` — the network (`net.go`, `model.json`), scoring, and the
  earlier hand-built measure (used with `-net none`)
- `internal/runner` — database reader/writer, photo fetching, 360 frames, tilt
- `cmd/bowtie` — CLI
- `train/` — training, label merging, benchmark, expert comparison
- `data/` — rubrics, anchors, labels, stone list. The photos and crops are not
  in the repository.
- `reports/`, `research_notes/` — the bow-tie research and its sources

## Licence

MIT, see `LICENSE`.
