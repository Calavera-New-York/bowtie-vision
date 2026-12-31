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
3. **Grade** with a small convolutional network (five 3x3 convolutions, about
   196,000 weights, `internal/bowtie/model.json`). It outputs a severity on a
   continuous 0-3 scale, the probability that the photo can be graded at all,
   and the bow-tie's span, darkness and thickness. The crop and its three mirror
   images are averaged.
4. **Report** a 0-100 score, a grade (none / slight / moderate / severe), a
   confidence, `span` / `darkness` / `thickness` (each 0-3, defined in
   `data/RUBRIC2.md`), and `status`: `ok`, or `review` with a reason.

Two optional uses of the 360:

- `-tilt`: when the still is a frame of the 360, also grade the frames about 7,
  14 and 28 degrees either side and record how the bow-tie holds up
  (`tilt_min`, `tilt_median`, `persistence`). The trade's main test of a
  bow-tie is whether it stays dark as the stone is rocked; see
  `reports/Diamond bow tie grading research.md`.
- Fallback: if the still cannot be graded, neighbouring frames and then a sweep
  of the turn are tried. A grade obtained that way is marked `from_360` with
  reduced confidence.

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

## How accurate it is

There is no objective bow-tie grade; the yardstick is a panel of LLM grading
passes (see "The training data"), not human gemologists. For each of 3,382
stones with four or more grades, each grader in turn is compared with the consensus of the others, and the model is compared with
the same consensus. Model figures are on stones it was not trained on (5-fold
cross-validation). `train/benchmark.py` computes this comparison, rounding the
model's value to the nearest grade (see "Evaluating" below). The grader row
follows from the committed labels; the model row also needs held-out
predictions, which are not in the repository.

| Against the panel | same grade | within one grade |
|---|---|---|
| One more LLM grading pass | 73.1% | 99.5% |
| **The model** | **79.9%** | **99.9%** |

By group, model / single grader, same grade as the panel: oval 79.7 / 71.0,
pear 78.9 / 71.5, marquise 80.6 / 74.6, radiant 81.9 / 79.0, cushion
72.5 / 62.3, lab-grown 80.1 / 72.4, natural 78.6 / 76.5.

On all 5,451 stones with at least two grades, with the grade cut-offs now in the
binary, the model matches the graders' consensus on 84% of none, 80% of slight,
75% of moderate and 67% of severe stones. Severe is the hardest grade: it is
rare, and the graders themselves most often split between moderate and severe.
The "gradable" output agrees with the graders on 97.7% of photos.

Confidence is measured: the grade matches the consensus 57% of the time when
the model's value sits on a boundary between two grades and 94% when it sits
well inside one. **Rank and filter on the 0-100 score**, which does not jump at
a boundary, and treat the grade as a label for it.

What moved accuracy, in order: a higher-resolution colour input (+2 points),
more grades per stone (the cleaner target is why the model now beats a single
pass), more stones (a learning curve still rises slowly: 69.7% at an eighth of
the data, 72.8% at all of it, on the first 4,115 stones), and tuned cut-offs
(severe found 67% of the time, up from 44%). What did not: a network four
times wider, and the attribute outputs (kept because they are useful to read).

### Evaluating

The model outputs a value on 0-3, and two policies turn it into a grade:

- **nearest (baseline)**: cuts at 0.5, 1.5 and 2.5, the benchmark's default.
- **production**: cuts at 0.5, 1.4 and 2.3, what the binary reports for the
  network. A value on a cut takes the higher grade.

Both need held-out predictions (`cv.json`, written by `train/train.py --dump`,
see "Retraining"), which are not in the repository.

```sh
# the baseline table
python train/benchmark.py --labels data/labels.json --pred cv.json --stones data/stones.jsonl
# the same, then both policies with confusion matrices, per-class precision,
# recall and F1, macro F1 and severe false positives and negatives
python train/benchmark.py --labels data/labels.json --pred cv.json --stones data/stones.jsonl --detailed
```

`--detailed` reports two units. *Leave-one-grader-out* counts one comparison per
grade, against the other LLM graders' consensus, on stones with four or more
grades: use it to set the model beside one more grading pass. *Stone-level* counts each
stone once, against all its graders, with four or more grades and with two or
more: use it for per-class performance. In both, the consensus is the rounded
mean grade under either policy. Macro F1 is the unweighted mean F1 over the
grades the reference contains, so compare it only between cohorts that contain
the same grades.

`score.go` records that the production cuts were chosen on held-out stones, so
scores on this label set are not an independent test of them. The benchmark
grades one still per stone, whether or not the model calls it gradable.

## Coverage and speed

On 879 catalogue diamonds that have a 360 video: 85% graded (749 from the
still, 2 from the 360), 12% not gradable for the reasons the graders gave, 3%
with no usable photo.

About 120 ms of CPU per stone on a laptop core. A run is limited by photo
downloads in practice. 300,000 stones a month is roughly 10 CPU-hours.

## Limits

- **Grades from the 360 alone are weak.** A bow-tie changes with viewing angle.
  On 160 graded stones, grading from the 360 alone gave a result for 54% and
  matched the still-based grade 51% of the time (96% within one). It is a
  flagged fallback only.
- **Darkness depends on the camera rig.** The bow-tie is the camera's own
  reflection, so a close lens darkens it. Grades are comparable across the
  catalogue's suppliers as photographed, not corrected for rig.
- **Persistence is reported, not graded.** The graders saw one still per stone,
  so the grade is the bow-tie in that photo. `-tilt` adds how it behaves either
  side; in a sample, bow-ties were on average about a third as strong at their
  mildest neighbouring frame.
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
go build -o bin/bowtie ./cmd/bowtie

bowtie score -ratio 1.45 photo.jpg ...         # local photos, JSON per line
bowtie spin  -ratio 1.45 <frame or viewer URL>  # one stone from its 360, frame by frame

psql "$DATABASE_URL" -f schema.sql             # once: creates bowtie_scores
bowtie run -with-video -dry-run -max 500       # score, write nothing
bowtie run -with-video                         # every pending stone that has a 360
bowtie run -with-video -tilt                   # the same, plus persistence (6 more downloads each)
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
# 3. crops, then train (PyTorch; reports held-out agreement) and benchmark
bowtie canon -list stones.tsv -out data/canon
python train/train.py --canon data/canon --labels data/labels.json --input crop \
       --widths 16,32,64,96,128 --aux 0.3 --dump cv.json --out internal/bowtie/model.json
python train/benchmark.py --labels data/labels.json --pred cv.json --stones data/stones.jsonl
go build -o bin/bowtie ./cmd/bowtie            # the new grader is compiled in
```

`go test ./...` checks that the grader is deterministic and gives the same
answer for a photo turned upside down, and that the 360 frame handling is
right. `python3 -m unittest discover -s train` checks the evaluation code, and
both suites check the production cuts against one fixture
(`internal/bowtie/testdata/grade_cuts.json`). Go and PyTorch outputs match to
five decimal places.

## Layout

- `internal/vision` — decode, outline, pose normalisation, upright crops
- `internal/bowtie` — the network (`net.go`, `model.json`), scoring, and the
  earlier hand-built measure (used with `-net none`)
- `internal/runner` — database reader/writer, photo fetching, 360 frames, tilt
- `cmd/bowtie` — CLI
- `train/` — training, label merging, benchmark
- `data/` — rubrics, anchors, labels, stone list. The photos and crops are not
  in the repository.
- `reports/`, `research_notes/` — the bow-tie research and its sources

## Licence

MIT, see `LICENSE`.
