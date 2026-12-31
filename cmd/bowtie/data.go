package main

import (
	"context"
	"encoding/csv"
	"flag"
	"fmt"
	"hash/fnv"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
	"github.com/Calavera-New-York/bowtie-vision/internal/runner"
)

var csvHead = []string{"id", "shape", "label_raw", "label", "status", "confidence", "score", "grade"}

func cmdRun(args []string, export bool) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	modelPath := fs.String("model", "", "calibration model (from `bowtie train`)")
	spin := fs.String("spin", runner.SpinAuto, "use neighbouring 360 frames: auto (only when the still is not trusted), always, never")
	shapes := fs.String("shapes", runner.DefaultShapes, "regex of shapes to score")
	minRatio := fs.Float64("min-ratio", 1.1, "skip stones with length/width below this")
	maxRows := fs.Int("max", 0, "stop after this many stones (0 = all pending)")
	conc := fs.Int("concurrency", 16, "parallel photo fetches")
	dry := fs.Bool("dry-run", false, "score but write nothing to the database")
	tilt := fs.Bool("tilt", false, "also grade the 360 frames either side of the still and record how persistent the bow-tie is (6 more downloads per stone)")
	withVideo := fs.Bool("with-video", false, "only stones that have a 360 video")
	skipFeeds := fs.String("exclude-feeds", os.Getenv("BOWTIE_EXCLUDE_FEEDS"), "comma-separated feeds to leave out, e.g. coloured gemstones (the grader was trained on diamonds)")
	netPath := fs.String("net", "", "grader network to use instead of the built-in one; \"none\" for the hand-built measure")
	out := fs.String("out", "", "export: CSV to write")
	labelled := fs.Bool("labelled", false, "export: only stones the supplier remarked on")
	fs.Parse(args)

	dsn := os.Getenv("DATABASE_URL")
	if dsn == "" {
		return fmt.Errorf("DATABASE_URL is not set")
	}
	var model *bowtie.Model
	if *modelPath != "" {
		var err error
		if model, err = bowtie.LoadModel(*modelPath); err != nil {
			return err
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		return err
	}
	defer pool.Close()

	if err := chooseNet(*netPath); err != nil {
		return err
	}
	o := runner.Opts{Shapes: *shapes, MinRatio: *minRatio, MaxRows: *maxRows, Concurrency: *conc, DryRun: *dry,
		WithVideo: *withVideo, ExcludeFeeds: splitList(*skipFeeds)}
	var sink func(runner.Scored)
	if export {
		if *out == "" {
			return fmt.Errorf("export needs -out")
		}
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer f.Close()
		w := csv.NewWriter(f)
		defer w.Flush()
		w.Write(append(append([]string{}, csvHead...), bowtie.FeatureNames...))
		o.DryRun, o.Rescore, o.Labelled = true, true, *labelled // export never writes scores
		sink = func(r runner.Scored) {
			if r.Views == 0 {
				return // nothing was measured
			}
			lab := ""
			if g, ok := bowtie.NormalizeLabel(r.Label); ok {
				lab = strconv.Itoa(g)
			}
			rec := []string{r.ID, r.Shape, r.Label, lab, r.Status, ff(r.Confidence), ff(r.Score), r.Grade}
			for _, n := range bowtie.FeatureNames {
				rec = append(rec, ff(r.Features[n]))
			}
			w.Write(rec)
		}
	}
	t0 := time.Now()
	scorer := runner.NewScorer(model, *spin)
	scorer.Tilt = *tilt
	st, err := runner.Run(ctx, pool, scorer, o, sink)
	el := time.Since(t0)
	fmt.Fprintf(os.Stderr, "stones %d  ok %d  review %d  retry-later %d  in %s (%.0f/s)\n",
		st.Selected, st.OK, st.Review, st.Transient, el.Round(time.Millisecond), float64(st.Selected)/el.Seconds())
	return err
}

func chooseNet(path string) error {
	switch path {
	case "":
		return nil
	case "none":
		bowtie.UseNet(nil)
		return nil
	}
	n, err := bowtie.LoadNet(path)
	if err != nil {
		return err
	}
	bowtie.UseNet(n)
	return nil
}

func ff(v float64) string { return strconv.FormatFloat(v, 'g', 6, 64) }

// sample is one labelled stone read back from an export CSV.
type sample struct {
	id    string
	ft    map[string]float64
	label int
	conf  float64 // as scored at export time
	grade int
}

// loadSamples reads an export CSV and, when given, a gold file of
// "id,label" lines that overrides the supplier's remark. Stones without a
// usable label are dropped; unknown wordings are reported, not guessed.
func loadSamples(csvPath, goldPath string) ([]sample, error) {
	gold := map[string]int{}
	unknown := map[string]int{}
	if goldPath != "" {
		recs, err := readCSV(goldPath)
		if err != nil {
			return nil, err
		}
		for _, r := range recs {
			if len(r) < 2 {
				continue
			}
			if g, ok := bowtie.NormalizeLabel(r[1]); ok {
				gold[r[0]] = g
			} else if r[0] != "id" {
				unknown[r[1]]++
			}
		}
	}
	recs, err := readCSV(csvPath)
	if err != nil {
		return nil, err
	}
	if len(recs) < 2 {
		return nil, fmt.Errorf("%s: no rows", csvPath)
	}
	col := map[string]int{}
	for i, h := range recs[0] {
		col[h] = i
	}
	for _, h := range csvHead {
		if _, ok := col[h]; !ok {
			return nil, fmt.Errorf("%s: missing column %q (is this a `bowtie export` file?)", csvPath, h)
		}
	}
	var out []sample
	for _, r := range recs[1:] {
		s := sample{id: r[col["id"]], ft: map[string]float64{}, label: -1}
		if g, ok := gold[s.id]; ok {
			s.label = g
		} else if goldPath == "" {
			if g, err := strconv.Atoi(r[col["label"]]); err == nil {
				s.label = g
			} else if raw := r[col["label_raw"]]; raw != "" {
				unknown[raw]++
			}
		}
		if s.label < 0 {
			continue
		}
		for _, n := range bowtie.FeatureNames {
			if i, ok := col[n]; ok {
				s.ft[n], _ = strconv.ParseFloat(r[i], 64)
			}
		}
		s.conf, _ = strconv.ParseFloat(r[col["confidence"]], 64)
		for g, name := range bowtie.Grades {
			if name == r[col["grade"]] {
				s.grade = g
			}
		}
		out = append(out, s)
	}
	for w, n := range unknown {
		fmt.Fprintf(os.Stderr, "label wording not recognised, %d rows skipped: %q (add it to NormalizeLabel)\n", n, w)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no labelled stones in %s", csvPath)
	}
	return out, nil
}

func readCSV(path string) ([][]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	return r.ReadAll()
}

// heldOut: a fixed fifth of stones, chosen by id, never trained on.
func heldOut(id string) bool {
	h := fnv.New32a()
	h.Write([]byte(id))
	return h.Sum32()%5 == 0
}

func predict(m *bowtie.Model, s sample) (int, float64) {
	if m == nil {
		return s.grade, s.conf
	}
	p := m.Predict(s.ft)
	k := 0
	for j := range p {
		if p[j] > p[k] {
			k = j
		}
	}
	return k, p[k]
}

func report(m *bowtie.Model, ss []sample) bowtie.Report {
	var pred, truth []int
	var conf []float64
	for _, s := range ss {
		g, c := predict(m, s)
		pred, truth, conf = append(pred, g), append(truth, s.label), append(conf, c)
	}
	return bowtie.Evaluate(pred, truth, conf)
}

func cmdTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	csvPath := fs.String("csv", "", "CSV from `bowtie export`")
	goldPath := fs.String("labels", "", "optional id,label file that replaces the supplier's remarks")
	out := fs.String("out", "model.json", "where to write the model")
	feats := fs.String("features", "auto", "basic (summary measurements), all (plus the darkness map), or auto by label count")
	fs.Parse(args)
	ss, err := loadSamples(*csvPath, *goldPath)
	if err != nil {
		return err
	}
	// The darkness map is 64 extra inputs; with few labels it memorises them.
	names := bowtie.FeatureNames
	if *feats == "basic" || (*feats == "auto" && len(ss) < 2000) {
		names = names[:len(names)-bowtie.MapN*bowtie.MapN]
	}
	var X [][]float64
	var y []int
	var test []sample
	for _, s := range ss {
		if heldOut(s.id) {
			test = append(test, s)
			continue
		}
		x := make([]float64, len(names))
		for j, n := range names {
			x[j] = s.ft[n]
		}
		X, y = append(X, x), append(y, s.label)
	}
	if len(X) < 50 || len(test) < 10 {
		return fmt.Errorf("%d labelled stones is too few to train on", len(ss))
	}
	m := bowtie.Train(X, y, names)
	fmt.Printf("trained %s on %d stones with %d inputs; held out %d\n\n", m.ID, len(X), len(names), len(test))
	fmt.Printf("held-out, built-in thresholds:\n%s\n", report(nil, test))
	fmt.Printf("held-out, trained model:\n%s\n", report(m, test))
	return m.Save(*out)
}

func cmdEval(args []string) error {
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	csvPath := fs.String("csv", "", "CSV from `bowtie export`")
	goldPath := fs.String("labels", "", "optional id,label file that replaces the supplier's remarks")
	modelPath := fs.String("model", "", "model to evaluate (default: built-in thresholds as exported)")
	fs.Parse(args)
	ss, err := loadSamples(*csvPath, *goldPath)
	if err != nil {
		return err
	}
	var m *bowtie.Model
	if *modelPath != "" {
		if m, err = bowtie.LoadModel(*modelPath); err != nil {
			return err
		}
		var test []sample
		for _, s := range ss {
			if heldOut(s.id) {
				test = append(test, s)
			}
		}
		ss = test // a trained model is only judged on stones it never saw
	}
	fmt.Print(report(m, ss))
	return nil
}

// splitList: "a, b" -> ["a" "b"]; never nil, so it binds as an empty array.
func splitList(s string) []string {
	out := []string{}
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f != "" {
			out = append(out, f)
		}
	}
	return out
}
