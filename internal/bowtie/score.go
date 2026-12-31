package bowtie

import (
	"fmt"
	"image"
	"math"
	"sort"

	"github.com/Calavera-New-York/bowtie-vision/internal/vision"
)

// Version names the measurement code. Bump it when measure.go or vision.go
// change in a way that moves scores; stored scores carry it so a rerun knows
// what is stale.
const Version = "cv1"

var Grades = [4]string{"none", "slight", "moderate", "severe"}

// Default grade boundaries on the uncalibrated 0..100 score.
var rawCuts = [3]float64{18, 43, 77}

// ReviewBelow: results under this confidence are marked for review instead of
// being trusted. Raise it for more accuracy and less coverage.
const ReviewBelow = 0.6

// Meta is what the catalogue knows about the stone. Zero means unknown.
type Meta struct {
	Ratio    float64 // length / width from the certificate
	DepthPct float64
	TablePct float64
}

// View is one photo (the still, or a spin frame) measured.
type View struct {
	F        Features
	Aspect   float64
	Solidity float64
	AreaFrac float64
	BGSpread float64
	LengthPx float64
	Cropped  bool
	Oriented bool

	// Set when a trained network graded this view.
	Net      bool
	Grade    float64 // 0..3 on the graders' scale
	Gradable float64 // probability the view can be graded at all
	Attrs    Verdict // span, darkness, thickness when the network reports them
}

// activeNet grades every view when set; without it the hand-built measure is
// used. It starts as the network compiled into the binary.
var activeNet = DefaultNet()

// ModelName is what a result scored now will carry in its model field; the
// runner uses it to tell which stored scores are stale.
func ModelName(m *Model) string {
	switch {
	case activeNet != nil:
		return Version + "+" + activeNet.ID
	case m != nil:
		return Version + "+" + m.ID
	}
	return Version
}

// UseNet replaces the network (nil switches back to the hand-built measure).
func UseNet(n *Net) { activeNet = n }

// AnalyseView decodes, locates and measures one photo.
func AnalyseView(b []byte) (View, error) {
	if activeNet != nil && activeNet.WantsCrop() {
		v, _, _, err := AnalyseCrop(b)
		return v, err
	}
	img, err := vision.Decode(b)
	if err != nil {
		return View{}, err
	}
	return analyse(img)
}

func analyse(img *vision.Image) (View, error) {
	v, _, err := analyseCanon(img)
	return v, err
}

// AnalyseDebug is AnalyseView that also hands back the working copy and the
// pose-normalised grid, for contact sheets.
func AnalyseDebug(b []byte) (View, *vision.Image, *vision.Canon, error) {
	img, err := vision.Decode(b)
	if err != nil {
		return View{}, nil, nil, err
	}
	if activeNet != nil && activeNet.WantsCrop() {
		v, c, _, err := AnalyseCrop(b)
		return v, img, c, err
	}
	v, c, err := analyseCanon(img)
	return v, img, c, err
}

func analyseCanon(img *vision.Image) (View, *vision.Canon, error) {
	st, err := vision.Locate(img)
	if err != nil {
		return View{}, nil, err
	}
	c := st.Canonical()
	f, ok := Measure(c)
	if !ok {
		return View{}, c, vision.ErrNoStone
	}
	v := View{F: f, Aspect: st.Aspect, Solidity: st.Solidity, AreaFrac: st.AreaFrac,
		BGSpread: st.BGSpread, LengthPx: st.LengthPx, Cropped: st.TouchesBorder,
		Oriented: st.AxisFromMoment}
	if activeNet != nil && !activeNet.WantsCrop() {
		v.Net = true
		v.Attrs = activeNet.Grade(c)
		v.Grade, v.Gradable = v.Attrs.Grade, v.Attrs.Gradable
	}
	return v, c, nil
}

// Result is the stone's verdict.
type Result struct {
	Score      float64            `json:"score"`      // 0..100
	Grade      string             `json:"grade"`      // none | slight | moderate | severe
	Confidence float64            `json:"confidence"` // 0..1
	Status     string             `json:"status"`     // ok | review
	Reason     string             `json:"reason,omitempty"`
	Views      int                `json:"views"` // face-up views that agreed and were used
	Model      string             `json:"model"`
	Features   map[string]float64 `json:"features"`
	Spin       *Spin              `json:"spin,omitempty"` // the stone as it turns, when its 360 frames were read
}

// FeatureNames is the calibration model's input, in order.
var FeatureNames = []string{
	"raw", "zone", "contrast", "dark_w", "dark_r", "extent", "symmetry", "dip", "dip_width",
	"raw_min", "raw_max", "persist", "views",
	"ratio", "depth_pct", "table_pct", "ratio_known", "depth_known", "table_known",
}

func mapName(k int) string { return fmt.Sprintf("m%d_%d", k/MapN, k%MapN) }

func init() {
	for k := 0; k < MapN*MapN; k++ {
		FeatureNames = append(FeatureNames, mapName(k))
	}
}

// Crop is the grader's second view of a stone: an upright, true-proportion,
// full-colour crop on a fixed canvas (CropW x CropH, RGB). The stone is CropH
// tall; narrower stones are centred with the photo's own surroundings, wider
// ones are centre-cropped.
const (
	CropW = 112
	CropH = 160
)

func cropOf(st *vision.Stone, full *image.RGBA) []uint8 {
	up := st.Upright(full, CropH)
	out := make([]uint8, CropW*CropH*3)
	uw := up.Rect.Dx()
	for y := 0; y < CropH; y++ {
		for x := 0; x < CropW; x++ {
			sx := x + (uw-CropW)/2
			if uw < CropW {
				sx = x - (CropW-uw)/2
			}
			sx = max(0, min(uw-1, sx)) // narrower than the canvas: repeat the edge column
			p := up.Pix[y*up.Stride+sx*4:]
			o := out[(y*CropW+x)*3:]
			o[0], o[1], o[2] = p[0], p[1], p[2]
		}
	}
	return out
}

// AnalyseCrop is AnalyseDebug plus the colour crop, for exporting training data.
func AnalyseCrop(b []byte) (View, *vision.Canon, []uint8, error) {
	img, full, err := vision.DecodeFull(b)
	if err != nil {
		return View{}, nil, nil, err
	}
	st, err := vision.Locate(img)
	if err != nil {
		return View{}, nil, nil, err
	}
	v, c, err := analyseCanon(img)
	if err != nil {
		return View{}, nil, nil, err
	}
	crop := cropOf(st, full)
	if activeNet != nil && activeNet.WantsCrop() {
		v.Net = true
		v.Attrs = activeNet.GradeCrop(crop)
		v.Grade, v.Gradable = v.Attrs.Grade, v.Attrs.Gradable
	}
	return v, c, crop, nil
}

// HeatOverlay grades a photo and paints where the grade came from over the
// stone's upright crop (scale times the crop's size).
func HeatOverlay(b []byte, scale int) (View, *image.RGBA, error) {
	v, _, crop, err := AnalyseCrop(b)
	if err != nil {
		return v, nil, err
	}
	if activeNet == nil {
		return v, nil, fmt.Errorf("heat maps need the network grader")
	}
	ht, err := activeNet.HeatCrop(crop)
	if err != nil {
		return v, nil, err
	}
	return v, ht.Overlay(crop, v.Grade, scale), nil
}

// Upright locates the stone in a photo and returns its measurement together
// with a full-resolution upright crop for a person to grade.
func Upright(b []byte, length int) (View, *image.RGBA, error) {
	img, full, err := vision.DecodeFull(b)
	if err != nil {
		return View{}, nil, err
	}
	st, err := vision.Locate(img)
	if err != nil {
		return View{}, nil, err
	}
	v, _, err := analyseCanon(img)
	if err != nil {
		return View{}, nil, err
	}
	return v, st.Upright(full, length), nil
}

// Combine merges the still and any spin frames into one result. views[0] is
// the still when there is one. A bow-tie that is really there survives a few
// degrees of tilt; a reflection does not, so the median across face-up views
// is the measurement and the spread feeds confidence.
func Combine(views []View, meta Meta, m *Model) Result {
	res := Result{Model: ModelName(m), Status: "review", Grade: Grades[0], Features: map[string]float64{}}
	if len(views) == 0 {
		res.Reason = "no_usable_view"
		return res
	}
	// Keep only views that show the stone face-up: their outline must match the
	// certificate's length-to-width ratio (or, without one, the first view).
	ref := meta.Ratio
	if ref < 1 {
		ref = views[0].Aspect
	}
	// The network was trained on views up to a third off the certificate's
	// proportions (stones shot at an angle) and says itself when a view is
	// unusable; the hand-built measure needs a much straighter view.
	tol, net := 0.12, views[0].Net
	if net {
		tol = 0.35
	}
	var use []View
	for _, v := range views {
		if math.Abs(v.Aspect/ref-1) <= tol {
			use = append(use, v)
		}
	}
	if net {
		// Prefer the views the network considers gradable.
		var ok []View
		for _, v := range use {
			if v.Gradable >= 0.5 {
				ok = append(ok, v)
			}
		}
		if len(ok) > 0 {
			use = ok
		}
		// A sweep of the 360 yields many passable frames; the ones whose
		// outline is closest to the certificate's proportions are the most
		// face-up, so grade on the best five.
		if len(use) > 5 {
			sort.SliceStable(use, func(i, j int) bool {
				return math.Abs(use[i].Aspect/ref-1) < math.Abs(use[j].Aspect/ref-1)
			})
			use = use[:5]
		}
	}
	if len(use) == 0 {
		res.Reason = "outline_does_not_match_ratio"
		return res
	}
	res.Views = len(use)

	med := func(get func(View) float64) float64 {
		v := make([]float64, len(use))
		for i, u := range use {
			v[i] = get(u)
		}
		sort.Float64s(v)
		if n := len(v); n%2 == 1 {
			return v[n/2]
		} else {
			return (v[n/2-1] + v[n/2]) / 2
		}
	}
	raw := med(func(v View) float64 { return v.F.Raw })
	lo, hi, persist := math.Inf(1), math.Inf(-1), 0.0
	quality, cause := 1.0, ""
	for _, v := range use {
		lo, hi = math.Min(lo, v.F.Raw), math.Max(hi, v.F.Raw)
		if v.F.Raw >= rawCuts[1] {
			persist++
		}
		if q, why := viewQuality(v); q < quality {
			quality, cause = q, why
		}
	}
	persist /= float64(len(use))

	ft := map[string]float64{
		"raw":       raw,
		"zone":      med(func(v View) float64 { return v.F.Zone }),
		"contrast":  med(func(v View) float64 { return v.F.Contrast }),
		"dark_w":    med(func(v View) float64 { return v.F.DarkW }),
		"dark_r":    med(func(v View) float64 { return v.F.DarkR }),
		"extent":    med(func(v View) float64 { return v.F.Extent }),
		"symmetry":  med(func(v View) float64 { return v.F.Symmetry }),
		"dip":       med(func(v View) float64 { return v.F.Dip }),
		"dip_width": med(func(v View) float64 { return v.F.DipWidth }),
		"raw_min":   lo, "raw_max": hi, "persist": persist, "views": float64(len(use)),
		"ratio": meta.Ratio, "depth_pct": meta.DepthPct, "table_pct": meta.TablePct,
		"ratio_known": b2f(meta.Ratio > 0), "depth_known": b2f(meta.DepthPct > 0), "table_known": b2f(meta.TablePct > 0),
	}
	for k := 0; k < MapN*MapN; k++ {
		k := k
		ft[mapName(k)] = med(func(v View) float64 { return v.F.Map[k] })
	}
	res.Features = ft

	var gi int
	var certainty float64
	if net {
		return combineNet(res, use, med)
	}
	if m != nil {
		p := m.Predict(ft)
		for k, pk := range p {
			res.Score += pk * float64(k) / 3 * 100
			if pk > p[gi] {
				gi = k
			}
		}
		certainty = p[gi]
	} else {
		res.Score = raw
		for gi < 3 && raw >= rawCuts[gi] {
			gi++
		}
		// Certainty from the distance to the nearest grade boundary and from
		// how much the views disagree.
		margin := math.Inf(1)
		for _, c := range rawCuts {
			margin = math.Min(margin, math.Abs(raw-c))
		}
		certainty = 0.55 + 0.45*math.Min(1, margin/8)
		if len(use) > 1 && hi-lo > 15 {
			certainty *= math.Max(0.6, 1-(hi-lo-15)/60)
		}
	}
	res.Grade = Grades[gi]
	res.Confidence = math.Round(certainty*quality*1000) / 1000
	res.Score = math.Round(res.Score*10) / 10
	if res.Confidence >= ReviewBelow {
		res.Status = "ok"
	} else if quality < 0.75 {
		res.Reason = cause
	} else {
		res.Reason = "borderline"
	}
	return res
}

// CombineSpin grades a stone from 360 frames when its still could not be
// graded. Only frames whose outline is close to the certificate's proportions
// count; of those, the three the network is surest are gradable decide, and
// they must roughly agree. A bow-tie genuinely changes with viewing angle, so a
// grade taken from other frames is a weaker statement than one from the
// supplier's still: on 160 graded stones it matched the still-based grade about
// half the time and was within one grade about nine times in ten. The result
// says so (reason "from_360") and carries reduced confidence.
func CombineSpin(views []View, meta Meta) Result {
	res := Result{Model: ModelName(nil), Status: "review", Grade: Grades[0], Reason: "not_gradable", Features: map[string]float64{}}
	if activeNet == nil || meta.Ratio < 1 {
		return res
	}
	var ok []View
	for _, v := range views {
		if math.Abs(v.Aspect/meta.Ratio-1) <= 0.2 && v.Gradable >= 0.8 {
			ok = append(ok, v)
		}
	}
	if len(ok) < 2 {
		return res
	}
	sort.SliceStable(ok, func(i, j int) bool { return ok[i].Gradable > ok[j].Gradable })
	if len(ok) > 3 {
		ok = ok[:3]
	}
	lo, hi := 3.0, 0.0
	for _, v := range ok {
		lo, hi = math.Min(lo, v.Grade), math.Max(hi, v.Grade)
	}
	if hi-lo > 1 {
		res.Reason = "360_frames_disagree"
		return res
	}
	med := func(get func(View) float64) float64 {
		x := make([]float64, len(ok))
		for i, v := range ok {
			x[i] = get(v)
		}
		sort.Float64s(x)
		if n := len(x); n%2 == 1 {
			return x[n/2]
		} else {
			return (x[n/2-1] + x[n/2]) / 2
		}
	}
	res = combineNet(res, ok, med)
	res.Views = len(ok)
	res.Reason = "from_360"
	res.Confidence = math.Round(res.Confidence*0.7*1000) / 1000
	res.Features["from_360"] = 1
	return res
}

// netCuts are the boundaries between grades on the network's 0..3 value. They
// were chosen on 5,451 held-out stones to agree best with the consensus of the
// graders while keeping the four grades balanced: plain rounding (0.5, 1.5,
// 2.5) finds only 43% of the stones the graders agreed were severe; these find
// 60% of them and 72% of the moderate ones.
var netCuts = [3]float64{0.5, 1.4, 2.3}

// combineNet turns the network's per-view outputs into the verdict. The
// confidence curve is measured, not assumed: on the held-out stones the grade
// matched the graders' consensus 55% of the time when the value sat on a
// boundary and 92% when it sat well inside a grade, and was within one grade
// 99.9% of the time throughout.
func combineNet(res Result, use []View, med func(func(View) float64) float64) Result {
	v := math.Max(0, math.Min(3, med(func(u View) float64 { return u.Grade })))
	gradable := med(func(u View) float64 { return u.Gradable })
	gi, d := 0, math.Inf(1)
	for _, c := range netCuts {
		if v >= c {
			gi++
		}
		d = math.Min(d, math.Abs(v-c))
	}
	res.Score = math.Round(v/3*1000) / 10
	res.Grade = Grades[gi]
	res.Confidence = math.Round(math.Min(0.92, 0.52+0.95*d)*1000) / 1000
	res.Features["grade_value"], res.Features["gradable"] = v, gradable
	if use[0].Attrs.HasAttrs {
		r1 := func(x float64) float64 { return math.Round(x*100) / 100 }
		res.Features["span"] = r1(med(func(u View) float64 { return u.Attrs.Span }))
		res.Features["darkness"] = r1(med(func(u View) float64 { return u.Attrs.Darkness }))
		res.Features["thickness"] = r1(med(func(u View) float64 { return u.Attrs.Thickness }))
	}
	if gradable < 0.5 {
		res.Status, res.Reason = "review", "not_gradable"
		res.Confidence = math.Round(res.Confidence*gradable*1000) / 1000
		return res
	}
	res.Status = "ok"
	return res
}

// viewQuality discounts photos the measurement should not be trusted on, and
// names the worst problem.
func viewQuality(v View) (float64, string) {
	q, worst, cause := 1.0, 1.0, ""
	hit := func(f float64, why string) {
		q *= f
		if f < worst {
			worst, cause = f, why
		}
	}
	if v.Solidity < 0.88 { // holder, tweezers or clutter fused to the outline
		hit(math.Max(0.4, 1-(0.88-v.Solidity)*5), "cluttered_outline")
	}
	if v.BGSpread > 12 { // gradient or scene backdrop
		hit(math.Max(0.5, 1-(v.BGSpread-12)/40), "uneven_backdrop")
	}
	if v.LengthPx < 70 {
		hit(0.6, "stone_too_small")
	}
	if v.Cropped {
		hit(0.6, "stone_cropped")
	}
	if !v.Oriented {
		hit(0.8, "outline_too_round")
	}
	if v.F.Raw >= rawCuts[0] && v.F.Symmetry < 0.5 { // one-sided: inclusion or reflection, not a bow-tie
		hit(0.7, "one_sided_darkness")
	}
	return q, cause
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// NormalizeLabel maps a supplier or reviewer's wording to a grade index.
func NormalizeLabel(s string) (int, bool) {
	t := make([]rune, 0, len(s))
	for _, r := range s {
		if r >= 'A' && r <= 'Z' {
			r += 'a' - 'A'
		}
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			t = append(t, r)
		}
	}
	switch string(t) {
	case "none", "no", "nil", "non", "n", "0", "absent", "nobowtie":
		return 0, true
	case "slight", "veryslight", "faint", "minor", "small", "light", "weak", "sl", "vsl", "1", "low", "mild":
		return 1, true
	case "moderate", "medium", "med", "m", "2", "noticeable":
		return 2, true
	case "severe", "strong", "heavy", "large", "high", "obvious", "dark", "3", "st", "hv", "verystrong":
		return 3, true
	}
	return 0, false
}

// Spin is the verdict on a stone as it turns: the same scale as the still's
// grade, but a bow-tie only counts for as much as it persists across the
// frames either side of face-up.
type Spin struct {
	Score       float64 `json:"score"`       // 0..100
	Grade       string  `json:"grade"`       // none | slight | moderate | severe
	Persistence float64 `json:"persistence"` // 0 = never there, 3 = there in every frame at full strength
	Frames      int     `json:"frames"`      // frames used, the still included
}

// MinSpinFrames is the fewest frames (the still included) a spin verdict is
// given from; the graders it was learned from always saw at least this many.
const MinSpinFrames = 4

// GradeSpin grades a stone from its still and the 360 frames either side of
// it. A turned frame is used only if the stone is whole in it and its outline
// still resembles the still's; ok is false when too few frames survive, the
// network has no per-stone head, or it judges the strip ungradable.
func GradeSpin(still []byte, turned [][]byte) (Spin, bool) {
	if activeNet == nil || !activeNet.WantsCrop() || !activeNet.HasStrip() {
		return Spin{}, false
	}
	v0, _, c0, err := AnalyseCrop(still)
	if err != nil {
		return Spin{}, false
	}
	crops := [][]uint8{c0}
	for _, b := range turned {
		v, _, c, err := AnalyseCrop(b)
		if err != nil || v.Cropped || math.Abs(v.Aspect/v0.Aspect-1) > 0.3 {
			continue
		}
		crops = append(crops, c)
	}
	if len(crops) < MinSpinFrames {
		return Spin{}, false
	}
	sv := activeNet.GradeStrip(crops)
	if sv.Gradable < 0.5 {
		return Spin{}, false
	}
	val := math.Max(0, math.Min(3, sv.Grade))
	g := 0
	for g < 3 && val >= spinCuts[g] {
		g++
	}
	return Spin{Score: math.Round(val/3*1000) / 10, Grade: Grades[g], Persistence: math.Round(sv.Persistence*100) / 100, Frames: len(crops)}, true
}

// spinCuts are the grade boundaries on the spin head's value, chosen the same
// way as netCuts on 1,787 held-out stones graded from their strips.
var spinCuts = [3]float64{0.5, 1.4, 2.3}
