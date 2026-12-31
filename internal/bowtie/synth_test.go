package bowtie

import (
	"image"
	"image/color"
	"math"
	"math/rand"
	"testing"

	"github.com/Calavera-New-York/bowtie-vision/internal/vision"
)

// render draws a faceted elongated stone with a bow-tie of the given strength
// (0 = none, 1 = black). It is a stand-in for a supplier photo: it checks that
// the pipeline is invariant and monotone, not that it is accurate on real
// stones — only labelled real photos can show that.
type spec struct {
	shape    string  // oval | pear | marquise
	ratio    float64 // length / width
	strength float64
	angle    float64 // degrees
	bg       color.RGBA
	size     int
	seed     int64
}

func render(s spec) *image.RGBA {
	rng := rand.New(rand.NewSource(s.seed))
	n := s.size
	img := image.NewRGBA(image.Rect(0, 0, n, n))
	// Facet mosaic: random brightness per cell of a jittered polar grid.
	const rings, spokes = 7, 28
	var facet [rings][spokes]float64
	for i := range facet {
		for j := range facet[i] {
			facet[i][j] = 175 + 75*rng.Float64() // lit facets are brighter than the backdrop, as in the studio shots
			if rng.Float64() < 0.08 {
				facet[i][j] = 120 + 40*rng.Float64() // ordinary shaded facets: mild, as under studio light
			}
		}
	}
	halfL := 0.36 * float64(n)
	halfW := halfL / s.ratio
	sin, cos := math.Sincos(s.angle * math.Pi / 180)
	for py := 0; py < n; py++ {
		for px := 0; px < n; px++ {
			dx, dy := float64(px)-float64(n)/2, float64(py)-float64(n)/2+0.04*float64(n)
			u := (dx*cos + dy*sin) / halfW  // across
			v := (-dx*sin + dy*cos) / halfL // along
			var inside bool
			w := 1.0 // local half-width
			switch s.shape {
			case "pear":
				if v > 0 {
					w = math.Sqrt(math.Max(0, 1-v*v))
				} else {
					w = math.Max(0, 1+v) * math.Sqrt(math.Max(0, 1-v*v*0.35))
				}
				inside = math.Abs(v) <= 1 && math.Abs(u) <= w
			case "marquise":
				w = math.Max(0, 1-v*v)
				inside = math.Abs(v) <= 1 && math.Abs(u) <= w
			default:
				inside = u*u+v*v <= 1
				w = math.Sqrt(math.Max(0, 1-v*v))
			}
			if !inside {
				img.SetRGBA(px, py, s.bg)
				continue
			}
			r := math.Min(0.999, math.Hypot(u, v))
			th := (math.Atan2(v, u) + math.Pi) / (2 * math.Pi)
			l := facet[int(r*rings)][int(th*spokes)%spokes]
			if math.Abs(u) > 0.9*w || math.Abs(v) > 0.96 {
				l *= 0.45 // girdle: the dark rim that outlines every stone
			}
			// Bow-tie: wedge across the width through the centre.
			xr := math.Abs(u) / math.Max(w, 1e-6)
			edge := 0.05 + 0.26*xr
			if d := math.Abs(v); d < edge+0.03 {
				k := s.strength * math.Min(1, (edge+0.03-d)/0.03)
				l *= 1 - 0.75*k
			}
			c := uint8(math.Max(0, math.Min(255, l)))
			img.SetRGBA(px, py, color.RGBA{c, c, uint8(math.Min(255, float64(c)+6)), 255})
		}
	}
	return img
}

func score(t *testing.T, s spec) (View, Result) {
	t.Helper()
	v, err := analyse(vision.FromImage(render(s)))
	if err != nil {
		t.Fatalf("%+v: %v", s, err)
	}
	return v, Combine([]View{v}, Meta{Ratio: s.ratio}, nil)
}

var gray = color.RGBA{168, 170, 193, 255} // the catalogue's usual backdrop

func TestMonotoneInStrength(t *testing.T) {
	for _, shape := range []string{"oval", "pear", "marquise"} {
		prev := -1.0
		for _, st := range []float64{0, 0.25, 0.5, 0.75, 1} {
			var sum float64
			for seed := int64(1); seed <= 8; seed++ {
				_, r := score(t, spec{shape, 1.5, st, 0, gray, 600, seed})
				sum += r.Score
			}
			avg := sum / 8
			t.Logf("%-8s strength %.2f -> score %.1f", shape, st, avg)
			if avg <= prev && prev < 99.9 {
				t.Errorf("%s: score not increasing at strength %.2f (%.1f <= %.1f)", shape, st, avg, prev)
			}
			prev = avg
		}
	}
}

func TestExtremes(t *testing.T) {
	flagged := 0
	for seed := int64(1); seed <= 20; seed++ {
		// Random facets occasionally line up into a faint wedge; that may read
		// as slight, never as more.
		if _, r := score(t, spec{"oval", 1.45, 0, 0, gray, 600, seed}); r.Grade != "none" {
			flagged++
			if r.Grade != "slight" || flagged > 1 {
				t.Errorf("seed %d: clean stone graded %s (%.1f)", seed, r.Grade, r.Score)
			}
		}
		if _, r := score(t, spec{"oval", 1.45, 1, 0, gray, 600, seed}); r.Grade != "severe" {
			t.Errorf("seed %d: black bow-tie graded %s (%.1f)", seed, r.Grade, r.Score)
		}
	}
}

// The same stone must score the same whatever the rotation, backdrop or size.
func TestInvariance(t *testing.T) {
	base := spec{"oval", 1.5, 0.6, 0, gray, 600, 3}
	_, ref := score(t, base)
	cases := map[string]spec{}
	for _, a := range []float64{17, 45, 90, 133} {
		s := base
		s.angle = a
		cases["rot"+string(rune('0'+int(a)/45))+"_"+itoa(int(a))] = s
	}
	for name, bg := range map[string]color.RGBA{"white": {250, 250, 250, 255}, "black": {4, 4, 4, 255}, "bluegray": {110, 125, 150, 255}} {
		s := base
		s.bg = bg
		cases["bg_"+name] = s
	}
	for _, n := range []int{300, 1000, 1600} {
		s := base
		s.size = n
		cases["size_"+itoa(n)] = s
	}
	for name, s := range cases {
		_, r := score(t, s)
		t.Logf("%-12s score %.1f (ref %.1f)", name, r.Score, ref.Score)
		if math.Abs(r.Score-ref.Score) > 8 {
			t.Errorf("%s: score %.1f drifted from %.1f", name, r.Score, ref.Score)
		}
	}
}

func TestDeterministic(t *testing.T) {
	s := spec{"pear", 1.6, 0.4, 30, gray, 800, 9}
	_, a := score(t, s)
	_, b := score(t, s)
	if a.Score != b.Score || a.Confidence != b.Confidence {
		t.Fatalf("two runs differ: %v vs %v", a, b)
	}
}

// A spin frame that is not face-up has the wrong outline and must be dropped.
func TestOffAxisFramesDropped(t *testing.T) {
	face, _ := score(t, spec{"oval", 1.5, 0.7, 0, gray, 600, 2})
	side, _ := score(t, spec{"oval", 2.4, 0, 0, gray, 600, 2})
	r := Combine([]View{face, side}, Meta{Ratio: 1.5}, nil)
	if r.Views != 1 {
		t.Fatalf("used %d views, want 1", r.Views)
	}
}

func TestTrainRecoversGrades(t *testing.T) {
	var X [][]float64
	var y []int
	var fts []map[string]float64
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 240; i++ {
		g := i % 4
		st := []float64{0, 0.3, 0.6, 0.95}[g] + 0.08*(rng.Float64()-0.5)
		_, r := score(t, spec{[]string{"oval", "pear", "marquise"}[i%3], 1.3 + 0.5*rng.Float64(), math.Max(0, st), 360 * rng.Float64(), gray, 500, int64(i)})
		if r.Views == 0 {
			continue // outline did not match the ratio: the abstain path, not a grade
		}
		x := make([]float64, len(FeatureNames))
		for j, n := range FeatureNames {
			x[j] = r.Features[n]
		}
		X, y, fts = append(X, x), append(y, g), append(fts, r.Features)
	}
	cut := len(X) * 3 / 4
	m := Train(X[:cut], y[:cut], FeatureNames)
	var pred []int
	var conf []float64
	for _, ft := range fts[cut:] {
		p := m.Predict(ft)
		k := 0
		for j := range p {
			if p[j] > p[k] {
				k = j
			}
		}
		pred, conf = append(pred, k), append(conf, p[k])
	}
	if len(X) < 220 {
		t.Errorf("only %d of 240 synthetic stones were measurable", len(X))
	}
	rep := Evaluate(pred, y[cut:], conf)
	t.Log("\n" + rep.String())
	if rep.Exact < 0.9 {
		t.Errorf("held-out exact agreement %.2f on synthetic stones", rep.Exact)
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for ; n > 0; n /= 10 {
		b = append([]byte{byte('0' + n%10)}, b...)
	}
	return string(b)
}

func BenchmarkAnalyse(b *testing.B) {
	img := vision.FromImage(render(spec{"oval", 1.5, 0.5, 20, gray, 1000, 1}))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := analyse(img); err != nil {
			b.Fatal(err)
		}
	}
}
