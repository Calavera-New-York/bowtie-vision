package bowtie

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Model is an ordinal logistic calibration over FeatureNames: one weight per
// feature and three ordered thresholds. Small enough to read, and a pure
// function of its inputs, so the same stone always gets the same grade.
type Model struct {
	ID       string    `json:"id"`
	Features []string  `json:"features"`
	Mean     []float64 `json:"mean"`
	Std      []float64 `json:"std"`
	Weights  []float64 `json:"weights"`
	Cuts     []float64 `json:"cuts"`
	TrainedN int       `json:"trained_on"`
}

func LoadModel(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Model
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if len(m.Weights) != len(m.Features) || len(m.Cuts) != 3 {
		return nil, fmt.Errorf("%s: malformed model", path)
	}
	return &m, nil
}

func (m *Model) Save(path string) error {
	b, _ := json.MarshalIndent(m, "", "  ")
	return os.WriteFile(path, b, 0o644)
}

func (m *Model) z(x []float64) float64 {
	var z float64
	for i, w := range m.Weights {
		z += w * (x[i] - m.Mean[i]) / m.Std[i]
	}
	return z
}

// Predict returns the probability of each of the four grades.
func (m *Model) Predict(ft map[string]float64) [4]float64 {
	x := make([]float64, len(m.Features))
	for i, n := range m.Features {
		x[i] = ft[n]
	}
	return probs(m.z(x), m.Cuts)
}

func probs(z float64, cuts []float64) [4]float64 {
	var p [4]float64
	prev := 0.0
	for k := 0; k < 4; k++ {
		c := 1.0
		if k < 3 {
			c = sigmoid(cuts[k] - z)
		}
		p[k] = math.Max(c-prev, 1e-9)
		prev = c
	}
	return p
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// Train fits the model by full-batch gradient descent. Classes are weighted
// by inverse square-root frequency so a catalogue that is mostly "none" does
// not teach the model to answer "none".
func Train(X [][]float64, y []int, names []string) *Model {
	n, d := len(X), len(names)
	m := &Model{Features: names, Mean: make([]float64, d), Std: make([]float64, d),
		Weights: make([]float64, d), Cuts: []float64{-1, 0, 1}, TrainedN: n}
	for j := 0; j < d; j++ {
		for i := range X {
			m.Mean[j] += X[i][j]
		}
		m.Mean[j] /= float64(n)
		for i := range X {
			m.Std[j] += (X[i][j] - m.Mean[j]) * (X[i][j] - m.Mean[j])
		}
		m.Std[j] = math.Sqrt(m.Std[j]/float64(n)) + 1e-6
	}
	var cnt [4]float64
	for _, c := range y {
		cnt[c]++
	}
	var cw [4]float64
	var wsum float64
	for k := range cw {
		if cnt[k] > 0 {
			cw[k] = 1 / math.Sqrt(cnt[k])
			wsum += cw[k] * cnt[k]
		}
	}
	Z := make([][]float64, n)
	for i := range X {
		Z[i] = make([]float64, d)
		for j := 0; j < d; j++ {
			Z[i][j] = (X[i][j] - m.Mean[j]) / m.Std[j]
		}
	}
	const iters, lr, l2 = 1500, 0.3, 1e-3
	gw := make([]float64, d)
	for it := 0; it < iters; it++ {
		for j := range gw {
			gw[j] = l2 * m.Weights[j]
		}
		var gc [3]float64
		for i := range Z {
			var z float64
			for j, w := range m.Weights {
				z += w * Z[i][j]
			}
			k := y[i]
			var cK, cP float64 = 1, 0
			if k < 3 {
				cK = sigmoid(m.Cuts[k] - z)
			}
			if k > 0 {
				cP = sigmoid(m.Cuts[k-1] - z)
			}
			p := math.Max(cK-cP, 1e-9)
			gK, gP := cK*(1-cK), cP*(1-cP)
			s := cw[k] / wsum
			dz := s * (gK - gP) / p
			for j := range gw {
				gw[j] += dz * Z[i][j]
			}
			if k < 3 {
				gc[k] -= s * gK / p
			}
			if k > 0 {
				gc[k-1] += s * gP / p
			}
		}
		for j := range gw {
			m.Weights[j] -= lr * gw[j]
		}
		for k := range gc {
			m.Cuts[k] -= lr * gc[k]
		}
		for k := 1; k < 3; k++ { // keep thresholds ordered
			if m.Cuts[k] < m.Cuts[k-1]+1e-3 {
				m.Cuts[k] = m.Cuts[k-1] + 1e-3
			}
		}
	}
	b, _ := json.Marshal([]any{m.Features, m.Mean, m.Std, m.Weights, m.Cuts})
	h := sha256.Sum256(b)
	m.ID = "cal-" + hex.EncodeToString(h[:4])
	return m
}

// Report is agreement between predicted and labelled grades.
type Report struct {
	N        int
	Exact    float64 // same grade
	Within1  float64 // off by at most one grade
	Kappa    float64 // quadratic weighted kappa
	Confuse  [4][4]int
	Coverage []CoveragePoint
}

// CoveragePoint: if only results at or above MinConf are trusted, how many
// stones is that and how accurate are they.
type CoveragePoint struct {
	MinConf, Coverage, Exact, Within1 float64
}

func Evaluate(pred, truth []int, conf []float64) Report {
	r := Report{N: len(pred)}
	if r.N == 0 {
		return r
	}
	var ex, w1 float64
	var rowT, colT [4]float64
	for i := range pred {
		r.Confuse[truth[i]][pred[i]]++
		rowT[truth[i]]++
		colT[pred[i]]++
		if pred[i] == truth[i] {
			ex++
		}
		if d := pred[i] - truth[i]; d >= -1 && d <= 1 {
			w1++
		}
	}
	n := float64(r.N)
	r.Exact, r.Within1 = ex/n, w1/n
	var num, den float64
	for a := 0; a < 4; a++ {
		for b := 0; b < 4; b++ {
			w := float64((a-b)*(a-b)) / 9
			num += w * float64(r.Confuse[a][b])
			den += w * rowT[a] * colT[b] / n
		}
	}
	if den > 0 {
		r.Kappa = 1 - num/den
	}
	for _, t := range []float64{0, 0.5, 0.6, 0.7, 0.8, 0.9} {
		var k, e, w float64
		for i := range pred {
			if conf[i] < t {
				continue
			}
			k++
			if pred[i] == truth[i] {
				e++
			}
			if d := pred[i] - truth[i]; d >= -1 && d <= 1 {
				w++
			}
		}
		if k > 0 {
			r.Coverage = append(r.Coverage, CoveragePoint{t, k / n, e / k, w / k})
		}
	}
	return r
}

func (r Report) String() string {
	s := fmt.Sprintf("n=%d  exact=%.1f%%  within-one-grade=%.1f%%  weighted-kappa=%.3f\n\n", r.N, 100*r.Exact, 100*r.Within1, r.Kappa)
	s += fmt.Sprintf("%-18s %8s %8s %8s %8s\n", "labelled \\ scored", Grades[0], Grades[1], Grades[2], Grades[3])
	for a := 0; a < 4; a++ {
		s += fmt.Sprintf("%-18s %8d %8d %8d %8d\n", Grades[a], r.Confuse[a][0], r.Confuse[a][1], r.Confuse[a][2], r.Confuse[a][3])
	}
	s += "\nmin confidence   kept   exact   within-one\n"
	for _, c := range r.Coverage {
		s += fmt.Sprintf("%14.2f %5.1f%% %6.1f%% %11.1f%%\n", c.MinConf, 100*c.Coverage, 100*c.Exact, 100*c.Within1)
	}
	return s
}
