package bowtie

import (
	"math"
	"math/rand"
	"testing"
)

// The backward pass must agree with finite differences at the input.
func TestBackTo(t *testing.T) {
	n := DefaultNet()
	if n == nil || !n.WantsCrop() {
		t.Skip("no crop network")
	}
	m := &n.members[0]
	r := rand.New(rand.NewSource(1))
	in := make([]float32, 3*CropW*CropH)
	for i := range in {
		in[i] = float32(r.NormFloat64())
	}
	g, _ := m.backTo(in, CropW, CropH, -1)
	var worst, scale float64
	for trial := 0; trial < 40; trial++ {
		k := r.Intn(len(in))
		const e = 1e-2
		old := in[k]
		in[k] = old + e
		up := m.forward(in, CropW, CropH)[0]
		in[k] = old - e
		dn := m.forward(in, CropW, CropH)[0]
		in[k] = old
		fd := float64(up-dn) / (2 * e)
		worst = math.Max(worst, math.Abs(fd-float64(g[k])))
		scale = math.Max(scale, math.Abs(fd))
	}
	if worst > 0.1*scale+1e-4 {
		t.Fatalf("gradient off by %g (largest gradient %g)", worst, scale)
	}
	t.Logf("worst %g of %g", worst, scale)
}
