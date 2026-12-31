package bowtie

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestParity checks the Go network against the outputs PyTorch recorded when
// the model was trained. Set BOWTIE_PARITY to a directory holding model.json,
// model.json.check (from train_strip.py) and parity.bin (per stone: a frame
// count byte, then that many CropW x CropH RGB crops, the still first).
func TestParity(t *testing.T) {
	dir := os.Getenv("BOWTIE_PARITY")
	if dir == "" {
		t.Skip("BOWTIE_PARITY not set")
	}
	n, err := LoadNet(filepath.Join(dir, "model.json"))
	if err != nil {
		t.Fatal(err)
	}
	var check struct {
		Still [][]float64 `json:"still"`
		Strip [][]float64 `json:"strip"`
	}
	b, err := os.ReadFile(filepath.Join(dir, "model.json.check"))
	if err != nil || json.Unmarshal(b, &check) != nil {
		t.Fatal("cannot read the check file")
	}
	bin, err := os.ReadFile(filepath.Join(dir, "parity.bin"))
	if err != nil {
		t.Fatal(err)
	}
	const sz = CropW * CropH * 3
	var worst float64
	for k := range check.Still {
		nf := int(bin[0])
		crops := make([][]uint8, nf)
		for j := range crops {
			crops[j] = bin[1+j*sz : 1+(j+1)*sz]
		}
		bin = bin[1+nf*sz:]
		v := n.GradeCrop(crops[0])
		s := n.GradeStrip(crops)
		worst = math.Max(worst, math.Abs(v.Grade-check.Still[k][0]))
		worst = math.Max(worst, math.Abs(s.Grade-check.Strip[k][0]))
		worst = math.Max(worst, math.Abs(s.Persistence-math.Max(0, math.Min(3, check.Strip[k][1]))))
	}
	if worst > 1e-3 {
		t.Fatalf("Go and PyTorch differ by %g", worst)
	}
	t.Logf("%d stones, largest difference %g", len(check.Still), worst)
}
