package bowtie

import (
	"encoding/json"
	"os"
	"testing"
)

// testdata/grade_cuts.json is shared with train/test_policy.py, so the Python
// evaluation cannot drift from the grade the binary reports.
func TestNetCutsMatchSharedFixture(t *testing.T) {
	b, err := os.ReadFile("testdata/grade_cuts.json")
	if err != nil {
		t.Fatal(err)
	}
	var f struct {
		Cuts  [3]float64   `json:"cuts"`
		Cases [][2]float64 `json:"cases"` // network value, grade index
	}
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	if netCuts != f.Cuts {
		t.Fatalf("netCuts = %v, fixture %v: update the fixture and train/policy.py together", netCuts, f.Cuts)
	}
	for _, c := range f.Cases {
		view := View{Grade: c[0], Gradable: 1}
		res := combineNet(Result{Features: map[string]float64{}}, []View{view},
			func(get func(View) float64) float64 { return get(view) })
		if want := Grades[int(c[1])]; res.Grade != want {
			t.Errorf("value %v graded %s, want %s", c[0], res.Grade, want)
		}
	}
}
