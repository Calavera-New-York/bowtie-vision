package runner

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSpinBase(t *testing.T) {
	// base64("https://x.com/v?d=1"), and a token whose base64 contains a slash.
	const tok = "aHR0cHM6Ly94LmNvbS92P2Q9MQ=="
	const slashTok = "aHR0cHM6Ly94LmNvbS8/Pz8+" // base64("https://x.com/???>")
	SpinHost = "https://frames.example.com"
	const host = "https://frames.example.com/"
	cases := []struct{ in, want string }{
		{"https://viewer.example.com/spins/" + tok, host + tok + "/"},
		{"https://viewer.example.com/spins/" + slashTok + "?x=1", host + slashTok + "/"},
		{"https://cdn.example.com/" + slashTok + "/212.jpg?d_id=9", "https://cdn.example.com/" + slashTok + "/"},
		{"https://x.com/spins/ZD1IUzY0QS0xMDMtRA==", ""}, // decodes to "d=HS64A-103-D": junk
		{"https://photos.example.com/e187eaf9.jpg", ""},
		{"", ""},
	}
	for _, c := range cases {
		if got := spinBase(c.in); got != c.want {
			t.Errorf("spinBase(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestSpinNeighbours(t *testing.T) {
	got := SpinNeighbours("https://h/tok/part/3.jpg?d_id=1")
	if len(got) != 6 || got[0] != "https://h/tok/part/239.jpg?d_id=1" || got[5] != "https://h/tok/part/23.jpg?d_id=1" {
		t.Fatalf("neighbours = %v", got)
	}
	if SpinNeighbours("https://h/photo-uuid.jpg") != nil {
		t.Fatal("an ordinary still has no neighbours")
	}
}

// Too few frames is a measurement when they are missing for good, and no
// measurement when some only failed for now. Enough frames is a measurement
// either way.
func TestTiltRecordsOnlyFinishedMeasurements(t *testing.T) {
	stone := stonePNG(t)
	cases := []struct {
		name   string
		fail   int // how many of the six neighbours fail
		status int
		want   float64 // tilt_frames; -1 for nothing recorded
	}{
		{"all there", 0, 0, 6},
		{"all missing", 6, 404, 0},
		{"two left, rest missing", 4, 404, 2},
		{"all busy", 6, 429, -1},
		{"two left, rest down", 4, 503, -1},
		{"four left", 2, 503, 4},
	}
	for _, c := range cases {
		n := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if n++; n <= c.fail {
				w.WriteHeader(c.status)
				return
			}
			w.Write(stone)
		}))
		ft := NewScorer(nil, SpinNever).tilt(context.Background(), Stone{ImageURL: srv.URL + "/100.jpg", Ratio: 1.5}, 2)
		srv.Close()
		got := -1.0
		if ft != nil {
			got = ft["tilt_frames"]
		}
		if got != c.want {
			t.Errorf("%s: tilt_frames %v, want %v", c.name, got, c.want)
		}
	}
}
