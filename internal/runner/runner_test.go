package runner

import "testing"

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

func TestSpinTurned(t *testing.T) {
	got := SpinTurned("https://h/tok/250.jpg")
	want := []string{"https://h/tok/230.jpg", "https://h/tok/240.jpg", "https://h/tok/4.jpg", "https://h/tok/14.jpg"}
	if len(got) != len(want) {
		t.Fatalf("turned = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("turned = %v", got)
		}
	}
	if SpinTurned("https://h/photo-uuid.jpg") != nil {
		t.Fatal("an ordinary still has no turned frames")
	}
}
