package bowtie

import (
	"bytes"
	"image"
	"image/png"
	"math"
	"os"
	"testing"
)

// The synthetic-stone tests exercise the hand-built measure; the network is
// tested here and switched off for the rest.
func TestMain(m *testing.M) {
	testNet = activeNet
	UseNet(nil)
	os.Exit(m.Run())
}

var testNet *Net

func pngOf(t testing.TB, img image.Image) []byte {
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// The network must give the same answer twice, and (near enough) the same
// answer for a photo turned upside down: pose normalisation and the mirror
// averaging together remove orientation.
func TestNetDeterministicAndOrientationFree(t *testing.T) {
	if testNet == nil {
		t.Skip("no network compiled in")
	}
	UseNet(testNet)
	defer UseNet(nil)
	img := render(spec{"oval", 1.5, 0.5, 0, gray, 600, 4})
	a, err := AnalyseView(pngOf(t, img))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := AnalyseView(pngOf(t, img))
	if !a.Net || a.Grade != b.Grade || a.Gradable != b.Gradable {
		t.Fatalf("two runs differ: %v/%v vs %v/%v", a.Grade, a.Gradable, b.Grade, b.Gradable)
	}
	flipped := image.NewRGBA(img.Bounds())
	n := img.Bounds().Dx()
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			flipped.Set(x, y, img.At(n-1-x, n-1-y))
		}
	}
	c, err := AnalyseView(pngOf(t, flipped))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(c.Grade-a.Grade) > 0.15 {
		t.Fatalf("upside-down photo graded %.3f, original %.3f", c.Grade, a.Grade)
	}
}

func BenchmarkNet(b *testing.B) {
	if testNet == nil {
		b.Skip("no network compiled in")
	}
	UseNet(testNet)
	defer UseNet(nil)
	data := pngOf(b, render(spec{"oval", 1.5, 0.5, 0, gray, 600, 4}))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := AnalyseView(data); err != nil {
			b.Fatal(err)
		}
	}
}
