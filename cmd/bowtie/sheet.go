package main

import (
	"image"
	"image/color"
	"image/png"
	"os"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
	"github.com/Calavera-New-York/bowtie-vision/internal/vision"
)

// A contact sheet: each tile is the photo as supplied beside the
// pose-normalised stone the measurement was taken on, with a tick where the
// bow-tie was looked for. Tiles are in the order given (callers sort by score).
type tile struct {
	img *vision.Image
	c   *vision.Canon
	y0  float64
}

const (
	thumb  = 100
	zoom   = 3
	tileW  = thumb + bowtie.W*zoom + 12
	tileH  = bowtie.H*zoom + 8
	perRow = 7
)

func writeSheet(path string, tiles []tile) error {
	rows := (len(tiles) + perRow - 1) / perRow
	out := image.NewRGBA(image.Rect(0, 0, perRow*tileW, rows*tileH))
	for i := range out.Pix {
		out.Pix[i] = 40
	}
	for n, t := range tiles {
		ox, oy := (n%perRow)*tileW+4, (n/perRow)*tileH+4
		if t.img != nil {
			s := float64(max(t.img.W, t.img.H)) / thumb
			for y := 0; y < thumb; y++ {
				for x := 0; x < thumb; x++ {
					sx, sy := int(float64(x)*s), int(float64(y)*s)
					if sx < t.img.W && sy < t.img.H {
						p := t.img.Pix[(sy*t.img.W+sx)*3:]
						out.SetRGBA(ox+x, oy+y, color.RGBA{p[0], p[1], p[2], 255})
					}
				}
			}
		}
		if t.c != nil {
			cx := ox + thumb + 4
			for y := 0; y < bowtie.H*zoom; y++ {
				for x := 0; x < bowtie.W*zoom; x++ {
					k := (y/zoom)*bowtie.W + x/zoom
					l := uint8(t.c.L[k])
					col := color.RGBA{l, l, l, 255}
					if !t.c.In[k] {
						col = color.RGBA{60, 20, 20, 255}
					}
					out.SetRGBA(cx+x, oy+y, col)
				}
			}
			ty := oy + int((t.y0+1)/2*bowtie.H*zoom)
			for x := 0; x < 4; x++ {
				out.SetRGBA(cx-4+x, ty, color.RGBA{255, 60, 60, 255})
			}
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, out)
}
