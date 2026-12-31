package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
)

// Strip sheets: each numbered row is one stone seen in several frames of its
// 360 (the still in the middle, the stone turned a little either way on each
// side), seven stones to a page. They are for grading how a bow-tie behaves
// as the stone tilts, and for ranking the stones on a page against each other.

const (
	sRows   = 7
	sStone  = 220
	sTileW  = 170
	sTileH  = 232
	sMargin = 44 // room for the row number
)

func cmdStrips(args []string) error {
	fs := flag.NewFlagSet("strips", flag.ExitOnError)
	list := fs.String("list", "", "file of lines: id<TAB>frame path<TAB>frame path... (frames in turning order, the still in the middle)")
	dir := fs.String("dir", "strips", "output directory")
	seed := fs.Int64("seed", 1, "shuffle seed (a different seed puts each stone among different neighbours)")
	minFrames := fs.Int("min-frames", 4, "skip stones with fewer usable frames than this")
	keep := fs.Bool("keep-order", false, "keep the list's order instead of shuffling")
	fs.Parse(args)
	f, err := os.Open(*list)
	if err != nil {
		return err
	}
	defer f.Close()
	var items [][]string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		if p := strings.Split(sc.Text(), "\t"); len(p) >= 3 {
			items = append(items, p)
		}
	}
	if !*keep {
		rand.New(rand.NewSource(*seed)).Shuffle(len(items), func(i, j int) { items[i], items[j] = items[j], items[i] })
	}
	if err := os.MkdirAll(*dir, 0o755); err != nil {
		return err
	}
	manifest := map[string][]string{}
	var page *image.RGBA
	var ids []string
	flush := func() error {
		if len(ids) == 0 {
			return nil
		}
		name := fmt.Sprintf("strip_%04d.png", len(manifest)+1)
		out, err := os.Create(filepath.Join(*dir, name))
		if err != nil {
			return err
		}
		defer out.Close()
		manifest[name] = ids
		ids = nil
		return png.Encode(out, page)
	}
	skipped := 0
	for _, it := range items {
		frames := it[1:]
		crops := make([]*image.RGBA, len(frames))
		aspects := make([]float64, len(frames))
		ok := 0
		for i, p := range frames {
			b, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			if v, crop, err := bowtie.Upright(b, sStone); err == nil {
				crops[i], aspects[i] = crop, v.Aspect
				if v.Cropped && i != len(frames)/2 {
					crops[i] = nil
				}
			}
		}
		// A turned frame whose outline is nothing like the still's is not a
		// usable view of the stone (the stand, a zoomed crop, another frame set).
		mid := len(frames) / 2
		for i := range crops {
			if crops[i] != nil && crops[mid] != nil && math.Abs(aspects[i]/aspects[mid]-1) > 0.3 {
				crops[i] = nil
			}
			if crops[i] != nil {
				ok++
			}
		}
		if ok < *minFrames || crops[mid] == nil {
			skipped++
			continue
		}
		if len(ids) == 0 {
			page = image.NewRGBA(image.Rect(0, 0, sMargin+len(frames)*sTileW, sRows*sTileH))
			draw.Draw(page, page.Bounds(), image.NewUniform(color.RGBA{30, 30, 30, 255}), image.Point{}, draw.Src)
		}
		oy := len(ids) * sTileH
		for i, crop := range crops {
			if crop == nil {
				continue
			}
			cw := min(crop.Rect.Dx(), sTileW-6)
			ox := sMargin + i*sTileW + (sTileW-cw)/2
			draw.Draw(page, image.Rect(ox, oy+6, ox+cw, oy+6+sStone), crop, image.Point{(crop.Rect.Dx() - cw) / 2, 0}, draw.Src)
		}
		drawNumber(page, 4, oy+sTileH/2-18, len(ids)+1)
		ids = append(ids, it[0])
		if len(ids) == sRows {
			if err := flush(); err != nil {
				return err
			}
		}
	}
	if err := flush(); err != nil {
		return err
	}
	mb, _ := json.MarshalIndent(manifest, "", " ")
	if err := os.WriteFile(filepath.Join(*dir, "manifest.json"), mb, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%d sheets, %d stones skipped (too few usable frames)\n", len(manifest), skipped)
	return nil
}
