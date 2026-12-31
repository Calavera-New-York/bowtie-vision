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
	"strconv"
	"strings"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
)

// Grading sheets: numbered, upright, true-proportion crops of each stone at
// full resolution, twelve to a page, for a gemologist (or a vision model) to
// grade. The manifest maps page and number back to stone ids.

const (
	gCols, gRows = 4, 3
	gTileW       = 270
	gTileH       = 400
	gStone       = 380
)

var digits = [10][5]string{
	{"###", "# #", "# #", "# #", "###"}, {" # ", "## ", " # ", " # ", "###"},
	{"###", "  #", "###", "#  ", "###"}, {"###", "  #", "###", "  #", "###"},
	{"# #", "# #", "###", "  #", "  #"}, {"###", "#  ", "###", "  #", "###"},
	{"###", "#  ", "###", "# #", "###"}, {"###", "  #", "  #", "  #", "  #"},
	{"###", "# #", "###", "# #", "###"}, {"###", "# #", "###", "  #", "###"},
}

func drawNumber(img *image.RGBA, x, y, n int) {
	const s = 5
	str := strconv.Itoa(n)
	draw.Draw(img, image.Rect(x, y, x+len(str)*4*s+s, y+7*s), image.NewUniform(color.RGBA{0, 0, 0, 255}), image.Point{}, draw.Src)
	for i, ch := range str {
		for r, row := range digits[ch-'0'] {
			for c, px := range row {
				if px == '#' {
					x0, y0 := x+s+i*4*s+c*s, y+s+r*s
					draw.Draw(img, image.Rect(x0, y0, x0+s, y0+s), image.NewUniform(color.RGBA{255, 230, 0, 255}), image.Point{}, draw.Src)
				}
			}
		}
	}
}

func cmdSheets(args []string) error {
	fs := flag.NewFlagSet("sheets", flag.ExitOnError)
	list := fs.String("list", "", "file of lines: id<TAB>photo path<TAB>certificate ratio")
	dir := fs.String("dir", "sheets", "output directory")
	seed := fs.Int64("seed", 1, "shuffle seed (a different seed gives a second, independent arrangement)")
	tol := fs.Float64("tolerance", 0.12, "skip photos whose outline differs from the ratio by more than this")
	keep := fs.Bool("keep-order", false, "keep the list's order instead of shuffling")
	cropped := fs.Bool("include-cropped", false, "include photos where the stone runs off the frame")
	fs.Parse(args)
	f, err := os.Open(*list)
	if err != nil {
		return err
	}
	defer f.Close()
	type item struct {
		id, path string
		ratio    float64
	}
	var items []item
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) < 3 {
			continue
		}
		r, _ := strconv.ParseFloat(p[2], 64)
		items = append(items, item{p[0], p[1], r})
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
		name := fmt.Sprintf("sheet_%04d.png", len(manifest)+1)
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
		b, err := os.ReadFile(it.path)
		if err != nil {
			skipped++
			continue
		}
		v, crop, err := bowtie.Upright(b, gStone)
		if err != nil || (it.ratio > 0 && math.Abs(v.Aspect/it.ratio-1) > *tol) || (v.Cropped && !*cropped) {
			skipped++
			continue
		}
		if len(ids) == 0 {
			page = image.NewRGBA(image.Rect(0, 0, gCols*gTileW, gRows*gTileH))
			draw.Draw(page, page.Bounds(), image.NewUniform(color.RGBA{30, 30, 30, 255}), image.Point{}, draw.Src)
		}
		n := len(ids)
		ox, oy := (n%gCols)*gTileW, (n/gCols)*gTileH
		cw := min(crop.Rect.Dx(), gTileW-10)
		src := image.Point{(crop.Rect.Dx() - cw) / 2, 0}
		draw.Draw(page, image.Rect(ox+(gTileW-cw)/2, oy+10, ox+(gTileW-cw)/2+cw, oy+10+gStone), crop, src, draw.Src)
		drawNumber(page, ox+4, oy+4, n+1)
		ids = append(ids, it.id)
		if len(ids) == gCols*gRows {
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
	fmt.Fprintf(os.Stderr, "%d sheets, %d stones skipped (no face-up outline)\n", len(manifest), skipped)
	return nil
}
