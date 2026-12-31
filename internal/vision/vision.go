// Package vision turns a supplier photo into a pose-normalised luminance grid
// of the stone: background found, stone outlined, long axis vertical, length
// and width each stretched to a fixed size. Everything downstream measures on
// that grid, so rotation, zoom, framing and length-to-width ratio are gone
// before any bow-tie measurement happens.
package vision

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/draw"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"sort"

	_ "golang.org/x/image/webp"
)

const (
	// WorkSide is the longest side of the working copy. A stone ~200px long is
	// plenty: the bow-tie is a low-frequency feature, facet sparkle is noise.
	WorkSide  = 320
	maxPixels = 40_000_000 // decode-bomb guard

	// CanonW x CanonH is the pose-normalised grid (x across width, y along length).
	CanonW = 48
	CanonH = 96

	fgThreshold = 28 // channel distance from background that counts as stone
	shadowMax   = 70 // beyond this distance it is not a shadow whatever the texture
	shadowFlat  = 14 // luminance range in a 5x5 window below which a patch is smooth
)

var (
	ErrDecode  = errors.New("undecodable image")
	ErrNoStone = errors.New("no stone found")
)

// Image is a small interleaved RGB working copy.
type Image struct {
	W, H  int
	Pix   []uint8
	Scale int // source pixels per working pixel
}

func (m *Image) lum(x, y int) float32 {
	i := (y*m.W + x) * 3
	return 0.299*float32(m.Pix[i]) + 0.587*float32(m.Pix[i+1]) + 0.114*float32(m.Pix[i+2])
}

// Decode reads JPEG/PNG/WebP bytes into a box-downscaled working copy.
func Decode(b []byte) (*Image, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrDecode, err)
	}
	if cfg.Width < 32 || cfg.Height < 32 || cfg.Width*cfg.Height > maxPixels {
		return nil, fmt.Errorf("%w: %dx%d", ErrDecode, cfg.Width, cfg.Height)
	}
	src, _, err := image.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrDecode, err)
	}
	return FromImage(src), nil
}

// DecodeFull also returns the full-resolution pixels, for rendering crops a
// person can grade.
func DecodeFull(b []byte) (*Image, *image.RGBA, error) {
	src, _, err := image.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %v", ErrDecode, err)
	}
	bd := src.Bounds()
	if bd.Dx() < 32 || bd.Dy() < 32 || bd.Dx()*bd.Dy() > maxPixels {
		return nil, nil, fmt.Errorf("%w: %dx%d", ErrDecode, bd.Dx(), bd.Dy())
	}
	rgba := image.NewRGBA(image.Rect(0, 0, bd.Dx(), bd.Dy()))
	draw.Draw(rgba, rgba.Bounds(), image.White, image.Point{}, draw.Src)
	draw.Draw(rgba, rgba.Bounds(), src, bd.Min, draw.Over)
	return FromImage(rgba), rgba, nil
}

// Upright renders the stone from the full-resolution photo with its long axis
// vertical and true proportions, `length` pixels tall plus a small margin.
func (s *Stone) Upright(full *image.RGBA, length int) *image.RGBA {
	const margin = 0.06
	k := s.LengthPx * (1 + 2*margin) / float64(length) // working px per output px
	w := int(math.Ceil(s.WidthPx * (1 + 2*margin) / k))
	out := image.NewRGBA(image.Rect(0, 0, w, length))
	f := float64(s.img.Scale)
	for oy := 0; oy < length; oy++ {
		for ox := 0; ox < w; ox++ {
			a := s.minA - margin*s.LengthPx + (float64(oy)+0.5)*k
			b := s.minB - margin*s.WidthPx + (float64(ox)+0.5)*k
			x := (s.cx+a*s.ax-b*s.ay)*f + f/2
			y := (s.cy+a*s.ay+b*s.ax)*f + f/2
			x = math.Min(math.Max(x, 0), float64(full.Rect.Dx()-1))
			y = math.Min(math.Max(y, 0), float64(full.Rect.Dy()-1))
			x0, y0 := int(x), int(y)
			x1, y1 := min(x0+1, full.Rect.Dx()-1), min(y0+1, full.Rect.Dy()-1)
			fx, fy := x-float64(x0), y-float64(y0)
			o := out.Pix[oy*out.Stride+ox*4:]
			for c := 0; c < 3; c++ {
				p := func(xx, yy int) float64 { return float64(full.Pix[yy*full.Stride+xx*4+c]) }
				o[c] = uint8((p(x0, y0)*(1-fx)+p(x1, y0)*fx)*(1-fy) + (p(x0, y1)*(1-fx)+p(x1, y1)*fx)*fy)
			}
			o[3] = 255
		}
	}
	return out
}

// FromImage flattens onto white (transparent PNGs) and downscales.
func FromImage(src image.Image) *Image {
	bd := src.Bounds()
	w, h := bd.Dx(), bd.Dy()
	rgba := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(rgba, rgba.Bounds(), image.White, image.Point{}, draw.Src)
	draw.Draw(rgba, rgba.Bounds(), src, bd.Min, draw.Over)

	f := 1
	if s := max(w, h); s > WorkSide {
		f = (s + WorkSide - 1) / WorkSide
	}
	ow, oh := w/f, h/f
	out := &Image{W: ow, H: oh, Pix: make([]uint8, ow*oh*3), Scale: f}
	n := uint32(f * f)
	for oy := 0; oy < oh; oy++ {
		for ox := 0; ox < ow; ox++ {
			var r, g, bl uint32
			for dy := 0; dy < f; dy++ {
				row := rgba.Pix[(oy*f+dy)*rgba.Stride+ox*f*4:]
				for dx := 0; dx < f; dx++ {
					r += uint32(row[dx*4])
					g += uint32(row[dx*4+1])
					bl += uint32(row[dx*4+2])
				}
			}
			i := (oy*ow + ox) * 3
			out.Pix[i], out.Pix[i+1], out.Pix[i+2] = uint8(r/n), uint8(g/n), uint8(bl/n)
		}
	}
	return out
}

// Stone is the located stone: outline, pose and the quality signals that decide
// how far to trust a measurement taken from it.
type Stone struct {
	img            *Image
	hull           [][2]float64
	cx, cy         float64 // centroid
	ax, ay         float64 // unit long axis
	minA, maxA     float64 // extent along the long axis
	minB, maxB     float64 // extent across it
	LengthPx       float64
	WidthPx        float64
	Aspect         float64 // length / width as photographed
	Solidity       float64 // silhouette / convex hull; low = holder, tweezers, clutter
	AreaFrac       float64 // hull share of the frame
	BGSpread       float64 // how non-uniform the border is (0 = flat studio backdrop)
	TouchesBorder  bool    // stone is cropped by the frame
	AxisFromMoment bool    // false when the outline was too round to orient
}

// Locate finds the stone against the photo's own background.
func Locate(m *Image) (*Stone, error) {
	w, h := m.W, m.H
	bg, spread := background(m)

	// Foreground: anything a clear step away from the backdrop. On a pale
	// backdrop a pale stone only fires on facet edges, so components are found
	// on a dilated copy and the outline is taken as a convex hull.
	thr := fgThreshold + int(2*spread)
	lum := make([]float32, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			lum[y*w+x] = m.lum(x, y)
		}
	}
	fg := make([]bool, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			i := y*w + x
			p := m.Pix[i*3:]
			d := max(absDiff(p[0], bg[0]), absDiff(p[1], bg[1]), absDiff(p[2], bg[2]))
			if d <= thr {
				continue
			}
			// A cast shadow is a smooth dimming of the backdrop; a stone is
			// busy. Mild differences only count where the neighbourhood has
			// facet-like contrast.
			fg[i] = d > shadowMax || localRange(lum, w, h, x, y) > shadowFlat
		}
	}
	r := max(2, max(w, h)/70)
	comp := largestComponent(dilate(fg, w, h, r), w, h)
	if comp == nil {
		return nil, ErrNoStone
	}

	// Row and column extents of real foreground inside that component.
	rowMin, rowMax := make([]int, h), make([]int, h)
	colMin, colMax := make([]int, w), make([]int, w)
	for y := range rowMin {
		rowMin[y], rowMax[y] = w, -1
	}
	for x := range colMin {
		colMin[x], colMax[x] = h, -1
	}
	n := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if fg[y*w+x] && comp[y*w+x] {
				n++
				rowMin[y], rowMax[y] = min(rowMin[y], x), max(rowMax[y], x)
				colMin[x], colMax[x] = min(colMin[x], y), max(colMax[x], y)
			}
		}
	}
	if n < 200 {
		return nil, ErrNoStone
	}
	// Silhouette = inside both the row extent and the column extent. Opening it
	// (erode, keep the largest piece, dilate back) removes what is thinner than
	// a stone: the stand line under it, tweezers, a watermark stroke.
	sil := make([]bool, w*h)
	for y := 0; y < h; y++ {
		for x := rowMin[y]; x <= rowMax[y]; x++ {
			sil[y*w+x] = y >= colMin[x] && y <= colMax[x]
		}
	}
	k := max(3, max(w, h)/60)
	inv := make([]bool, w*h)
	for i, v := range sil {
		inv[i] = !v
	}
	inv = dilate(inv, w, h, k)
	for i, v := range inv {
		sil[i] = !v
	}
	core := largestComponent(sil, w, h)
	if core == nil {
		return nil, ErrNoStone
	}
	open := dilate(core, w, h, k)
	var pts [][2]float64
	contact := 0 // outline pixels lying on the frame edge
	for y := 0; y < h; y++ {
		lo, hi := -1, -1
		for x := 0; x < w; x++ {
			if open[y*w+x] {
				if lo < 0 {
					lo = x
				}
				hi = x
			}
		}
		if lo < 0 {
			rowMin[y], rowMax[y] = w, -1
			continue
		}
		rowMin[y], rowMax[y] = lo, hi
		pts = append(pts, [2]float64{float64(lo), float64(y)}, [2]float64{float64(hi), float64(y)})
		switch {
		case y == 0 || y == h-1:
			contact += hi - lo + 1
		case lo <= 0 || hi >= w-1:
			contact++
		}
	}
	hull := convexHull(pts)
	if len(hull) < 3 {
		return nil, ErrNoStone
	}

	// Moments of the filled hull give centroid and long axis; the opened
	// silhouette against the hull gives solidity.
	var area, solid, sx, sy, sxx, syy, sxy float64
	for y := 0; y < h; y++ {
		x0, x1, ok := hullSpan(hull, float64(y))
		if !ok {
			continue
		}
		for x := int(math.Ceil(x0)); x <= int(math.Floor(x1)); x++ {
			if x < 0 || x >= w {
				continue
			}
			fx, fy := float64(x), float64(y)
			area++
			sx += fx
			sy += fy
			sxx += fx * fx
			syy += fy * fy
			sxy += fx * fy
			if open[y*w+x] {
				solid++
			}
		}
	}
	if area < 400 {
		return nil, ErrNoStone
	}
	cx, cy := sx/area, sy/area
	mxx, myy, mxy := sxx/area-cx*cx, syy/area-cy*cy, sxy/area-cx*cy
	theta := 0.5 * math.Atan2(2*mxy, mxx-myy)
	ax, ay := math.Cos(theta), math.Sin(theta)

	s := &Stone{img: m, hull: hull, cx: cx, cy: cy,
		Solidity: solid / area, AreaFrac: area / float64(w*h),
		BGSpread: spread, AxisFromMoment: true}
	s.setAxis(ax, ay)
	// Stones are often composed sitting on the bottom edge; only a contact
	// longer than a sliver of the width means part of the stone is missing.
	s.TouchesBorder = float64(contact) > 0.2*s.WidthPx
	if s.Aspect < 1.06 {
		// Too round to orient from shape: stones are shot upright, use that.
		s.AxisFromMoment = false
		s.setAxis(0, 1)
		if s.Aspect < 1 {
			s.setAxis(1, 0)
		}
	}
	return s, nil
}

func (s *Stone) setAxis(ax, ay float64) {
	// Fixed sign so the same photo always canonicalises the same way.
	if ay < 0 || (ay == 0 && ax < 0) {
		ax, ay = -ax, -ay
	}
	s.ax, s.ay = ax, ay
	s.minA, s.maxA, s.minB, s.maxB = math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1)
	for _, p := range s.hull {
		dx, dy := p[0]-s.cx, p[1]-s.cy
		a, b := dx*ax+dy*ay, -dx*ay+dy*ax
		s.minA, s.maxA = math.Min(s.minA, a), math.Max(s.maxA, a)
		s.minB, s.maxB = math.Min(s.minB, b), math.Max(s.maxB, b)
	}
	s.LengthPx, s.WidthPx = s.maxA-s.minA, s.maxB-s.minB
	s.Aspect = s.LengthPx / math.Max(s.WidthPx, 1)
}

// Canon is the pose-normalised stone. L is luminance 0..255; In marks cells
// inside the outline.
type Canon struct {
	L  [CanonW * CanonH]float32
	In [CanonW * CanonH]bool
}

// Canonical resamples the stone so its long axis runs down the grid and its
// outline's bounding box fills it.
func (s *Stone) Canonical() *Canon {
	c := &Canon{}
	m := s.img
	// 2x2 supersample per cell: averages facet sparkle instead of aliasing it.
	offs := [2]float64{0.25, 0.75}
	for j := 0; j < CanonH; j++ {
		for i := 0; i < CanonW; i++ {
			var sum float32
			in := 0
			for _, oj := range offs {
				for _, oi := range offs {
					a := s.minA + (float64(j)+oj)/CanonH*s.LengthPx
					b := s.minB + (float64(i)+oi)/CanonW*s.WidthPx
					x := s.cx + a*s.ax - b*s.ay
					y := s.cy + a*s.ay + b*s.ax
					sum += bilinear(m, x, y)
					if x0, x1, ok := hullSpan(s.hull, y); ok && x >= x0 && x <= x1 {
						in++
					}
				}
			}
			k := j*CanonW + i
			c.L[k] = sum / 4
			c.In[k] = in >= 3
		}
	}
	return c
}

func bilinear(m *Image, x, y float64) float32 {
	x = math.Min(math.Max(x, 0), float64(m.W-1))
	y = math.Min(math.Max(y, 0), float64(m.H-1))
	x0, y0 := int(x), int(y)
	x1, y1 := min(x0+1, m.W-1), min(y0+1, m.H-1)
	fx, fy := float32(x-float64(x0)), float32(y-float64(y0))
	top := m.lum(x0, y0)*(1-fx) + m.lum(x1, y0)*fx
	bot := m.lum(x0, y1)*(1-fx) + m.lum(x1, y1)*fx
	return top*(1-fy) + bot*fy
}

// background: per-channel median of the frame's border ring, plus how much the
// ring disagrees with itself (mean absolute deviation, in channel units).
func background(m *Image) ([3]uint8, float64) {
	ring := max(2, min(m.W, m.H)/40)
	var ch [3][]int
	for y := 0; y < m.H; y++ {
		for x := 0; x < m.W; x++ {
			if x >= ring && x < m.W-ring && y >= ring && y < m.H-ring {
				x = m.W - ring - 1 // jump the interior
				continue
			}
			i := (y*m.W + x) * 3
			for c := 0; c < 3; c++ {
				ch[c] = append(ch[c], int(m.Pix[i+c]))
			}
		}
	}
	var bg [3]uint8
	var spread float64
	for c := 0; c < 3; c++ {
		sort.Ints(ch[c])
		med := ch[c][len(ch[c])/2]
		bg[c] = uint8(med)
		var dev float64
		for _, v := range ch[c] {
			dev += math.Abs(float64(v - med))
		}
		spread = math.Max(spread, dev/float64(len(ch[c])))
	}
	return bg, spread
}

func localRange(lum []float32, w, h, x, y int) float32 {
	lo, hi := float32(255), float32(0)
	for yy := max(y-2, 0); yy <= min(y+2, h-1); yy++ {
		for xx := max(x-2, 0); xx <= min(x+2, w-1); xx++ {
			v := lum[yy*w+xx]
			lo, hi = min(lo, v), max(hi, v)
		}
	}
	return hi - lo
}

func absDiff(a, b uint8) int {
	if a > b {
		return int(a - b)
	}
	return int(b - a)
}

// dilate with a (2r+1) square, separably.
func dilate(src []bool, w, h, r int) []bool {
	tmp, out := make([]bool, w*h), make([]bool, w*h)
	for y := 0; y < h; y++ {
		last := -1 << 30
		for x := 0; x < w; x++ {
			if src[y*w+x] {
				for k := max(max(last+r+1, x-r), 0); k < x; k++ {
					tmp[y*w+k] = true
				}
				last = x
			}
			if x-last <= r {
				tmp[y*w+x] = true
			}
		}
	}
	for x := 0; x < w; x++ {
		last := -1 << 30
		for y := 0; y < h; y++ {
			if tmp[y*w+x] {
				for k := max(max(last+r+1, y-r), 0); k < y; k++ {
					out[k*w+x] = true
				}
				last = y
			}
			if y-last <= r {
				out[y*w+x] = true
			}
		}
	}
	return out
}

// largestComponent returns the mask of the biggest 4-connected region, or nil.
func largestComponent(mask []bool, w, h int) []bool {
	label := make([]int32, w*h)
	var stack []int32
	best, bestN := int32(0), 0
	next := int32(0)
	for i := range mask {
		if !mask[i] || label[i] != 0 {
			continue
		}
		next++
		n := 0
		label[i] = next
		stack = append(stack[:0], int32(i))
		for len(stack) > 0 {
			p := int(stack[len(stack)-1])
			stack = stack[:len(stack)-1]
			n++
			x, y := p%w, p/w
			for _, q := range [4]int{p - 1, p + 1, p - w, p + w} {
				if q < 0 || q >= w*h || (q == p-1 && x == 0) || (q == p+1 && x == w-1) {
					continue
				}
				_ = y
				if mask[q] && label[q] == 0 {
					label[q] = next
					stack = append(stack, int32(q))
				}
			}
		}
		if n > bestN {
			best, bestN = next, n
		}
	}
	if bestN == 0 {
		return nil
	}
	out := make([]bool, w*h)
	for i, l := range label {
		out[i] = l == best
	}
	return out
}

// convexHull: Andrew's monotone chain, counter-clockwise.
func convexHull(p [][2]float64) [][2]float64 {
	sort.Slice(p, func(i, j int) bool {
		if p[i][0] != p[j][0] {
			return p[i][0] < p[j][0]
		}
		return p[i][1] < p[j][1]
	})
	cross := func(o, a, b [2]float64) float64 {
		return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
	}
	var hl [][2]float64
	for pass := 0; pass < 2; pass++ {
		start := len(hl)
		for i := range p {
			q := p[i]
			if pass == 1 {
				q = p[len(p)-1-i]
			}
			for len(hl) >= start+2 && cross(hl[len(hl)-2], hl[len(hl)-1], q) <= 0 {
				hl = hl[:len(hl)-1]
			}
			hl = append(hl, q)
		}
		hl = hl[:len(hl)-1]
	}
	return hl
}

// hullSpan: the x interval the convex outline covers on scanline y.
func hullSpan(hl [][2]float64, y float64) (float64, float64, bool) {
	lo, hi := math.Inf(1), math.Inf(-1)
	for i := range hl {
		a, b := hl[i], hl[(i+1)%len(hl)]
		if (a[1] < y && b[1] < y) || (a[1] > y && b[1] > y) {
			continue
		}
		if a[1] == b[1] {
			lo, hi = math.Min(lo, math.Min(a[0], b[0])), math.Max(hi, math.Max(a[0], b[0]))
			continue
		}
		x := a[0] + (y-a[1])/(b[1]-a[1])*(b[0]-a[0])
		lo, hi = math.Min(lo, x), math.Max(hi, x)
	}
	return lo, hi, hi >= lo
}
