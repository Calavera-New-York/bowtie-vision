// Package bowtie measures the bow-tie on a pose-normalised stone and turns the
// measurement into a severity score, a grade and a confidence.
//
// A bow-tie is two dark triangles meeting at the centre of an elongated
// brilliant, lying across the width. On the canonical grid that is a fixed
// place and a fixed shape, so the measurement is geometry rather than
// recognition: how much darker is the wedge than the facets directly above and
// below it, how much of it is dark, and how far across the stone it reaches.
package bowtie

import (
	"math"
	"sort"

	"github.com/Calavera-New-York/bowtie-vision/internal/vision"
)

const (
	W = vision.CanonW
	H = vision.CanonH

	rimCut     = 0.85 // ignore the outer 15% of each row: the girdle is dark on every stone
	wedgeHalf  = 0.05 // wedge half-height at the centre, in stone half-lengths
	wedgeSlope = 0.28 // how fast the wedge opens toward the girdle
	refGap     = 0.08 // clearance between wedge and reference flanks
	refReach   = 0.55 // how far the flanks extend from the bow-tie centre
	bins       = 6    // columns per side for extent/symmetry
	mapReach   = 0.6  // the darkness map covers this far from the bow-tie centre
	zoneHalf   = 0.12 // bow-tie zone half-height on the long axis
	zoneSlope  = 0.25 // and how fast it opens toward the girdle
)

// Features is one view's measurement. All ratios are relative to the stone's
// own brightness, so exposure and backdrop cancel.
type Features struct {
	Contrast float64 // (flank mean - wedge mean) / flank mean, 0..1
	DarkW    float64 // how dark the wedge cells are, 0..1
	DarkR    float64 // the same for the flanks (the stone's normal)
	Extent   float64 // share of the width over which the wedge is clearly darker
	Symmetry float64 // left wing vs right wing agreement, 0..1
	Dip      float64 // depth of the brightness dip along the length, 0..1
	DipWidth float64 // width of that dip as a share of the length
	Y0       float64 // where along the length the bow-tie sits, -1..1
	Zone     float64 // mean darkness of the bow-tie zone on the folded map, 0..1
	Raw      float64 // uncalibrated severity, 0..100

	// Map is the stone's darkness folded onto one quadrant around the bow-tie
	// centre: MapN columns from the long axis out to the girdle, MapN rows from
	// the bow-tie centre toward the tips. Each cell is how much darker that
	// zone is than the stone's typical brightness (0..1). A bow-tie is
	// symmetric left-right and top-bottom, so folding keeps the signal and
	// averages away one-off reflections. This is what the trained model reads.
	Map [MapN * MapN]float64
}

// MapN is the side of the folded darkness map.
const MapN = 8

// Measure returns the view's features, or ok=false when too little of the
// stone is usable.
func Measure(c *vision.Canon) (Features, bool) {
	// Per row: centre and half-width of the outline, so x can be expressed as a
	// fraction of the local half-width (a pear narrows; the wedge follows it).
	var rc, rh [H]float64
	widest := 0.0
	for j := 0; j < H; j++ {
		lo, hi := -1, -1
		for i := 0; i < W; i++ {
			if c.In[j*W+i] {
				if lo < 0 {
					lo = i
				}
				hi = i
			}
		}
		if lo < 0 {
			continue
		}
		rc[j], rh[j] = float64(lo+hi+1)/2, float64(hi-lo+1)/2
		if rh[j] > widest {
			widest = rh[j]
		}
	}
	if widest < W/4 {
		return Features{}, false
	}
	// The bow-tie sits at the widest part (centre of an oval, belly of a pear).
	// Many rows tie for widest on the grid, so take the middle of that band,
	// then search a small window around it and keep the strongest response.
	first, last := -1, -1
	for j := 0; j < H; j++ {
		if rh[j] >= 0.97*widest {
			if first < 0 {
				first = j
			}
			last = j
		}
	}
	yw := math.Max(-0.25, math.Min(0.25, (rowY(first)+rowY(last))/2))
	var best Features
	found := false
	for d := -6; d <= 6; d++ {
		y0 := yw + float64(d)*2/H
		f, ok := measureAt(c, &rc, &rh, y0)
		if ok && (!found || f.Raw > best.Raw) {
			best, found = f, true
		}
	}
	return best, found
}

func rowY(j int) float64 { return (float64(j)+0.5)/H*2 - 1 }

func measureAt(c *vision.Canon, rc, rh *[H]float64, y0 float64) (Features, bool) {
	var wv, rv []float64
	var wSum, rSum [2 * bins]float64
	var wN, rN [2 * bins]float64
	var prof, profN [H]float64

	for j := 0; j < H; j++ {
		if rh[j] == 0 {
			continue
		}
		dy := math.Abs(rowY(j) - y0)
		for i := 0; i < W; i++ {
			if !c.In[j*W+i] {
				continue
			}
			xr := (float64(i) + 0.5 - rc[j]) / rh[j]
			ax := math.Abs(xr)
			if ax > rimCut {
				continue
			}
			l := float64(c.L[j*W+i])
			if ax <= 0.7 {
				prof[j] += l
				profN[j]++
			}
			b := int(ax / rimCut * bins)
			if b >= bins {
				b = bins - 1
			}
			if xr >= 0 {
				b += bins
			}
			edge := wedgeHalf + wedgeSlope*ax
			switch {
			case dy <= edge:
				wv = append(wv, l)
				wSum[b] += l
				wN[b]++
			case dy >= edge+refGap && dy <= refReach:
				rv = append(rv, l)
				rSum[b] += l
				rN[b]++
			}
		}
	}
	if len(wv) < 60 || len(rv) < 200 {
		return Features{}, false
	}
	wMean, rMean := mean(wv), mean(rv)
	if rMean < 8 {
		return Features{}, false // the whole stone is black: nothing to compare
	}
	sort.Float64s(rv)
	med := rv[len(rv)/2]

	var f Features
	f.Y0 = y0
	f.Contrast = clamp01((rMean - wMean) / rMean)
	f.DarkW, f.DarkR = darkness(wv, med), darkness(rv, med)

	// Extent and symmetry from per-column contrast.
	var col [2 * bins]float64
	reach, used := 0.0, 0.0
	for b := range col {
		if wN[b] < 3 || rN[b] < 6 {
			col[b] = math.NaN()
			continue
		}
		r := rSum[b] / rN[b]
		col[b] = clamp01((r - wSum[b]/wN[b]) / math.Max(r, 1))
		used++
		reach += clamp01((col[b] - 0.10) / 0.30) // soft, so a small change cannot flip a column

	}
	if used > 0 {
		f.Extent = reach / used
	}
	var diff, tot, pairs float64
	for b := 0; b < bins; b++ {
		l, r := col[b], col[b+bins]
		if math.IsNaN(l) || math.IsNaN(r) {
			continue
		}
		diff += math.Abs(l - r)
		tot += (l + r) / 2
		pairs++
	}
	f.Symmetry = 1
	if pairs > 0 && tot > 0.05*pairs {
		f.Symmetry = clamp01(1 - diff/tot/2)
	}

	// Brightness profile along the length: a bow-tie is a dip at y0.
	var base []float64
	minP, minJ := math.Inf(1), -1
	sm := func(j int) float64 {
		var s, n float64
		for k := j - 2; k <= j+2; k++ {
			if k >= 0 && k < H && profN[k] > 0 {
				s += prof[k] / profN[k]
				n++
			}
		}
		if n == 0 {
			return math.NaN()
		}
		return s / n
	}
	for j := 0; j < H; j++ {
		p := sm(j)
		if math.IsNaN(p) {
			continue
		}
		dy := math.Abs(rowY(j) - y0)
		if dy <= 0.12 && p < minP {
			minP, minJ = p, j
		}
		if dy > 0.2 && dy < 0.6 {
			base = append(base, p)
		}
	}
	if minJ >= 0 && len(base) > 4 {
		sort.Float64s(base)
		b := base[len(base)/2]
		f.Dip = clamp01((b - minP) / math.Max(b, 1))
		half := b - 0.5*(b-minP)
		n := 1
		for j := minJ - 1; j >= 0 && sm(j) < half; j-- {
			n++
		}
		for j := minJ + 1; j < H && sm(j) < half; j++ {
			n++
		}
		if f.Dip > 0.05 {
			f.DipWidth = float64(n) / H
		}
	}

	// Folded darkness map, relative to the median of everything inside the rim.
	var all []float64
	for j := 0; j < H; j++ {
		for i := 0; i < W && rh[j] > 0; i++ {
			if c.In[j*W+i] && math.Abs((float64(i)+0.5-rc[j])/rh[j]) <= rimCut {
				all = append(all, float64(c.L[j*W+i]))
			}
		}
	}
	sort.Float64s(all)
	typ := math.Max(all[len(all)/2], 1)
	var mSum, mN [MapN * MapN]float64
	for j := 0; j < H; j++ {
		dy := math.Abs(rowY(j) - y0)
		if rh[j] == 0 || dy >= mapReach {
			continue
		}
		for i := 0; i < W; i++ {
			ax := math.Abs((float64(i) + 0.5 - rc[j]) / rh[j])
			if !c.In[j*W+i] || ax >= 1 {
				continue
			}
			k := int(dy/mapReach*MapN)*MapN + int(ax*MapN)
			mSum[k] += clamp01((typ - float64(c.L[j*W+i])) / typ)
			mN[k]++
		}
	}
	for k := range f.Map {
		if mN[k] > 0 {
			f.Map[k] = mSum[k] / mN[k]
		}
	}

	// Uncalibrated severity: mean darkness of the zone where bow-ties were found
	// to sit on real supplier photos — a band through the centre that opens
	// toward the girdle, out to three quarters of the half-width. Scale and
	// zone were set on 40 hand-graded stones and checked on 57 others; they
	// are a starting point that `bowtie train` replaces once labels exist.
	var d, n float64
	for i := 0; i < MapN; i++ {
		for j := 0; j < MapN*3/4; j++ {
			if (float64(i)+0.5)*mapReach/MapN <= zoneHalf+zoneSlope*(float64(j)+0.5)/MapN {
				d += f.Map[i*MapN+j]
				n++
			}
		}
	}
	f.Zone = d / n
	f.Raw = 100 * clamp01((f.Zone-0.03)/0.30)
	return f, true
}

func mean(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// darkness: mean of a soft "is this cell dark" ramp, 0 at three quarters of the
// stone's typical brightness and 1 at one quarter. A ramp rather than a cut-off
// so a wedge sitting near the threshold does not flip between photos.
func darkness(v []float64, med float64) float64 {
	var s float64
	for _, x := range v {
		s += clamp01((0.75*med - x) / (0.5 * med))
	}
	return s / float64(len(v))
}

func clamp01(x float64) float64 { return math.Max(0, math.Min(1, x)) }
