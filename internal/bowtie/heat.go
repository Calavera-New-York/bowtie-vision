package bowtie

import (
	"fmt"
	"image"
	"image/color"
	"math"
)

// Heat is where on the stone the grade came from: a map over the upright crop
// (W x H cells, row-major), each cell 0..1 relative to the hottest cell.
//
// It is integrated gradients: the crop is compared with the same crop painted
// flat in the stone's typical colour (a stone with nothing to see), and the
// difference in severity between the two is shared out among the pixels that
// caused it. Only pixels that raise the severity are shown.
type Heat struct {
	W, H int
	Cell []float32
	// Explained is the severity the map accounts for: the network's value for
	// this crop minus its value for the flat one.
	Explained float64
}

// heatFloor is the share of the peak below which a cell is left unpainted.
const heatFloor = 0.3

const heatSteps = 8

// HeatCrop explains the severity output for one colour crop.
func (n *Net) HeatCrop(crop []uint8) (Heat, error) {
	if !n.WantsCrop() {
		return Heat{}, fmt.Errorf("heat maps need a network that reads the colour crop")
	}
	x1 := n.cropTensor(crop)
	x0 := n.cropTensor(flatCrop(crop))
	const w, h, n3 = CropW, CropH, CropW * CropH
	attr := make([]float32, n3)
	x, a, b := make([]float32, len(x1)), make([]float32, len(x1)), make([]float32, len(x1))
	var explained float64
	for flip := 0; flip < 2; flip++ { // as photographed and mirrored left-right
		flipInto(a, x0, 3, w, h, flip)
		flipInto(b, x1, 3, w, h, flip)
		for mi := range n.members {
			m := &n.members[mi]
			for k := 0; k < heatSteps; k++ {
				t := (float32(k) + 0.5) / heatSteps
				for i := range x {
					x[i] = a[i] + t*(b[i]-a[i])
				}
				g, _ := m.backTo(x, w, h, -1)
				for c := 0; c < 3; c++ {
					for j := 0; j < h; j++ {
						for i := 0; i < w; i++ {
							si := i
							if flip == 1 {
								si = w - 1 - i
							}
							q := c*n3 + j*w + i
							attr[j*w+si] += g[q] * (b[q] - a[q])
						}
					}
				}
			}
			explained += float64(m.forward(b, w, h)[0] - m.forward(a, w, h)[0])
		}
	}
	runs := float32(2 * len(n.members) * heatSteps)
	for i := range attr {
		attr[i] /= runs
	}
	attr = boxBlur(boxBlur(attr, w, h, 4), w, h, 4)
	var top float32
	for i, v := range attr {
		if v < 0 {
			attr[i] = 0
		}
		top = max(top, v)
	}
	if top > 0 {
		for i := range attr {
			attr[i] /= top
		}
	}
	return Heat{W: w, H: h, Cell: attr, Explained: explained / float64(2*len(n.members))}, nil
}

// flatCrop is the crop painted in one colour: the median of its middle, where
// the stone is.
func flatCrop(crop []uint8) []uint8 {
	var hist [3][256]int
	n := 0
	for y := CropH / 5; y < CropH*4/5; y++ {
		for x := CropW / 4; x < CropW*3/4; x++ {
			for c := 0; c < 3; c++ {
				hist[c][crop[(y*CropW+x)*3+c]]++
			}
			n++
		}
	}
	var med [3]uint8
	for c := 0; c < 3; c++ {
		for v, seen := 0, 0; v < 256; v++ {
			if seen += hist[c][v]; seen*2 >= n {
				med[c] = uint8(v)
				break
			}
		}
	}
	out := make([]uint8, len(crop))
	for i := range out {
		out[i] = med[i%3]
	}
	return out
}

// boxBlur averages each cell with its neighbours within r cells.
func boxBlur(x []float32, w, h, r int) []float32 {
	tmp, out := make([]float32, len(x)), make([]float32, len(x))
	for j := 0; j < h; j++ {
		for i := 0; i < w; i++ {
			var s float32
			lo, hi := max(0, i-r), min(w-1, i+r)
			for k := lo; k <= hi; k++ {
				s += x[j*w+k]
			}
			tmp[j*w+i] = s / float32(hi-lo+1)
		}
	}
	for j := 0; j < h; j++ {
		lo, hi := max(0, j-r), min(h-1, j+r)
		for i := 0; i < w; i++ {
			var s float32
			for k := lo; k <= hi; k++ {
				s += tmp[k*w+i]
			}
			out[j*w+i] = s / float32(hi-lo+1)
		}
	}
	return out
}

// backTo runs the network forward keeping every stage, then pushes the
// gradient of the severity output back to the pooled output of the given
// stage (-1 for the network's input). It returns that gradient and the
// activation it belongs to.
func (m *netWeights) backTo(in []float32, w, h, stage int) (grad, act []float32) {
	type layer struct {
		x, y []float32 // input and pre-pool output
		w, h int
	}
	var st []layer
	x := in
	for i := range m.Conv {
		y := conv3x3(x, w, h, &m.Conv[i])
		st = append(st, layer{x, y, w, h})
		x, w, h = maxPool2(y, m.Conv[i].Out, w, h)
	}
	last := len(m.Conv) - 1
	ch := m.Conv[last].Out
	feat := make([]float32, ch)
	for c := 0; c < ch; c++ {
		for _, v := range x[c*w*h : (c+1)*w*h] {
			feat[c] += v / float32(w*h)
		}
	}
	hid := dense(feat, &m.FC1, true)
	gfeat := make([]float32, ch)
	for j, hv := range hid {
		if hv <= 0 {
			continue
		}
		g := m.FC2.W[j] // output 0 is the grade
		for c := 0; c < ch; c++ {
			gfeat[c] += g * m.FC1.W[j*ch+c]
		}
	}
	g := make([]float32, ch*w*h)
	for c := 0; c < ch; c++ {
		for k := 0; k < w*h; k++ {
			g[c*w*h+k] = gfeat[c] / float32(w*h)
		}
	}
	for l := last; l > stage; l-- {
		s := st[l]
		g = convBack(unpool(g, s.y, m.Conv[l].Out, s.w, s.h), s.w, s.h, &m.Conv[l])
	}
	if stage < 0 {
		return g, in
	}
	return g, st[stage+1].x
}

// unpool sends each pooled cell's gradient to the cell that won the 2x2 max,
// and nowhere if the winner was clipped by the ReLU.
func unpool(g, y []float32, ch, w, h int) []float32 {
	ow, oh := w/2, h/2
	out := make([]float32, ch*w*h)
	for c := 0; c < ch; c++ {
		for j := 0; j < oh; j++ {
			for i := 0; i < ow; i++ {
				best, bv := c*w*h+2*j*w+2*i, float32(math.Inf(-1))
				for _, k := range [4]int{c*w*h + 2*j*w + 2*i, c*w*h + 2*j*w + 2*i + 1, c*w*h + (2*j+1)*w + 2*i, c*w*h + (2*j+1)*w + 2*i + 1} {
					if y[k] > bv {
						best, bv = k, y[k]
					}
				}
				if bv > 0 {
					out[best] = g[c*ow*oh+j*ow+i]
				}
			}
		}
	}
	return out
}

// convBack: gradient at a 3x3 convolution's input given the gradient at its
// (already ReLU-masked) output.
func convBack(gy []float32, w, h int, l *netLayer) []float32 {
	gx := make([]float32, l.In*w*h)
	for o := 0; o < l.Out; o++ {
		go_ := gy[o*w*h : (o+1)*w*h]
		for c := 0; c < l.In; c++ {
			gc := gx[c*w*h : (c+1)*w*h]
			k := l.W[(o*l.In+c)*9 : (o*l.In+c)*9+9]
			for ky := 0; ky < 3; ky++ {
				for kx := 0; kx < 3; kx++ {
					wt := k[ky*3+kx]
					if wt == 0 {
						continue
					}
					dy, dx := ky-1, kx-1
					for j := max(0, -dy); j < min(h, h-dy); j++ {
						src, dst := go_[j*w:(j+1)*w], gc[(j+dy)*w:(j+dy+1)*w]
						for i := max(0, -dx); i < min(w, w-dx); i++ {
							dst[i+dx] += wt * src[i]
						}
					}
				}
			}
		}
	}
	return gx
}

// Overlay paints the map over the crop it explains, scale times larger. The
// strength of the paint follows the grade (0..3), so a clean stone stays
// clean instead of showing its least-unimportant corner in red.
func (ht Heat) Overlay(crop []uint8, grade float64, scale int) *image.RGBA {
	out := image.NewRGBA(image.Rect(0, 0, CropW*scale, CropH*scale))
	strength := float32(math.Max(0, math.Min(1, grade/2)))
	for y := 0; y < CropH*scale; y++ {
		for x := 0; x < CropW*scale; x++ {
			p := crop[((y/scale)*CropW+x/scale)*3:]
			v := ht.at((float32(x)+0.5)/float32(CropW*scale), (float32(y)+0.5)/float32(CropH*scale))
			v = max(0, v-heatFloor) / (1 - heatFloor) // drop the faint wash that covers the whole stone
			a := 0.65 * strength * v
			r, g, b := heatColour(v)
			out.SetRGBA(x, y, color.RGBA{
				uint8(float32(p[0])*(1-a) + r*a), uint8(float32(p[1])*(1-a) + g*a), uint8(float32(p[2])*(1-a) + b*a), 255})
		}
	}
	return out
}

// at samples the map bilinearly at a point given as fractions of the crop.
func (ht Heat) at(fx, fy float32) float32 {
	x, y := fx*float32(ht.W)-0.5, fy*float32(ht.H)-0.5
	x0, y0 := int(math.Floor(float64(x))), int(math.Floor(float64(y)))
	tx, ty := x-float32(x0), y-float32(y0)
	get := func(i, j int) float32 {
		return ht.Cell[min(max(j, 0), ht.H-1)*ht.W+min(max(i, 0), ht.W-1)]
	}
	return (get(x0, y0)*(1-tx)+get(x0+1, y0)*tx)*(1-ty) + (get(x0, y0+1)*(1-tx)+get(x0+1, y0+1)*tx)*ty
}

// heatColour: yellow through orange to red as the cell gets hotter.
func heatColour(v float32) (r, g, b float32) {
	return 255, 230 * (1 - v), 30 * (1 - v)
}
