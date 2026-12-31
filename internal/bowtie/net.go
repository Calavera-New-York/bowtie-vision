package bowtie

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"sort"

	"github.com/Calavera-New-York/bowtie-vision/internal/vision"
)

// The grader: a small convolutional network over the pose-normalised stone,
// trained on stones graded by two independent expert passes (train/train.py).
// It answers two things: how severe the bow-tie is on a 0..3 scale, and
// whether the photo can be graded at all. Inference is plain Go: four
// 3x3 convolutions and two dense layers, a few milliseconds per stone.

//go:embed model.json
var defaultModel []byte

type netLayer struct {
	Out int       `json:"out"`
	In  int       `json:"in"`
	W   []float32 `json:"w"`
	B   []float32 `json:"b"`
}

type netDense struct {
	W []float32 `json:"w"`
	B []float32 `json:"b"`
}

// Net is one trained network, or an ensemble whose outputs are averaged.
type Net struct {
	ID      string
	members []netWeights
}

type netWeights struct {
	Conv  []netLayer `json:"conv"`
	FC1   netDense   `json:"fc1"`
	FC2   netDense   `json:"fc2"`
	FC3   netDense   `json:"fc3"`  // per stone, over the frames of its 360; absent in still-only networks
	Norm  string     `json:"norm"` // "p90": each crop is divided by its own highlight level
	W     int        `json:"w"`
	H     int        `json:"h"`
	Input string     `json:"input"` // "canon" (pose-normalised grid) or "crop" (colour crop); empty = canon
}

// WantsCrop reports whether the network reads the colour crop.
func (n *Net) WantsCrop() bool { return n.members[0].Input == "crop" }

// DefaultNet is the network compiled into the binary; nil when none is.
func DefaultNet() *Net {
	if len(defaultModel) < 100 {
		return nil
	}
	n, err := parseNet(defaultModel)
	if err != nil {
		panic("embedded model: " + err.Error())
	}
	return n
}

func LoadNet(path string) (*Net, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return parseNet(b)
}

// A model file is one network object or a JSON array of them (an ensemble).
func parseNet(b []byte) (*Net, error) {
	var ms []netWeights
	if err := json.Unmarshal(b, &ms); err != nil {
		var one netWeights
		if err := json.Unmarshal(b, &one); err != nil {
			return nil, err
		}
		ms = []netWeights{one}
	}
	for _, m := range ms {
		ww, hh := W, H
		if m.Input == "crop" {
			ww, hh = CropW, CropH
		}
		if m.W != ww || m.H != hh || len(m.Conv) == 0 || m.Input != ms[0].Input {
			return nil, fmt.Errorf("model input is %dx%d %q, this build expects %dx%d", m.W, m.H, m.Input, ww, hh)
		}
		for _, l := range m.Conv {
			if len(l.W) != l.Out*l.In*9 || len(l.B) != l.Out {
				return nil, fmt.Errorf("malformed convolution layer")
			}
		}
	}
	h := sha256.Sum256(b)
	return &Net{ID: "net-" + hex.EncodeToString(h[:4]), members: ms}, nil
}

// Grade returns the severity on the graders' 0..3 scale and the probability
// that the photo is gradable (plus the bow-tie's attributes when trained). The stone and its three mirror images are each
// scored and averaged: a bow-tie reads the same flipped, so this removes
// whatever the network learned about left versus right.
func (n *Net) Grade(c *vision.Canon) Verdict {
	// Input: luminance relative to the stone's typical brightness (outside the
	// outline = 1), plus the outline mask. Luminance is truncated to bytes
	// exactly as the training export does.
	var inside []float64
	for k := range c.L {
		if c.In[k] {
			inside = append(inside, float64(uint8(c.L[k])))
		}
	}
	typ := 128.0
	if len(inside) > 0 {
		sort.Float64s(inside)
		typ = inside[len(inside)/2]
		if len(inside)%2 == 0 {
			typ = (inside[len(inside)/2-1] + typ) / 2
		}
	}
	if typ < 1 {
		typ = 1
	}
	base := make([]float32, 2*W*H)
	for k := range c.L {
		if c.In[k] {
			v := float64(uint8(c.L[k])) / typ
			if v > 2 {
				v = 2
			}
			base[k], base[W*H+k] = float32(v), 1
		} else {
			base[k] = 1
		}
	}
	return n.gradeTensor(base, 2, W, H)
}

// GradeCrop is Grade for networks that read the colour crop (CropW x CropH RGB
// bytes): each channel is scaled to roughly zero mean, as in training.
func (n *Net) GradeCrop(crop []uint8) Verdict {
	return n.gradeTensor(n.cropTensor(crop), 3, CropW, CropH)
}

// cropTensor: interleaved RGB bytes to the network's planar input. Networks
// trained with exposure normalisation divide the crop by its own highlight
// level first (the 90th percentile of brightness over the middle of the crop,
// where the stone is), so a darker or brighter exposure of the same stone
// gives the same input.
func (n *Net) cropTensor(crop []uint8) []float32 {
	scale := float32(255)
	if n.members[0].Norm == "p90" {
		var hist [256]int
		total := 0
		for y := CropH / 5; y < CropH*4/5; y++ {
			for x := CropW / 4; x < CropW*3/4; x++ {
				p := crop[(y*CropW+x)*3:]
				hist[(int(p[0])+int(p[1])+int(p[2]))/3]++
				total++
			}
		}
		need, seen := (total*9+9)/10, 0 // ceil(0.9 * total)
		for v := 0; v < 256; v++ {
			if seen += hist[v]; seen >= need {
				scale = float32(max(v, 1))
				break
			}
		}
	}
	base := make([]float32, 3*CropW*CropH)
	for k := 0; k < CropW*CropH; k++ {
		for c := 0; c < 3; c++ {
			v := float32(crop[k*3+c]) / scale
			if scale != 255 && v > 1.5 {
				v = 1.5
			}
			base[c*CropW*CropH+k] = (v - 0.5) / 0.25
		}
	}
	return base
}

// HasStrip reports whether the network can grade a stone from several frames
// of its 360 together.
func (n *Net) HasStrip() bool { return len(n.members[0].FC3.B) >= 2 }

// StripVerdict is the network's reading of a stone across frames of its 360.
type StripVerdict struct {
	Grade       float64 // severity as the stone turns, 0..3
	Persistence float64 // 0 = never there, 3 = there in every frame at full strength
	Gradable    float64
	Frames      int
}

// GradeStrip grades one stone from colour crops of several frames of its 360
// (the still and its neighbours, any order).
func (n *Net) GradeStrip(crops [][]uint8) StripVerdict {
	var sum [3]float64
	x := make([]float32, 3*CropW*CropH)
	bases := make([][]float32, len(crops))
	for i, c := range crops {
		bases[i] = n.cropTensor(c)
	}
	for flip := 0; flip < 4; flip++ {
		for mi := range n.members {
			m := &n.members[mi]
			nh := len(m.FC1.B)
			pooled := make([]float32, 2*nh) // mean, then max, of the hidden layer over frames
			for i, b := range bases {
				flipInto(x, b, 3, CropW, CropH, flip)
				_, hid := m.forwardHidden(x, CropW, CropH)
				for j, v := range hid {
					pooled[j] += v / float32(len(bases))
					if i == 0 || v > pooled[nh+j] {
						pooled[nh+j] = v
					}
				}
			}
			for i, v := range dense(pooled, &m.FC3, false) {
				if i < 3 {
					sum[i] += float64(v)
				}
			}
		}
	}
	k := float64(4 * len(n.members))
	return StripVerdict{Grade: sum[0] / k, Persistence: clamp03(sum[1] / k), Gradable: sigmoid(sum[2] / k), Frames: len(crops)}
}

// flipInto writes base mirrored left-right (flip&1) and/or top-bottom (flip&2) into x.
func flipInto(x, base []float32, chans, w, h, flip int) {
	for ch := 0; ch < chans; ch++ {
		for j := 0; j < h; j++ {
			sj := j
			if flip&2 != 0 {
				sj = h - 1 - j
			}
			for i := 0; i < w; i++ {
				si := i
				if flip&1 != 0 {
					si = w - 1 - i
				}
				x[ch*w*h+j*w+i] = base[ch*w*h+sj*w+si]
			}
		}
	}
}

// gradeTensor averages the network over the input and its three mirror images.
func (n *Net) gradeTensor(base []float32, chans, w, h int) Verdict {
	var sum [5]float64
	x := make([]float32, len(base))
	for flip := 0; flip < 4; flip++ {
		flipInto(x, base, chans, w, h, flip)
		for _, m := range n.members {
			o := m.forward(x, w, h)
			for i, v := range o {
				sum[i] += float64(v)
			}
		}
	}
	k := float64(4 * len(n.members))
	v := Verdict{Grade: sum[0] / k, Gradable: sigmoid(sum[1] / k)}
	if len(n.members[0].FC2.B) >= 5 {
		v.HasAttrs = true
		v.Span, v.Darkness, v.Thickness = clamp03(sum[2]/k), clamp03(sum[3]/k), clamp03(sum[4]/k)
	}
	return v
}

// Verdict is what the network says about one view. Span, Darkness and
// Thickness (each 0..3, as defined in the grading rubric) are present when the
// network was trained to report them.
type Verdict struct {
	Grade, Gradable           float64
	HasAttrs                  bool
	Span, Darkness, Thickness float64
}

func clamp03(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 3 {
		return 3
	}
	return v
}

func (m *netWeights) forward(in []float32, w, h int) [5]float32 {
	out, _ := m.forwardHidden(in, w, h)
	return out
}

// forwardHidden also returns the hidden layer the per-stone head pools.
func (m *netWeights) forwardHidden(in []float32, w, h int) ([5]float32, []float32) {
	x := in
	for _, l := range m.Conv {
		y := conv3x3(x, w, h, &l)
		x, w, h = maxPool2(y, l.Out, w, h)
	}
	// Global average pool, then two dense layers.
	ch := m.Conv[len(m.Conv)-1].Out
	feat := make([]float32, ch)
	for c := 0; c < ch; c++ {
		var s float32
		for _, v := range x[c*w*h : (c+1)*w*h] {
			s += v
		}
		feat[c] = s / float32(w*h)
	}
	hid := dense(feat, &m.FC1, true)
	out := dense(hid, &m.FC2, false)
	var r [5]float32
	copy(r[:], out)
	return r, hid
}

// conv3x3: stride 1, zero padding 1, bias, ReLU. Weights are [out][in][3][3].
func conv3x3(x []float32, w, h int, l *netLayer) []float32 {
	y := make([]float32, l.Out*w*h)
	for o := 0; o < l.Out; o++ {
		yo := y[o*w*h : (o+1)*w*h]
		for i := range yo {
			yo[i] = l.B[o]
		}
		for c := 0; c < l.In; c++ {
			xc := x[c*w*h : (c+1)*w*h]
			k := l.W[(o*l.In+c)*9 : (o*l.In+c)*9+9]
			for ky := 0; ky < 3; ky++ {
				for kx := 0; kx < 3; kx++ {
					wt := k[ky*3+kx]
					if wt == 0 {
						continue
					}
					dy, dx := ky-1, kx-1
					for j := max(0, -dy); j < min(h, h-dy); j++ {
						row, src := yo[j*w:(j+1)*w], xc[(j+dy)*w:(j+dy+1)*w]
						for i := max(0, -dx); i < min(w, w-dx); i++ {
							row[i] += wt * src[i+dx]
						}
					}
				}
			}
		}
		for i, v := range yo {
			if v < 0 {
				yo[i] = 0
			}
		}
	}
	return y
}

func maxPool2(x []float32, ch, w, h int) ([]float32, int, int) {
	ow, oh := w/2, h/2
	y := make([]float32, ch*ow*oh)
	for c := 0; c < ch; c++ {
		for j := 0; j < oh; j++ {
			for i := 0; i < ow; i++ {
				a := x[c*w*h+2*j*w+2*i:]
				b := x[c*w*h+(2*j+1)*w+2*i:]
				y[c*ow*oh+j*ow+i] = max(a[0], a[1], b[0], b[1])
			}
		}
	}
	return y, ow, oh
}

func dense(x []float32, d *netDense, relu bool) []float32 {
	out := make([]float32, len(d.B))
	for o := range out {
		s := d.B[o]
		for i, v := range x {
			s += d.W[o*len(x)+i] * v
		}
		if relu && s < 0 {
			s = 0
		}
		out[o] = s
	}
	return out
}
