// Package runner feeds stones from the catalogue database through the scorer
// and writes the verdicts back. It works as a resumable pass:
// keyset by id, each row commits on its own, transient fetch failures are left
// unscored so the next run retries them.
package runner

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"bowtie/internal/bowtie"
	"bowtie/internal/vision"
)

const maxImageBytes = 20 << 20

// Stone is the catalogue row the scorer needs.
type Stone struct {
	ID       string
	Shape    string
	ImageURL string
	Ratio    float64
	DepthPct float64
	TablePct float64
	Label    string // the supplier's own bow-tie remark, when the feed has one
	SpinURI  string // the feed's 360 viewer link (extra.videosImageUri), when there is one

	// Set when the stone is already scored and only tilt is missing.
	scoredAt *time.Time // when that score was written
	still    float64    // its grade_value
}

func (s Stone) Meta() bowtie.Meta {
	return bowtie.Meta{Ratio: s.Ratio, DepthPct: pct(s.DepthPct), TablePct: pct(s.TablePct)}
}

// The feed carries depth and table as a percentage on some rows and as a
// fraction on others (59 and 0.59 both occur).
func pct(v float64) float64 {
	if v > 0 && v < 1.5 {
		return v * 100
	}
	return v
}

// Spin modes: when to fetch neighbouring frames of the 360 spin.
const (
	SpinNever  = "never"
	SpinAuto   = "auto" // only when the still alone is not trusted
	SpinAlways = "always"
)

type Scorer struct {
	Client *http.Client
	Model  *bowtie.Model
	Spin   string
	Tilt   bool // also measure how the bow-tie holds up in the frames either side of the still
}

func NewScorer(model *bowtie.Model, spin string) *Scorer {
	return &Scorer{Client: &http.Client{Timeout: 20 * time.Second}, Model: model, Spin: spin}
}

// ErrTransient marks a fetch worth retrying on a later run.
var ErrTransient = errors.New("transient fetch failure")

// Score fetches the stone's photo (and, per Spin, nearby spin frames) and
// returns the verdict. A transient error means "leave unscored"; any other
// failure comes back as a review result so the row is not retried forever.
func (s *Scorer) Score(ctx context.Context, st Stone) (bowtie.Result, error) {
	var still []bowtie.View
	b, err := s.fetch(ctx, st.ImageURL)
	if errors.Is(err, ErrTransient) {
		return bowtie.Result{}, err
	}
	reason := ""
	if err != nil {
		reason = "photo_unavailable"
	} else if v, err := bowtie.AnalyseView(b); err != nil {
		reason = "no_stone_found"
		if errors.Is(err, vision.ErrDecode) {
			reason = "photo_undecodable"
		}
	} else {
		still = append(still, v)
	}
	res := bowtie.Combine(still, st.Meta(), s.Model)
	if s.Spin == SpinAlways || (s.Spin == SpinAuto && res.Status != "ok") {
		// The still did not settle it: grade from the 360 instead. When the
		// still is one of its frames, try the frames either side first (the
		// supplier picked that part of the turn as face-up), then a sweep.
		for _, frames := range [][]string{SpinNeighbours(st.ImageURL), SpinSweep(firstNonEmpty(st.SpinURI, st.ImageURL))} {
			if frames == nil {
				continue
			}
			if r := bowtie.CombineSpin(views(s.Frames(ctx, frames)), st.Meta()); r.Status == "ok" {
				return r, nil
			}
		}
	}
	if s.Tilt && res.Status == "ok" {
		maps.Copy(res.Features, s.tilt(ctx, st, res.Features["grade_value"]))
	}
	if res.Views == 0 && reason != "" {
		res.Reason = reason
	}
	return res, nil
}

var spinFrame = regexp.MustCompile(`^(.*/)(\d{1,3})(\.jpe?g)$`)

// spinFrameURL is spinFrame and SpinNeighbours' range check as a pattern over a
// whole URL, so the database can pick out the stills that have neighbours.
const spinFrameURL = `^[^?#]*/([01]?[0-9]?[0-9]|2[0-4][0-9]|25[0-5])\.jpe?g([?#]|$)`

// spinFrames is the length of the supplier's 360 spin (frames 0..255).
const spinFrames = 256

// SpinNeighbours: when the still is itself a frame of the 360 spin
// (".../<token>/212.jpg"), the frames a few degrees either side show the same
// face-up stone under slightly different tilt. Returns nil for ordinary stills.
func SpinNeighbours(still string) []string {
	u, err := url.Parse(still)
	if err != nil {
		return nil
	}
	m := spinFrame.FindStringSubmatch(u.Path)
	if m == nil {
		return nil
	}
	n, _ := strconv.Atoi(m[2])
	if n >= spinFrames {
		return nil
	}
	var out []string
	for _, d := range []int{-20, -10, -5, 5, 10, 20} { // 256 frames per turn: about 7, 14 and 28 degrees
		v := *u
		v.Path = fmt.Sprintf("%s%d%s", m[1], (n+d+spinFrames)%spinFrames, m[3])
		out = append(out, v.String())
	}
	return out
}

// SpinHost serves any frame of a spin given the spin's token
// ("<SpinHost>/<token>/<n>.jpg"). It is deployment-specific, so it comes from
// BOWTIE_SPIN_HOST; when unset, only stills that are themselves spin frames
// can reach their 360.
var SpinHost = os.Getenv("BOWTIE_SPIN_HOST")

// spinBase returns the URL prefix under which a spin's frames live
// ("<base><n>.jpg"), from either a frame URL or the feed's viewer link
// (".../spins/<token>"). The token is base64 of the supplier's viewer URL and
// may itself contain slashes, so it is everything after "/spins/", not the
// last path segment. Tokens that do not decode to a URL are junk (they 404).
func spinBase(uri string) string {
	if !strings.HasPrefix(uri, "http") {
		return ""
	}
	bare := strings.SplitN(uri, "?", 2)[0]
	if m := spinFrame.FindStringSubmatch(bare); m != nil {
		return m[1]
	}
	i := strings.Index(bare, "/spins/")
	if i < 0 {
		return ""
	}
	token := strings.Trim(bare[i+len("/spins/"):], "/")
	raw := strings.TrimRight(token, "=")
	dec, err := base64.RawStdEncoding.DecodeString(raw)
	if err != nil {
		dec, err = base64.RawURLEncoding.DecodeString(raw)
	}
	if SpinHost == "" || token == "" || err != nil || !strings.HasPrefix(string(dec), "http") {
		return ""
	}
	return strings.TrimRight(SpinHost, "/") + "/" + token + "/"
}

// SpinSweep: sixteen frames spread around the whole turn, for a stone whose
// still is an ordinary photo or is unusable.
func SpinSweep(uri string) []string {
	base := spinBase(uri)
	if base == "" {
		return nil
	}
	var out []string
	for n := 0; n < spinFrames; n += spinFrames / 16 {
		out = append(out, fmt.Sprintf("%s%d.jpg", base, n))
	}
	return out
}

// FrameView is what one 360 frame showed.
type FrameView struct {
	URL  string
	View bowtie.View
	Err  string

	transient bool // the fetch is worth retrying
}

// Frames fetches and measures the given 360 frames.
func (s *Scorer) Frames(ctx context.Context, urls []string) []FrameView {
	var out []FrameView
	for _, u := range urls {
		fv := FrameView{URL: u}
		if b, err := s.fetch(ctx, u); err != nil {
			fv.Err = err.Error() // a missing frame costs a view, not the stone
			fv.transient = errors.Is(err, ErrTransient)
		} else if v, err := bowtie.AnalyseView(b); err != nil {
			fv.Err = err.Error()
		} else {
			fv.View = v
		}
		out = append(out, fv)
	}
	return out
}

func views(fs []FrameView) []bowtie.View {
	var out []bowtie.View
	for _, f := range fs {
		if f.Err == "" {
			out = append(out, f.View)
		}
	}
	return out
}

func (s *Scorer) fetch(ctx context.Context, raw string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, raw, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "bowtie-scorer/1")
	resp, err := s.Client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("%w: %v", ErrTransient, err)
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == 429 || resp.StatusCode >= 500:
		return nil, fmt.Errorf("%w: HTTP %d", ErrTransient, resp.StatusCode)
	case resp.StatusCode != 200:
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxImageBytes+1))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrTransient, err)
	}
	if len(b) > maxImageBytes {
		return nil, errors.New("image too large")
	}
	return b, nil
}

func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// tilt measures persistence. The trade's main test of a bow-tie is whether
// it stays dark as the stone is rocked: one that brightens within a few
// degrees is harmless, one present in every position is the defect. When the
// still is a frame of the 360, the frames about 7, 14 and 28 degrees either
// side are graded as well and summarised as features:
//
//	tilt_frames  how many of those frames could be graded
//	tilt_min     the mildest the bow-tie gets across them (0..3)
//	tilt_median  the typical value across them
//	persistence  tilt_min relative to the still's value (0 = clears, 1 = never lets up)
//
// The grade itself stays the still's: the graders the model learned from saw
// only the still.
//
// still is the still's grade_value. It returns nil, so that a later run tries
// again, when too few frames could be graded and some failed only for now; and
// nil when the still is not a spin frame.
func (s *Scorer) tilt(ctx context.Context, st Stone, still float64) map[string]float64 {
	urls := SpinNeighbours(st.ImageURL)
	if urls == nil {
		return nil
	}
	frames := s.Frames(ctx, urls)
	ratio := st.Meta().Ratio
	var vals []float64
	for _, v := range views(frames) {
		if v.Net && v.Gradable >= 0.5 && (ratio < 1 || math.Abs(v.Aspect/ratio-1) <= 0.35) {
			vals = append(vals, math.Max(0, math.Min(3, v.Grade)))
		}
	}
	ft := map[string]float64{"tilt_frames": float64(len(vals))}
	if len(vals) < 3 {
		if slices.ContainsFunc(frames, func(f FrameView) bool { return f.transient }) {
			return nil
		}
		return ft
	}
	sort.Float64s(vals)
	ft["tilt_min"] = vals[0]
	ft["tilt_median"] = (vals[(len(vals)-1)/2] + vals[len(vals)/2]) / 2
	if still >= 0.5 {
		ft["persistence"] = math.Min(1, vals[0]/still)
	}
	return ft
}
