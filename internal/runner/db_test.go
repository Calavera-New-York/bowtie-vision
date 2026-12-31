package runner

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"bowtie/internal/bowtie"
)

// These tests run Run's real SQL. They need a disposable PostgreSQL, named by
// BOWTIE_TEST_DATABASE_URL (never DATABASE_URL), and work in their own schema,
// which they drop afterwards.
func testDB(t *testing.T) *pgxpool.Pool {
	t.Helper()
	dsn := os.Getenv("BOWTIE_TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("BOWTIE_TEST_DATABASE_URL is not set")
	}
	ctx := context.Background()
	cfg, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		t.Fatal(err)
	}
	name := fmt.Sprintf("bowtie_test_%d", time.Now().UnixNano())
	cfg.ConnConfig.RuntimeParams["search_path"] = name
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
	exec(t, pool, "CREATE SCHEMA "+name)
	t.Cleanup(func() { exec(t, pool, "DROP SCHEMA "+name+" CASCADE") })
	// A connection pooler may ignore search_path; stop before touching tables.
	var current string
	if err := pool.QueryRow(ctx, "SELECT COALESCE(current_schema(), '')").Scan(&current); err != nil || current != name {
		t.Fatalf("test schema is not in use (current schema %q, %v)", current, err)
	}
	// The columns of the catalogue table that the runner reads.
	exec(t, pool, `CREATE TABLE diamonds (
		id uuid PRIMARY KEY, shape text, image_url text, video_url text, ratio numeric,
		length_mm numeric, width_mm numeric, depth_pct numeric, table_pct numeric,
		bowtie text, extra jsonb, feed text, status text, deleted_at timestamptz)`)
	schema, err := os.ReadFile("../../schema.sql")
	if err != nil {
		t.Fatal(err)
	}
	exec(t, pool, string(schema))
	return pool
}

func exec(t *testing.T, pool *pgxpool.Pool, sql string, args ...any) {
	t.Helper()
	if _, err := pool.Exec(context.Background(), sql, args...); err != nil {
		t.Fatal(err)
	}
}

// addStone adds an elongated oval that has a 360 video.
func addStone(t *testing.T, pool *pgxpool.Pool, id, imageURL string) {
	t.Helper()
	exec(t, pool, `INSERT INTO diamonds (id, shape, image_url, video_url, ratio, length_mm, width_mm, feed, status)
		VALUES ($1, 'OVAL', $2, 'v', 1.5, 9, 6, 'f', 'active')`, id, imageURL)
}

// stonePNG draws a faceted oval with a dark bow-tie on a studio backdrop.
func stonePNG(t *testing.T) []byte {
	const n = 600
	rng := rand.New(rand.NewSource(3))
	var facet [7][28]float64
	for i := range facet {
		for j := range facet[i] {
			facet[i][j] = 175 + 75*rng.Float64()
		}
	}
	img := image.NewRGBA(image.Rect(0, 0, n, n))
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			u := (float64(x) - n/2) / (0.24 * n)
			v := (float64(y) - n/2) / (0.36 * n)
			r := math.Hypot(u, v)
			if r > 1 {
				img.SetRGBA(x, y, color.RGBA{168, 170, 193, 255})
				continue
			}
			l := facet[int(math.Min(0.999, r)*7)][int((math.Atan2(v, u)+math.Pi)/(2*math.Pi)*28)%28]
			if r > 0.92 {
				l *= 0.45
			}
			if math.Abs(v) < 0.05+0.26*math.Abs(u)/math.Sqrt(math.Max(1e-6, 1-v*v)) {
				l *= 0.4
			}
			img.SetRGBA(x, y, color.RGBA{uint8(l), uint8(l), uint8(math.Min(255, l+6)), 255})
		}
	}
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// photos serves stills and spin frames. A path is "/<stone>/<frame>.jpg";
// status overrides the answer for a stone's frames other than the still (100).
type photos struct {
	mu     sync.Mutex
	stone  []byte
	blank  []byte // a still with no stone in it
	status map[string]int
	hits   map[string]int // requests per stone
}

func (p *photos) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p.mu.Lock()
	defer p.mu.Unlock()
	name, file, _ := strings.Cut(strings.TrimPrefix(r.URL.Path, "/"), "/")
	p.hits[name]++
	still := file == "100.jpg" || file == "photo.jpg"
	switch {
	case still && strings.HasPrefix(name, "blank"):
		w.Write(p.blank)
	case !still && p.status[name] != 0:
		w.WriteHeader(p.status[name])
	default:
		w.Write(p.stone)
	}
}

func (p *photos) set(name string, status int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.status[name] = status
}

// take returns the requests made since the last call.
func (p *photos) take() map[string]int {
	p.mu.Lock()
	defer p.mu.Unlock()
	h := p.hits
	p.hits = map[string]int{}
	return h
}

type row struct {
	status, reason, model string
	frames, persistence   *float64
	rest                  string // the whole row but for the tilt features
}

func readRow(t *testing.T, pool *pgxpool.Pool, id string) (r row) {
	t.Helper()
	err := pool.QueryRow(context.Background(), `SELECT status, COALESCE(reason, ''), model,
		(features->>'tilt_frames')::float8, (features->>'persistence')::float8,
		jsonb_set(to_jsonb(b), '{features}', features - '{tilt_frames,tilt_min,tilt_median,persistence}'::text[])::text
		FROM bowtie_scores b WHERE diamond_id = $1`, id).
		Scan(&r.status, &r.reason, &r.model, &r.frames, &r.persistence, &r.rest)
	if err != nil {
		t.Fatal(id, err)
	}
	return r
}

func uid(n int) string { return fmt.Sprintf("00000000-0000-0000-0000-%012d", n) }

func TestRunTiltBackfill(t *testing.T) {
	pool := testDB(t)
	blank := image.NewGray(image.Rect(0, 0, 200, 200))
	var b bytes.Buffer
	if err := png.Encode(&b, blank); err != nil {
		t.Fatal(err)
	}
	ph := &photos{stone: stonePNG(t), blank: b.Bytes(), status: map[string]int{}, hits: map[string]int{}}
	srv := httptest.NewServer(ph)
	defer srv.Close()

	// name, still's file. Only "spin", "gone" and "flaky" can end up with tilt.
	stones := []struct{ name, still string }{
		{"spin", "100.jpg"},
		{"plain", "photo.jpg"},  // not a frame of a spin
		{"blank", "photo.jpg"},  // review
		{"blank360", "100.jpg"}, // still unusable, graded from_360
		{"gone", "100.jpg"},     // neighbouring frames do not exist
		{"flaky", "100.jpg"},    // neighbouring frames fail for now
	}
	id := map[string]string{}
	for i, s := range stones {
		id[s.name] = uid(i + 1)
		addStone(t, pool, id[s.name], srv.URL+"/"+s.name+"/"+s.still)
	}
	ph.set("gone", 404)
	ph.set("flaky", 503)

	model := bowtie.ModelName(nil)
	run := func(tilt, dry bool) (Stats, map[string]int) {
		t.Helper()
		sc := NewScorer(nil, SpinAuto)
		sc.Tilt = tilt
		st, err := Run(context.Background(), pool, sc, Opts{WithVideo: true, DryRun: dry, Batch: 2, ExcludeFeeds: []string{}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return st, ph.take()
	}
	wantHits := func(got, want map[string]int) {
		t.Helper()
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("requests = %v, want %v", got, want)
		}
	}

	// A normal run scores every stone and measures no tilt.
	if st, _ := run(false, false); st.Selected != len(stones) {
		t.Fatalf("first run: %+v", st)
	}
	before := map[string]row{}
	for name := range id {
		before[name] = readRow(t, pool, id[name])
		if before[name].frames != nil {
			t.Fatalf("%s: tilt measured without -tilt", name)
		}
	}
	for _, name := range []string{"spin", "plain", "gone", "flaky"} {
		if r := before[name]; r.status != "ok" || r.reason != "" {
			t.Fatalf("fixture %s: %s %q", name, r.status, r.reason)
		}
	}
	if r := before["blank"]; r.status != "review" {
		t.Fatalf("fixture blank: %s %q", r.status, r.reason)
	}
	if r := before["blank360"]; r.status != "ok" || r.reason != "from_360" {
		t.Fatalf("fixture blank360: %s %q", r.status, r.reason)
	}
	st, hits := run(false, false)
	if st != (Stats{}) {
		t.Errorf("second run without -tilt: %+v", st)
	}
	wantHits(hits, map[string]int{})

	// -tilt -dry-run measures but writes nothing.
	run(true, true)

	// Export rescores every stone and hands each to its sink, writing nothing.
	exported := 0
	sc := NewScorer(nil, SpinAuto)
	sc.Tilt = true
	if _, err := Run(context.Background(), pool, sc, Opts{Rescore: true, DryRun: true, ExcludeFeeds: []string{}},
		func(Scored) { exported++ }); err != nil || exported != len(stones) {
		t.Errorf("export: %d results, %v", exported, err)
	}
	ph.take()
	for name := range id {
		if got := readRow(t, pool, id[name]); got.frames != nil || got.rest != before[name].rest {
			t.Errorf("%s: written by a dry run or export", name)
		}
	}

	// -tilt backfills the eligible stones, fetching only the six neighbours.
	st, hits = run(true, false)
	if st != (Stats{Selected: 3, OK: 2, Transient: 1}) {
		t.Errorf("backfill: %+v", st)
	}
	wantHits(hits, map[string]int{"flaky": 6, "gone": 6, "spin": 6})
	spin := readRow(t, pool, id["spin"])
	if spin.frames == nil || *spin.frames != 6 || spin.persistence == nil {
		t.Errorf("spin: tilt not backfilled: %+v", spin)
	}
	if spin.rest != before["spin"].rest {
		t.Errorf("backfill changed more than tilt:\n%s\n%s", spin.rest, before["spin"].rest)
	}
	if r := readRow(t, pool, id["gone"]); r.frames == nil || *r.frames != 0 {
		t.Errorf("gone: unavailable tilt not recorded: %+v", r)
	}
	if r := readRow(t, pool, id["flaky"]); r.frames != nil {
		t.Errorf("flaky: transient failure recorded as a measurement: %+v", r)
	}

	// Only the transient failure is retried, and it completes once it clears.
	st, hits = run(true, false)
	if st != (Stats{Selected: 1, Transient: 1}) {
		t.Errorf("retry: %+v", st)
	}
	wantHits(hits, map[string]int{"flaky": 6})
	ph.set("flaky", 0)
	ph.set("gone", 0) // recorded as unavailable: stays that way
	st, hits = run(true, false)
	if st != (Stats{Selected: 1, OK: 1}) {
		t.Errorf("recovery: %+v", st)
	}
	wantHits(hits, map[string]int{"flaky": 6})
	st, hits = run(true, false)
	if st != (Stats{}) {
		t.Errorf("nothing left: %+v", st)
	}
	wantHits(hits, map[string]int{})

	// A new photo or a new model invalidates the measurement: the stone is
	// rescored, and tilt measured in the same pass.
	exec(t, pool, `UPDATE diamonds SET image_url = image_url || '?v=2' WHERE id = $1`, id["spin"])
	exec(t, pool, `UPDATE bowtie_scores SET model = 'old' WHERE diamond_id = $1`, id["gone"])
	st, hits = run(true, false)
	if st != (Stats{Selected: 2, OK: 2}) {
		t.Errorf("stale: %+v", st)
	}
	wantHits(hits, map[string]int{"gone": 7, "spin": 7})
	for _, name := range []string{"spin", "gone"} {
		if r := readRow(t, pool, id[name]); r.model != model || r.frames == nil || *r.frames != 6 {
			t.Errorf("%s: not remeasured: %+v", name, r)
		}
	}
}

// A first scoring with -tilt whose neighbouring frames fail transiently keeps
// the score and leaves tilt for a later run.
func TestRunTiltTransientOnFirstScore(t *testing.T) {
	pool := testDB(t)
	ph := &photos{stone: stonePNG(t), status: map[string]int{"a": 429}, hits: map[string]int{}}
	srv := httptest.NewServer(ph)
	defer srv.Close()
	addStone(t, pool, uid(1), srv.URL+"/a/100.jpg")
	sc := NewScorer(nil, SpinAuto)
	sc.Tilt = true
	run := func() Stats {
		t.Helper()
		st, err := Run(context.Background(), pool, sc, Opts{ExcludeFeeds: []string{}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return st
	}
	if st := run(); st != (Stats{Selected: 1, OK: 1}) {
		t.Fatalf("first run: %+v", st)
	}
	if r := readRow(t, pool, uid(1)); r.status != "ok" || r.frames != nil {
		t.Fatalf("first run: %+v", r)
	}
	ph.set("a", 0)
	run()
	if r := readRow(t, pool, uid(1)); r.frames == nil || *r.frames != 6 {
		t.Fatalf("not backfilled: %+v", r)
	}
}

// The database must pick out exactly the stills SpinNeighbours can use: more
// and they are selected on every run, fewer and they are never backfilled.
func TestSpinFrameURL(t *testing.T) {
	pool := testDB(t)
	for _, u := range []string{
		"https://h/t/0.jpg", "https://h/t/7.jpg", "https://h/t/07.jpg", "https://h/t/007.jpg",
		"https://h/t/99.jpg", "https://h/t/199.jpeg", "https://h/t/249.jpg", "https://h/t/255.jpg?d=1",
		"https://h/t/212.jpg#x", "https://h/a/b/212.jpg?u=/x.png",
		"https://h/t/256.jpg", "https://h/t/260.jpg", "https://h/t/999.jpg", "https://h/t/1000.jpg",
		"https://h/t/12.png", "https://h/t/12.JPG", "https://h/t/a12.jpg", "https://h/t/12.jpg/x",
		"https://h/photo-uuid.jpg", "https://h/p?src=/12.jpg", "https://h/p#/12.jpg",
	} {
		var got bool
		if err := pool.QueryRow(context.Background(), `SELECT $1::text ~ $2`, u, spinFrameURL).Scan(&got); err != nil {
			t.Fatal(err)
		}
		if want := SpinNeighbours(u) != nil; got != want {
			t.Errorf("%s: SQL %v, SpinNeighbours %v", u, got, want)
		}
	}
}

// A backfill is selected, then fetches, then writes. A row that changed in
// between is left exactly as the other writer made it.
func TestRunTiltBackfillRowChangedMeanwhile(t *testing.T) {
	stone := stonePNG(t)
	for name, change := range map[string]string{
		"rescored":   `status = 'review', reason = 'photo_unavailable', features = '{}', scored_at = now()`,
		"backfilled": `features = features || '{"tilt_frames": 2}'`,
		"new model":  `model = 'other'`,
		"new photo":  `image_url = 'other'`,
	} {
		t.Run(name, func(t *testing.T) {
			pool := testDB(t)
			var meanwhile func()
			var once sync.Once
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if meanwhile != nil && !strings.HasSuffix(r.URL.Path, "/100.jpg") {
					once.Do(meanwhile)
				}
				w.Write(stone)
			}))
			defer srv.Close()
			addStone(t, pool, uid(1), srv.URL+"/a/100.jpg")
			sc := NewScorer(nil, SpinNever)
			run := func() {
				t.Helper()
				if _, err := Run(context.Background(), pool, sc, Opts{ExcludeFeeds: []string{}}, nil); err != nil {
					t.Fatal(err)
				}
			}
			run()
			var want string
			meanwhile = func() {
				if err := pool.QueryRow(context.Background(), `UPDATE bowtie_scores AS b SET `+change+` RETURNING to_jsonb(b)::text`).Scan(&want); err != nil {
					t.Error(err)
				}
			}
			sc.Tilt = true
			run()
			if got := snapshot(t, pool, uid(1)); want == "" || got != want {
				t.Errorf("row = %s\nwant  %s", got, want)
			}
		})
	}
}

// snapshot is the whole stored row.
func snapshot(t *testing.T, pool *pgxpool.Pool, id string) (s string) {
	t.Helper()
	if err := pool.QueryRow(context.Background(), `SELECT to_jsonb(b)::text FROM bowtie_scores b WHERE diamond_id = $1`, id).Scan(&s); err != nil {
		t.Fatal(id, err)
	}
	return s
}
