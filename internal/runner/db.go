package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"golang.org/x/sync/errgroup"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
)

// Shapes that can show a bow-tie: elongated brilliants. Step cuts (emerald,
// asscher) and rounds do not. Matched as a prefix-free regex because the feed
// carries variants such as "OVAL MIXED CUT".
const DefaultShapes = `OVAL|PEAR|MARQUISE|RADIANT|CUSHION|HEART`

type Opts struct {
	Shapes       string  // regex over diamonds.shape
	MinRatio     float64 // skip stones squarer than this (bow-ties need elongation)
	Batch        int
	Concurrency  int
	MaxRows      int      // 0 = until dry
	Labelled     bool     // only stones the supplier remarked on (for export)
	Rescore      bool     // ignore existing scores (for export)
	WithVideo    bool     // only stones that have a 360 video
	ExcludeFeeds []string // feeds to leave out, e.g. coloured gemstones (the grader was trained on diamonds)
	DryRun       bool     // score but write nothing
}

func (o *Opts) defaults() {
	if o.Shapes == "" {
		o.Shapes = DefaultShapes
	}
	if o.MinRatio == 0 {
		o.MinRatio = 1.1
	}
	if o.Batch <= 0 {
		o.Batch = 500
	}
	if o.Concurrency <= 0 {
		o.Concurrency = 16
	}
}

type Stats struct {
	Selected, OK, Review, Transient int
}

// Scored is one stone with its verdict, handed to the caller's sink.
type Scored struct {
	Stone
	bowtie.Result
}

// selectSQL: stones that can have a bow-tie, have a photo, and have no score
// from this model on this photo. ORDER BY names the table column so the
// keyset walks the primary key (ordering by the output column instead forces a full sort).
const selectSQL = `
SELECT d.id::text, d.shape, d.image_url,
       COALESCE(d.ratio, d.length_mm / NULLIF(d.width_mm, 0), 0)::float8,
       COALESCE(d.depth_pct, 0)::float8, COALESCE(d.table_pct, 0)::float8,
       COALESCE(d.bowtie, ''), COALESCE(d.extra->>'videosImageUri', '')
FROM diamonds d
WHERE d.id > $1::uuid
  AND d.deleted_at IS NULL AND d.status = 'active' AND d.image_url IS NOT NULL
  AND d.shape ~* $2
  AND GREATEST(d.length_mm, d.width_mm) >= $3 * LEAST(d.length_mm, d.width_mm)
  AND ($4 OR NOT EXISTS (SELECT 1 FROM bowtie_scores b
        WHERE b.diamond_id = d.id AND b.model = $5 AND b.image_url = d.image_url))
  AND (NOT $6 OR NULLIF(d.bowtie, '') IS NOT NULL)
  AND (NOT $8 OR d.video_url IS NOT NULL OR d.extra ? 'videosImageUri')
  AND NOT (d.feed = ANY($9::text[]))
ORDER BY d.id LIMIT $7`

const upsertSQL = `
INSERT INTO bowtie_scores (diamond_id, image_url, model, score, grade, confidence, status, reason, views, features, scored_at)
VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, NULLIF($8, ''), $9, $10, now())
ON CONFLICT (diamond_id) DO UPDATE SET
  image_url = EXCLUDED.image_url, model = EXCLUDED.model, score = EXCLUDED.score,
  grade = EXCLUDED.grade, confidence = EXCLUDED.confidence, status = EXCLUDED.status,
  reason = EXCLUDED.reason, views = EXCLUDED.views, features = EXCLUDED.features,
  scored_at = EXCLUDED.scored_at`

// Run scores every pending stone. sink, when set, sees each result (used by
// export); results are also written to bowtie_scores unless DryRun.
func Run(ctx context.Context, pool *pgxpool.Pool, sc *Scorer, o Opts, sink func(Scored)) (Stats, error) {
	o.defaults()
	model := bowtie.ModelName(sc.Model)
	var st Stats
	last := "00000000-0000-0000-0000-000000000000"
	for {
		limit := o.Batch
		if o.MaxRows > 0 {
			if left := o.MaxRows - st.Selected; left <= 0 {
				break
			} else if left < limit {
				limit = left
			}
		}
		rows, err := pool.Query(ctx, selectSQL, last, "^("+o.Shapes+")", o.MinRatio, o.Rescore, model, o.Labelled, limit, o.WithVideo, o.ExcludeFeeds)
		if err != nil {
			return st, fmt.Errorf("select batch: %w", err)
		}
		batch, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (Stone, error) {
			var s Stone
			err := r.Scan(&s.ID, &s.Shape, &s.ImageURL, &s.Ratio, &s.DepthPct, &s.TablePct, &s.Label, &s.SpinURI)
			return s, err
		})
		if err != nil {
			return st, fmt.Errorf("read batch: %w", err)
		}
		if len(batch) == 0 {
			break
		}
		st.Selected += len(batch)
		last = batch[len(batch)-1].ID

		out := make([]*Scored, len(batch))
		g, gctx := errgroup.WithContext(ctx)
		g.SetLimit(o.Concurrency)
		var mu sync.Mutex
		for i, s := range batch {
			g.Go(func() error {
				res, err := sc.Score(gctx, s)
				if errors.Is(err, ErrTransient) {
					mu.Lock()
					st.Transient++
					mu.Unlock()
					return nil
				}
				if err != nil {
					return err
				}
				out[i] = &Scored{s, res}
				return gctx.Err()
			})
		}
		if err := g.Wait(); err != nil {
			return st, err
		}
		pb := &pgx.Batch{}
		for _, r := range out {
			if r == nil {
				continue
			}
			if r.Status == "ok" {
				st.OK++
			} else {
				st.Review++
			}
			if sink != nil {
				sink(*r)
			}
			ft, _ := json.Marshal(r.Features)
			pb.Queue(upsertSQL, r.ID, r.ImageURL, r.Model, r.Score, r.Grade, r.Confidence, r.Status, r.Reason, r.Views, ft)
		}
		if !o.DryRun && pb.Len() > 0 {
			if err := pool.SendBatch(ctx, pb).Close(); err != nil {
				return st, fmt.Errorf("write batch: %w", err)
			}
		}
	}
	return st, nil
}
