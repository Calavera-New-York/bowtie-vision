-- Bow-tie severity, one row per stone. Kept out of `diamonds` on purpose: that
-- table's `bowtie` column holds the supplier's own remark, and a side table means a rescoring never touches the
-- catalogue's hot rows or its indexes.
--
-- Apply once:  psql "$DATABASE_URL" -f schema.sql   (idempotent)

CREATE TABLE IF NOT EXISTS bowtie_scores (
    diamond_id  uuid PRIMARY KEY REFERENCES diamonds (id) ON DELETE CASCADE,
    image_url   text NOT NULL,          -- the photo that was scored; a new photo is rescored
    model       text NOT NULL,          -- measurement version + calibration id, e.g. cv1+cal-3fa9c210
    score       real NOT NULL,          -- 0..100
    grade       text NOT NULL,          -- none | slight | moderate | severe
    confidence  real NOT NULL,          -- 0..1
    status      text NOT NULL,          -- ok | review
    reason      text,                   -- why a row is in review
    views       smallint NOT NULL,      -- face-up views that agreed and were used
    features    jsonb NOT NULL,         -- the measurements, for retraining without refetching
    scored_at   timestamptz NOT NULL DEFAULT now()
);

-- The review queue: what a person (or one LLM call) should look at.
CREATE INDEX IF NOT EXISTS bowtie_scores_review_idx
    ON bowtie_scores (confidence) WHERE status = 'review';
