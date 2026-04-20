-- v011: persistent storage for rules the system induced from episodes.
--
-- A learned transform is a `(lhs, rhs)` pattern pair derived by Plotkin
-- anti-unification of solved episode pairs (sare_core::induction).
-- Promotion is gated by the eval harness — only rules that *do not*
-- regress `eval_runs.solved` and ideally help the stretch tier are
-- promoted to `status = 'active'`. Anything else stays `'candidate'`
-- (or moves to `'demoted'` if it later degrades).

CREATE TABLE IF NOT EXISTS learned_transforms (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    transform_id    TEXT    NOT NULL UNIQUE,           -- e.g. induced::algebra::abc123
    family          TEXT    NOT NULL,                  -- usually source domain
    lhs_json        TEXT    NOT NULL,                  -- serialised Pattern
    rhs_json        TEXT    NOT NULL,                  -- serialised Pattern
    arity           INTEGER NOT NULL,                  -- number of $V vars
    estimated_delta REAL    NOT NULL DEFAULT 0.0,
    status          TEXT    NOT NULL DEFAULT 'candidate', -- candidate | active | demoted
    support_count   INTEGER NOT NULL DEFAULT 0,        -- # source episodes
    apply_count     INTEGER NOT NULL DEFAULT 0,        -- live use, updated by runtime
    win_count       INTEGER NOT NULL DEFAULT 0,
    eval_solved_at_promotion INTEGER,                  -- eval_runs.solved when promoted
    eval_solved_baseline      INTEGER,                 -- eval_runs.solved before promotion
    provenance_json TEXT    NOT NULL,                  -- {source_episode_uuids, …}
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_learned_transforms_status
    ON learned_transforms(status, family);
