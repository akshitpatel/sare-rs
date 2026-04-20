CREATE TABLE autobiographical_episodes (
    id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    event_type TEXT NOT NULL,
    domain TEXT NOT NULL,
    description TEXT NOT NULL,
    importance REAL NOT NULL,
    related_rules TEXT NOT NULL,
    emotional_valence REAL NOT NULL
);

CREATE TABLE autobiographical_trajectories (
    domain TEXT NOT NULL,
    timestamp REAL NOT NULL,
    mastery_level REAL NOT NULL,
    UNIQUE(domain, timestamp)
);

CREATE TABLE memory_curve_items (
    item_id TEXT PRIMARY KEY,
    item_type TEXT NOT NULL,
    domain TEXT NOT NULL,
    strength REAL NOT NULL,
    stability REAL NOT NULL,
    leitner_box INTEGER NOT NULL,
    review_count INTEGER NOT NULL,
    last_reviewed REAL NOT NULL,
    registered_at REAL NOT NULL,
    due_at REAL NOT NULL
);
