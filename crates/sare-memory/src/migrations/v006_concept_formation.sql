CREATE TABLE concepts (
    domain TEXT NOT NULL,
    concept_name TEXT NOT NULL,
    transform_chain TEXT NOT NULL,
    abstraction_level INTEGER NOT NULL,
    verified_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (domain, concept_name)
);
