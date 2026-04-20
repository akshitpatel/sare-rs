# Developmental Curriculum

Developer guide for `sare_runtime::developmental_curriculum`.

This module models learning progression as a staged ladder:

`toddler -> preschooler -> elementary -> middle_school -> high_school -> undergraduate -> graduate -> phd`

It does not solve tasks by itself. It decides what kind of domains should be in-bounds now, what is still too advanced, what has been mastered, and what should be reviewed again later.

## 1. Overview

### What this module does

`DevelopmentalCurriculum` is the runtime's stage tracker and progression gate.

It keeps three kinds of state:

- Global progress: total attempts, total successes, current stage, and sustained-good counters.
- Per-domain progress: attempts, successes, prerequisites, mastered flag, and whether the domain is unlocked.
- Review state: a small Leitner-style spaced-repetition box per mastered domain.

It exists so the runtime does not throw every domain at the learner at once. The module gives the rest of the system a simple answer to:

- What should the learner be working on now?
- What is too advanced for the current stage?
- What has already been learned well enough to revisit on a slower cadence?

### Why it exists

Without this module, the learning loop can look busy while being incoherent. A domain-gated curriculum gives the daemon and API a durable developmental story instead of a flat queue.

### Reality check: will it learn genuinely, is it honest, can it reach AGI?

Short version:

- `Will it learn genuinely?` Partially. This module performs genuine state updates from observed outcomes and changes future curriculum based on them. It does not, by itself, prove that the system is learning concepts correctly in the world.
- `Is it honest?` Not by itself. There is no honesty model here. It records whatever success/failure signal callers feed into it. Honest behavior depends on truth-gated evaluation elsewhere in the runtime.
- `Can it reach AGI?` No, not alone. This is scaffolding, not AGI. It helps the broader system learn in a staged way, but AGI would require much stronger reasoning, grounding, verification, world modeling, and robustness than this module provides.

## 2. Quick Start

### In 3 steps

1. Create or load a curriculum.
2. Feed it task outcomes with `record_outcome`.
3. Persist it with `save` and query `zpd_domains` or `status_json`.

```rust
use sare_memory::Db;
use sare_runtime::DevelopmentalCurriculum;

let db = Db::open("data/sare.db")?;
let mut curriculum = DevelopmentalCurriculum::load(&db).unwrap_or_default();

curriculum.record_outcome("arithmetic", true);
curriculum.save(&db)?;

println!("{}", curriculum.status_json());
# Ok::<(), anyhow::Error>(())
```

## 3. API Reference

## `LearnerStage`

### `LearnerStage::name(&self) -> &'static str`

Returns the stable serialized stage name.

Params:
- `self`: current stage enum value

Returns:
- Snake-case identifier such as `"toddler"` or `"phd"`

Example:

```rust
use sare_runtime::LearnerStage;

assert_eq!(LearnerStage::HighSchool.name(), "high_school");
```

### `LearnerStage::display_name(&self) -> &'static str`

Returns a UI-friendly label.

Params:
- `self`: current stage enum value

Returns:
- Human-readable name such as `"High School"` or `"PhD"`

Example:

```rust
use sare_runtime::LearnerStage;

assert_eq!(LearnerStage::PhD.display_name(), "PhD");
```

### `LearnerStage::all() -> &'static [LearnerStage]`

Returns the full ordered ladder from `Toddler` to `PhD`.

Params:
- None

Returns:
- Static slice of all stages in progression order

Example:

```rust
use sare_runtime::LearnerStage;

let names: Vec<_> = LearnerStage::all().iter().map(|s| s.name()).collect();
assert_eq!(names[0], "toddler");
assert_eq!(names.last(), Some(&"phd"));
```

### `LearnerStage::parse(raw: &str) -> LearnerStage`

Parses a saved or legacy stage name. Unknown values fall back to `Toddler`.

Params:
- `raw`: persisted stage string

Returns:
- Parsed `LearnerStage`

Example:

```rust
use sare_runtime::LearnerStage;

assert_eq!(LearnerStage::parse("student"), LearnerStage::Undergraduate);
assert_eq!(LearnerStage::parse("researcher"), LearnerStage::PhD);
```

### `LearnerStage::advance_threshold(&self) -> f64`

Minimum global solve rate needed to graduate from this stage.

Params:
- `self`: current stage

Returns:
- Solve-rate threshold in the range `0.0..=1.0`

Example:

```rust
use sare_runtime::LearnerStage;

assert!(LearnerStage::Graduate.advance_threshold() > LearnerStage::Elementary.advance_threshold());
```

### `LearnerStage::min_attempts(&self) -> u64`

Minimum total attempts needed before stage advancement is even considered.

Params:
- `self`: current stage

Returns:
- Required attempt count

Example:

```rust
use sare_runtime::LearnerStage;

assert_eq!(LearnerStage::Toddler.min_attempts(), 40);
```

### `LearnerStage::min_mastered_domains(&self) -> usize`

Minimum number of mastered domains needed before advancement from this stage.

Params:
- `self`: current stage

Returns:
- Count of mastered domains required

Example:

```rust
use sare_runtime::LearnerStage;

assert_eq!(LearnerStage::HighSchool.min_mastered_domains(), 6);
```

### `LearnerStage::next(&self) -> Option<LearnerStage>`

Returns the next stage, or `None` at `PhD`.

Params:
- `self`: current stage

Returns:
- `Some(next_stage)` or `None`

Example:

```rust
use sare_runtime::LearnerStage;

assert_eq!(LearnerStage::Toddler.next(), Some(LearnerStage::Preschooler));
assert_eq!(LearnerStage::PhD.next(), None);
```

## `DomainNode`

### `DomainNode::new(name: &str, prerequisites: Vec<String>, competence_threshold: f64) -> DomainNode`

Creates a domain entry. New nodes start locked, unmastered, with zero attempts and Leitner box `1`.

Params:
- `name`: domain identifier such as `"algebra"`
- `prerequisites`: names of prerequisite domains
- `competence_threshold`: solve-rate threshold required for mastery

Returns:
- Fresh `DomainNode`

Example:

```rust
use sare_runtime::DomainNode;

let node = DomainNode::new("algebra", vec!["arithmetic".into()], 0.6);
assert_eq!(node.name, "algebra");
assert!(!node.unlocked);
assert!(!node.mastered);
```

### `DomainNode::solve_rate(&self) -> f64`

Computes per-domain solve rate. If the node has zero attempts, this returns `0.0`.

Params:
- `self`: domain node

Returns:
- Solve rate as `successes / max(attempts, 1)`

Example:

```rust
use sare_runtime::DomainNode;

let node = DomainNode::new("logic", vec![], 0.75);
assert_eq!(node.solve_rate(), 0.0);
```

### `DomainNode::needs_review(&self) -> bool`

Returns whether a mastered domain is due for review based on its Leitner box and last review timestamp.

Params:
- `self`: domain node

Returns:
- `true` if review is due, otherwise `false`

Example:

```rust
use sare_runtime::DomainNode;

let node = DomainNode::new("logic", vec![], 0.75);
assert!(!node.needs_review());
```

### `DomainNode::record_attempt(&mut self, success: bool)`

Updates attempt counters and last-attempt timestamp.

Params:
- `success`: whether the latest attempt succeeded

Returns:
- Nothing

Example:

```rust
use sare_runtime::DomainNode;

let mut node = DomainNode::new("logic", vec![], 0.75);
node.record_attempt(true);
assert_eq!(node.attempts, 1);
assert_eq!(node.successes, 1);
```

### `DomainNode::record_review(&mut self, correct: bool)`

Updates spaced-repetition state. Correct review answers advance the Leitner box up to `5`; incorrect answers reset it to `1`.

Params:
- `correct`: whether the review answer was correct

Returns:
- Nothing

Example:

```rust
use sare_runtime::DomainNode;

let mut node = DomainNode::new("logic", vec![], 0.75);
node.mastered = true;
node.record_review(true);
assert_eq!(node.leitner_box, 2);
```

## `DevelopmentalCurriculum`

### `DevelopmentalCurriculum::new() -> DevelopmentalCurriculum`

Builds a fresh curriculum seeded with default domains and starting at `Toddler`.

Params:
- None

Returns:
- New in-memory curriculum

Example:

```rust
use sare_runtime::DevelopmentalCurriculum;

let curriculum = DevelopmentalCurriculum::new();
assert_eq!(curriculum.stage.name(), "toddler");
```

### `DevelopmentalCurriculum::load(db: &Db) -> anyhow::Result<DevelopmentalCurriculum>`

Loads the latest saved curriculum snapshot from SQLite. If no snapshot exists, it returns a seeded default curriculum.

Params:
- `db`: open SARE database handle

Returns:
- `Ok(curriculum)` or an error from storage/serialization

Example:

```rust
use sare_memory::Db;
use sare_runtime::DevelopmentalCurriculum;

let db = Db::open_in_memory()?;
let curriculum = DevelopmentalCurriculum::load(&db)?;
assert_eq!(curriculum.stage.name(), "toddler");
# Ok::<(), anyhow::Error>(())
```

### `DevelopmentalCurriculum::save(&self, db: &Db) -> anyhow::Result<()>`

Persists the curriculum snapshot under the `developmental_curriculum` scope.

Params:
- `db`: open SARE database handle

Returns:
- `Ok(())` on success

Example:

```rust
use sare_memory::Db;
use sare_runtime::DevelopmentalCurriculum;

let db = Db::open_in_memory()?;
let curriculum = DevelopmentalCurriculum::new();
curriculum.save(&db)?;
# Ok::<(), anyhow::Error>(())
```

### `DevelopmentalCurriculum::record_outcome(&mut self, domain: &str, success: bool) -> bool`

Records one learning outcome, updates global and per-domain stats, unlocks dependents when a domain is newly mastered, and may advance the stage.

Params:
- `domain`: domain name such as `"arithmetic"` or `"logic"`
- `success`: whether the task was solved successfully

Returns:
- `true` if that call caused the domain to become newly mastered, otherwise `false`

Example:

```rust
use sare_runtime::DevelopmentalCurriculum;

let mut curriculum = DevelopmentalCurriculum::new();
for _ in 0..5 {
    curriculum.record_outcome("arithmetic", true);
}

assert!(curriculum.domains["arithmetic"].mastered);
assert!(curriculum.domains["algebra"].unlocked);
```

### `DevelopmentalCurriculum::domains_due_for_review(&self) -> Vec<&DomainNode>`

Returns mastered domains that are due for spaced repetition.

Params:
- `self`: curriculum state

Returns:
- Borrowed list of review-due domains

Example:

```rust
use sare_runtime::DevelopmentalCurriculum;

let curriculum = DevelopmentalCurriculum::new();
let due = curriculum.domains_due_for_review();
assert!(due.is_empty());
```

### `DevelopmentalCurriculum::zpd_domains(&self) -> Vec<&DomainNode>`

Returns unlocked, not-yet-mastered domains that are also allowed by the current stage. This is the main "what should I practice now?" API.

Params:
- `self`: curriculum state

Returns:
- Borrowed list of current ZPD domains

Example:

```rust
use sare_runtime::DevelopmentalCurriculum;

let curriculum = DevelopmentalCurriculum::new();
let names: Vec<_> = curriculum.zpd_domains().iter().map(|d| d.name.as_str()).collect();
assert!(names.contains(&"arithmetic"));
assert!(!names.contains(&"physics"));
```

### `DevelopmentalCurriculum::status_json(&self) -> serde_json::Value`

Builds a dashboard-friendly JSON summary of the current curriculum, including stage metadata, available domains, ZPD domains, review-due domains, and per-domain details.

Params:
- `self`: curriculum state

Returns:
- JSON object for API or dashboard use

Example:

```rust
use sare_runtime::DevelopmentalCurriculum;

let curriculum = DevelopmentalCurriculum::new();
let status = curriculum.status_json();
assert_eq!(status["stage"], "toddler");
```

## 4. Common Patterns

### Pattern 1: Bootstrap or resume the curriculum from the DB

Use this in long-running services where you want continuity across restarts.

```rust
use sare_memory::Db;
use sare_runtime::DevelopmentalCurriculum;

let db = Db::open("data/sare.db")?;
let curriculum = DevelopmentalCurriculum::load(&db).unwrap_or_default();

println!("stage={}", curriculum.stage.display_name());
# Ok::<(), anyhow::Error>(())
```

### Pattern 2: Feed solve outcomes from a daemon loop

Use this when you already have per-task solve results and want curriculum adaptation over time.

```rust
use sare_runtime::DevelopmentalCurriculum;

let mut curriculum = DevelopmentalCurriculum::new();

let outcomes = [
    ("arithmetic", true),
    ("arithmetic", true),
    ("logic", false),
    ("logic", true),
];

for (domain, solved) in outcomes {
    let just_mastered = curriculum.record_outcome(domain, solved);
    if just_mastered {
        println!("newly mastered: {domain}");
    }
}
```

### Pattern 3: Ask the curriculum what to train next

Use `zpd_domains` for "train now" and `domains_due_for_review` for "review now".

```rust
use sare_runtime::DevelopmentalCurriculum;

let curriculum = DevelopmentalCurriculum::new();

let train_now: Vec<_> = curriculum
    .zpd_domains()
    .into_iter()
    .map(|d| d.name.clone())
    .collect();

let review_now: Vec<_> = curriculum
    .domains_due_for_review()
    .into_iter()
    .map(|d| d.name.clone())
    .collect();

println!("train={train_now:?} review={review_now:?}");
```

## 5. Gotchas

### Unknown domains still affect global stats

`record_outcome("made_up_domain", true)` increments global attempts and successes even if the domain does not exist in `domains`. That can distort stage advancement if callers pass inconsistent domain names.

### `load` trusts the stored snapshot shape

If the stored snapshot contains an empty or partial `domains` map, `load` does not currently re-seed missing default domains. A malformed snapshot can leave you with a valid object that has no useful ZPD.

### Stage gating is stricter than unlock gating

A domain can be `unlocked == true` but still not appear in `zpd_domains()` because the current learner stage is too low. That is intentional, but it surprises people on first read.

### `solve_rate()` returns `0.0` for untouched domains

There is no "unknown" or `Option<f64>` state here. Zero attempts look like zero success rate.

### Review state is time-based

`needs_review()` depends on wall-clock timestamps. Tests or local experiments that reuse old snapshots may suddenly show many domains as review-due.

### This module is not a truth engine

If upstream code marks bad answers as `success = true`, the curriculum will happily promote the wrong thing. Truth gating must happen before calling `record_outcome`.

### This module is not an honesty guarantee

It does not model deception, calibration, or self-reported uncertainty. Honest behavior depends on adjacent modules like verification, truth snapshots, and evaluation harnesses.

### This module is not AGI

It is a scheduler and progress tracker. It helps organize learning pressure, but it does not create grounded understanding on its own.

## 6. Related

This module works most directly with:

- `sare_runtime::solver`
  Produces the solve outcomes that should be fed into `record_outcome`.

- `sare_runtime::orchestrator`
  Owns the long-running runtime loop and is the natural place to persist the curriculum snapshot.

- `sare_runtime::curriculum`
  Handles broader lane allocation and task planning. `developmental_curriculum` is narrower and stage-focused.

- `sare_runtime::meta`
  Weakness reports and phase tracking can complement the stage model.

- `sare_runtime::goal_setter`
  Uses performance data to set explicit learning goals. This is often a companion signal to stage progression.

- `sare_runtime::forgetting_prevention`
  Protects what has already been learned; `developmental_curriculum` decides what should be learned next and what should be reviewed.

- `sare_memory::LearningRepo`
  Persists snapshots and exposes the DB-facing primitives used by `load` and `save`.

- `sare_api`
  Surfaces `status_json()` and other curriculum-adjacent state over HTTP for dashboards and operational debugging.

## When to reach for this module

Use it when you need a durable answer to "what stage is the learner at and what should it work on next?"

Do not use it when you need:

- truth verification
- task solving
- planning over multiple learning lanes
- concept induction
- honesty or safety guarantees
- evidence that the system is close to AGI
