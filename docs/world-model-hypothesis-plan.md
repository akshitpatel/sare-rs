# World-Model Hypothesis Phase

## Goal

Make world-model revision create concrete, deterministic learning pressure instead of only
changing summaries, weights, and queue heuristics.

## First-pass implementation

1. Add a deterministic `HypothesisEngine` in runtime.
2. Generate hypothesis probes from:
   - contradiction pairs
   - low-confidence / high-conflict beliefs
   - weak causal links
3. Feed those probes into task generation as:
   - `contradiction_probe`
   - `uncertainty_reduction`
4. Persist enough metadata in task payloads that later phases can measure:
   - repeated failures
   - source belief / causal link usefulness
   - domain-level uncertainty reduction

## Probe kinds

- `ContradictionResolution`
  - created from direct contradiction pairs in recent world-model deltas
- `BeliefStressTest`
  - created from beliefs with low confidence and meaningful counter-evidence
- `CausalMechanismTest`
  - created from causal links with low confidence or weak evidence count

## Why this phase matters

This moves the loop from:

`surprise -> summary -> queue pressure`

toward:

`surprise/contradiction -> explicit hypothesis -> concrete probe -> updated memory`

## Next follow-on steps

After this first slice:

1. Store per-hypothesis longitudinal outcomes.
2. Let successful probes merge/split beliefs and causal links.
3. Add hypothesis ranking by uncertainty reduction value.
4. Connect the best probes into curriculum planning directly.
