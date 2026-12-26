# Network Visualization

**Status:** `[DECIDED — deferred to v0.1.1]` per
[`LOG-009`](project/research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md#2-maintainer-decisions-2026-12-26).

No `visualization` binary is currently present in `src/bin/`. The graph helpers
under `src/view/` are retained in the source tree and `src/lib.rs` leaves them
outside the public module exports for `v0.1.0`.
[Public modules](../src/lib.rs)

## What is planned for `v0.1.1`?

The visualization subsystem (subsampled layer layout, activation intensity, and
signed weight styling) is scheduled for **`v0.1.1`** behind an optional `viz`
Cargo feature so that the default `v0.1.0` crate stays lean without pulling
unused graph/YAML dependencies.
[Visualization requirements](project/V0_CONTRACT.md#3-visualization-and-observability-specifications) ·
[Release dispositions](project/research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md)

The engineering proposal records the graph representation and observer
design. The Rust development shell includes Graphviz for that work.
[Observability proposal](engineering/OBSERVABILITY_PROPOSAL.md) ·
[Development shells](GETTING_STARTED.md#1-environment)
