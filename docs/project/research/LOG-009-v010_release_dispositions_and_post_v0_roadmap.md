# Research Log LOG-009: v0.1.0 Release Dispositions and Post-v0 Public Roadmap

**Document type:** Engineering research log under the protocol defined in
[`V0_CONTRACT.md`](../V0_CONTRACT.md), Section 4.

**Status:** `[DECIDED]` Accepted maintainer decisions. Authoritative on commit
under the governance model of
[`LOG-008`](LOG-008-v0_governance_and_release_decisions.md).
**Date:** 2026-12-26.
**Baseline audited:** `main` @ `9559c38` (PRs `#69`–`#83`).

This log closes the remaining scope dispositions for tagging `v0.1.0` without
feature creep and establishes the public post-`v0.1.0` version sequence centered
on the programmable NPU top, `#![no_std]` embedded inference, ternary CNN
co-design, and GPU training via `cubecl`.

---

## 1. Context and Problem Statement

At revision `9559c38`, the core numerical and parity gates for `v0.1.0` are
implemented and observed:

- `cargo test` passes `41/41` tests across seven suites, including `MSE` slice
  migration (PR `#78`), `zip_map`/`zip_map_mut` (PR `#73`), `Decision` traits
  (PR `#69`), `ModelReport` JSON export (PR `#81`), and `Activation::Silu`
  validation rejection at NPU export (PRs `#82`–`#83`).
- `forward_q8_24` with round-half-to-even `to_q8_24` scores **`97.45%`
  (`9745/10000`)** on official MNIST `test_data` (`38.95%` sparsity, `15.68x`
  weight+parameter compression from `397.54 KB` to `25.36 KB`), and Tier 2
  `tb_parity.sv` passes **`1000/1000` exact Q8.24 words** (`got !== exp`) on
  `784 -> 128 -> 10`.
- Vivado 2025.2 synthesis on RealDigital Urbana (`xc7s50csga324-1`) after the
  pipelined `epilogue.sv` and synchronous reset refactor (PR `#79`) reduced LUT
  utilization from `10,434 (32.01%)` to **`3,538 (10.85%)`**, closed reset
  timing (`+4.282 ns`, `0` failing endpoints) and hold (`+0.065 ns`), and
  isolated the only residual setup bottleneck to the combinational `argmax`
  block inside the git-ignored local board wrapper (`WNS = -9.426 ns`,
  `Fmax ≈ 51 MHz`).

Three non-numerical scope items (`src/view/`, recursive `Module::backward`, and
the local board wrapper's `100 MHz` `argmax` timing closure) remained open in
`V0_CONTRACT.md` and `LOG-008`, threatening to stall the `v0.1.0` release tag.
In parallel, the post-`v0.1.0` roadmap required formal alignment around ternary
convolutional networks (`v0.2.0` / `v0.2.1`) and `#![no_std]` inference
(`v0.1.1`).

---

## 2. Maintainer Decisions (2026-12-26)

### Decision 1 — Visualization (`src/view/`) Deferred to `v0.1.1` Behind `viz` Feature `[DECIDED]`

- `src/view/` and its Graphviz topology renderer are **deferred from `v0.1.0`
  to `v0.1.1`**, gated behind an optional Cargo feature (`viz`).
- Unused visualization dependencies (`petgraph`, `yaml-rust2`) are scheduled
  for removal from the default `v0.1.0` dependency tree in
  [`Cargo.toml`](../../../Cargo.toml) before publishing to `crates.io`.
- **Amends:** [`V0_CONTRACT.md`](../V0_CONTRACT.md) §3 and
  [`LOG-008`](LOG-008-v0_governance_and_release_decisions.md) (2026-12-04
  amendment, item 4). See [`VISUALIZATION.md`](../../VISUALIZATION.md).

### Decision 2 — Recursive `Module::backward` Deferred to `v0.2.0` `[DECIDED]`

- `v0.1.0` ships with the verified analytical `backward` / `backward_with_delta`
  implementation in [`src/optim/grad.rs`](../../../src/optim/grad.rs) (covered
  by `tests/grad_check.rs` and `tests/backward_characterization.rs`).
- Migrating to polymorphic, module-local `Module::backward` with per-layer
  traces is scheduled as the **opening PR of `v0.2.0`**, where `Conv2d` and
  `MaxPool2d` directly require per-module trace state (e.g., `argmax` indices
  and `im2col` shapes).
- **Amends:** [`LOG-008`](LOG-008-v0_governance_and_release_decisions.md)
  (2026-12-04 disposition) and
  [`V0_DELIVERY_PLAN.md`](../V0_DELIVERY_PLAN.md) §3.2.1 / §4.

### Decision 3 — Urbana `100 MHz` Board Timing Closure Scoped to `v0.1.1` `[DECIDED]`

- Full post-route `100 MHz` (`WNS >= 0 ns`) timing closure on the local
  RealDigital Urbana (`xc7s50csga324-1`) board wrapper is **scoped to
  `v0.1.1`** alongside the programmable top (`program.mem` + sequencer +
  ping-pong activation banks).
- Rationale: the versioned NPU core primitives (`epilogue.sv`, `layer_engine.sv`)
  already achieved `~3x` LUT reduction and zero reset/hold failures under
  Vivado 2025.2; only the local wrapper's combinational `argmax` remains to be
  pipelined/registered.
- **Amends:** [`LOG-008`](LOG-008-v0_governance_and_release_decisions.md)
  (2026-12-04 amendment, item 3 — `model.export_npu` stays in `v0.1.0`, already
  implemented in PR `#79`).

### Decision 4 — Public Post-`v0.1.0` Version Sequence and Scope Boundary `[DECIDED]`

Public TARS focuses strictly on **feedforward dense and ternary convolutional
co-design**, synthesizable FPGA NPU RTL, `#![no_std]` embedded integer
inference, and GPU training via `cubecl`. The authoritative public version
ladder is:

| Version | Public Scope | Primary Gate |
|---|---|---|
| **`v0.1.0`** | Dense ternary MNIST MLP (`784 -> 128 -> 10`), bit-exact Q8.24 parity, `crates.io` publication (no new features) | Unit tests for `src/export.rs` + STE fixture; Wilson 95% CI + exact McNemar (`F32` vs. `Q8.24`); `tb_parity` `0` mismatches; clean `cargo publish --dry-run` |
| **`v0.1.1`** | Programmable NPU top (`program.mem` + sequencer + ping-pong SRAM, Tier 3 `tb_shell`), Urbana `100 MHz` timing closure (`WNS >= 0`), `tars-core` (`#![no_std]` pure integer/ternary inference), optional `viz` feature | `tb_shell` `0` mismatches; Urbana `100 MHz` post-route closure; `tars-core` builds for `no_std` targets |
| **`v0.2.0`** | Ternary CNN software runtime: 4D `NCHW` tensors (`reshape`, `permute`, `slice`), recursive `Module::backward`, `Conv2d` (QAT + STE), `MaxPool2d`, `Flatten`, `forward_q8_24` convolutional oracle | Numerical gradient check ($\epsilon \le 10^{-4}$); MNIST 2D `>= 98.0%` and Fashion-MNIST `>= 85.0%` (Q8.24 bit-exact) with `<= 3 KiB` packed weights (`TARS-CNN-Tiny`) |
| **`v0.2.1`** | Ternary CNN NPU RTL (`conv_engine.sv`, `pool_engine.sv`) reusing `t3_dec.sv`, `pe.sv`, and `epilogue.sv` (with optional per-channel `w0[c_out]` bank), Tier 1/2 CNN parity, Urbana XC7S50 synthesis | `tb_parity_conv` `0` mismatched words on trained MNIST/Fashion-MNIST CNN; Urbana synthesis with `0` DSPs in the PE array |
| **`v0.3.0`** | GPU training via `cubecl` (`vulkan`, compile-time feature-gated; CPU golden reference preserved), `BatchNorm2d` export folding, `GlobalAvgPool`, CIFAR-10 benchmark | `>= 10x` training speedup vs. 1-thread CPU; CIFAR-10 `>= 78.0%` (Q8.24 bit-exact) with `<= 16 KiB` packed weights |
| **`v1.0.0`** | `Model<M>` DAG topologies (`ResidualBlock`), manifest-to-RTL generator (`NPU_SPECIALIZATION_PROPOSAL.md`), SemVer 1.0 API stability | Bit-exact residual skip-add in Q8.24; automated RTL elaboration from hardware manifest |

**Scope clarification:** Earlier exploratory mentions of recurrent/continuous-time
architectures (CfC, Neural ODEs) and sparse token RTL implementation (`mode = 2`)
are **unscheduled from the active public roadmap**. Dated logs
[`LOG-006`](LOG-006-ternary_zero_skipping_encoding.md) and
[`LOG-007`](LOG-007-v0_execution_mode_phasing.md) are preserved unchanged as
historical design records, and the descriptor `mode = 2` / `mode = 3` values
remain reserved for wire-format stability.

---

## 3. Remaining `v0.1.0` Closure Checklist (Pre-Tag)

No new architectural features are admitted before the `v0.1.0` tag. Tagging
requires closing these exact remaining items on `main`:

1. **`src/export.rs` unit tests + explicit STE fixture** (Arthur): `#[cfg(test)]`
   coverage for `to_q8_24` (ties-to-even, saturation), `epilogue_q8_24` (negative
   arithmetic floor `-1 * 0.5 -> -1`, pre/post-bias saturation),
   `validate_npu_model` error cases, hand-calculated `forward_q8_24`, and a
   deterministic QAT/STE step regression test.
2. **Release statistics & API polish** (Gustavo): `wilson_ci_95` and exact
   conditional two-sided McNemar `p`-value comparing frozen `F32` vs. bit-exact
   `Q8.24` on identical `10,000` `test_data` IDs; by-value `impl Decision`
   ergonomics; fix silent write error suppression (`let _ =`) in
   `ModelReport::export_json`.
3. **Batch loader cleanup** (Gildo): reusable batch buffers in
   `DataMiniBatches` and configurable `.shuffle_seed(...)` on `Trainer`.
4. **Crate packaging hygiene** (Arthur): crates.io metadata (`description`,
   `license`, `repository`, `readme`, `keywords`, `categories`, `exclude`) and
   removal of unused `petgraph`/`yaml-rust2` default dependencies in
   `Cargo.toml`, verified by `cargo publish --dry-run`.

---

## 4. Related Records

| Record | Relationship |
|---|---|
| [`FUTURE_PLAN_2027.md`](../FUTURE_PLAN_2027.md) | Operational milestones, team ownership, evaluation protocol, and 3-wave launch plan |
| [`CNN_TERNARY.md`](../../engineering/specs/CNN_TERNARY.md) | Target software and RTL specification for `v0.2.0` and `v0.2.1` |
| [`V0_CONTRACT.md`](../V0_CONTRACT.md) | Updated release acceptance criteria and version boundaries |
| [`FUTURE_TARGETS.md`](../../engineering/FUTURE_TARGETS.md) | Execution targets and invariance rules aligned with Decision 4 |
| [`STATUS.md`](../STATUS.md) | Audited implementation snapshot at `9559c38` |
