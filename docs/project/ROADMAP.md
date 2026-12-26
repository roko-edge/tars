# Project Roadmap and Engineering Organization

**Document type:** Internal project plan. Planned work is not part of the current
public API unless separately documented under [`docs/`](../README.md).

This document records active assignments, cross-functional responsibilities,
and integration rules for TARS development.

---

## What is the current v0.1.0 work?

The [v0.1.0 delivery plan](V0_DELIVERY_PLAN.md) records release evidence,
proposed hardening, and conflicts. [`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md)
closes the remaining `v0.1.0` scope dispositions and sets the post-`v0.1.0`
public version ladder; see [`FUTURE_PLAN_2027.md`](FUTURE_PLAN_2027.md) for
`v0.1.1` through `v1.0.0` milestones. The [release contract](V0_CONTRACT.md)
governs acceptance.

| Owner | Current assignment (`v0.1.0` closure) | Definition of done | Unblocks |
|---|---|---|---|
| Gustavo | [PARTIAL] Implemented `tests/grad_check.rs`, cross-layer seeded RNG (`tests/math_tests.rs`), `Decision` (`Hardmax`, `Threshold`, PR `#69`), WP-07 `zip_map`/`zip_map_mut` (PR `#73`), `mcnemar_statistic`/`contingency_matrix` (PR `#75`), and `ModelReport::export_json` (PRs `#80`–`#81`); remaining for `v0.1.0`: add `wilson_ci_95` and exact conditional McNemar `p`-value (`F32` vs. `Q8.24` on `test_data`), accept `Decision` by value (`impl Decision`), and propagate write errors in `ModelReport::export_json` (**[PENDING]**). Graphviz `src/view/` is deferred to `v0.1.1` behind the optional `viz` feature (`LOG-009`). | Wilson 95% CI and exact McNemar `p`-value reported over identical held-out `test_data` IDs; `Decision` accepted by value with unit tests; `export_json` propagates `io::Result`; all math/stats tests pass. | Release statistical proof, ergonomic evaluation API, and clean JSON reporting |
| Gildo | [PARTIAL] Stabilized `SoftmaxCE` log-sum-exp and fused `forward_and_backward`, slice-based `MSE` (PR `#78`), `backward_characterization` tests (PR `#77`), `backward_with_delta`, `Adam`/`BGD` slice updates, and `Trainer` validation/checkpoints/LR schedules (**implemented**); remaining for `v0.1.0`: `DataMiniBatches` batch-buffer reuse and configurable `.shuffle_seed(...)` (**[PENDING]**). Polymorphic `Module::backward` is deferred to the opening PR of `v0.2.0` alongside `Conv2d`/`MaxPool2d` (`LOG-009`). [Current training API](../API.md#3-training-operations) | Reusable batch buffers and configurable shuffle seed verified by unit/integration tests; training suite green. | Allocation-lean training loop and reproducible seed control for `v0.1.0`, preparing N-D batching for `v0.2.0` |
| Arthur | [PARTIAL] Implemented `forward_q8_24`, `to_q8_24` round-half-to-even, `validate_npu_model`/`export_npu`, full 10,000-sample `test_data` Q8.24 scoring (`97.45%`, `9745/10000`), pipelined `epilogue.sv` + synchronous reset in `npu/src/` (PR `#79`), `SiLU` export guard (PR `#83`), and exact `tb_parity.sv` (`1000/1000` words on `H = 128`); remaining for `v0.1.0`: add `#[cfg(test)]` unit tests in `src/export.rs`, explicit QAT/STE step fixture, and `Cargo.toml` publication metadata + unused `petgraph`/`yaml-rust2` cleanup (**[PENDING]**). Urbana `100 MHz` wrapper `argmax` closure is scoped to `v0.1.1` (`LOG-009`). | `src/export.rs` unit tests and STE fixture green; `cargo publish --dry-run` clean; `lint`, `test-core`, and `test-parity` green on release SHA; `v0.1.0` tagged and published. | Verified Rust–RTL deployment artifacts and `crates.io` `v0.1.0` launch |
| João Pedro | [PARTIAL] Implemented `Activation::Silu` forward and non-monotonic derivative in `backward_with_delta` (PR `#82`); next: add numerical finite-difference gradient check for `SiLU` in `tests/grad_check.rs` (**[PENDING]**), then own `MaxPool2d`/`Flatten`/Fashion-MNIST fixtures in `v0.2.0` ([`FUTURE_PLAN_2027.md`](FUTURE_PLAN_2027.md)). | `SiLU` finite-difference gradient check ($\epsilon \le 10^{-4}$) passing in `tests/grad_check.rs`. | Complete gradient verification across all shipped activations and readiness for `v0.2.0` CNN layers |

For v0.1.0, Gildo must close tensor packages WP-01, WP-03 through WP-05, and
WP-10 through WP-13. Gustavo owns WP-07, on which WP-09 and WP-11 depend.
WP-09 and WP-11 stay with Gildo; their acceptance runs after WP-07 lands
(2026-12-04). The package dependencies and test matrix define closure. [Tensor packages](TENSOR_PHASE_B.md#3-work-package-decomposition) ·
[Test matrix](TENSOR_PHASE_B.md#5-test-matrix)

---

## 1. System Vision and Boundaries

TARS is a TinyML co-design stack: quantization-first models with ternary weights,
inference on microcontroller-class CPUs and the ternary NPU, and training on
commodity GPUs. Capabilities that can be resolved at compile time — element types,
operation availability, and mixed-precision signatures — are resolved statically.
TARS unifies an experimental deep learning engine written in Rust with a synthesizable
hardware neural processing unit (NPU) specified in SystemVerilog.

```text
┌─────────────────────────────────────────────────────────────┐
│                        RUST RUNTIME                         │
│                                                             │
│   Model<M> ──► Module Composition ──► Tensor Engine         │
│        │                                     ▲              │
│        ▼ (Train)                             │ (Verify)     │
│   Analytic Backprop ──► Optimizer (BGD) ─────┘              │
│        │                                                    │
│        ▼ (Export)                                           │
│   Hardware Manifest + Q8.24 Memory Artifacts (.mem)         │
└──────────────────────────────┬──────────────────────────────┘
                               │ File / IPC Boundary
┌──────────────────────────────▼──────────────────────────────┐
│                    SYSTEMVERILOG NPU (DUT)                  │
│                                                             │
│   Memory Controller ──► Layer Engine FSM ──► MAC Array       │
│                                                   │         │
│   Self-Checking Testbench (Bit-Exact Parity) ◄────┘         │
└─────────────────────────────────────────────────────────────┘
```

The system requires strict parity between software inference and RTL simulation.
To achieve this without blocking parallel velocity, work is distributed across three
core engineers with explicit cross-domain intersections.

---

## 2. Engineering Matrix and Cross-Functional Intersections

Work is structured around five primary intersections where each domain features an
**Owner** (responsible for design and delivery) and a **Peer Reviewer** (responsible
for review and verification).

```text
                [ GUSTAVO ]
      Stochasticity, Numerics, Testing & Analytics
                  /         \
   Intersection 1 /           \ Intersection 5
 (Network Arch.)/             \(Stochastics & Benchmarks)
               /               \
        [ GILDO ] ─────────── [ ARTHUR ]
 Engine, Backprop &           NPU, Hardware Tests &
 NPU RTL Reviewer             Systems Integration
        \                       /
   Intersection 2 \           / Intersection 4
  (Tensor Core)  (Owner:     (NPU & Parity)
                  Gildo)    /
               \           /
            Intersection 3
        (Compute & Backprop)
```

### Intersections Specification

| Intersection | Subsystem | Lead (Owner) | Peer Reviewer | Joint Scope & Deliverables |
| --- | --- | --- | --- | --- |
| **1** | **Network Architecture (`Model` vs `Sequential`)** | Arthur | Gustavo | `Module` trait definition, parameter tracking, topologically ordered IR extraction, and deprecation of monolithic `Sequential`. |
| **2** | **Tensor Core, Layout & Data Types** | Gildo (Layout) / Gustavo (DType) | Gustavo / Gildo | Strided memory layout, zero-copy views (`strides`, `offset`), multidimensional broadcasting rules, and copy-on-write semantics (Gildo); the typed element layer (`Tensor<T>`: `f32` in the current phase, `T3` in the v0.1.0 arc), the `DType` wire tag, ternary storage representations, and mixed-precision operations (Gustavo). The `i8` element type is deferred beyond v0.1.0, and Q8.24 remains an export-only serialization format. |
| **3** | **Compute Engine, Tensorized Backprop & Quantization** | Gildo (Float) / Gustavo (Ternary) | Arthur / Gildo | Batched tensor float arithmetic (`matmul`, element-wise), elimination of `Vec<Vec<f32>>`, and tensorized analytical backprop (Gildo); ternary weight kernels, mixed-precision `matmul` ($\text{act} \times \text{ternary}$), and ternary quantizer logic (Gustavo). |
| **4** | **NPU Co-Processor, Parity & Ternary RTL** | Arthur | Gildo | Dense ternary layer engine over Q8.24 activations, signed 64-bit accumulation and epilogue saturation, Tier 1 hand-calculated checks, and exact Rust–RTL parity in Tier 2. The original Q8.24 weight prototype remains a historical synthesis baseline. |
| **5** | **Stochasticity, Numerical Controls & Benchmark Analytics** | Gustavo | Gildo | Deterministic PRNG harness, random weight initialization algorithms (Xavier/Glorot, He/Kaiming, ternary), Rust test suite, dataset loading, metric computation, and empirical research analysis. |

### Domain Responsibility Summary

- **Arthur** owns NPU microarchitecture (`layer_engine.sv`, `pe.sv`, `epilogue.sv`, `t3_dec.sv`, `npu_pkg.sv`), the synthesizable Urbana FPGA target (Spartan-7 / Vivado synthesis, pin constraints, clocking, timing closure), hardware testing (`npu/tests/tb.sv`, `tb_core.sv`), Verilator linting, VCD tracing, `Module` trait design, the high-level `model.export_npu()` method and layer-manifest format contract, the Track T quantizer and QAT engine (TS-04), the bit-exact golden inference model and golden vector export (TS-05), and the deferred `Model<M>` container. He supplies raw hardware metrics (cycle latency, resource utilization, parity outcomes) to Gustavo for benchmark aggregation.
- **Gustavo** owns stochastic weight generation (seeded PRNG, Xavier/He, ternary sampling), numerical controls (gradient validation with $\epsilon \le 10^{-4}$ in `tests/grad_check.rs`), automated Rust test suite for the stochasticity surface (`tests/`, `cargo test`), MNIST dataset ingestion, statistical evaluation harness (Wilson 95% CI, confusion matrix, paired McNemar), benchmark analytics aggregation for research publications (`tars-research`), tensor package WP-07 (element-wise kernels and `map`/`zip_map`), discrete `Decision` rules (`Hardmax`, `Threshold`) separated from `Loss`, model evaluation methods on `Sequential`/`Module`, and the planned topology graph visualization in Graphviz.
- **Gildo** owns the float tensor engine's storage, view, and product surface (WP-01, WP-03–05, WP-09–10, WP-12–13), recursive `backward` matching `forward` composite descent, losses and optimizers (including Adam moment streamlining), the streamlined batch loader, the high-level `Trainer` ergonomics, the `Display` implementation for `Sequential`, the MNIST runner (`examples/mnist.rs`), and the exporter implementation against the maintainer's contract. He reviews the NPU FSM, saturation logic, and parity co-simulation, and supplies profiling data to Gustavo.

---

## What are the training work packages?

The work-package IDs identify assignments. The delivery plan owns their
verification steps and the release contract owns acceptance.
[Training verification](V0_DELIVERY_PLAN.md#22-how-do-we-restore-trustworthy-training-pending) ·
[Release contract](V0_CONTRACT.md)

The training stack delivers the software capabilities required to train, quantize, and verify the $784 \to 128 \to 10$ MNIST network on the release path. Interfaces are frozen in [`TRAINING.md`](../engineering/specs/TRAINING.md) and [`QUANT.md`](../engineering/specs/QUANT.md).

| WP | Scope | Owner | Exit condition |
|---|---|---|---|
| TS-01 | `Loss` trait + `MSE` / `SoftmaxCE` (`forward`, `backward`, `forward_and_backward`) | Gildo | Closed: both `SoftmaxCE` and `MSE` (PR `#78`) operate over contiguous slices (`tests/loss_tests.rs`, `tests/grad_check.rs` passing) |
| TS-02 | Batch loader: `Data` → batches with seeded shuffle; batch size parameter; epoch loop | Gildo | Implemented (`DataMiniBatches` slice gather); batch-buffer reuse required for release; configurable `Trainer` seed pending |
| TS-03 | `Optimizer::step(&mut Sequential,&Grad)` with AdamW as the v0.1.0 reference optimizer | Gildo | `BGD` and `Adam` (`Adam::w`) functional and slice-based; AdamW matches the MNIST release baseline |
| TS-04 | Quantizer (absmean + threshold + STE) + QAT engine (quantized-weight forward, STE backward) | Arthur | QAT functional (`97.46%` float-projected MNIST ternary accuracy on `784 → 128 → 10` — a float diagnostic, not the release fixed-point score); quantizer tie rules closed (2026-12-04); explicit STE step fixture pending |
| TS-05 | Bit-exact integer reference, validated export, and `tb_parity` | Arthur | Closed: `to_q8_24` ties-to-even, `forward_q8_24` + unit tests, `validate_npu_model`/`export_npu`, and exact `tb_parity` pass `1000/1000` words on pipelined `npu.sv` (`H = 128`, `784 → 128 → 10`; `cargo test`, `lint`, `test-core`, and `test-parity` verified) |
| TS-06 | MNIST release evidence: held-out evaluation (Gustavo), float accuracy $\ge 95\%$ (Gildo), fixed-point ternary accuracy $> 90\%$ and parity (Arthur), 95% Wilson score interval and paired comparison (Gustavo) | all three | Partial: Arthur's 10,000-sample Q8.24 evaluation verified at `97.45% (9745/10000)` with `1000/1000` exact RTL parity; 95% Wilson CI + paired McNemar on held-out `test_data` remain pending (Gustavo) |

---

## 4. Engineering Invariants and Anti-Regression Policy

1. **Continuous Verification:** The legacy training path must remain functional until XOR convergence on the tensor backend is verified against the golden characterization fixtures.
2. **Deterministic Reproducibility:** Every automated test, benchmark, and experiment must initialize PRNG state with a hard-coded seed.
3. **Interface Authority:** Design standards and modifications to public structs or traits in `src/math/` or `src/modules/` are set by the maintainer, recorded with date in research logs, with zero sign-off ceremony.
4. **Hardware-Software Synchronization:** Standards are defined by the maintainer. Design decisions are recorded with date in the research log; implementation and documentation move in one revision. Any modification to numeric representation, scaling, or rounding behavior requires simultaneous updates to `src/export.rs`, documentation, and the NPU RTL (`npu/src/epilogue.sv`, `npu/src/layer_engine.sv`, `npu/src/t3_dec.sv`). No sign-off ceremony: the maintainer decides, the history records.
5. **Empirical Data Provenance:** All published benchmarks, convergence metrics, and research claims must be generated from version-controlled fixtures managed under `docs/project/research/` with documented random seeds.
