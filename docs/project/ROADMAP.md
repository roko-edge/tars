# Project Roadmap and Engineering Organization

**Document type:** Internal project plan. Planned work is not part of the current
public API unless separately documented under [`docs/`](../README.md).

This document records active assignments, cross-functional responsibilities,
and integration rules for TARS development.

---

## What is the current v0.1.0 work?

The [v0.1.0 delivery plan](V0_DELIVERY_PLAN.md) records release evidence,
proposed hardening, and conflicts that need a maintainer disposition. The
[release contract](V0_CONTRACT.md) governs acceptance. This snapshot uses the
existing ownership assignments.

| Owner | Current assignment | Definition of done | Unblocks |
|---|---|---|---|
| Gustavo | [PARTIAL] Implement finite-difference gradient tests (`tests/grad_check.rs` — **implemented**), fix cross-layer seeded RNG initialization (`tests/math_tests.rs` — **implemented**), implement `Decision` rules (`Hardmax`, `Threshold`) and `Sequential::evaluate_accuracy` (`ModelReport::with_accuracy` / `with_ternary_accuracy` — **implemented via PR #69**); update `evaluate_accuracy`, `ModelReport::with_accuracy`, and `ModelReport::with_ternary_accuracy` to accept `Decision` by value (`impl Decision`, e.g. `Hardmax` without `&`, optionally with `impl<T: Decision + ?Sized> Decision for &T`) and add unit tests for `Decision` (**[PENDING]**), own tensor package WP-07 (element-wise kernels, `map`/`zip_map`, stride-aware traversal and shape diagnostics — **[PENDING]**, decision 2026-12-04), compute release statistics (McNemar and 95% CI — **[PENDING]**), and implement topology graph visualization in Graphviz (`src/view/` — **[PENDING]**). | WP-07 element-wise kernels closed (stride-aware traversal, shape diagnostics, `zip_map`); `Decision` (`Hardmax`, `Threshold`) separated from differentiable `Loss` and accepted by value (`model.evaluate_accuracy(&dataset, decision)` / `report.with_accuracy(&dataset, decision)`) with unit tests; numerical gradient check ($\epsilon \le 10^{-4}$) passing (verified); statistical interval and paired comparison generated; visualization entry point producing valid diagrams; math and evaluation tests pass. | Ergonomic task-agnostic model evaluation, tensor execution speed, mathematical gradient proof, research telemetry, and architectural visualization |
| Gildo | [PARTIAL] Stabilize `SoftmaxCE` log-sum-exp and fused `forward_and_backward`, streamline slice-based `backward`/`backward_with_delta`, batch loader, and `Adam`/`BGD` updates, and implement `Trainer` validation/checkpoints/LR schedules (**implemented**); settle remaining `MSE` slice cleanup, `DataMiniBatches` buffer reuse, and implementation of module-local `backward` with recursive composition mirroring `forward` (**[PENDING]**, contract confirmed 2026-12-04). [Current training API](../API.md#3-training-operations) | Verified gradients and consistent losses (verified), streamlined batching and optimizer updates (verified), finalized training API and `MSE`/buffer cleanups, and an architecture table rendered by `Display`. | Extensible composite backpropagation, clean training data flow, and high-level framework UX |
| Arthur | [PARTIAL] Implement `forward_q8_24` integer reference + unit tests in `src/export.rs`, `to_q8_24` round-half-to-even, validated `model.export_npu(dir)`, full 10,000-sample `test_data` Q8.24 scoring (`97.45%`, `9745/10000`), pipelined `epilogue.sv` + synchronous reset in `npu/src/`, exact word comparison (`got !== exp`) in `tb_parity.sv`, and `H = 128` wrapper default in `npu.sv` (**implemented and verified: `cargo test` 34 passed, `lint`, `test-core`, and `test-parity` `1000/1000` words exact**); add explicit QAT/STE step fixture (**[PENDING]**) and verify Urbana board timing closure on the pipelined RTL (**[PENDING]**). | Synthesizable RTL achieving timing closure on Urbana; bit-exact integer reference scoring all held-out test samples; `model.export_npu()` emitting valid `.mem` artifacts; small fixtures and release-shaped MNIST model passing exact parity with zero mismatched output words in `tb_parity.sv`; held-out fixed-point score reaching the ternary threshold (>90%). | Synthesizable hardware NPU on Urbana FPGA, verified Rust–RTL deployment artifacts, and release parity |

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
| TS-01 | `Loss` trait + `MSE` / `SoftmaxCE` (`forward`, `backward`, `forward_and_backward`) | Gildo | Implemented and passing (`tests/loss_tests.rs`, `tests/grad_check.rs`); `MSE` slice cleanup required for release |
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
