# Normative Specification: TARS v0.1.0 Release Contract (V0 Scope)

**Document type:** Project release target. The capabilities in this contract are not
claims about the current public library.

This document defines the normative scope, benchmark criteria, hardware-software capabilities,
visualization requirements, and research logging protocol for TARS Release v0.1.0 (v0).

---

## 1. Primary Benchmark Goal

**The flagship milestone of TARS v0.1.0 is solving the MNIST Handwritten Digit Recognition task.**

- **Input Dimension:** 784 features ($28 \times 28$ normalized grayscale pixels).
- **Output Dimension:** 10 classes ($0$ through $9$ softmax/one-hot logits).
- **Target Accuracy (f32 reference):** $\ge 95\%$ classification accuracy on the MNIST validation set for the floating-point model in Rust simulation.
- **Target Accuracy (ternary release gate):** $> 90\%$ for the ternary-quantized model, measured on the bit-exact inference path (identical to the NPU output by parity), reported with a 95% binomial confidence interval. The 90% threshold is pre-registered by this contract before any measurement.
- **Hardware Target:** Full inference of the trained and ternary-quantized MNIST model executing on the SystemVerilog NPU with bit-exact numeric parity.

---

## 2. Core Library Architecture and Functional Capabilities

TARS v0.1.0 must be structured as an elegant, clean Rust crate (`tars`) with a public API designed for future extensibility (ternary CNNs, `#![no_std]` embedded inference, GPU training via `cubecl`, and DAG topologies per [`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md)).

```text
tars/
├── src/
│   ├── lib.rs                   # Public crate re-exports and prelude
│   ├── math/                    # Tensor engine (strides, views, broadcasting, matmul)
│   ├── modules/                 # Module trait, Linear, Activations, Sequential
│   ├── model/                   # Model<M> container and IR graph extraction
│   ├── optim/                   # Tensorized Backprop, BGD, Adam, Xavier/He init
│   ├── quant/                   # Quantization engine (Q8.24 fixed-point & ternary {-1, 0, +1})
│   ├── export/                  # Hardware manifest & memory artifact generators (.mem)
│   ├── observe/                 # Observer trait, telemetry event stream, metrics
│   └── view/                    # Graphviz topology & node activation visualization
```

The `model/` container is deferred until a non-sequential topology exists (Section 6.1 and [`engineering/specs/MODEL_TRAIT.md`](../engineering/specs/MODEL_TRAIT.md)); manifest extraction is served by `Sequential` in the interim. The tensor engine lives at `src/tensor/`, `view/` remains outside the public module tree, and `observe/` (observer trait, telemetry) and He initialization are future work outside v0.1.0 (decided 2026-12-04).

### 2.1 Complete Tensor Engine (`src/tensor/`)

**Decided 2026-12-04:** v0.1.0 ships the surface that the training, export, and
evaluation paths consume. Operations outside it are deferred under the phase
boundary of [`engineering/specs/TENSOR.md`](../engineering/specs/TENSOR.md),
which owns their contract.

- N-dimensional contiguous and strided `Tensor` implementation with `Arc` storage.
- Compile-time element types on `Tensor<T>` (`f32` in the current phase; `T3` experimental; `i8` deferred), with `DType` as the one-byte wire tag derived from the element type, matching [`engineering/specs/TENSOR.md`](../engineering/specs/TENSOR.md). Q8.24 is strictly a serialization format of the exporter and is not an element type.
- Metadata-only `transpose`, shared storage with copy-on-write mutation, and `make_contiguous` materialization.
- Full-tensor reduction (`sum`); rank-zero and empty-extent behavior follows the tensor specification.
- Row-major `matmul`, `matvec`, and `outer` for float tensors. The mixed-precision ternary product remains an inference option with no release consumer.
- Element-wise `add`, `sub`, `mul`, `div`, `map`, and `map_mut`; stride-aware traversal and shape diagnostics are the WP-07 release cleanup.
- **Deferred beyond v0.1.0:** `slice`, `reshape`, `permute`, multidimensional broadcasting, axis reductions, `mean`, and the packed `T3` consumer. Each receives its contract in the tensor specification before implementation.

### 2.2 Quantization & Ternary Engine (`src/quant/`)
- **Q8.24 Fixed-Point Engine:** Quantization of continuous floats into signed 32-bit Q8.24 integers.
- **Ternary Quantization Engine ($\{-1, 0, +1\}$):** Weight quantization mapping parameters to ternary states $\{-W_0, 0, +W_0\}$ with scaling factor $W_0$.
- **Ternary Compute Operations:** Tensor-level mixed-precision dot products reducing continuous/fixed-point activations against ternary weights via conditional add/sub/zero accumulation. The packed `T3` tensor and its mixed product are inference options (Section 2.1; LOG-008 Decision 4); the release path evaluates through the scalar encoder and the integer reference.
- **Training Modes:** Training operates on latent `F32` master weights in all modes. The ternary training mode is quantization-aware: the forward pass evaluates against the quantized weight representation and the backward pass applies the straight-through estimator to the quantizer. Integer-only training is out of scope for v0.1.0.
- **Quantization-Aware Export:** Export the layer manifest, dense ternary
  weight codes (`wt.mem`), one Q8.24 scale per layer (`w0.mem`), Q8.24
  biases (`bias.mem`), and inference fixtures for the assembled wrapper.
  `program.mem` belongs to the programmable top in v0.1.1.
  [Artifact formats](../engineering/MEM_FORMAT.md) ·
  [LOG-008 scope decision](research/LOG-008-v0_governance_and_release_decisions.md#2-maintainer-decisions-november-2026)

### 2.3 Respective NPU Hardware (`npu/`)
- Multi-cycle **Layer Engine FSM** in SystemVerilog capable of processing $784 \to H \to 10$ layer shapes.
- The v0.1.0 MNIST release topology is $784 \to 128 \to 10$; the NPU wrapper parameters must match this shape.
- **Ternary-only release engine:** 2-bit dense ternary weights with conditional add/sub/zero accumulation, a Q8.24 activation substrate, and the per-layer scale $W_0$ applied in the epilogue before the bias. The dense Q8.24 weight mode is not implemented in the release engine; the single-layer Q8.24 prototype was replaced in the source tree by the ternary engine (October 2026) and is retained in repository history as the development substrate and as the synthesis baseline for resource and energy comparisons (maintainer decision, October 2026).
- Layer-descriptor modes are reserved: `mode = 0` (dense Q8.24, unused), `mode = 1` (dense ternary, release), `mode = 2` (reserved per `LOG-006`/`LOG-009`, unscheduled on the public roadmap), `mode = 3` (int8, future phase).
- Signed 64-bit accumulator for the full ternary dot product. The epilogue
  saturates after rescaling and again after bias addition.
  [Arithmetic contract](../engineering/specs/ARITHMETIC_Q8_24.md#32-accumulation)
- The assembled Tier 2 bench (`tb_parity.sv`) must compare against the
  independent Rust integer reference with zero mismatched output words.

### 2.4 Tensorized Analytical Backpropagation
- Pure tensor-based **analytical** gradient computation (`backward()`), eliminating all `Vec<Vec<f32>>` allocations. Per [`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md) (2026-12-26), `v0.1.0` ships with the verified `backward_with_delta` pass (`src/optim/grad.rs`), and polymorphic module-local `Module::backward` is deferred to the opening PR of `v0.2.0` alongside `Conv2d`/`MaxPool2d`. No operation-graph autodiff engine is included in v0.1.0 (deferred to v1.0+, Section 5).
- Quantizer gradients follow the straight-through estimator. Numerical
  gradient regressions compare the analytical weights and bias gradients
  against finite differences on the `F32` graph with quantization disabled.

---

## 3. Visualization and Observability Specifications

**Amended 2026-12-26 (`LOG-009`):** Deferred from `v0.1.0` to **`v0.1.1`** behind an optional `viz` Cargo feature; see [`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md) and [`VISUALIZATION.md`](../VISUALIZATION.md).

The visualization subsystem (`src/view/`) must enhance the topology renderer:

1. **Topology Graph Rendering:** Render neurons organized in layer columns (Input 784 $\to$ Hidden $H$ $\to$ Output 10, with configurable subsampling for display).
2. **Dynamic Node Activation Color Intensity:**
   - Each neuron vertex in the graph must visually encode its activation level $a \in [0, 1]$ (or normalized range).
   - The fill color hue is chosen per-network (e.g., deep cobalt blue or emerald green), while the **color intensity / saturation / alpha** scales dynamically with $a$:
     $$\text{Color}(a) = \text{RGBA}(\text{R}_{\text{base}}, \text{G}_{\text{base}}, \text{B}_{\text{base}}, \alpha = a)$$
3. **Edge Weight Rendering:** Edge stroke width and color polarity scale with $w_{ij}$ magnitude and sign.

---

## 4. Academic Research Logging Protocol (Paper Prerequisites)

To support the subsequent publication of an academic research paper on the TARS architecture and hardware-software co-design, all engineering discoveries, design trade-offs, and empirical results must be formally recorded.

### 4.1 Research Artifact Directory (`docs/project/research/`)

Every non-trivial engineering decision or discovery must produce a numbered log in
`docs/project/research/`:

```text
docs/project/research/
├── README.md                      # Index of research logs and paper outline
├── LOG-001-q8_24_truncation_error.md
├── LOG-002-ternary_quantization_loss.md
├── LOG-003-npu_accumulator_overflow.md
└── LOG-004-mnist_accuracy_vs_bitwidth.md
```

### 4.2 Research Log Requirements
Each log entry must follow a standardized academic structure:
1. **Title and Context:** Problem statement or hypothesis.
2. **Theoretical Formulation:** Mathematical equations or hardware state transition models.
3. **Empirical Benchmarks:** Numerical tables, accuracy graphs, or RTL cycle counts comparing alternatives.
4. **Conclusion & Architectural Implication:** Final decision and impact on TARS v0.1.0.

---

## 5. Future-Proofing Invariants (Preparing for v1.0+)

To ensure v0.1.0 abstractions seamlessly scale to ternary CNNs, residual DAG topologies, and automated hardware elaboration:

1. **Graph Agnosticism:** The `Module` trait must enforce `forward(&self, input: &Tensor) -> Tensor` without assuming 1D or 2D vector shapes.
2. **Tensor Dimensionality:** `Tensor` must support arbitrary rank $N \ge 1$ (e.g., $N \times C \times H \times W$ for ternary CNNs in `v0.2.0`).
3. **Intermediate Representation (IR):** The `HardwareManifest` exported by `Model` must represent layers as a directed acyclic graph (DAG) of tensor operations, not hard-coded linear chains.

---

## 6. Release Boundaries and Terminology

### 6.1 Version Boundaries

| Version | Scope |
|---|---|
| **v0.1.0** | MNIST $784 \to 128 \to 10$ with the f32 reference model ($\ge 95\%$) and the ternary release gate ($> 90\%$ on the bit-exact Q8.24 path); dense ternary NPU engine (`mode = 1`) with zero-mismatch parity; research logging (Section 4) and `crates.io` publication. Visualization (`viz`), recursive `Module::backward`, and Urbana `100 MHz` board wrapper closure are moved to `v0.1.1`/`v0.2.0` per [`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md). |
| **v0.1.1** | Programmable NPU top with sequencer, `program.mem`, and ping-pong activation banks (`tb_shell`), Urbana `100 MHz` timing closure (`WNS >= 0`), `tars-core` (`#![no_std]` pure integer/ternary inference), and optional `viz` feature (Section 3). |
| **v0.2.0 / v0.2.1** | **Ternary CNN co-design** ([`CNN_TERNARY.md`](../engineering/specs/CNN_TERNARY.md)): 4D `NCHW` tensors, recursive `Module::backward`, `Conv2d` (QAT/STE), `MaxPool2d`, `Flatten`, `forward_q8_24` conv reference (`v0.2.0`, MNIST 2D & Fashion-MNIST), followed by `conv_engine.sv` / `pool_engine.sv` RTL and Urbana synthesis (`v0.2.1`). |
| **v0.3.0** | GPU training via `cubecl` (Vulkan) with custom ternary kernels ([`engineering/FUTURE_TARGETS.md`](../engineering/FUTURE_TARGETS.md)), `BatchNorm2d` export folding, `GlobalAvgPool`, and CIFAR-10 benchmark. The golden reference stays CPU-deterministic. |
| **v1.0+** | `Model<M>` DAG topologies (`ResidualBlock`), manifest-to-RTL elaboration generator ([`NPU_SPECIALIZATION_PROPOSAL.md`](../engineering/NPU_SPECIALIZATION_PROPOSAL.md)), and SemVer 1.0 API stability. |

AdamW (`Adam::w`) is the reference optimizer for the v0.1.0 MNIST baseline.

### 6.2 Terminology

| Term | Meaning |
|---|---|
| Training mode | `F32` training or quantization-aware ternary training; both operate on latent `F32` master weights |
| Element type | The compile-time `T` of `Tensor<T>`: `f32` in the current phase, `T3` in the v0.1.0 arc, `i8` deferred; `DType` is the one-byte wire tag derived from `T` |
| Export format | Q8.24 words or dense ternary words written under `npu/data/` from the layer manifest |
| NPU mode | Layer-descriptor field: 0 (dense Q8.24, reserved), 1 (dense ternary, release), 2 (reserved per `LOG-006`/`LOG-009`, unscheduled), 3 (int8, future) |

An element type without an implementation cannot be constructed: absence is enforced
at compile time rather than diagnosed at runtime. The `i8` wire tag is retained for
artifact stability, under the same rule as the reserved descriptor `mode = 3`.

### 6.3 Research Claim Discipline

Published results must separate measured values, tool-derived estimates, and cited constants. Accuracy claims carry a 95% Wilson score interval for the binomial accuracy proportion (decided 2026-12-04) over the held-out test set and a paired comparison (exact conditional McNemar) between the f32 and ternary classifiers over identical inputs. Energy figures are estimates: exact operation counts and cycle counts from simulation, synthesis reports under a declared flow, and per-operation energy classes cited from the literature. Cycle-count parity between dense modes must not be presented as a latency advantage of ternary inference.
