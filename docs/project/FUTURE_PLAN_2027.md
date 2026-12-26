# TARS Future Plan (2027+): Milestones, Evaluation, Launch, and Goals

**Document type:** Internal project plan (public-sanitized). Planned
capabilities are not part of the current public API until implemented and
verified.
**Status:** `[DECIDED]` version ladder and `v0.1.0` dispositions per
[`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md);
operational schedule and KPIs `[PROPOSED]`.

> [!IMPORTANT]
> **Release discipline:** no new architectural feature (including ternary CNN
> code) merges into `main` until **`v0.1.0`** is tagged, verified end-to-end,
> and published on `crates.io`.

---

## 1. What is the phased version roadmap?

| Phase | Target Window | Scope | Binary Exit Gate |
|---|---|---|---|
| **Phase 0 — `v0.1.0`** | **Jan 2027** | Freeze and ship dense ternary MNIST MLP (`784 -> 128 -> 10`); zero new features | `cargo test` green including `src/export.rs` unit tests + STE fixture; Wilson 95% CI + exact McNemar (`F32` vs. `Q8.24`); `tb_parity` `0` mismatches; `Cargo.toml` metadata clean & `cargo publish --dry-run` green; leak scan clean; tag `v0.1.0` + `crates.io` release |
| **Phase 1 — `v0.1.1`** | **Feb–Apr 2027** | Programmable NPU top (`program.mem` + sequencer + ping-pong SRAM, Tier 3 `tb_shell`), Urbana `100 MHz` timing closure (`argmax` pipelined), `tars-core` (`#![no_std]`), optional `viz` feature | `tb_shell` `0` mismatches; Urbana `xc7s50csga324-1` `WNS >= 0 ns` @ `100 MHz`; `tars-core` compiles with `--no-default-features` on `no_std` embedded targets; Paper 1 CSVs + draft in `tars-research` |
| **Phase 2 — `v0.2.0`** | **Apr–Jul 2027** | **Ternary CNN software stack** ([`CNN_TERNARY.md`](../engineering/specs/CNN_TERNARY.md)): 4D `NCHW` tensors, recursive `Module::backward`, `Conv2d` (QAT + STE), `MaxPool2d`, `Flatten`, `forward_q8_24` conv oracle | `tests/grad_check_cnn.rs` passes ($\epsilon \le 10^{-4}$); `TARS-CNN-Tiny` achieves **`>= 98.0%`** (MNIST 2D) and **`>= 85.0%`** (Fashion-MNIST) in bit-exact Q8.24 with **`<= 3 KiB`** packed weights |
| **Phase 3 — `v0.2.1`** | **Jul–Sep 2027** | **Ternary CNN NPU RTL:** `conv_engine.sv` + `pool_engine.sv` reusing `t3_dec.sv`/`pe.sv`/`epilogue.sv`, optional per-channel `w0[c_out]` bank, Tier 1/2/3 CNN parity, Urbana XC7S50 synthesis | `make -C npu lint`, `test-core-cnn`, and `test-parity-conv` report **`0` mismatched words**; post-route Vivado metrics (`0` PE DSPs, `WNS >= 0`) archived in `tars-research/data/` |
| **Phase 4 — `v0.3.0`** | **Sep–Nov 2027** | **GPU training via `cubecl` (`vulkan`)** ([`FUTURE_TARGETS.md`](../engineering/FUTURE_TARGETS.md)), `BatchNorm2d` algebraic export folding, `GlobalAvgPool`, CIFAR-10 benchmark | `>= 10x` training wall-time speedup over 1-thread CPU; CIFAR-10 **`>= 78.0%`** (Q8.24 bit-exact) in `<= 16 KiB` packed weights with `0` RTL parity mismatches |
| **Phase 5 — `v1.0.0`** | **Dec 2027+** | `Model<M>` DAG (`ResidualBlock`), manifest-to-RTL elaboration generator ([`NPU_SPECIALIZATION_PROPOSAL.md`](../engineering/NPU_SPECIALIZATION_PROPOSAL.md)), SemVer 1.0 stability | Bit-exact Q8.24 skip-add residual block in Rust and RTL; automated RTL elaboration from hardware manifest |

---

## 2. How is work divided across the team?

Active contributors and primary domains:

| Contributor | Primary Domain | Q1 (`v0.1.0` -> `v0.1.1`) | Q2–Q3 (`v0.2.0` -> `v0.2.1` CNN) | Q4 (`v0.3.0` -> `v1.0.0`) |
|---|---|---|---|---|
| **Arthur** (`arthur-og`) | Maintainer, NPU RTL, quantization, export, parity, releases, UFCA papers | `src/export.rs` unit tests + STE fixture; `LOG-009` + sanitization + `v0.1.0` publish; programmable top + Urbana `100 MHz`; `tars-core` `#![no_std]` | `forward_q8_24` conv oracle; per-layer vs. per-channel $W_0$ ablation + BN folding; `conv_engine.sv` + `tb_parity_conv.sv`; Urbana synthesis; Paper 2 | `cubecl` (`vulkan`) kernel integration architecture + manifest-to-RTL generator |
| **Gustavo** (`santos-ag`) | Statistics, evaluation, visualization, tensor kernels | `wilson_ci_95` + exact McNemar (`F32` vs. `Q8.24`); by-value `Decision`; `export_json` error fix; `viz` feature gate | 4D tensor ops (`reshape`, `permute`, `slice`, `im2col`/`col2im` CPU); multi-seed statistical harness; 1-thread CPU benchmark vs. Burn/Candle/PyTorch | Evaluation telemetry & publication plots |
| **Gildo** (`GildoALJ`) | Training runtime, `Module::backward`, batching, optimizers | `DataMiniBatches` buffer reuse + `.shuffle_seed(...)`; remaining tensor WPs | Recursive `Module::backward` with per-layer traces; N-D `Data`/`Batch`; `Conv2d` (forward/backward/QAT) and `BatchNorm2d` | `Trainer` GPU backend integration + `Model<M>` |
| **João Pedro** (`jp-snsilva`) | Feedforward modules, activations, datasets, numerical tests | Numerical gradient check for `SiLU` + example cleanup | `MaxPool2d`, `AvgPool2d`/`GlobalAvgPool`, `Flatten`, `tests/grad_check_cnn.rs`, Fashion-MNIST loader, `examples/mnist_cnn.rs` | CIFAR-10 loader, deep CNN examples, tutorials |

---

## 3. How will models and hardware be evaluated?

Every published number follows [`V0_CONTRACT.md` §6.3](V0_CONTRACT.md#63-research-claim-discipline)
and [`EXPERIMENTS.md`](../EXPERIMENTS.md#how-should-benchmark-runs-be-recorded-proposed):
measured values, tool estimates, and literature constants are always labeled
separately, and every figure traces to a committed CSV + commit SHA + fixed seed
+ reproducible command in `tars-research/data/`.

### 3.1 Pre-registered Benchmark Ladder

| Release | Dataset (official test split) | Model | F32 Ref Gate | Ternary Q8.24 Gate | Packed 2-bit Weights Gate | RTL Parity Gate |
|---|---|---|---:|---:|---:|---|
| `v0.1.0` | MNIST (`10,000`) | `MLP 784 -> 128 -> 10` | `>= 95.0%` | `> 90.0%` *(observed: `97.45%`)* | `<= 26 KiB` *(observed: `25.36 KiB` total)* | `0` mismatches (`1000/1000`) |
| `v0.2.0/v0.2.1` | MNIST 2D (`10,000`) | `TARS-CNN-Tiny` | `>= 98.5%` | **`>= 98.0%`** | **`<= 3 KiB`** (`~2.21 KiB` weights) | `0` mismatches (`tb_parity_conv`) |
| `v0.2.0/v0.2.1` | Fashion-MNIST (`10,000`) | `TARS-CNN-Tiny` / `Small` | `>= 88.0%` | **`>= 85.0%`** (Tiny) / **`>= 87.0%`** (Small) | `<= 6 KiB` | `0` mismatches (`tb_parity_conv`) |
| `v0.3.0` | CIFAR-10 (`10,000`) | `TARS-CNN-CIFAR` (BN fold) | `>= 82.0%` | **`>= 78.0%`** | `<= 16 KiB` (`~5.89 KiB` weights) | `0` mismatches (`tb_parity_conv`) |

### 3.2 Mandatory 4-Track Paired Protocol

All hyperparameter and architecture selection uses strictly `fit` / `dev`
partitions; the official held-out test split is evaluated once on frozen
checkpoints across four paired paths over identical sample IDs:

1. **`F32-Ref`** — unquantized floating-point baseline.
2. **`PTQ-Q8.24`** — post-training ternary quantization of `F32-Ref` evaluated
   through `forward_q8_24` (quantifies raw quantization cost).
3. **`QAT-F32Proj`** — QAT checkpoint evaluated via float projection (software
   diagnostic).
4. **`QAT-Q8.24`** — QAT checkpoint evaluated through `forward_q8_24` (official
   release and hardware-parity score).

### 3.3 Statistical, Runtime, and Hardware Evidence Suite

| Dimension | Required Metrics | Source / Method |
|---|---|---|
| **Accuracy & uncertainty** | Exact `correct / total`, **95% Wilson score interval**, multi-seed mean ± std across 3 fixed seeds (`67`, `137`, `2027`) | `src/math/statistic_eval.rs` + `predictions.csv` |
| **Paired comparison** | Two-sided **exact conditional McNemar** (`b`, `c`, $\Delta$ pp, $p$-value) for `F32-Ref` vs. `QAT-Q8.24` and `PTQ-Q8.24` vs. `QAT-Q8.24` | Same `10,000` held-out IDs |
| **Compression & sparsity** | Total weights, `F32` vs. `INT8` vs. packed 2-bit `T3` + scales + biases, per-layer and count-weighted sparsity, confusion matrix | `ModelReport::export_json` + `quantization.csv` |
| **CPU / GPU throughput** | Median and p95 batch/inference latency; 1-thread pinned CPU comparison (`taskset -c`, `OMP_NUM_THREADS=1`) against Burn, Candle, and PyTorch | [`EXPERIMENTS.md`](../EXPERIMENTS.md#how-should-single-thread-cpu-performance-be-compared-proposed) |
| **RTL & FPGA synthesis** | Exact simulated cycles, LUTs, FFs, BRAMs, DSPs, `WNS`/`TNS`/`Fmax` post-route on `xc7s50csga324-1`; tool power labeled explicitly as *tool estimate* | Verilator + Vivado non-project flow |
| **Research ablations** | (1) Per-layer vs. per-channel $W_0$; (2) iso-memory MLP vs. CNN comparison; (3) BatchNorm folding impact; (4) `Conv2D + ReLU` activation sparsity cycles (`exp02_zero_skip_cycles`) | `tars-research/experiments/` -> `data/*.csv` |

---

## 4. How will TARS launch?

### 4.1 Pre-Flight Checklist (Mandatory Before Tagging `v0.1.0`)

- [ ] **Leak scan (`AGENTS.md` §4.2–§4.3):** automated check confirms zero
      external proprietary references, credentials, or internal hostnames across
      `tars/` and `tars-research/`.
- [ ] **Canonical docs aligned:** `LOG-009`, `STATUS.md`, `ROADMAP.md`,
      `V0_CONTRACT.md`, `V0_DELIVERY_PLAN.md`, and `FUTURE_TARGETS.md` match the
      tagged revision.
- [ ] **`Cargo.toml` publication hygiene:** `description`, `license = "Apache-2.0"`,
      `repository`, `readme = "README.md"`, `keywords`, `categories`, and
      `exclude` (`mnist-data/*`, `npu/data/*`, `npu/synthesis/*`,
      `docs/assets/*`) populated; unused default dependencies (`petgraph`,
      `yaml-rust2`) removed or gated behind `viz`.
- [ ] **All gates green on candidate SHA:** `cargo test --locked --all-targets`,
      `cargo clippy --all-targets`, `cargo publish --dry-run`,
      `make -C npu lint`, `make -C npu test`, `make -C npu test-parity`
      (`1000/1000`), and `.github/workflows/docs-links.yml`.
- [ ] **Clean-checkout reproduction:** fresh clone runs
      `cargo run --release --locked --example mnist` and
      `make -C npu test-parity` without undocumented local files.
- [ ] **Frozen release evidence:** release JSON/CSV (`F32`, `PTQ`, `QAT`,
      `Q8.24`, Wilson 95% CI, exact McNemar) archived in `tars-research/data/`.
- [ ] **Community files:** `CONTRIBUTING.md`, `CHANGELOG.md`, and issue/PR
      templates added to the repository root.

### 4.2 Three-Wave Public Launch Strategy

| Wave | Milestone | Core Defensible Narrative | Launch Deliverables | Channels |
|---|---|---|---|---|
| **Wave 1 — Open Foundation** | **`v0.1.0`** (Jan 2027) | *"Experimental Rust + SystemVerilog ternary neural network co-design: 97.45% MNIST in 25 KB packed weights with 1000/1000 bit-exact Q8.24 RTL parity."* | Git tag + GitHub Release + `crates.io` (`tars 0.1.0`) + architecture diagram + visual cards ([`docs/assets/linkedin/`](../assets/linkedin/README.md)) | GitHub, `crates.io`, LinkedIn, `r/rust`, `r/FPGA`, *This Week in Rust* |
| **Wave 2 — Silicon & `no_std`** | **`v0.1.1`** (Apr 2027) | *"100 MHz programmable ternary NPU on Spartan-7 FPGA (10.8% LUTs, 0 DSPs in the MAC array) + pure `#![no_std]` Rust inference core (`tars-core`)."* | Short Urbana board demo video + post-route synthesis table + **Paper 1 / PIBIC-UFCA report** | Show HN, `r/FPGA`, `r/embedded`, `r/rust`, LinkedIn, UFCA seminars |
| **Wave 3 — Ternary CNN in 2.2 KiB** | **`v0.2.0` / `v0.2.1`** (Sep 2027) | *"Bit-exact ternary CNN in 2.2 KiB of weights: 11x smaller than v0.1 MLP, >=98% MNIST & >=85% Fashion-MNIST on the same zero-DSP SystemVerilog PE."* | Iso-memory MLP vs. CNN benchmark + feature-map demo + **Paper 2** submission (embedded/FPGA conference or workshop) | Show HN, `r/MachineLearning`, `r/FPGA`, `r/rust`, LinkedIn, academic submission |

---

## 5. Quarterly Goals (2027 OKRs)

| Quarter | Software (`tars`) | Hardware (`npu/`) | Research (`tars-research` / UFCA) | Community & Adoption |
|---|---|---|---|---|
| **Q1 2027** | Tag & publish **`v0.1.0`** on `crates.io`; close `export.rs` tests, STE fixture, Wilson 95% CI, exact McNemar; kick off `tars-core` `#![no_std]` | Pipeline wrapper `argmax` to close **`100 MHz` (`WNS >= 0`)** on Urbana; start programmable top (`program.mem` + ping-pong) | Monthly IC reports on schedule; `v0.1.0` CSV evidence committed; draft `LOG-001`–`LOG-004` | **Wave 1 launch (`v0.1.0`)**; `CONTRIBUTING.md` + `good-first-issue` backlog; target `>= 50` GitHub stars |
| **Q2 2027** | Ship **`v0.1.1`** + `tars-core` `no_std`; land 4D `Tensor`, `Module::backward`, `Conv2d`, `MaxPool2d`, `Flatten` in Rust | Validate `tb_shell` (`0` mismatches); freeze `conv_engine.sv` contract | Complete/submit **Paper 1 (Bit-Exact Ternary MLP on FPGA)**; run per-layer vs. per-channel $W_0$ ablation CSV | **Wave 2 launch (`v0.1.1` + Urbana demo)**; target `>= 150` stars; *This Week in Rust* mention |
| **Q3 2027** | Ship **`v0.2.0`** (CNN Rust: MNIST `>= 98%`, Fashion-MNIST `>= 85%` Q8.24) and **`v0.2.1`** (CNN export + parity) | Ship **`conv_engine.sv` + `pool_engine.sv`** with **`0` mismatches** in `tb_parity_conv` and closed Urbana timing | Close `exp02_zero_skip_cycles` with real Verilator cycle CSVs; draft **Paper 2 (Ternary CNN Co-Design)** | **Wave 3 launch (`v0.2.0/v0.2.1`)**; publish 1-thread CPU benchmark vs. Burn/Candle/PyTorch |
| **Q4 2027** | Ship **`v0.3.0`** (`cubecl` Vulkan GPU `>= 10x` speedup, BN folding, CIFAR-10 `>= 78%` Q8.24); RFC for `Model<M>` DAG (`v1.0`) | Evaluate multi-PE (`P = 4` output-channel lanes) synthesis on Urbana | Submit **Paper 2**; close annual PIBIC/UFCA reproducibility package | Target `>= 300` stars, recurring `crates.io` downloads, `>= 5` active contributors |
