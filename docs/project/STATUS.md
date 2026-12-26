# Implementation Status

**Document type:** Project status record. User instructions are maintained in
[`docs/`](../README.md).

The training, export, and RTL entries reflect source inspection on 2026-12-26
(`main` @ `9559c38`, PRs `#69`–`#83`).
The command table describes available entry points.
The delivery plan and [`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md)
tie release evidence and scope dispositions to the tested revision.
[Delivery plan](V0_DELIVERY_PLAN.md) · [2027+ plan](FUTURE_PLAN_2027.md) · [Status update workflow](DOCUMENTATION_AUDIT.md#what-should-reach-the-public-main-branch)

---

## State in Ten Lines

1. `Trainer::fit` runs float training and exposes QAT, validation split/data, learning-rate schedules, and best-checkpoint restoration over `Tensor<f32>`. [Training API](../API.md#3-training-operations)
2. The NPU release engine uses dense 2-bit ternary weights, conditional add/subtract, a 64-bit accumulator, and a per-neuron epilogue with one scale $W_0$ per layer.
3. The ternary encoding is $v = b_0 - b_1$ ($00=0, 01=+1, 10=-1, 11=0$). The canonical encoder emits `00` for zero. [Encoding contract](../engineering/specs/QUANT.md#2-canonical-hardware-code-serialization)
4. RTL is organised in three layers: primitives (`t3_dec`, `pe`, `epilogue`), the single-layer engine (`layer_engine`), and a per-network wrapper (`npu.sv`). Both `npu.sv` and the v0.1.0 release target use `784 → 128 → 10` (`H = 128`).
5. CI runs RTL lint and `test-core`. The default `make test` runs the Tier 1 assertions.
6. Tier 2 (`tb_parity`) enforces exact word comparison (`got !== exp`) against Q8.24 expectations from `forward_q8_24` in `src/export.rs`; the recorded run passed `1000/1000` words on the 100-sample `784 → 128 → 10` MNIST fixture, and `ModelReport::with_q8_24_accuracy` scored `97.45% (9745/10000)` across all 10,000 `test_data` samples.
7. Dense ternary weight export (`wt.mem`), per-layer scales (`w0.mem`), Q8.24 biases (`bias.mem`), and Q8.24 inference fixtures (`activations.mem`, `target.mem`) are implemented in `src/export.rs`; generated `npu/data/*.mem` files are untracked and ignored by `.gitignore`.
8. The manual wrapper is the v0.1.0 assembly. The programmable top is scheduled for v0.1.1. [Scope decision](research/LOG-008-v0_governance_and_release_decisions.md#2-maintainer-decisions-november-2026)
9. Release target: MNIST $784 \to 128 \to 10$ bit-exact against the Rust integer model, ternary accuracy $> 90\%$; tag v0.1.0.
10. The MNIST example (`examples/mnist.rs`) runs `784 → 128 → 10` with QAT, `Adam::w`, cosine LR schedule, 10% validation split, and best-checkpoint restoration, reports `ModelReport` on `test_data`, and exports `.mem` artifacts under `npu/data/`. [Experiment behavior](../EXPERIMENTS.md#selection-and-execution)

---

## Rust Package

| Component | Status | Implementation Details |
|---|---|---|
| Sequential Model | Implemented | `Sequential` stores `Vec<AnyModule>` with a cross-layer advancing `ChaCha8Rng` stream (`rng_word_pos`), forward caching, `.quantize()`, `.zeros_like()` / `.quantize_into()`, single-pass `.sparsity()`, and `.evaluate_accuracy(&dataset, &decision)` using `Decision` (`Hardmax`, `Threshold`) |
| Dense Layer | Implemented | `Linear` uses contiguous `Tensor<f32>` weights and `Tensor<f32>` biases (slice-based batch bias broadcast via `chunks_exact_mut`), `.quantize()`, in-place `.quantize_into()`, and `.sparsity()` |
| Activations | Implemented | `ReLU`, `Sigmoid`, and `SiLU` (PR `#82`) in Rust; `validate_npu_model` and `forward_q8_24` accept `ReLU` and reject `Sigmoid`/`SiLU` (PR `#83`) |
| Tensor Core | Partial | Typed `Tensor<T>` with strided geometry and copy-on-write storage. The float backend uses `Arc<Vec<f32>>` with slice-optimized `MatMul` and `matvec`. Element-wise ops (`map`, `map_mut`, `add`/`sub`/`mul`/`div`, `outer`, `zip_map`, `zip_map_mut`) use `zip_map`/`zip_map_mut` with a dense slice fast-path for contiguous tensors and a strided fallback otherwise (PR `#73`). The experimental T3 backend packs 32 trits per `u64` |
| Loss Function | Implemented | `MSE` and `SoftmaxCE` implement `Loss`. Both `SoftmaxCE` (max-shifted log-sum-exp across `forward`, `backward`, and `forward_and_backward`) and `MSE` (PR `#78`) operate over contiguous slices (`tests/loss_tests.rs` passing) |
| Analytical Backpropagation | Implemented (`v0.1.0`) | `backward` and `backward_with_delta` in `src/optim/grad.rs` traverse `ForwardCache` in reverse using slice `db` reduction, skipping layer-0 input gradient propagation, and handling non-monotonic `SiLU` derivatives via pre-activation `z` (PR `#82`; covered by `tests/grad_check.rs` and `tests/backward_characterization.rs`, PR `#77`). Polymorphic `Module::backward` is deferred to `v0.2.0` (`LOG-009`) |
| Finite-Difference Gradient | Implemented | `tests/grad_check.rs` verifies multilayer `Sigmoid`/`MSE`, 3-layer mixed `BGD`, and `ReLU`/`SoftmaxCE` analytical vs numerical gradients ($\epsilon \le 10^{-4}$); all integration tests pass (`SiLU` numerical check pending) |
| Statistical Evaluation | Partial | `src/math/statistic_eval.rs` implements `mcnemar_statistic`, `contingency_matrix`, and `mcnemar_from_matrix` (PR `#75`); Wilson 95% CI and exact conditional McNemar `p`-value comparing frozen `F32` vs. `Q8.24` remain `[PENDING]` |
| Optimizer | Implemented | `BGD` and `Adam` (`Adam::new`, `Adam::w`, `with_weight_decay`, `Optimizer::set_lr`) update float parameters on contiguous slices. The MNIST runner uses AdamW (`Adam::w`), the release reference optimizer |
| Training Loop & Schedules | Implemented | `Trainer` supports `with_qat`, `silent`, `batch_size` (default `1024`), `log_every`, `val_split`, `val_data`, `restore_best`, `restore_best_by`, and `lr_schedule` (`LrSchedule::Cosine`, `LrSchedule::Step`), returning `TrainSummary` with `best_epoch`, `val_loss`, and `val_acc` |
| Examples & Reporting | Implemented | Standalone examples in `examples/{or, xor, mnist}.rs` use `DatasetSplit`, `Trainer`, and `ModelReport`; `ModelReport` formats training summary, accuracies (`F32`, `Ternary`, `Q8.24`), sparsity, footprint, and JSON export (`write_json`/`export_json`, PRs `#80`–`#81`). [Experiment behavior](../EXPERIMENTS.md#selection-and-execution) |
| Fixed-Point & Ternary Export | Partial | `Sequential::export_npu`, `export_quantized_model_to`, and `export_quantized_model` validate topology/activations and write `wt.mem`, `w0.mem`, and `bias.mem`. `export_inference` writes Q8.24 inputs (`activations.mem`) and `forward_q8_24` integer-reference outputs (`target.mem`). `to_q8_24` uses round-half-to-even (`round_ties_even`, PR `#79`). `#[cfg(test)]` unit tests inside `src/export.rs` remain `[PENDING]` |
| QAT and fixed-point reference | Partial | `Trainer` QAT, `forward_q8_24` + `evaluate_q8_24_counts` in `src/export.rs`, `ModelReport::with_q8_24_accuracy` (`97.45%`, `9745/10000` on `test_data`, `38.95%` sparsity, `15.68x` compression), `npu.sv` (`H = 128`), and exact Tier 2 `tb_parity` (`1000/1000` words on `784 → 128 → 10`) are implemented and verified; the explicit QAT/STE step fixture remains `[PENDING]` |

The Rust implementation uses contiguous `Tensor<f32>` storage and matrix multiplication. Analytical backpropagation operates through `ForwardCache`. Quantization maps latent weights to ternary states scaled by layer-wise $W_0$.

---

## Visualization

**`[DECIDED — deferred to v0.1.1]`** per
[`LOG-009`](research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md).
No `visualization` binary is present in `src/bin/`. The graph helpers under
`src/view/` sit outside the public module tree for `v0.1.0` and will be gated
behind an optional `viz` Cargo feature in `v0.1.1`.
[Visualization status](../VISUALIZATION.md)

---

## SystemVerilog NPU Prototype

| Component | Status | Implementation Details |
|---|---|---|
| Ternary Decode | Implemented | `t3_dec.sv` in `npu/src/` decodes the 2-bit dense ternary code $v = b_0 - b_1$ (`w_en = w[1] ^ w[0]`, `w_s = w[1]`); all four codes are valid (`2'b11` is the redundant zero) |
| Processing Element | Implemented | `pe.sv` in `npu/src/` conditionally adds or subtracts the signed 32-bit Q8.24 activation into a signed 64-bit accumulator; negation is evaluated at 33 bits before extension |
| Epilogue | Implemented | `epilogue.sv` in `npu/src/` pipelines the 96-bit $\mathrm{acc} \cdot W_0$ product and arithmetic shift by 24 (floor) + pre-bias saturation across two registered stages with a `valid_in`/`valid_out` handshake, followed by bias addition, post-bias saturation, and activation (`RELU`; `IDENTITY` fallback) |
| Layer Engine | Implemented | `layer_engine.sv` in `npu/src/`: `IDLE`/`RUN`/`WRITE` FSM with synchronous reset (control registers only), sequential computation of `OUT` outputs from `IN` activations, linear weight-stream pointer (rule R1), instantiating one `pe` and one pipelined `epilogue`; `done` is a one-cycle registered pulse |
| Network Wrapper | Implemented | `npu.sv` chains two `layer_engine` instances through `u_l0.done` with default $784 \to 128 \to 10$ (`H = 128`), matching the v0.1.0 release target (`make lint`, `make test-core`, and `make test-parity` verified) |
| Shared Package | Implemented | `npu_pkg.sv` in `npu/src/` declares `activation_t` (`IDENTITY`, `RELU`; `SIGMOID` reserved), `state_t` (`IDLE`, `RUN`, `WRITE`), and the `Q8_24_MAX`/`Q8_24_MIN` constants |
| Layer Dimensions | Parameterized | Each engine uses elaboration parameters `IN` and `OUT`. Runtime shape registers belong to the programmable top in v0.1.1. |
| Internal Storage | Refactored | Activation, weight, and bias arrays are explicit top-level ports driven by the testbench (`$readmemh` into testbench-level arrays) |
| Control Logic | Implemented | `clk`, `rst`, `start`, and `done` handshaking signals |
| Testbench (Tier 1) | Implemented | `tests/tb_core.sv` instantiates `npu`, asserts deterministic hand-calculated Q8.24 outputs, and calls `$fatal` on mismatch; runs via `make test-core` / `make test` |
| Testbench (Legacy Smoke) | Retained (historical) | `tests/tb.sv` instantiates `layer_engine` and prints outputs without automated assertions; the `make sim`/`make wave` targets were retired on 2026-12-04 (LOG-008), so the testbench has no make target |

---

## Command Status

| Command | Status | Notes |
|---|---|---|
| `cargo build --lib --examples` | Available | Compiles the Rust library and all runnable examples |
| `cargo run --release --example mnist` | Available | Trains MNIST with QAT, prints `ModelReport` on `test_data`, and exports `.mem` artifacts |
| `cargo run --example or` / `xor` | Available | Trains OR/XOR with `Adam`/`MSE` and prints `ModelReport` plus truth-table outputs |
| `cargo test` | Available | Runs `41` tests across library unit tests (`ternary_tensor`) and integration suites (`backward_characterization`, `grad_check`, `loss_tests`, `math_tests`, `tensor_tests`). CI invokes this command. |
| `make sim` / `make run` (from `npu/`) | Retired (2026-12-04) | Legacy smoke targets removed; `tests/tb.sv` remains as a historical source and requires an externally supplied `weights.mem` fixture |
| `make test` / `make all` | Available | Executes Tier 1 testbench `test-core` (`tests/tb_core.sv`) and propagates its exit status |
| `make test-core` | Available | Compiles and executes `tests/tb_core.sv` in `build/core/tb_core_sim`; asserts deterministic hand-calculated Q8.24 outputs |
| `make test-parity` | Available (requires generated `data/*.mem`) | Runs `tests/tb_parity.sv` (`H = 128`, 100 samples, `101632 weights`) with exact word comparison (`got !== exp`) against Q8.24 `target.mem` generated by `examples/mnist.rs` |
| `make wave-core` / `make wave-parity` | Available | Runs GTKWave against the tier simulation dumps (`build/core/dump.vcd`, `build/parity/dump.vcd`) |
| `make lint` | Available | Runs `verilator --lint-only -Wall --top-module npu -f files.f` over the wrapper, engines, and primitives |
| `make clean` | Available | Cleans NPU build outputs |

---

## Known Technical Limitations

1. **Testbench Self-Checking (Tier 1 vs Tier 2) and Topology Alignment:** Tier 1 core assertions run through `make test`. Tier 2 (`tb_parity.sv`) enforces exact Q8.24 comparison (`got !== exp`) and passes `1000/1000` words on the `784 → 128 → 10` MNIST fixture emitted by `examples/mnist.rs`, matching `npu.sv` (`H = 128`).
2. **Q8.24 Rounding Strategy & Export Tests:** `to_q8_24` in `src/export.rs` encodes floats with round-half-to-even (`round_ties_even`, PR `#79`), and the NPU epilogue + `forward_q8_24` reduce the 96-bit $W_0$ product with an arithmetic right shift (floor toward negative infinity, `npu/src/epilogue.sv`). Dedicated `#[cfg(test)]` unit tests in `src/export.rs` remain `[PENDING]` for `v0.1.0` (`LOG-009`).
3. **Vector Tensor Storage (Resolved in PR #26):** Linear layers and backward passes have migrated to contiguous `Tensor<f32>` storage and matrix multiplication (`matmul`), eliminating `Vec<Vec<f32>>` in model execution. Residual legacy vector dependencies in `export.rs` have been updated to the tensor access interface.
4. **Gradient Verification (Unit/Integration Closed):** `tests/grad_check.rs` verifies analytical weight and bias gradients against finite differences ($\epsilon \le 10^{-4}$) on multilayer `Sigmoid`/`MSE`, 3-layer mixed `BGD`, and `ReLU`/`SoftmaxCE` fixtures. Separate QAT/STE step fixture verification remains [PENDING].
5. **Artifact Integration and Held-Out Integer Scoring (Closed):** `export_inference` writes Q8.24 expectations via `forward_q8_24` to `target.mem` (`100` samples in `examples/mnist.rs`), and generated `npu/data/*.mem` files are ignored by `.gitignore`. `ModelReport::with_q8_24_accuracy` evaluates all `10,000` `test_data` samples via `forward_q8_24` (`97.45%`, `9745/10000`), and `validate_npu_model` validates layer shapes and supported activations before emitting `.mem` files.
6. **Determinism:** `Sequential` advances `ChaCha8Rng` word position across layers via `rng_word_pos` (verified by `tests/math_tests.rs`). `DataMiniBatches` increments its epoch offset from seed `42` inside `Trainer::fit`; configuring the shuffle seed on `Trainer` remains [PENDING].
7. **RTL Activation Unit:** The activation unit implements ReLU only; `SIGMOID` is declared in `npu_pkg::activation_t` as reserved and falls through to the identity path (`forward_q8_24` panics with `unimplemented!` on `Sigmoid`), so testbenches must keep `act_fn != SIGMOID` until it is implemented.
8. **Remaining `v0.1.0` Cleanups & Packaging:** `DataMiniBatches::iter_epoch` still allocates fresh batch vectors per step; `ModelReport::export_json` currently ignores `write_json` I/O errors (`let _ =`); `Sequential::evaluate_accuracy` and `ModelReport` still take `&impl Decision` instead of accepting `Decision` by value; Wilson 95% CI and exact McNemar `p`-value remain pending in `src/math/statistic_eval.rs`; and `Cargo.toml` still lacks crates.io metadata while listing unused `petgraph`/`yaml-rust2` default dependencies (`LOG-009`). `MSE` slice migration (`PR #78`) and `zip_map`/`zip_map_mut` (`PR #73`) are complete; `MatMul` tiling/SIMD/threading remains deferred beyond `v0.1.0`.
