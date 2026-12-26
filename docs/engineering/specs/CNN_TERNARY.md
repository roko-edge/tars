# Specification: Ternary Convolutional Neural Networks (Software & RTL)

**Document type:** Target engineering specification (not yet implemented).
**Status:** `[PROPOSED]` — scheduled for `v0.2.0` (Rust software & Q8.24 oracle)
and `v0.2.1` (SystemVerilog RTL & Urbana FPGA parity), per
[`LOG-009`](../../project/research/LOG-009-v010_release_dispositions_and_post_v0_roadmap.md).
**Owns:** 4D tensor prerequisites, `Conv2d` / `MaxPool2d` / `AvgPool2d` /
`GlobalAvgPool` / `Flatten` / `BatchNorm2d` mathematical contracts, per-layer vs.
per-channel ternary scaling, BatchNorm folding, reference topologies, and the
`conv_engine.sv` RTL co-design contract.

---

## 1. Why Ternary CNNs Fit the TARS Substrate

A 2D convolution evaluates a ternary inner product over a sliding receptive
field of size $K_{\text{eff}} = C_{\text{in}} \cdot K_h \cdot K_w$ for each
output element $(c_{\text{out}}, o_y, o_x)$. It therefore reuses the exact
Layer-0 hardware primitives already verified in `v0.1.0`:

- **Ternary decode:** [`t3_dec.sv`](../../../npu/src/t3_dec.sv) ($v = b_0 - b_1$,
  2-bit dense codes).
- **Zero-DSP MAC:** [`pe.sv`](../../../npu/src/pe.sv) (conditional `+a / -a / 0`
  into signed 64-bit accumulator, 33-bit negation).
- **Pipelined Q8.24 epilogue:** [`epilogue.sv`](../../../npu/src/epilogue.sv)
  (96-bit $\mathrm{acc} \cdot W_0 \ggg 24$, pre-bias saturation, bias add,
  post-bias saturation, `RELU`/`IDENTITY`).
- **Bit-exact pooling:** `MaxPool2d` is pure signed 32-bit integer comparison
  (`v > best`) with zero quantization drift; power-of-two `GlobalAvgPool` is a
  64-bit sum followed by an arithmetic right shift (`>>> k`) with zero divider
  hardware.

---

## 2. Software Prerequisites (`v0.2.0` — Sprint 1)

Three foundation changes land before `Conv2d` while preserving full backwards
compatibility with `v0.1.0` MLP workloads:

### 2.1 4D Tensor Layout (`NCHW`) and View Operations

Canonical image/feature-map layout is **`[N, C, H, W]`** (row-major C-order).
The following deferred operations from [`TENSOR.md`](TENSOR.md#42-delivery-phases)
enter `v0.2.0`:

| Operation | Signature / Behavior | Zero-copy? |
|---|---|---|
| `reshape` | Reinterprets contiguous tensor shape while verifying equal `numel()` | Yes (when contiguous; materializes otherwise) |
| `permute` | Reorders `shape` and `strides` by an arbitrary axis permutation | Yes (metadata only) |
| `slice` | Produces a bounded sub-view by adjusting `offset` and `shape` | Yes (metadata only) |
| `im2col` / `col2im` | Crate-internal kernels behind `src/tensor/kernels/` (Invariance Rule 1 of [`FUTURE_TARGETS.md`](../FUTURE_TARGETS.md)) | Allocates working column buffer (swappable with `cubecl` kernels in `v0.3.0`) |

### 2.2 Arbitrary-Rank Batching (`src/data.rs`)

`Data`, `Batch::from_samples`, and `DataMiniBatches::iter_epoch` generalize from
1D samples (`[in_sz] -> [B, in_sz]`) to arbitrary sample shapes
(`[...sample_shape] -> [B, ...sample_shape]`), supporting `[B, 1, 28, 28]`
(MNIST 2D / Fashion-MNIST) and `[B, 3, 32, 32]` (CIFAR-10) alongside `[B, 784]`.

### 2.3 Polymorphic `Module::backward` with Per-Module Trace

Replacing the flat reverse walker in `src/optim/grad.rs` per
[`MODEL_TRAIT.md`](MODEL_TRAIT.md):

- Each module exposes `forward_with_trace(&self, x: &Tensor<f32>) -> (Tensor<f32>, LayerTrace)`
  and `backward(&self, trace: &LayerTrace, grad_out: &Tensor<f32>) -> (Tensor<f32>, Option<LayerGrad>)`.
- `Sequential` records one `LayerTrace` per child during traced forward and
  folds `backward` in reverse order without re-evaluating forward.
- `MaxPool2d` stores deterministic `argmax` indices (row-major first-maximum
  tie-break) in its trace; `Conv2d` stores its input shape and `im2col` matrix
  (or input tensor).

---

## 3. Layer Contracts (Rust Float/QAT + Bit-Exact Q8.24)

### 3.1 `Conv2d`

- **Parameters:** `weights: Tensor<f32>` with shape `[C_out, C_in, K_h, K_w]`,
  `bias: Tensor<f32>` with shape `[C_out]`, `stride: (usize, usize)`,
  `padding: (usize, usize)`.
- **Output geometry:**
  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2 P_h - K_h}{S_h} \right\rfloor + 1, \qquad
    W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2 P_w - K_w}{S_w} \right\rfloor + 1$$
- **Forward (`f32` / QAT):**
  1. In QAT mode, materialize effective weights $\widehat{W} = W_0 \odot Q(W)$
     using the canonical quantizer ([`QUANT.md`](QUANT.md)).
  2. Unfold input `X: [N, C_in, H_in, W_in]` via `im2col` into
     `Col: [N * H_out * W_out, C_in * K_h * K_w]`.
  3. Multiply `Col @ W_2d^T` (`W_2d: [C_out, C_in * K_h * K_w]`), add `bias`
     per output channel, and reshape/permute to `[N, C_out, H_out, W_out]`.
- **Backward (analytical + STE):**
  - `dW = dY_2d^T @ Col` (routed to latent `weights` via identity STE).
  - `db[c] = sum_{n, oh, ow} dY[n, c, oh, ow]`.
  - `dCol = dY_2d @ W_2d` (using effective $\widehat{W}$ in QAT), folded back
    to `dX` via `col2im` (skipped at layer 0 when input gradient is unused).
- **Integer reference (`forward_q8_24`):**
  - Signed 64-bit accumulation over `(ic, kh, kw)` with virtual zero-padding
    (`0i32` outside `[0, H_in) x [0, W_in)`).
  - Applies the exact `epilogue_q8_24(acc, w0_q, bias_q)` rule of
    [`ARITHMETIC_Q8_24.md`](ARITHMETIC_Q8_24.md).

### 3.2 `MaxPool2d`, `GlobalAvgPool`, and `Flatten`

| Layer | Forward (`f32`) | Backward (`f32`) | Integer Reference (Q8.24) |
|---|---|---|---|
| `MaxPool2d(k, s)` | Window maximum per channel; first row-major index wins ties | Scatter `grad_out` to stored `argmax` indices | Signed `i32` comparison (`v > best`); exact, zero quantization error |
| `GlobalAvgPool` (`v0.3.0`) | Spatial mean `[N, C, H, W] -> [N, C]` | Broadcast `grad_out / (H * W)` to every pixel | For $H \cdot W = 2^k$: 64-bit sum + arithmetic shift `>> k` + `sat_i32` |
| `Flatten` | `reshape([N, C * H * W])` | `reshape([N, C, H, W])` | Zero-cost view in `CHW` order |

---

## 4. Quantization Extensions for CNNs

### 4.1 Scale Granularity: Per-Layer vs. Per-Channel $W_0$ `[PROPOSED]`

In deeper CNNs, distinct filters often span different $L_1$ norms; a single
per-layer $W_0$ can collapse low-norm filters to all-zero trits.

- **Per-layer $W_0$ (`ScaleGranularity::PerLayer`):** one scalar per `Conv2d`
  layer (100% compatible with the `v0.1.0` scalar `w0` port).
- **Per-channel $W_0[c_{\text{out}}]$ (`ScaleGranularity::PerChannel`):**
  $$W_0^{(c)} = \frac{1}{C_{\text{in}} K_h K_w} \sum_{i,u,v} |W_{c,i,u,v}|$$
  with the existing strict tie rule ($|w| > 0.5\,W_0^{(c)}$) and zero cutoff
  ($W_0^{(c)} \le 10^{-7}$).
- **RTL cost:** `epilogue.sv` already indexes `b[c_out]`; indexing
  `w0_mem[c_out]` adds `C_out` Q8.24 words (`64–256 B` for `16–64` channels) and
  zero change to `pe.sv`.
- **Gate:** `v0.2.0` implements both options and runs a controlled ablation in
  `tars-research` before freezing the default `v0.2.1` RTL format.

### 4.2 Exact `BatchNorm2d` Folding at Export (`v0.3.0`)

For deeper CNNs (e.g., CIFAR-10 in `v0.3.0`), `BatchNorm2d` is trained normally
in `f32`/QAT and **folded algebraically into `(w0[c], b[c])` at export time**:

$$W_0'^{(c)} = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}} W_0^{(c)}, \qquad
  b'_c = \beta_c + \frac{\gamma_c (b_c - \mu_c)}{\sqrt{\sigma_c^2 + \epsilon}}$$

Because the ternary code matrix $Q(W)$ is unchanged and only the per-channel
epilogue scale and bias change, `BatchNorm2d` incurs **zero additional silicon
area and zero extra RTL cycles** during inference.

---

## 5. Reference Topologies and Spartan-7 XC7S50 Budget

Target FPGA reference: RealDigital Urbana (`xc7s50csga324-1`, `32,600` LUTs,
`65,200` FFs, `225 KiB` BRAM, `120` DSP48E1, `100 MHz` clock).

| Model | Dataset | Topology | Weights | Packed 2-bit Weights | Peak Q8.24 Activation (unfused / fused pool) | MACs / Image | Est. Latency @ 100 MHz (1 PE / 4 PEs) |
|---|---|---|---:|---:|---:|---:|---:|
| `TARS-MLP-v0` *(shipped)* | MNIST | `784 -> 128 -> 10` | `101,632` | `24.81 KiB` | `3.06 KiB` | `101,632` | `~1.02 ms` / — |
| `TARS-CNN-Tiny` *(v0.2.0/v0.2.1)* | MNIST 2D, Fashion-MNIST | `Conv(1->8, 3x3, p1) -> ReLU -> Pool2 -> Conv(8->16, 3x3, p1) -> ReLU -> Pool2 -> Flat(784) -> FC(10)` | **`9,064`** (`11.2x` smaller) | **`2.21 KiB`** | `24.5 KiB` / **`6.13 KiB`** | `290,080` | `~2.90 ms` / `~0.75 ms` |
| `TARS-CNN-Small` *(v0.2.x)* | Fashion-MNIST | `Conv(1->16, 3x3, p1) -> ReLU -> Pool2 -> Conv(16->32, 3x3, p1) -> ReLU -> Pool2 -> Flat(1568) -> FC(10)` | `20,432` | `4.99 KiB` | `49.0 KiB` / `12.25 KiB` | `914,560` | `~9.15 ms` / `~2.30 ms` |
| `TARS-CNN-CIFAR` *(v0.3.0)* | CIFAR-10 (`3x32x32`) | `Conv(3->16) -> BN -> ReLU -> Pool2 -> Conv(16->32) -> BN -> ReLU -> Pool2 -> Conv(32->64) -> BN -> ReLU -> GAP(8x8) -> FC(10)` | `24,112` | `5.89 KiB` | `64.0 KiB` / `16.0 KiB` | `~2.80 M` | `~28 ms` / `~7.0 ms` |

All figures for `TARS-CNN-*` are analytical projections; measured LUTs, FFs,
BRAMs, cycle counts, and post-route slack attach upon `v0.2.1` implementation.

---

## 6. Hardware Architecture (`conv_engine.sv` — `v0.2.1`)

### 6.1 Datapath and Reuse Contract

`conv_engine.sv` sits at **Layer 1 (Engines)** alongside `layer_engine.sv`,
obeying the same `start`/`done` handshake ([`PROTOCOL.md`](../PROTOCOL.md)) and
instantiating the unmodified Layer-0 primitives:

1. **Address FSM:** walks `(oc, oh, ow)` outer loops and `(ic, kh, kw)` inner
   receptive-field loops, advancing a linear weight pointer `w_ptr` (Rule R1).
2. **Virtual zero-padding:** computes signed input coordinates
   `ih = oh * S_h + kh - P_h` and `iw = ow * S_w + kw - P_w`. When out of
   bounds, a combinational mux drives `32'sd0` directly into `pe.sv`, avoiding
   zero-padded copies in activation BRAM.
3. **Accumulation and epilogue:** feeds `(w[w_ptr], act_mux)` into `pe.sv` and
   commits each output pixel through `epilogue.sv` (reading `b[oc]` and
   `w0[oc]` or scalar `w0`).
4. **Pooling (`pool_engine.sv` or fused streaming pool):** `MaxPool2d(2x2)` runs
   either as a dedicated Layer-1 engine reading/writing the ping-pong activation
   banks or fused on the output stream of `conv_engine.sv` (reducing peak
   activation BRAM by `4x`).
5. **Output-channel parallelism (post-`v0.2.1`):** instantiating `P` parallel
   PEs across `oc` broadcasts one activation read per cycle to all `P` PEs
   (single BRAM read port, linear `P`-fold throughput scaling).

### 6.2 Verification Tiers (`v0.2.1`)

| Tier | Bench | Exit Condition |
|---|---|---|
| Tier 1 (Core) | `tb_core_conv.sv` | Hand-calculated `1x4x4` and `2x5x5` fixtures covering padding borders, stride 1 and 2, negative fractional rescale floor, dual saturation, and `MaxPool2d` signed-negative ties (`$fatal` on mismatch) |
| Tier 2 (Parity) | `tb_parity_conv.sv` | Trained `TARS-CNN-Tiny` exported via `export_npu`; **`0` mismatched Q8.24 words** (`got !== exp`) across 100 official test images |
| Tier 3 (System) | `tb_shell_cnn.sv` | Full multi-layer execution (`Conv2d -> MaxPool2d -> Conv2d -> MaxPool2d -> Linear`) sequenced from `program.mem` over ping-pong banks with `0` mismatches |
| Synthesis | Local Urbana flow | Post-route Vivado report on `xc7s50csga324-1`: `0` DSPs inside the PE array, `WNS >= 0 ns` at declared clock, LUT/FF/BRAM recorded in `tars-research/data/` |
