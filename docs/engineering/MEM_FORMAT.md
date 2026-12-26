# Memory Files

**Audience** Engineers working on the Rust-to-RTL boundary.

**Document type** Current artifact-format reference.

The exporter writes dense 2-bit ternary weight codes and 32-bit Q8.24 words
as hexadecimal text under `npu/data/`. The assembled Tier 2 bench reads these
files through `$readmemh`. Export uses separate calls for model parameters and
inference samples. [Exporter](../../src/export.rs) · [Tier 2 bench](../../npu/tests/tb_parity.sv)

The MNIST example calls `export_quantized_model` on the quantized model and
scales cached in `ModelReport`, then calls `export_inference` for evaluation-split
sample indices `0..100`. That forward pass runs `forward_q8_24` over quantized
ternary weights, Q8.24 scales, and Q8.24 biases using 64-bit PE accumulation
and Q8.24 epilogue rescaling. [MNIST example](../../examples/mnist.rs) · [Experiment behavior](../EXPERIMENTS.md#exports-and-constraints)

## Which files does the current exporter write?

| File | Writer | Encoding and order | Consumer |
| --- | --- | --- | --- |
| `wt.mem` | `export_quantized_model` | One 2-bit code per line, printed as two hex digits. Affine layers in model order, then output row, then input feature. | Tier 2 weight arrays |
| `w0.mem` | `export_quantized_model` | One signed Q8.24 word per supplied scale, printed as eight hex digits. Supply one scale per affine layer in model order. | One scale for each Tier 2 layer |
| `bias.mem` | `export_quantized_model` | One signed Q8.24 word per output neuron, printed as eight hex digits. Affine layers in model order, then output neuron order. | Tier 2 bias arrays |
| `activations.mem` | `export_inference` | Signed Q8.24 inputs in sample order and then feature order. | Tier 2 inputs and legacy smoke inputs |
| `target.mem` | `export_inference` | Signed Q8.24 words produced by `forward_q8_24`, in sample order and then output order. | Tier 2 exact parity expectations |

The canonical encoder emits `00` for zero, `01` for +1, and `10` for −1.
The decoder also accepts `11` as zero. `to_q8_24` scales by $2^{24}$, rounds
half to even (`round_ties_even()`, PR `#79`), and saturates through the signed
32-bit cast before preserving the word bits. The RTL epilogue and `forward_q8_24` both use an arithmetic
right shift (`>> 24`) with `sat_i32` saturations when rescaling the wide
accumulator product. [Quantization encoding](specs/QUANT.md#2-canonical-hardware-code-serialization) ·
[Q8.24 arithmetic](specs/ARITHMETIC_Q8_24.md)

`export_quantized_model` uses the same scalar quantizer as `Linear::quantize` to
select each weight's trit. A threshold change can produce different `wt.mem` contents
with the same encoding and order. The threshold and tie rules are
[DECIDED 2026-12-04] in the
[quantization specification](specs/QUANT.md#1-mathematical-formulation):
strict comparison, and a weight at exactly $0.5\,W_0$ maps to the zero trit.

## Which artifacts are legacy?

The legacy `tb.sv` smoke test reads `weights.mem`, `bias.mem` and
`activations.mem` for a single affine layer with two inputs and one output.
`weights.mem` contained older dense Q8.24 words; generated `npu/data/*.mem`
files are now untracked and ignored by `.gitignore`, and `export_quantized_model`
writes `wt.mem` rather than `weights.mem`, so `tb.sv` requires an externally
supplied `weights.mem` fixture; its `make sim` target was retired on
2026-12-04. The Tier 2 bench (`H = 128`) for 100 samples
expects 101,632 weights, 2 scales, 138 biases, 78,400 inputs, and 1,000 expected
outputs, matching `npu.sv` (`H = 128`) and the v0.1.0 target `784 → 128 → 10`.
[Legacy smoke bench](../../npu/tests/tb.sv) · [Tier 2 bench](../../npu/tests/tb_parity.sv)

## What remains pending for release parity?

- **[DECIDED / IMPLEMENTED]** `tb_parity.sv` enforces exact
  word equality (`got !== exp`) against `forward_q8_24` expectations in
  `target.mem`, passing `1000/1000` words on the `784 → 128 → 10` MNIST fixture
  with `npu.sv` defaulting to `H = 128`.
- **[DECIDED] Topology target.** The v0.1.0 release target is `784 → 128 → 10`,
  matching `npu.sv` (`H = 128`), `tb_parity.sv`, and `examples/mnist.rs` (`lint`,
  `test-core`, and `test-parity` verified).
- **[DECIDED / IMPLEMENTED]** `to_q8_24` uses `round_ties_even()`,
  `validate_npu_model` validates layer shapes and rejects unsupported
  activations (`Sigmoid`, `SiLU`), and `export_quantized_model_to` /
  `Sequential::export_npu(dir)` emit to an explicit output directory (PRs `#79`,
  `#83`).
- **[PENDING] Export unit tests.** Adding `#[cfg(test)]` unit tests in
  `src/export.rs` covering `to_q8_24`, `epilogue_q8_24`, `validate_npu_model`,
  and a hand-calculated `forward_q8_24` fixture remains required before tagging
  `v0.1.0` (`LOG-009`).
- **[DECIDED] Wrapper scope.** The v0.1.0 wrapper assembles two engines with
  elaboration-time dimensions. The files above contain parameter and
  inference data. `program.mem` and the programmable sequencer belong to
  v0.1.1. [LOG-008](../project/research/LOG-008-v0_governance_and_release_decisions.md#2-maintainer-decisions-november-2026)

[Parity delivery plan](../project/V0_DELIVERY_PLAN.md#24-how-do-export-and-rtl-establish-exact-parity-pending) ·
[RTL test tiers](ASSEMBLY_AND_TEST_MODEL.md#5-three-tier-verification-model)
