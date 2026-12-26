use crate::{Data, modules::*, quantize_scalar};
use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
pub fn to_q8_24(x: f32) -> u32 {
    //WARNING: Rust conversion from f32 to u32 saturate in type limits
    ((x * 16_777_216.0).round_ties_even() as i32) as u32
}
pub fn to_t3(x: f32, w0: f32) -> u8 {
    quantize_scalar(x, w0).bits() as u8
}
#[inline]
fn sat_i32(x: i128) -> i32 {
    x.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}
#[inline]
fn epilogue_q8_24(pe_acc: i64, w0_q: i32, bias_q: i32) -> i32 {
    let rescaled = sat_i32(((pe_acc as i128) * (w0_q as i128)) >> 24);
    sat_i32((rescaled as i128) + (bias_q as i128))
}
fn check_scales(model: &Sequential, scales: &[f32]) -> Result<(), Box<dyn Error>> {
    let n = model
        .modules
        .iter()
        .filter(|m| matches!(m, AnyModule::Linear(_)))
        .count();
    if n != scales.len() {
        return Err(format!("expected {n} scales, got {}", scales.len()).into());
    }
    Ok(())
}
pub fn forward_q8_24(model: &Sequential, scales: &[f32], input: &[f32]) -> Vec<i32> {
    let mut act: Vec<i32> = input.iter().map(|&x| to_q8_24(x) as i32).collect();
    let mut pos = 0;
    for module in &model.modules {
        match module {
            AnyModule::Linear(linear) => {
                let w0_q = to_q8_24(scales[pos]) as i32;
                act = (0..linear.out_sz)
                    .map(|o| {
                        let acc: i64 = (0..linear.in_sz)
                            .map(|w| {
                                let code = to_t3(linear.weights.get(&[o, w]), scales[pos]);
                                let trit = ((code & 1) as i64) - (((code >> 1) & 1) as i64);
                                trit * (act[w] as i64)
                            })
                            .sum();
                        let bias_q = to_q8_24(linear.bias.get(&[o])) as i32;
                        epilogue_q8_24(acc, w0_q, bias_q)
                    })
                    .collect();
                pos += 1;
            }
            AnyModule::Activation(Activation::Relu) => {
                act.iter_mut().for_each(|v| *v = (*v).max(0));
            }
            AnyModule::Activation(Activation::Sigmoid) => {
                unimplemented!("Sigmoid is not implemented in NPU RTL yet");
            }
            AnyModule::Activation(Activation::Silu) => {
                unimplemented!("SiLU is not implemented in NPU RTL yet");
            }
        }
    }
    act
}
pub fn validate_npu_model(model: &Sequential, scales: &[f32]) -> Result<(), Box<dyn Error>> {
    check_scales(model, scales)?;
    let mut prev_out: Option<usize> = None;
    let mut linear_count = 0usize;

    for module in &model.modules {
        match module {
            AnyModule::Linear(linear) => {
                if let Some(expected_in) = prev_out {
                    if linear.in_sz != expected_in {
                        return Err(format!(
                            "layer shape mismatch: expected in_sz={expected_in}, got {}",
                            linear.in_sz
                        )
                        .into());
                    }
                }
                prev_out = Some(linear.out_sz);
                linear_count += 1;
            }
            AnyModule::Activation(Activation::Relu) => {}
            AnyModule::Activation(Activation::Sigmoid) => {
                return Err("Sigmoid activation is not supported by NPU RTL".into());
            }
            AnyModule::Activation(Activation::Silu) => {
                return Err("SiLU activation is not supported by NPU RTL".into());
            }
        }
    }
    if linear_count == 0 {
        return Err("model has no Linear layers to export".into());
    }
    Ok(())
}

pub fn export_quantized_model(model: &Sequential, scales: &[f32]) -> Result<(), Box<dyn Error>> {
    export_quantized_model_to(model, scales, "npu/data")
}

pub fn export_quantized_model_to(
    model: &Sequential,
    scales: &[f32],
    dir: impl AsRef<Path>,
) -> Result<(), Box<dyn Error>> {
    validate_npu_model(model, scales)?;
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;

    let mut file_weights = File::create(dir.join("wt.mem"))?;
    let mut file_scales = File::create(dir.join("w0.mem"))?;
    let mut file_bias = File::create(dir.join("bias.mem"))?;

    for &scale in scales {
        writeln!(file_scales, "{:08X}", to_q8_24(scale))?;
    }
    let mut pos = 0;
    for module in &model.modules {
        if let AnyModule::Linear(linear) = module {
            for o in 0..linear.out_sz {
                for w in 0..linear.in_sz {
                    let code = to_t3(linear.weights.get(&[o, w]), scales[pos]);
                    writeln!(file_weights, "{:02X}", code)?;
                }
                writeln!(file_bias, "{:08X}", to_q8_24(linear.bias.get(&[o])))?;
            }
            pos += 1;
        }
    }
    Ok(())
}

pub fn evaluate_q8_24_counts(
    model: &Sequential,
    scales: &[f32],
    dataset: &[Data],
) -> (usize, usize) {
    assert!(!dataset.is_empty(), "cannot evaluate empty dataset");
    let mut correct = 0usize;

    for sample in dataset {
        let input: Vec<f32> = (0..sample.input.numel())
            .map(|i| sample.input.get(&[i]))
            .collect();
        let logits = forward_q8_24(model, scales, &input);

        let pred_idx = logits
            .iter()
            .enumerate()
            .skip(1)
            .fold(
                (0usize, logits[0]),
                |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                },
            )
            .0;

        let target_idx = (0..sample.target.numel())
            .skip(1)
            .fold((0usize, sample.target.get(&[0])), |(bi, bv), i| {
                let v = sample.target.get(&[i]);
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0;

        if pred_idx == target_idx {
            correct += 1;
        }
    }
    (correct, dataset.len())
}
pub fn export_inference(
    model: &Sequential,
    scales: &[f32],
    data: &[Data],
) -> Result<(), Box<dyn Error>> {
    check_scales(model, scales)?;
    let mut file_input = File::create("npu/data/activations.mem")?;
    let mut file_target = File::create("npu/data/target.mem")?;
    for sample in data {
        let input: Vec<f32> = (0..sample.input.numel())
            .map(|i| sample.input.get(&[i]))
            .collect();
        for &x in &input {
            writeln!(file_input, "{:08X}", to_q8_24(x))?;
        }
        for out_word in forward_q8_24(model, scales, &input) {
            writeln!(file_target, "{:08X}", out_word as u32)?;
        }
    }
    Ok(())
}
