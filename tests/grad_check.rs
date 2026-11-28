use tars::tensor_core::Tensor;
use tars::{AnyModule, BGD, Loss, MSE, Module, Sequential, SoftmaxCE, backward};

const H: f32 = 2e-3;
const ATOL: f32 = 1e-4;
const RTOL: f32 = 1e-4;

// These tests ensure that differences between analytical and numerical gradients
// do not compromise calculation accuracy. - Not 100% ready yet, need to verify more edge cases

fn set_layer_params(model: &mut Sequential, layer_idx: usize, weights: &[f32], bias: &[f32]) {
    let linear = model.modules[layer_idx].as_mut_linear();
    assert_eq!(weights.len(), linear.out_sz * linear.in_sz);
    assert_eq!(bias.len(), linear.out_sz);
    linear.weights = Tensor::from_vec(weights.to_vec(), vec![linear.out_sz, linear.in_sz]);
    linear.bias = Tensor::from_vec(bias.to_vec(), vec![linear.out_sz]);
}

fn assert_close_grad(label: &str, layer_idx: usize, coords: &[usize], g_ana: f32, g_num: f32) {
    let abs_err = (g_ana - g_num).abs();
    let scale = g_ana.abs().max(g_num.abs());
    let rel_err = if scale > 0.0 { abs_err / scale } else { 0.0 };
    let limit = ATOL + RTOL * scale;

    assert!(
        abs_err <= limit,
        "{label} mismatch at layer {layer_idx} {coords:?}:
         ana={g_ana:.6e}, num={g_num:.6e}, abs_err={abs_err:.3e},
         rel_err={rel_err:.3e}, limit={limit:.3e} (h={H})"
    );
}

fn check_model_gradients(
    model: &mut Sequential,
    inputs: &Tensor<f32>,
    targets: &Tensor<f32>,
    loss: &dyn Loss,
) {
    let cache = model.forward_cache(inputs);
    let grad = backward(model, &cache, targets, loss);

    for layer_idx in 0..model.modules.len() {
        let (out_sz, in_sz) = match &model.modules[layer_idx] {
            AnyModule::Linear(l) => (l.out_sz, l.in_sz),
            AnyModule::Activation(_) => continue,
        };

        let linear_grad = grad.modules[layer_idx]
            .as_ref()
            .expect("linear layer must have gradient");

        for o in 0..out_sz {
            for w in 0..in_sz {
                let orig = model.modules[layer_idx].as_linear().weights.get(&[o, w]);
                let plus = orig + H;
                let minus = orig - H;

                model.modules[layer_idx]
                    .as_mut_linear()
                    .weights
                    .set(&[o, w], plus);
                let l_plus = loss.forward(&model.forward(inputs), targets);

                model.modules[layer_idx]
                    .as_mut_linear()
                    .weights
                    .set(&[o, w], minus);
                let l_minus = loss.forward(&model.forward(inputs), targets);

                model.modules[layer_idx]
                    .as_mut_linear()
                    .weights
                    .set(&[o, w], orig);

                let g_num = (l_plus - l_minus) / (plus - minus);
                let g_ana = linear_grad.weights.get(&[o, w]);
                assert_close_grad("weight", layer_idx, &[o, w], g_ana, g_num);
            }
        }

        // Verifica todos os vieses b[o]
        for o in 0..out_sz {
            let orig = model.modules[layer_idx].as_linear().bias.get(&[o]);
            let plus = orig + H;
            let minus = orig - H;

            model.modules[layer_idx]
                .as_mut_linear()
                .bias
                .set(&[o], plus);
            let l_plus = loss.forward(&model.forward(inputs), targets);

            model.modules[layer_idx]
                .as_mut_linear()
                .bias
                .set(&[o], minus);
            let l_minus = loss.forward(&model.forward(inputs), targets);

            model.modules[layer_idx]
                .as_mut_linear()
                .bias
                .set(&[o], orig);

            let g_num = (l_plus - l_minus) / (plus - minus);
            let g_ana = linear_grad.bias.get(&[o]);
            assert_close_grad("bias", layer_idx, &[o], g_ana, g_num);
        }
    }
}

fn assert_relu_preactivations_away_from_zero(
    model: &Sequential,
    inputs: &Tensor<f32>,
    margin: f32,
) {
    let cache = model.forward_cache(inputs);
    for (idx, m) in model.modules.iter().enumerate() {
        if matches!(m, AnyModule::Activation(tars::Activation::Relu)) {
            let z = cache.module_input(idx);
            let rows = z.shape()[0];
            let cols = z.shape()[1];
            let mut has_pos = false;
            let mut has_neg = false;
            for r in 0..rows {
                for c in 0..cols {
                    let val = z.get(&[r, c]);
                    assert!(
                        val.abs() > margin,
                        "ReLU pre-activation too close to 0 at module {idx} [{r}, {c}]: z={val}"
                    );
                    has_pos |= val > 0.0;
                    has_neg |= val < 0.0;
                }
            }
            assert!(
                has_pos && has_neg,
                "fixture should exercise both ReLU branches"
            );
        }
    }
}

#[test]
fn grad_check_sigmoid_mse_multilayer() {
    let mut model = Sequential::new(3, 4).sigmoid().linear(2).sigmoid();
    set_layer_params(
        &mut model,
        0,
        &[
            0.4, -0.3, 0.25, -0.5, 0.6, -0.2, 0.35, 0.2, -0.45, -0.25, -0.4, 0.5,
        ],
        &[0.2, -0.3, 0.1, -0.15],
    );
    set_layer_params(
        &mut model,
        2,
        &[0.5, -0.4, 0.3, -0.25, -0.35, 0.45, -0.2, 0.4],
        &[0.15, -0.25],
    );

    let inputs = Tensor::from_vec(
        vec![1.0, 0.5, -0.5, -0.5, 1.0, 0.5, 0.5, -0.5, 1.0],
        vec![3, 3],
    );
    let targets = Tensor::from_vec(vec![0.8, 0.2, 0.1, 0.9, 0.6, 0.4], vec![3, 2]);

    check_model_gradients(&mut model, &inputs, &targets, &MSE);
}

#[test]
fn grad_check_relu_softmax_ce_multilayer() {
    let mut model = Sequential::new(3, 5).relu().linear(4);
    set_layer_params(
        &mut model,
        0,
        &[
            0.6, 0.4, -0.3, -0.5, 0.7, 0.2, 0.3, -0.6, 0.5, -0.4, -0.5, -0.6, 0.5, 0.3, 0.4,
        ],
        &[0.4, -0.3, 0.1, -0.4, 0.5],
    );
    set_layer_params(
        &mut model,
        2,
        &[
            0.3, -0.2, 0.4, -0.3, 0.25, -0.25, 0.35, -0.15, 0.2, -0.3, 0.2, 0.3, -0.35, 0.15, 0.4,
            -0.4, -0.1, 0.25, 0.35, -0.2,
        ],
        &[0.1, -0.2, 0.3, -0.1],
    );

    let inputs = Tensor::from_vec(
        vec![1.0, 0.5, -0.5, -0.5, 1.0, 0.5, 0.5, -0.5, 1.0],
        vec![3, 3],
    );
    let targets = Tensor::from_vec(
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        vec![3, 4],
    );

    assert_relu_preactivations_away_from_zero(&model, &inputs, 0.05);
    check_model_gradients(&mut model, &inputs, &targets, &SoftmaxCE);
}

#[test]
fn grad_check_three_layer_mixed_and_bgd_reduces_loss() {
    let mut model = Sequential::new(2, 3).relu().linear(3).sigmoid().linear(2);
    set_layer_params(
        &mut model,
        0,
        &[0.7, -0.4, 0.5, 0.6, -0.6, -0.5],
        &[0.3, 0.6, -0.5],
    );
    set_layer_params(
        &mut model,
        2,
        &[0.4, -0.3, 0.5, -0.2, 0.45, -0.35, 0.35, 0.25, -0.4],
        &[0.1, -0.2, 0.15],
    );
    set_layer_params(
        &mut model,
        4,
        &[0.5, -0.4, 0.3, -0.3, 0.6, -0.25],
        &[0.2, -0.1],
    );

    let inputs = Tensor::from_vec(vec![1.2, -0.7, -0.8, 1.1], vec![2, 2]);
    let targets = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);

    assert_relu_preactivations_away_from_zero(&model, &inputs, 0.05);
    check_model_gradients(&mut model, &inputs, &targets, &MSE);

    let loss_before = MSE.forward(&model.forward(&inputs), &targets);
    let cache = model.forward_cache(&inputs);
    let grad = backward(&model, &cache, &targets, &MSE);
    let bgd = BGD::new(0.05);
    bgd.step(&mut model, &grad);
    let loss_after = MSE.forward(&model.forward(&inputs), &targets);

    assert!(
        loss_after < loss_before,
        "expected BGD step to reduce loss: before={loss_before}, after={loss_after}"
    );
}
