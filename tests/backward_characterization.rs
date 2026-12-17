use tars::tensor_core::Tensor;
use tars::{AnyModule, MSE, Sequential, SoftmaxCE, backward};

const MAX_ABS_ERR: f32 = 1e-6;

fn set_layer_params(model: &mut Sequential, layer_idx: usize, weights: &[f32], bias: &[f32]) {
    let linear = model.modules[layer_idx].as_mut_linear();
    assert_eq!(weights.len(), linear.out_sz * linear.in_sz);
    assert_eq!(bias.len(), linear.out_sz);
    linear.weights = Tensor::from_vec(weights.to_vec(), vec![linear.out_sz, linear.in_sz]);
    linear.bias = Tensor::from_vec(bias.to_vec(), vec![linear.out_sz]);
}

fn assert_tensor_close(
    label: &str,
    layer_idx: usize,
    actual: &Tensor<f32>,
    expected: &Tensor<f32>,
) {
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{label} shape mismatch at layer {layer_idx}: actual={:?}, expected={:?}",
        actual.shape(),
        expected.shape()
    );

    let shape = actual.shape();
    if shape.len() == 2 {
        for r in 0..shape[0] {
            for c in 0..shape[1] {
                let a = actual.get(&[r, c]);
                let e = expected.get(&[r, c]);
                let abs_err = (a - e).abs();
                assert!(
                    abs_err <= MAX_ABS_ERR,
                    "{label} mismatch at layer {layer_idx} [{r}, {c}]: \
                     actual={a:?}, expected={e:?}, abs_err={abs_err:.3e}, max={MAX_ABS_ERR:.3e}"
                );
            }
        }
    } else if shape.len() == 1 {
        for i in 0..shape[0] {
            let a = actual.get(&[i]);
            let e = expected.get(&[i]);
            let abs_err = (a - e).abs();
            assert!(
                abs_err <= MAX_ABS_ERR,
                "{label} mismatch at layer {layer_idx} [{i}]: \
                 actual={a:?}, expected={e:?}, abs_err={abs_err:.3e}, max={MAX_ABS_ERR:.3e}"
            );
        }
    } else {
        panic!("{label} unexpected rank at layer {layer_idx}: shape={shape:?}");
    }
}

#[test]
fn backward_char_sigmoid_mse_multilayer() {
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

    let cache = model.forward_cache(&inputs);
    let grad = backward(&model, &cache, &targets, &MSE);

    assert_eq!(model.modules.len(), 4);
    for idx in [1, 3] {
        assert!(matches!(&model.modules[idx], AnyModule::Activation(_)));
        assert!(
            grad.modules[idx].is_none(),
            "activation at index {idx} must have None gradient"
        );
    }

    assert!(matches!(&model.modules[0], AnyModule::Linear(_)));
    let g0 = grad.modules[0]
        .as_ref()
        .expect("linear layer 0 must have gradient");
    let expected_w0 = Tensor::from_vec(
        vec![
            -0.007449495,
            0.0059186206,
            0.0051575704,
            0.007296871,
            -0.0055564907,
            -0.004962502,
            -0.004169994,
            0.0036396729,
            0.0029015546,
            0.005427562,
            -0.0046677184,
            -0.0036315916,
        ],
        vec![4, 3],
    );
    let expected_b0 = Tensor::from_vec(
        vec![0.0036266958, -0.0032221212, 0.0023712332, -0.0028717478],
        vec![4],
    );

    assert_tensor_close("weight", 0, &g0.weights, &expected_w0);
    assert_tensor_close("bias", 0, &g0.bias, &expected_b0);

    assert!(matches!(&model.modules[2], AnyModule::Linear(_)));
    let g2 = grad.modules[2]
        .as_ref()
        .expect("linear layer 2 must have gradient");
    let expected_w2 = Tensor::from_vec(
        vec![
            0.006936346,
            0.015710283,
            0.0061426074,
            0.01146316,
            -0.0022698366,
            -0.012507596,
            -0.001938523,
            -0.007820678,
        ],
        vec![2, 4],
    );
    let expected_b2 = Tensor::from_vec(vec![0.019879613, -0.011951628], vec![2]);

    assert_tensor_close("weight", 2, &g2.weights, &expected_w2);
    assert_tensor_close("bias", 2, &g2.bias, &expected_b2);
}

#[test]
fn backward_char_relu_softmax_ce_multilayer() {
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

    let cache = model.forward_cache(&inputs);
    let grad = backward(&model, &cache, &targets, &SoftmaxCE);

    assert_eq!(model.modules.len(), 3);
    assert!(matches!(&model.modules[1], AnyModule::Activation(_)));
    assert!(
        grad.modules[1].is_none(),
        "activation at index 1 must have None gradient"
    );

    assert!(matches!(&model.modules[0], AnyModule::Linear(_)));
    let g0 = grad.modules[0]
        .as_ref()
        .expect("linear layer 0 must have gradient");
    let expected_w0 = Tensor::from_vec(
        vec![
            0.029128581,
            -0.12102528,
            0.120442584,
            0.027607033,
            -0.055214066,
            -0.027607033,
            0.043130796,
            -0.043130796,
            0.08626159,
            0.0,
            0.0,
            0.0,
            0.110103294,
            -0.1507734,
            0.119170204,
        ],
        vec![5, 3],
    );
    let expected_b0 = Tensor::from_vec(
        vec![0.028545886, -0.055214066, 0.08626159, 0.0, 0.078500085],
        vec![5],
    );
    assert_tensor_close("weight", 0, &g0.weights, &expected_w0);
    assert_tensor_close("bias", 0, &g0.bias, &expected_b0);

    assert!(matches!(&model.modules[2], AnyModule::Linear(_)));
    let g2 = grad.modules[2]
        .as_ref()
        .expect("linear layer 2 must have gradient");
    let expected_w2 = Tensor::from_vec(
        vec![
            -0.22119735,
            0.062122494,
            0.1565652,
            0.0,
            0.01418826,
            -0.0069984943,
            0.03796285,
            -0.31635138,
            0.0,
            -0.23831248,
            0.16706759,
            -0.13070394,
            0.099084444,
            0.0,
            0.110869616,
            0.06112826,
            0.030618612,
            0.060701746,
            0.0,
            0.11325459,
        ],
        vec![4, 5],
    );
    let expected_b2 = Tensor::from_vec(
        vec![0.024525031, -0.22434181, 0.0750494, 0.12476736],
        vec![4],
    );
    assert_tensor_close("weight", 2, &g2.weights, &expected_w2);
    assert_tensor_close("bias", 2, &g2.bias, &expected_b2);
}

#[test]
fn backward_char_three_layer_mixed() {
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

    let cache = model.forward_cache(&inputs);
    let grad = backward(&model, &cache, &targets, &MSE);

    assert_eq!(model.modules.len(), 5);
    for idx in [1, 3] {
        assert!(matches!(&model.modules[idx], AnyModule::Activation(_)));
        assert!(
            grad.modules[idx].is_none(),
            "activation at index {idx} must have None gradient"
        );
    }

    assert!(matches!(&model.modules[0], AnyModule::Linear(_)));
    let g0 = grad.modules[0]
        .as_ref()
        .expect("linear layer 0 must have gradient");
    let expected_w0 = Tensor::from_vec(
        vec![
            -0.017344868,
            0.010117839,
            0.05169736,
            -0.062842265,
            0.0,
            0.0,
        ],
        vec![3, 2],
    );
    let expected_b0 = Tensor::from_vec(vec![-0.0144540565, -0.042933263, 0.0], vec![3]);
    assert_tensor_close("weight", 0, &g0.weights, &expected_w0);
    assert_tensor_close("bias", 0, &g0.bias, &expected_b0);

    assert!(matches!(&model.modules[2], AnyModule::Linear(_)));
    let g2 = grad.modules[2]
        .as_ref()
        .expect("linear layer 2 must have gradient");
    let expected_w2 = Tensor::from_vec(
        vec![
            -0.031137332,
            0.03756128,
            0.0,
            0.01474553,
            -0.07610312,
            0.0,
            -0.0146306325,
            0.0315926,
            0.0,
        ],
        vec![3, 3],
    );
    let expected_b2 = Tensor::from_vec(vec![0.041636117, -0.08752604, 0.03577714], vec![3]);
    assert_tensor_close("weight", 2, &g2.weights, &expected_w2);
    assert_tensor_close("bias", 2, &g2.bias, &expected_b2);

    assert!(matches!(&model.modules[4], AnyModule::Linear(_)));
    let g4 = grad.modules[4]
        .as_ref()
        .expect("linear layer 4 must have gradient");
    let expected_w4 = Tensor::from_vec(
        vec![
            -0.054190144,
            -0.004307136,
            -0.050788887,
            -0.29720503,
            -0.3303352,
            -0.37391746,
        ],
        vec![2, 3],
    );
    let expected_b4 = Tensor::from_vec(vec![-0.042459518, -0.6172297], vec![2]);
    assert_tensor_close("weight", 4, &g4.weights, &expected_w4);
    assert_tensor_close("bias", 4, &g4.bias, &expected_b4);
}
