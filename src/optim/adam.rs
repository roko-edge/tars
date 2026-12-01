use crate::Optimizer;
use crate::modules::{AnyModule, Sequential};
use crate::optim::grad::Grad;
use crate::tensor_core::Tensor;

pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub t: usize,
    pub weight_decay: f32,
    pub m_weights: Vec<Option<Tensor<f32>>>,
    pub v_weights: Vec<Option<Tensor<f32>>>,
    pub m_bias: Vec<Option<Tensor<f32>>>,
    pub v_bias: Vec<Option<Tensor<f32>>>,
}

#[derive(Clone, Copy)]
struct StepParams {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    one_minus_b1: f32,
    one_minus_b2: f32,
    decay: f32,
}

impl Adam {
    pub fn new(model: &Sequential, lr: f32) -> Self {
        Self::w(model, lr, 0.0)
    }
    pub fn w(model: &Sequential, lr: f32, weight_decay: f32) -> Self {
        assert!(lr.is_finite() && lr >= 0.0, "invalid lr for Adam");
        let len = model.modules.len();
        let mut m_weights = Vec::with_capacity(len);
        let mut v_weights = Vec::with_capacity(len);
        let mut m_bias = Vec::with_capacity(len);
        let mut v_bias = Vec::with_capacity(len);

        for module in &model.modules {
            match module {
                AnyModule::Linear(linear) => {
                    m_weights.push(Some(Tensor::zeros(vec![linear.out_sz, linear.in_sz])));
                    v_weights.push(Some(Tensor::zeros(vec![linear.out_sz, linear.in_sz])));
                    m_bias.push(Some(Tensor::zeros(vec![linear.out_sz])));
                    v_bias.push(Some(Tensor::zeros(vec![linear.out_sz])));
                }
                _ => {
                    m_weights.push(None);
                    v_weights.push(None);
                    m_bias.push(None);
                    v_bias.push(None);
                }
            }
        }

        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            weight_decay,
            m_weights,
            v_weights,
            m_bias,
            v_bias,
        }
    }
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
    pub fn step(&mut self, model: &mut Sequential, grad: &Grad) {
        assert_eq!(
            model.modules.len(),
            grad.modules.len(),
            "Adam: model and grad module counts differ"
        );
        assert_eq!(
            model.modules.len(),
            self.m_weights.len(),
            "Adam: optimizer state does not match model"
        );

        self.t += 1;

        let weight_params = StepParams {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            inv_bc1: 1.0 / (1.0 - self.beta1.powi(self.t as i32)),
            inv_bc2: 1.0 / (1.0 - self.beta2.powi(self.t as i32)),
            one_minus_b1: 1.0 - self.beta1,
            one_minus_b2: 1.0 - self.beta2,
            decay: 1.0 - self.lr * self.weight_decay,
        };
        let bias_params = StepParams {
            decay: 1.0,
            ..weight_params
        };
        for i in 0..model.modules.len() {
            let (
                AnyModule::Linear(linear),
                Some(linear_grad),
                Some(mw),
                Some(vw),
                Some(mb),
                Some(vb),
            ) = (
                &mut model.modules[i],
                &grad.modules[i],
                &mut self.m_weights[i],
                &mut self.v_weights[i],
                &mut self.m_bias[i],
                &mut self.v_bias[i],
            )
            else {
                continue;
            };

            Self::update_tensor(
                &mut linear.weights,
                &linear_grad.weights,
                mw,
                vw,
                weight_params,
            );
            Self::update_tensor(&mut linear.bias, &linear_grad.bias, mb, vb, bias_params);
        }
    }

    fn update_tensor(
        param: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        m_tensor: &mut Tensor<f32>,
        v_tensor: &mut Tensor<f32>,
        p: StepParams,
    ) {
        assert_eq!(
            param.shape(),
            grad.shape(),
            "Adam: param and grad shapes differ"
        );
        assert_eq!(
            param.shape(),
            m_tensor.shape(),
            "Adam: param and m shapes differ"
        );
        assert_eq!(
            param.shape(),
            v_tensor.shape(),
            "Adam: param and v shapes differ"
        );

        if !param.is_contiguous() {
            *param = param.make_contiguous();
        }
        let param_slice = param.as_mut_slice().unwrap();

        if !m_tensor.is_contiguous() {
            *m_tensor = m_tensor.make_contiguous();
        }
        let m_slice = m_tensor.as_mut_slice().unwrap();

        if !v_tensor.is_contiguous() {
            *v_tensor = v_tensor.make_contiguous();
        }
        let v_slice = v_tensor.as_mut_slice().unwrap();

        let grad_temp;

        let grad_slice = if let Some(s) = grad.as_slice() {
            s
        } else {
            grad_temp = grad.make_contiguous();
            grad_temp.as_slice().unwrap()
        };

        for (((w, &g), m), v) in param_slice
            .iter_mut()
            .zip(grad_slice.iter())
            .zip(m_slice.iter_mut())
            .zip(v_slice.iter_mut())
        {
            *m = p.beta1 * *m + p.one_minus_b1 * g;
            *v = p.beta2 * *v + p.one_minus_b2 * (g * g);

            let m_hat = *m * p.inv_bc1;
            let v_hat = *v * p.inv_bc2;

            *w = *w * p.decay - p.lr * m_hat / (v_hat.sqrt() + p.eps);
        }
    }
}

impl Optimizer for Adam {
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn step(&mut self, model: &mut Sequential, grad: &Grad) {
        Adam::step(self, model, grad);
    }
}
