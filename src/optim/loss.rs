use crate::tensor_core::Tensor;

pub trait Loss {
    fn forward(&self, predictions: &Tensor<f32>, targets: &Tensor<f32>) -> f32;
    fn backward(&self, predictions: &Tensor<f32>, targets: &Tensor<f32>) -> Tensor<f32>;

    fn forward_and_backward(
        &self,
        predictions: &Tensor<f32>,
        targets: &Tensor<f32>,
    ) -> (f32, Tensor<f32>) {
        (
            self.forward(predictions, targets),
            self.backward(predictions, targets),
        )
    }
}

#[derive(Clone, Debug)]
pub struct MSE;

#[derive(Clone, Debug)]
pub struct SoftmaxCE;

impl Loss for MSE {
    fn forward(&self, predictions: &Tensor<f32>, targets: &Tensor<f32>) -> f32 {
        assert_eq!(
            predictions.shape(),
            targets.shape(),
            "predictions and targets dont have the same shape"
        );

        let (b, out_sz) = match predictions.shape() {
            [n] => (1, *n),
            [b, out_sz] => (*b, *out_sz),
            _ => panic!("MSE only support 1d or 2d tensors"),
        };

        if b == 0 || out_sz == 0 {
            return 0.0;
        }

        let pred_tensor;

        let pred_slice = if let Some(s) = predictions.as_slice() {
            s
        } else {
            pred_tensor = predictions.make_contiguous();
            pred_tensor.as_slice().unwrap()
        };

        let targ_tensor;

        let targ_slice = if let Some(s) = targets.as_slice() {
            s
        } else {
            targ_tensor = targets.make_contiguous();
            targ_tensor.as_slice().unwrap()
        };

        let sum: f32 = pred_slice
            .iter()
            .zip(targ_slice.iter())
            .map(|(&p, &t)| {
                let diff = t - p;
                diff * diff
            })
            .sum();

        sum / (predictions.numel() as f32)
    }

    fn backward(&self, predictions: &Tensor<f32>, targets: &Tensor<f32>) -> Tensor<f32> {
        assert_eq!(
            predictions.shape(),
            targets.shape(),
            "predictions and targets dont have the same shape"
        );

        let (b, out_sz) = match predictions.shape() {
            [n] => (1, *n),
            [b, out_sz] => (*b, *out_sz),
            _ => panic!("MSE only support 1d or 2d tensors"),
        };

        if b == 0 || out_sz == 0 {
            return Tensor::zeros(predictions.shape().to_vec());
        }

        let pred_tensor;

        let pred_slice = if let Some(s) = predictions.as_slice() {
            s
        } else {
            pred_tensor = predictions.make_contiguous();
            pred_tensor.as_slice().unwrap()
        };

        let targ_tensor;

        let targ_slice = if let Some(s) = targets.as_slice() {
            s
        } else {
            targ_tensor = targets.make_contiguous();
            targ_tensor.as_slice().unwrap()
        };

        let scale = 2.0 / ((b * out_sz) as f32);

        let data: Vec<f32> = pred_slice
            .iter()
            .zip(targ_slice.iter())
            .map(|(&p, &t)| scale * (p - t))
            .collect();

        Tensor::from_vec(data, predictions.shape().to_vec())
    }
}

impl SoftmaxCE {
    fn softmax(elements: &Tensor<f32>) -> Tensor<f32> {
        let (b, out_sz) = match elements.shape() {
            [n] => (1, *n),
            [b, out_sz] => (*b, *out_sz),
            _ => panic!("Softmax only support 1d or 2d tensors"),
        };

        let mut probs = Tensor::zeros(elements.shape().to_vec());

        if b == 0 || out_sz == 0 {
            return probs;
        }

        let temp_tensor;
        let in_slice = if let Some(s) = elements.as_slice() {
            s
        } else {
            temp_tensor = elements.make_contiguous();
            temp_tensor.as_slice().unwrap()
        };

        let out_slice = probs.as_mut_slice().unwrap();

        for (row, prob_row) in in_slice
            .chunks_exact(out_sz)
            .zip(out_slice.chunks_exact_mut(out_sz))
        {
            let mut max_elem = f32::NEG_INFINITY;

            for &x in row {
                if x > max_elem {
                    max_elem = x;
                }
            }

            let mut sum = 0.0;

            for (p, &x) in prob_row.iter_mut().zip(row.iter()) {
                let exp_val = (x - max_elem).exp();
                *p = exp_val;
                sum += exp_val;
            }

            for p in prob_row.iter_mut() {
                *p /= sum;
            }
        }

        probs
    }
}

impl Loss for SoftmaxCE {
    fn forward(&self, predictions: &Tensor<f32>, targets: &Tensor<f32>) -> f32 {
        assert_eq!(
            predictions.shape(),
            targets.shape(),
            "logits and targets dont have the same shape"
        );

        let (b, out_sz) = match predictions.shape() {
            [n] => (1, *n),
            [b, out_sz] => (*b, *out_sz),
            _ => panic!("Softmax only support 1d or 2d tensors"),
        };

        let mut loss = 0.0;

        if b == 0 || out_sz == 0 {
            return 0.0;
        }

        let pred_temp;

        let pred_slice = if let Some(s) = predictions.as_slice() {
            s
        } else {
            pred_temp = predictions.make_contiguous();
            pred_temp.as_slice().unwrap()
        };

        let targ_temp;

        let targ_slice = if let Some(s) = targets.as_slice() {
            s
        } else {
            targ_temp = targets.make_contiguous();
            targ_temp.as_slice().unwrap()
        };

        for (pred_row, targ_row) in pred_slice
            .chunks_exact(out_sz)
            .zip(targ_slice.chunks_exact(out_sz))
        {
            let mut max_element = f32::NEG_INFINITY;
            for &p in pred_row {
                if p > max_element {
                    max_element = p;
                }
            }

            let mut sum_exp = 0.0;

            for &p in pred_row {
                sum_exp += (p - max_element).exp();
            }

            let log_sum = sum_exp.ln();

            for (&p, &t) in pred_row.iter().zip(targ_row.iter()) {
                if t > 0.0 {
                    loss -= t * ((p - max_element) - log_sum);
                }
            }
        }

        loss / (b as f32)
    }

    fn backward(&self, predictions: &Tensor<f32>, targets: &Tensor<f32>) -> Tensor<f32> {
        assert_eq!(
            predictions.shape(),
            targets.shape(),
            "predictions and targets dont have the same shape"
        );

        let (b, out_sz) = match predictions.shape() {
            [n] => (1, *n),
            [b, out_sz] => (*b, *out_sz),
            _ => panic!("Softmax only support 1d or 2d tensors"),
        };

        let mut grad = SoftmaxCE::softmax(predictions);

        if b == 0 || out_sz == 0 {
            return grad;
        }

        let targ_temp;

        let targ_slice = if let Some(s) = targets.as_slice() {
            s
        } else {
            targ_temp = targets.make_contiguous();
            targ_temp.as_slice().unwrap()
        };

        let scale = 1.0 / (b as f32);
        let grad_slice = grad.as_mut_slice().unwrap();

        for (g, &t) in grad_slice.iter_mut().zip(targ_slice.iter()) {
            *g = (*g - t) * scale;
        }

        grad
    }

    fn forward_and_backward(
        &self,
        predictions: &Tensor<f32>,
        targets: &Tensor<f32>,
    ) -> (f32, Tensor<f32>) {
        assert_eq!(
            predictions.shape(),
            targets.shape(),
            "predictions and targets dont have the same shape"
        );

        let (b, out_sz) = match predictions.shape() {
            [n] => (1, *n),
            [b, out_sz] => (*b, *out_sz),
            _ => panic!("Softmax only supports 1D or 2D tensors"),
        };

        let mut grad = Tensor::zeros(predictions.shape().to_vec());

        if b == 0 || out_sz == 0 {
            return (0.0, grad);
        }

        let pred_contig;

        let pred_slice = if let Some(s) = predictions.as_slice() {
            s
        } else {
            pred_contig = predictions.make_contiguous();
            pred_contig.as_slice().unwrap()
        };

        let targ_contig;

        let targ_slice = if let Some(s) = targets.as_slice() {
            s
        } else {
            targ_contig = targets.make_contiguous();
            targ_contig.as_slice().unwrap()
        };

        let scale = 1.0 / (b as f32);
        let grad_slice = grad.as_mut_slice().unwrap();
        let mut total_loss: f32 = 0.0;

        for ((p_row, t_row), g_row) in pred_slice
            .chunks_exact(out_sz)
            .zip(targ_slice.chunks_exact(out_sz))
            .zip(grad_slice.chunks_exact_mut(out_sz))
        {
            let mut max_element = f32::NEG_INFINITY;
            for &p in p_row {
                if p > max_element {
                    max_element = p;
                }
            }

            let mut sum: f32 = 0.0;
            for (g, &p) in g_row.iter_mut().zip(p_row.iter()) {
                let exp_val = (p - max_element).exp();
                *g = exp_val;
                sum += exp_val;
            }

            let log_sum = sum.ln();

            for ((g, &p), &t) in g_row.iter_mut().zip(p_row.iter()).zip(t_row.iter()) {
                if t > 0.0 {
                    total_loss -= t * ((p - max_element) - log_sum);
                }

                let prob = *g / sum;
                *g = (prob - t) * scale;
            }
        }
        (total_loss * scale, grad)
    }
}
