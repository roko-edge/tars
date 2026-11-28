use crate::Loss;
use crate::Optimizer;
use crate::backward_with_delta;
use crate::data::*;
use crate::experiments::experiment_type::ExperimentType;
use crate::sequential::*;
use std::fmt::Debug;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct Train<L: Loss> {
    pub model: Sequential,
    pub epochs: usize,
    pub lr: f32,
    pub dataset: Vec<Data>,
    pub experiment_type: ExperimentType,
    pub loss: L,
}

impl<L: Loss> Train<L> {
    pub fn view_metrics() {}
}

#[derive(Debug)]
pub struct Trainer<'a, L: Loss, O: Optimizer> {
    pub model: &'a mut Sequential,
    pub optimizer: O,
    pub loss_fn: L,
    qat_model: Option<Sequential>,
    silent: bool,
    batch_size: usize,
}

#[derive(Debug, Clone)]
pub struct TrainResults {
    pub epochs: usize,
    pub samples: usize,
    pub final_loss: f64,
    pub duration: Duration,
}

impl<'a, L: Loss + Debug, O: Optimizer> Trainer<'a, L, O> {
    pub fn new(model: &'a mut Sequential, optimizer: O, loss_fn: L) -> Self {
        Self {
            model,
            optimizer,
            loss_fn,
            qat_model: None,
            silent: false,
            batch_size: 1024,
        }
    }
    pub fn with_qat(mut self, value: bool) -> Self {
        if value {
            if self.qat_model.is_none() {
                self.qat_model = Some(self.model.zeros_like());
            }
        } else {
            self.qat_model = None;
        }
        self
    }
    pub fn silent(mut self, value: bool) -> Self {
        self.silent = value;
        self
    }
    pub fn batch_size(mut self, value: usize) -> Self {
        self.batch_size = value;
        self
    }

    pub fn fit(&mut self, train_dataset: &[Data], epochs: usize) -> TrainResults {
        let mut loader = DataMiniBatches::new(train_dataset, self.batch_size, 42);

        if !self.silent {
            println!(
                "==============================================================================================="
            );

            println!(
                "Samples per Dataset: {} | Epochs: {} | Learning Rate: {} | Batch size: {} | QAT: {}",
                train_dataset.len(),
                epochs,
                self.optimizer.lr(),
                self.batch_size,
                if self.qat_model.is_some() {
                    "Enabled"
                } else {
                    "Disabled"
                }
            );

            println!(
                "==============================================================================================="
            );
        }

        let mut scales = Vec::new();
        let training_start = Instant::now();
        let mut final_loss = 0.0;

        for i in 1..=epochs {
            let epoch_start = Instant::now();
            let mut epoch_loss_sum = 0.0;
            let mut processed_samples = 0;
            for batch in loader.iter_epoch() {
                let cache;
                let batch_loss;

                let grad = if let Some(effective_model) = self.qat_model.as_mut() {
                    self.model.quantize_into(effective_model, &mut scales);
                    cache = effective_model.forward_cache(&batch.input);
                    let (loss_value, delta) = self
                        .loss_fn
                        .forward_and_backward(cache.output(), &batch.target);
                    batch_loss = loss_value;
                    backward_with_delta(effective_model, &cache, delta)
                } else {
                    cache = self.model.forward_cache(&batch.input);
                    let (loss_value, delta) = self
                        .loss_fn
                        .forward_and_backward(cache.output(), &batch.target);
                    batch_loss = loss_value;
                    backward_with_delta(self.model, &cache, delta)
                };

                let batch_samples = batch.len();

                epoch_loss_sum += (batch_loss) as f64 * batch_samples as f64;
                processed_samples += batch_samples;

                self.optimizer.step(self.model, &grad);

                let avg_loss = epoch_loss_sum / processed_samples as f64;
                final_loss = avg_loss;
            }

            let epoch_duration = epoch_start.elapsed();
            let samples_per_sec = (train_dataset.len() as f64) / epoch_duration.as_secs_f64();
            let avg_loss = epoch_loss_sum / processed_samples as f64;

            if !self.silent {
                println!(
                    "Epoch [{:04}/{:04}] - Time: {:>6.2?} | Throughput: {:>8.0} img/s | Loss ({:?}): {:.6}",
                    i, epochs, epoch_duration, samples_per_sec, self.loss_fn, avg_loss
                );
            }
        }

        let training_duration = training_start.elapsed();

        if !self.silent {
            println!(
                "==============================================================================================="
            );

            println!(
                "Training completed in: {:.2?} | Average throughput: {:>8.0} img/s",
                training_duration,
                (train_dataset.len() * epochs) as f64 / training_duration.as_secs_f64()
            );

            println!(
                "==============================================================================================="
            );

            println!();
        }

        TrainResults {
            epochs,
            samples: train_dataset.len(),
            final_loss,
            duration: training_duration,
        }
    }
}
