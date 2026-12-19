mod checkpoint;
mod log;
pub mod schedule;
use crate::Decision;
use crate::Loss;
use crate::Module;
use crate::Optimizer;
use crate::backward_with_delta;
use crate::data::*;
use crate::sequential::*;
use crate::tensor_core::Tensor;
use checkpoint::{BestCheckpoint, BestMetric, split_fit_val};
use log::EpochLogger;
pub use schedule::*;
use std::fmt::Debug;

use std::time::Duration;
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct TrainSummary {
    pub epochs: usize,
    pub duration: Duration,
    pub final_loss: f32,
    pub avg_throughput: f64,
    pub qat: bool,
    pub best_epoch: Option<usize>,
    pub val_loss: Option<f32>,
    pub val_acc: Option<f32>,
}
#[derive(Debug)]
pub struct Trainer<'a, L: Loss, O: Optimizer> {
    pub model: &'a mut Sequential,
    pub optimizer: O,
    pub loss_fn: L,
    qat_model: Option<Sequential>,
    checkpoint: Option<BestCheckpoint>,
    val_split: Option<f32>,
    val_data: Option<&'a [Data]>,
    decision: Option<Box<dyn Decision>>,
    lr_schedule: Option<LrSchedule>,
    silent: bool,
    batch_size: usize,
    log_every: usize,
}

impl<'a, L: Loss + Debug, O: Optimizer> Trainer<'a, L, O> {
    pub fn new(model: &'a mut Sequential, optimizer: O, loss_fn: L) -> Self {
        Self {
            model,
            optimizer,
            loss_fn,
            qat_model: None,
            val_split: None,
            val_data: None,
            checkpoint: None,
            decision: None,
            lr_schedule: None,
            silent: false,
            batch_size: 1024,
            log_every: 1,
        }
    }

    pub fn with_qat(mut self, value: bool) -> Self {
        if value {
            self.qat_model
                .get_or_insert_with(|| self.model.zeros_like());
        } else {
            self.qat_model = None;
        }
        self
    }
    pub fn restore_best(mut self, value: bool) -> Self {
        if value {
            self.checkpoint
                .get_or_insert_with(|| BestCheckpoint::new(self.model));
        } else {
            self.checkpoint = None;
        }
        self
    }
    pub fn restore_best_by(mut self, decision: impl Decision + 'static) -> Self {
        self.decision = Some(Box::new(decision));
        self.checkpoint
            .get_or_insert_with(|| BestCheckpoint::new(self.model));
        self
    }
    pub fn val_split(mut self, ratio: f32) -> Self {
        assert!(
            ratio > 0.0 && ratio < 1.0,
            "val_split expects a fraction in (0.0, 1.0), e.g. 0.15 for 15%"
        );
        assert!(
            self.val_data.is_none(),
            "cannot combine val_split with val_data"
        );
        self.val_split = Some(ratio);
        self
    }
    pub fn val_data(mut self, data: &'a [Data]) -> Self {
        assert!(!data.is_empty(), "val_data cannot be empty");
        assert!(
            self.val_split.is_none(),
            "cannot combine val_data with val_split"
        );
        self.val_data = Some(data);
        self
    }
    pub fn lr_schedule(mut self, schedule: LrSchedule) -> Self {
        schedule.validate();
        self.lr_schedule = Some(schedule);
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

    pub fn log_every(mut self, value: usize) -> Self {
        self.log_every = value.max(1);
        self
    }

    fn train_epoch(&mut self, loader: &mut DataMiniBatches, scales: &mut Vec<f32>) -> (f64, usize) {
        let mut epoch_loss_sum = 0.0;
        let mut processed_samples = 0;
        for batch in loader.iter_epoch() {
            let cache;
            let batch_loss;
            let grad = if let Some(effective_model) = self.qat_model.as_mut() {
                self.model.quantize_into(effective_model, scales);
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

            epoch_loss_sum += batch_loss as f64 * batch_samples as f64;
            processed_samples += batch_samples;

            self.optimizer.step(self.model, &grad);
        }
        (epoch_loss_sum / processed_samples as f64, processed_samples)
    }

    fn eval_metrics(
        &mut self,
        data: &[Data],
        scales: &mut Vec<f32>,
    ) -> (f32, Option<(usize, usize)>) {
        assert!(!data.is_empty(), "eval dataset cannot be empty");
        let eval_model: &Sequential = if let Some(effective_model) = self.qat_model.as_mut() {
            self.model.quantize_into(effective_model, scales);
            effective_model
        } else {
            self.model
        };
        let decision = self.decision.as_deref();
        let mut loss_sum = 0.0f64;
        let mut total = 0usize;
        let mut correct = 0usize;
        for chunk in data.chunks(self.batch_size.max(1)) {
            let batch = Batch::from_samples(chunk);
            let preds = eval_model.forward(&batch.input);
            let batch_loss = self.loss_fn.forward(&preds, &batch.target);
            loss_sum += batch_loss as f64 * chunk.len() as f64;
            total += chunk.len();
            if let Some(dec) = decision {
                let out_sz = preds.shape()[1];
                let contig;
                let slice = match preds.as_slice() {
                    Some(s) => s,
                    None => {
                        contig = preds.make_contiguous();
                        contig.as_slice().expect("contiguous eval predictions")
                    }
                };
                for (row, sample) in slice.chunks_exact(out_sz).zip(chunk.iter()) {
                    let row_tensor = Tensor::from_slice(row, vec![out_sz]);
                    if dec.is_correct(&row_tensor, &sample.target) {
                        correct += 1;
                    }
                }
            }
        }
        (
            (loss_sum / total as f64) as f32,
            decision.map(|_| (correct, total)),
        )
    }

    pub fn fit(&mut self, train_dataset: &[Data], epochs: usize) -> TrainSummary {
        let split = self
            .val_split
            .map(|ratio| split_fit_val(train_dataset, ratio));
        let (fit_data, val_data) = match split.as_ref() {
            Some((fit, val)) => (fit.as_slice(), val.as_slice()),
            None => (train_dataset, self.val_data.unwrap_or(&[])),
        };
        let mut loader = DataMiniBatches::new(fit_data, self.batch_size, 42);
        let mut logger = EpochLogger::start(self, epochs, fit_data.len(), val_data.len());
        let mut scales = Vec::new();
        let base_lr = self.optimizer.lr();
        let mut final_loss = 0.0;
        let mut val_loss = None;
        let mut val_acc = None;
        for i in 1..=epochs {
            if let Some(schedule) = self.lr_schedule {
                self.optimizer.set_lr(schedule.at(base_lr, i, epochs));
            }
            let (avg_loss, processed_samples) = self.train_epoch(&mut loader, &mut scales);
            final_loss = avg_loss as f32;
            let (val_loss_now, val_acc_now) = if !val_data.is_empty() {
                let (vl, va) = self.eval_metrics(val_data, &mut scales);
                (Some(vl), va)
            } else {
                (None, None)
            };
            val_loss = val_loss_now;
            val_acc = val_acc_now.map(|(c, t)| (c as f32 / t as f32) * 100.0);
            let checkpoint_metric = match (val_loss_now, val_acc_now) {
                (Some(loss), acc) => Some((loss, acc)),
                (None, _) if self.checkpoint.is_some() => {
                    Some(self.eval_metrics(fit_data, &mut scales))
                }
                _ => None,
            };
            if let (Some(cp), Some((loss, acc))) = (self.checkpoint.as_mut(), checkpoint_metric) {
                cp.update(
                    self.model,
                    BestMetric {
                        epoch: i,
                        loss,
                        acc,
                    },
                );
            }
            let best_record = self.checkpoint.as_ref().and_then(BestCheckpoint::best);
            logger.epoch(
                self,
                i,
                processed_samples,
                avg_loss,
                val_loss,
                val_acc,
                best_record,
            );
        }

        let restored = self
            .checkpoint
            .as_mut()
            .and_then(|cp| cp.restore_into(self.model));
        if let Some(record) = restored {
            if val_loss.is_some() {
                val_loss = Some(record.loss);
                val_acc = record.acc_pct();
            } else {
                final_loss = record.loss;
            }
        }
        if self.lr_schedule.is_some() {
            self.optimizer.set_lr(base_lr);
        }
        let (duration, avg_throughput) = logger.finish(self, fit_data.len(), restored);
        TrainSummary {
            epochs,
            duration,
            final_loss,
            avg_throughput,
            qat: self.qat_model.is_some(),
            best_epoch: restored.map(|r| r.epoch),
            val_loss,
            val_acc,
        }
    }
}
