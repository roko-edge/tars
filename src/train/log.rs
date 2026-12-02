use super::Trainer;
use super::checkpoint::BestMetric;
use crate::Loss;
use crate::Optimizer;
use crate::format::{pretty, print_rule};
use std::fmt::Debug;
use std::time::{Duration, Instant};

fn throughput(samples: usize, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        samples as f64 / secs
    } else {
        0.0
    }
}

pub(super) struct EpochLogger {
    epochs: usize,
    width: usize,
    start: Instant,
    window_start: Instant,
    window_samples: usize,
}

impl EpochLogger {
    pub(super) fn start<L: Loss + Debug, O: Optimizer>(
        trainer: &Trainer<'_, L, O>,
        epochs: usize,
        fit_len: usize,
        val_len: usize,
    ) -> Self {
        trainer.print_training_init(epochs, fit_len, val_len);
        let now = Instant::now();
        Self {
            epochs,
            width: epochs.max(1).to_string().len(),
            start: now,
            window_start: now,
            window_samples: 0,
        }
    }

    pub(super) fn epoch<L: Loss + Debug, O: Optimizer>(
        &mut self,
        trainer: &Trainer<'_, L, O>,
        epoch: usize,
        samples: usize,
        avg_loss: f64,
        val_loss: Option<f32>,
        val_acc: Option<f32>,
        best: Option<BestMetric>,
    ) {
        self.window_samples += samples;
        if trainer.silent || (!epoch.is_multiple_of(trainer.log_every) && epoch != self.epochs) {
            return;
        }
        let elapsed = self.window_start.elapsed();
        let samples_per_sec = throughput(self.window_samples, elapsed);
        let epochs = self.epochs;
        print!(
            "Epoch [{epoch:>width$}/{epochs}] - Time: {:>6.2?} | Throughput: {} samples/s | Loss ({:?}): {}",
            elapsed,
            pretty(samples_per_sec.max(0.0).round() as usize),
            trainer.loss_fn,
            pretty(avg_loss),
            width = self.width,
        );
        if trainer.lr_schedule.is_some() {
            print!(" | LR: {}", pretty(trainer.optimizer.lr()));
        }
        if let Some(vl) = val_loss {
            print!(" | Val Loss: {}", pretty(vl));
        }
        if let Some(va) = val_acc {
            print!(" | Val Acc: {va:.2}%");
        }
        if let Some(record) = best {
            if let Some(ba) = record.acc_pct() {
                print!(
                    " | Best: #{} ({ba:.2}%, {})",
                    record.epoch,
                    pretty(record.loss)
                );
            } else {
                print!(" | Best: #{} ({})", record.epoch, pretty(record.loss));
            }
        }
        println!();
        self.window_start = Instant::now();
        self.window_samples = 0;
    }

    pub(super) fn finish<L: Loss + Debug, O: Optimizer>(
        self,
        trainer: &Trainer<'_, L, O>,
        fit_len: usize,
        best: Option<BestMetric>,
    ) -> (Duration, f64) {
        let duration = self.start.elapsed();
        let avg_throughput = throughput(fit_len * self.epochs, duration);
        trainer.print_training_end(duration, avg_throughput, best);
        (duration, avg_throughput)
    }
}

impl<'a, L: Loss + Debug, O: Optimizer> Trainer<'a, L, O> {
    fn print_training_init(&self, epochs: usize, fit_len: usize, val_len: usize) {
        if self.silent {
            return;
        }
        print_rule("=");
        let qat = if self.qat_model.is_some() {
            "Enabled"
        } else {
            "Disabled"
        };
        if val_len > 0 {
            print!(
                "Train Samples: {} | Val Samples: {} | ",
                pretty(fit_len),
                pretty(val_len)
            );
        } else {
            print!("Samples per Dataset: {} | ", pretty(fit_len));
        }
        println!(
            "Epochs: {} | Learning Rate: {} | Batch size: {} | QAT: {}",
            pretty(epochs),
            pretty(self.optimizer.lr()),
            self.batch_size,
            qat
        );
        print_rule("=");
    }

    fn print_training_end(
        &self,
        training_duration: Duration,
        avg_throughput: f64,
        best: Option<BestMetric>,
    ) {
        if self.silent {
            return;
        }
        print_rule("=");
        println!(
            "Training completed in: {:.2?} | Average throughput: {} samples/s",
            training_duration,
            pretty(avg_throughput.max(0.0).round() as usize)
        );
        if let Some(record) = best {
            if let Some(ba) = record.acc_pct() {
                println!(
                    "Restored best model: Epoch {} (Acc: {ba:.2}%, Loss: {})",
                    record.epoch,
                    pretty(record.loss)
                );
            } else {
                println!(
                    "Restored best model: Epoch {} (Loss: {})",
                    record.epoch,
                    pretty(record.loss)
                );
            }
        }
        print_rule("=");
        println!();
    }
}
