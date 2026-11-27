//! FlowMatchEulerDiscreteScheduler with dynamic-shift exponential schedule.

use crate::error::PipelineError;

/// Configuration for the FlowMatchEulerDiscreteScheduler.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerConfig {
    pub num_train_timesteps: usize,
    pub base_shift: f32,
    pub max_shift: f32,
    pub base_image_seq_len: usize,
    pub max_image_seq_len: usize,
    pub shift_terminal: f32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: 1000,
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256,
            max_image_seq_len: 4096,
            shift_terminal: 0.0,
        }
    }
}

/// Flow-matching Euler discrete scheduler with resolution-dependent dynamic shifting.
///
/// Implements:
/// - Dynamic shift parameter: $\mu = \text{image\_seq\_len} \cdot m + b$
/// - Exponential timestep shift: $\sigma = \frac{\exp(\mu)}{\exp(\mu) + (1/u - 1)}$
/// - Terminal stretch to `shift_terminal` (0.0 = disabled by default; the
///   Qwen-Image-2.1 scheduler config carries no terminal stretch)
/// - Terminal sigma: 0.0
/// - Step integration: $x_{\text{next}} = x + (\sigma_{\text{next}} - \sigma_{\text{curr}}) \cdot v$
#[derive(Clone, Debug)]
pub struct FlowMatchEulerDiscreteScheduler {
    config: SchedulerConfig,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    num_inference_steps: usize,
}

impl Default for FlowMatchEulerDiscreteScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl FlowMatchEulerDiscreteScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            num_inference_steps: 0,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    pub fn num_inference_steps(&self) -> usize {
        self.num_inference_steps
    }

    /// Calculates resolution-dependent shift parameter `mu`.
    pub fn calculate_shift(&self, image_seq_len: usize) -> f32 {
        let m = (self.config.max_shift - self.config.base_shift)
            / (self.config.max_image_seq_len as f32 - self.config.base_image_seq_len as f32);
        let b = self.config.base_shift - m * (self.config.base_image_seq_len as f32);
        (image_seq_len as f32) * m + b
    }

    /// Sets up the discrete timesteps and sigma schedule for inference.
    ///
    /// Generates `num_inference_steps` timesteps and `num_inference_steps + 1` sigmas.
    pub fn set_timesteps(
        &mut self,
        num_inference_steps: usize,
        image_seq_len: usize,
    ) -> Result<&[f32], PipelineError> {
        if num_inference_steps == 0 {
            return Err(PipelineError::InvalidSteps(0));
        }

        let n = num_inference_steps;
        let mut sigmas = Vec::with_capacity(n + 1);

        if n == 1 {
            sigmas.push(1.0);
        } else {
            let start = 1.0f32;
            let stop = 1.0f32 / (n as f32);
            let step = (stop - start) / ((n - 1) as f32);
            for i in 0..n {
                sigmas.push(start + step * (i as f32));
            }
        }

        // 1. Dynamic exponential time shift
        let mu = self.calculate_shift(image_seq_len);
        let exp_mu = mu.exp();
        for s in &mut sigmas {
            let u = *s;
            if u > 0.0 {
                *s = exp_mu / (exp_mu + (1.0 / u - 1.0));
            } else {
                *s = 0.0;
            }
        }

        // 2. Terminal stretch
        if self.config.shift_terminal > 0.0 && n > 1 {
            let one_minus_last = 1.0 - sigmas[n - 1];
            let scale_factor = one_minus_last / (1.0 - self.config.shift_terminal);
            for s in &mut sigmas {
                let one_minus_z = 1.0 - *s;
                *s = 1.0 - (one_minus_z / scale_factor);
            }
        }

        // 3. Timesteps
        let mut timesteps = Vec::with_capacity(n);
        for &s in &sigmas {
            timesteps.push(s * (self.config.num_train_timesteps as f32));
        }

        // 4. Append terminal sigma
        sigmas.push(0.0);

        self.sigmas = sigmas;
        self.timesteps = timesteps;
        self.num_inference_steps = n;

        Ok(&self.timesteps)
    }

    /// Performs one Euler step:
    /// `sample = sample + (sigma_next - sigma_curr) * model_output`
    pub fn step(
        &self,
        model_output: &[f32],
        sample: &mut [f32],
        step_idx: usize,
    ) -> Result<(), PipelineError> {
        if step_idx >= self.num_inference_steps {
            return Err(PipelineError::InvalidStepIndex {
                step_idx,
                num_steps: self.num_inference_steps,
            });
        }
        if model_output.len() != sample.len() {
            return Err(PipelineError::SchedulerError(format!(
                "model_output len {} != sample len {}",
                model_output.len(),
                sample.len()
            )));
        }

        let sigma_curr = self.sigmas[step_idx];
        let sigma_next = self.sigmas[step_idx + 1];
        let dt = sigma_next - sigma_curr;

        for (x, v) in sample.iter_mut().zip(model_output.iter()) {
            *x += dt * v;
        }

        Ok(())
    }
}
