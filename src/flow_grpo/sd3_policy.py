"""Transition replay and uncertainty controller shared with the GARDO SD3 trainer."""
import numpy as np
import torch

from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob


def compute_log_prob(transformer, pipeline, sample, j, embeds, pooled_embeds, config):
    if config.train.cfg:
        noise_pred = transformer(
            hidden_states=torch.cat([sample["latents"][:, j]] * 2),
            timestep=torch.cat([sample["timesteps"][:, j]] * 2),
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = (
            noise_pred_uncond
            + config.sample.guidance_scale
            * (noise_pred_text - noise_pred_uncond)
        )
    else:
        noise_pred = transformer(
            hidden_states=sample["latents"][:, j],
            timestep=sample["timesteps"][:, j],
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
    
    # compute the log prob of next_latents given latents under the current model
    prev_sample, log_prob, prev_sample_mean, std_dev_t = sde_step_with_logprob(
        pipeline.scheduler,
        noise_pred.float(),
        sample["timesteps"][:, j],
        sample["latents"][:, j].float(),
        prev_sample=sample["next_latents"][:, j].float(),
        noise_level=config.sample.noise_level,
    )

    return prev_sample, log_prob, prev_sample_mean, std_dev_t


def transition_kl(mean, reference_mean, std_dev_t):
    """Flow-GRPO's SD3 reference penalty, averaged over images and latent coordinates."""
    mse = (mean - reference_mean).square().mean(dim=(1, 2, 3), keepdim=True)
    return (mse / (2 * std_dev_t.square())).mean()


class RiskCompensator:
    def __init__(self, base=0.1, beta=0.1):
        self.risk_buffer = []  
        self.base=base
        self.alpha = 0.1
        self.beta = beta      
        self.beta_min = 0.02     
        self.beta_max = 0.2
    def update(self, pad_scores):
        # sliding window
        if len(self.risk_buffer)==0:
            self.beta=self.base
        elif np.mean(pad_scores) > max(self.risk_buffer):#np.mean(np.array([np.mean(p) for p in self.risk_buffer])):
            self.beta = self.beta * (1+self.alpha)
        elif np.mean(pad_scores) < min(self.risk_buffer):#np.mean(np.array([np.mean(p) for p in self.risk_buffer])):
            self.beta = self.beta * (1-self.alpha)
        self.beta = np.clip(self.beta,self.beta_min, self.beta_max)
        self.risk_buffer.append(np.mean(pad_scores))
        if len(self.risk_buffer) > 20:
            self.risk_buffer = self.risk_buffer[-20:]
