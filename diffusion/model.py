"""DDPM components adapted from Diffusers' Apache-2.0 unconditional example.

Reference: huggingface/diffusers v0.35.2, revision in utils.UPSTREAM.
The U-Net, scheduler, and EMA are upstream implementations.
"""
import torch
from diffusers import DDPMScheduler, UNet2DModel
from diffusers.training_utils import EMAModel


def make_model(c):
    return UNet2DModel(sample_size=32, in_channels=1, out_channels=1,
        layers_per_block=2, block_out_channels=tuple(c.channels),
        down_block_types=('DownBlock2D', 'AttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'AttnUpBlock2D', 'UpBlock2D'),
        norm_num_groups=32, attention_head_dim=8, dropout=0.,
        time_embedding_type='positional')


def make_scheduler(c):
    return DDPMScheduler(num_train_timesteps=c.timesteps, beta_start=1e-4,
        beta_end=.02, beta_schedule='linear', prediction_type='epsilon',
        variance_type='fixed_small', clip_sample=False)


def make_ema(model):
    return EMAModel(model.parameters(), decay=.9999, use_ema_warmup=True,
        inv_gamma=1., power=.75, model_cls=UNet2DModel, model_config=model.config)


def anchor_weights(scheduler, device):
    """KL per pixel = beta²/[2 posterior_variance alpha (1-alpha_bar)] * epsilon MSE.

    Index zero is excluded. Normalize over t=1,...,T-1 for the training loss.
    """
    beta = scheduler.betas.to(device)
    alpha = 1-beta
    abar = scheduler.alphas_cumprod.to(device)
    previous = torch.cat([torch.ones(1, device=device), abar[:-1]])
    variance = beta*(1-previous)/(1-abar)
    raw = torch.zeros_like(beta)
    raw[1:] = beta[1:].square()/(2*variance[1:]*alpha[1:]*(1-abar[1:]))
    return raw, raw/raw[1:].mean()


def anchor_loss(student_prediction, teacher_prediction, times, raw_weights, normalized_weights):
    error = (student_prediction.float()-teacher_prediction.detach().float()).square().flatten(1).mean(1)
    normalized = (error*normalized_weights[times]).mean()
    # Full vector KL, averaged across reference draws; the normalized loss is per pixel.
    raw = (error*raw_weights[times]).mean()*student_prediction[0].numel()
    return normalized, raw


def load_ema(c, checkpoint, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = make_model(c).to(device)
    model.load_state_dict(saved['model'])
    ema = make_ema(model)
    ema.load_state_dict(saved['ema'])
    ema.to(device)
    ema.copy_to(model.parameters())
    model.requires_grad_(False).eval()
    return model
