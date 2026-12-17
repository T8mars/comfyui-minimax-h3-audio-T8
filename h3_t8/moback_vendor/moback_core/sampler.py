"""Flow samplers for MoBack-Turbo background replacement and Stage-1 T2V inference.

LightX2VFourStep protocol: ModelTC/LightX2V lightx2v/models/schedulers/wan/step_distill/scheduler.py.
The published [1000,750,500,250] are indices BEFORE shift, not model timesteps.
"""

import numpy as np
import torch


class LightX2VFourStep:
    def __init__(self, device, shift=5.0):
        grid = torch.linspace(1, 0, 1001)[:-1]
        grid = shift * grid / (1 + (shift - 1) * grid)
        self.sigmas = grid[torch.tensor([0, 250, 500, 750])]
        self.timesteps = (self.sigmas * 1000).to(device)
        self.index = 0

    def step(self, velocity, timestep, sample, return_dict=False):
        if return_dict:
            raise ValueError("This evaluation sampler returns a tuple")
        i = self.index
        if i >= 4 or float(timestep) != float(self.timesteps[i]):
            raise ValueError("Four-step sampler called out of order")
        clean = sample.float() - self.sigmas[i].item() * velocity.float()
        result = clean + self.sigmas[i + 1].item() * velocity.float() if i < 3 else clean
        self.index += 1
        return (result.to(sample.dtype),)


def build_t2v_scheduler(kind, steps, shift, device):
    """Build a flow-matching scheduler for Stage-1 aligned Wan2.2-T2V-A14B inference."""
    kind = kind.lower()
    if kind == "lightx2v":
        if steps != 4:
            raise ValueError("The lightx2v sampler requires steps=4")
        return LightX2VFourStep(device, shift=shift)
    if kind == "unipc":
        from diffusers import UniPCMultistepScheduler

        scheduler = UniPCMultistepScheduler(
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            num_train_timesteps=1000,
            flow_shift=float(shift),
            final_sigmas_type="zero",
        )
        raw_sigmas = np.linspace(1.0, 0.0, int(steps) + 1)[:-1]
        scheduler.set_timesteps(sigmas=raw_sigmas, device=device)
        return scheduler
    if kind == "euler":
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=float(shift),
            use_dynamic_shifting=False,
        )
        scheduler.set_timesteps(int(steps), device=device)
        return scheduler
    raise ValueError(f"Unsupported T2V sampler {kind!r}; choose 'unipc', 'euler', or 'lightx2v'")
