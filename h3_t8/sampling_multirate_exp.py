from __future__ import annotations

import math

import torch

import comfy.model_sampling
import comfy.samplers
import comfy.utils
from comfy.k_diffusion.sampling import to_d

from .core import nested_av_parts


class MiniMaxH3MultiRateFlowSamplingEXP(
    comfy.model_sampling.ModelSamplingDiscreteFlow,
    comfy.model_sampling.CONST,
):
    @property
    def audio_scale(self):
        # This sampler owns the separate audio clock, so ComfyUI must not also
        # carry/scale the audio stream onto the video schedule.
        return 1.0


def model_uses_raw_audio_velocity(model) -> bool:
    """Detect the post-2026-08-06 ComfyUI MiniMax H3 sampling protocol."""
    base_model = getattr(model, "model", None)
    return callable(getattr(base_model, "audio_scale", None))


def shift_sigma(base_sigma, shift: float):
    return shift * base_sigma / (1.0 + (shift - 1.0) * base_sigma)


def time_shift_sigma(sigma, from_shift: float, to_shift: float):
    base_sigma = sigma / (from_shift + sigma * (1.0 - from_shift))
    return shift_sigma(base_sigma, to_shift)


def time_shift_slope(sigma, from_shift: float, to_shift: float):
    base_sigma = sigma / (from_shift + sigma * (1.0 - from_shift))
    numerator = to_shift * (1.0 + (from_shift - 1.0) * base_sigma) ** 2
    denominator = from_shift * (1.0 + (to_shift - 1.0) * base_sigma) ** 2
    return numerator / denominator


def balanced_microstep_counts(video_steps: int, audio_steps: int) -> tuple[int, ...]:
    if video_steps < 1:
        raise ValueError("video_steps must be at least 1")
    if audio_steps < video_steps:
        raise ValueError(
            "audio_steps must be greater than or equal to video_steps; "
            "the EXP sampler needs at least one joint H3 call per video macro step"
        )
    return tuple(
        ((macro + 1) * audio_steps) // video_steps
        - (macro * audio_steps) // video_steps
        for macro in range(video_steps)
    )


def multirate_flow_schedule(
    video_steps: int,
    audio_steps: int,
    shift_video: float,
) -> tuple[torch.Tensor, tuple[int, ...], tuple[int, ...]]:
    counts = balanced_microstep_counts(video_steps, audio_steps)
    base_sigmas = [1.0]
    macro_indices = [0]

    for macro, microsteps in enumerate(counts):
        macro_start = 1.0 - macro / video_steps
        macro_end = 1.0 - (macro + 1) / video_steps
        for micro in range(1, microsteps + 1):
            fraction = micro / microsteps
            base_sigmas.append(macro_start + (macro_end - macro_start) * fraction)
        macro_indices.append(len(base_sigmas) - 1)

    sigmas = shift_sigma(torch.tensor(base_sigmas, dtype=torch.float32), shift_video)
    return sigmas, tuple(macro_indices), counts


def _audio_step_scale(
    sigma_video,
    sigma_audio,
    slope_audio,
    denoise_mask,
    audio_velocity_is_raw: bool,
):
    flat_scale = -sigma_video
    dual_scale = -sigma_audio if audio_velocity_is_raw else -sigma_audio / slope_audio
    if denoise_mask is None:
        return dual_scale
    return flat_scale + denoise_mask * (dual_scale - flat_scale)


def sample_minimax_h3_multirate_exp_euler(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    *,
    video_values: int,
    packed_values: int,
    shift_video: float,
    shift_audio: float,
    macro_indices: tuple[int, ...],
    audio_velocity_is_raw: bool = False,
):
    extra_args = {} if extra_args is None else extra_args
    if x.shape[-1] != packed_values:
        raise ValueError(
            "MiniMax H3 packed latent changed after EXP sampler setup: "
            f"expected {packed_values} values, got {x.shape[-1]}"
        )
    if len(macro_indices) < 2 or macro_indices[0] != 0:
        raise ValueError("Invalid MiniMax H3 EXP macro-step boundaries")
    if macro_indices[-1] != len(sigmas) - 1:
        raise ValueError(
            "MiniMax H3 EXP sigma schedule changed after sampler setup: "
            f"expected {macro_indices[-1] + 1} values, got {len(sigmas)}"
        )

    denoise_mask = extra_args.get("denoise_mask")
    audio_mask = None
    if denoise_mask is not None:
        if denoise_mask.shape[-1] != packed_values:
            raise ValueError("MiniMax H3 denoise mask does not match the packed AV latent")
        audio_mask = denoise_mask[..., video_values:]

    video = x[..., :video_values]
    audio = x[..., video_values:]
    s_in = x.new_ones([x.shape[0]])
    progress = iter(comfy.utils.model_trange(len(sigmas) - 1, disable=disable))

    for macro in range(len(macro_indices) - 1):
        first_micro = macro_indices[macro]
        after_last_micro = macro_indices[macro + 1]
        sigma_macro_start = sigmas[first_micro]
        sigma_macro_end = sigmas[after_last_micro]
        video_start = video
        video_derivative = None

        for expected_step in range(first_micro, after_last_micro):
            step = next(progress)
            if step != expected_step:
                raise RuntimeError("MiniMax H3 EXP progress iterator returned an unexpected step")

            sigma_video = sigmas[step]
            sigma_video_next = sigmas[step + 1]
            if video_derivative is None:
                video_eval = video_start
            else:
                video_eval = video_start + video_derivative * (sigma_video - sigma_macro_start)

            x_eval = torch.cat((video_eval, audio), dim=-1)
            denoised = model(x_eval, sigma_video * s_in, **extra_args)
            derivative = to_d(x_eval, sigma_video, denoised)
            if video_derivative is None:
                video_derivative = derivative[..., :video_values]
            audio_derivative = derivative[..., video_values:]

            sigma_audio = time_shift_sigma(sigma_video, shift_video, shift_audio)
            sigma_audio_next = time_shift_sigma(sigma_video_next, shift_video, shift_audio)
            slope_audio = time_shift_slope(sigma_video, shift_video, shift_audio)
            video_delta = sigma_video_next - sigma_video
            audio_delta = sigma_audio_next - sigma_audio
            if not audio_velocity_is_raw:
                # Legacy H3 returned slope-scaled audio velocity; current H3
                # returns the raw audio-clock velocity.
                audio_delta = audio_delta / slope_audio
            if audio_mask is not None:
                audio_delta = video_delta + audio_mask * (audio_delta - video_delta)

            if callback is not None:
                video_endpoint = video_start - video_derivative * sigma_macro_start
                audio_endpoint_scale = _audio_step_scale(
                    sigma_video,
                    sigma_audio,
                    slope_audio,
                    audio_mask,
                    audio_velocity_is_raw,
                )
                audio_endpoint = audio + audio_derivative * audio_endpoint_scale
                callback({
                    "x": x_eval,
                    "i": step,
                    "sigma": sigma_video,
                    "sigma_hat": sigma_video,
                    "denoised": torch.cat((video_endpoint, audio_endpoint), dim=-1),
                })

            audio = audio + audio_derivative * audio_delta

        video = video_start + video_derivative * (sigma_macro_end - sigma_macro_start)

    return torch.cat((video, audio), dim=-1)


def _dual_clock_heun_schedule(sigmas, shift_video, shift_audio):
    if (not math.isfinite(shift_video) or shift_video <= 0. or
            not math.isfinite(shift_audio) or shift_audio <= 0.):
        raise ValueError("双时钟的音频和视频 shift 必须为有限正数")
    if sigmas.ndim != 1 or len(sigmas) < 2 or not sigmas.is_floating_point():
        raise ValueError("Heun 需要至少两个浮点 sigma")
    # Validate once, not one host/device round trip for each step.
    values = sigmas.detach().cpu().tolist()
    if (any(not math.isfinite(s) or not 0. <= s <= 1. for s in values)
            or any(a <= b for a, b in zip(values, values[1:]))):
        raise ValueError("Heun 的 sigma 必须在 [0,1] 内严格递减，0 只能是终点")
    return values[-1] == 0.


@torch.no_grad()
def sample_minimax_h3_dual_clock_heun(
    model, x, sigmas, extra_args=None, callback=None, disable=None, *,
    video_values: int, packed_values: int, shift_video: float, shift_audio: float,
    audio_velocity_is_raw: bool = False,
):
    terminal_zero = _dual_clock_heun_schedule(sigmas, shift_video, shift_audio)
    if x.shape[-1] != packed_values or not 0 < video_values < packed_values:
        raise ValueError("Heun 的打包 AV latent 形状与配置不符")
    extra_args = {} if extra_args is None else extra_args
    mask = extra_args.get("denoise_mask")
    if mask is not None and mask.shape[-1] != packed_values:
        raise ValueError("Heun 的打包 AV denoise mask 形状与配置不符")
    audio_mask = None if mask is None else mask[..., video_values:]
    s_in = x.new_ones([x.shape[0]])
    sigmas_audio = time_shift_sigma(sigmas, shift_video, shift_audio)
    audio_slopes = time_shift_slope(sigmas, shift_video, shift_audio)
    steps = len(sigmas) - 1
    nfe = 0

    def interval_delta(da, dv, slope):
        # Legacy Core's denoised-to-d path has already multiplied the
        # audio velocity by the local audio/video Jacobian.
        separate = da if audio_velocity_is_raw else da / slope
        # Match the existing Euler blend: locked audio stays on the flat
        # video clock (including fractional masks); do not re-mask the field.
        return separate if audio_mask is None else dv + audio_mask * (separate - dv)

    for step in comfy.utils.model_trange(steps, disable=disable):
        start, end = sigmas[step], sigmas[step + 1]
        dv = end - start
        da = sigmas_audio[step + 1] - sigmas_audio[step]
        left = to_d(x, start, model(x, start * s_in, **extra_args))
        nfe += 1
        left_v = left[..., :video_values]
        left_a = left[..., video_values:]
        da_left = interval_delta(da, dv, audio_slopes[step])
        predictor = torch.cat((x[..., :video_values] + left_v * dv,
                               x[..., video_values:] + left_a * da_left), dim=-1)
        if terminal_zero and step == steps - 1:
            updated = predictor
        else:
            right = to_d(predictor, end, model(predictor, end * s_in, **extra_args))
            nfe += 1
            da_right = interval_delta(da, dv, audio_slopes[step + 1])
            updated = torch.cat((x[..., :video_values] + (left_v + right[..., :video_values]) * (dv * .5),
                                 x[..., video_values:] + (left_a * da_left + right[..., video_values:] * da_right) * .5),
                                dim=-1)
        if callback is not None:
            endpoint_a = _audio_step_scale(start, sigmas_audio[step], audio_slopes[step],
                                           audio_mask, audio_velocity_is_raw)
            callback({"x": x, "i": step, "sigma": start, "sigma_hat": start, "model_evaluations": nfe,
                      "denoised": torch.cat((x[..., :video_values] - left_v * start,
                                             x[..., video_values:] + left_a * endpoint_a), dim=-1)})
        x = updated
    return x


def _prepare_dual_clock_model(model, shift_video, shift_audio):
    patched_model = model.clone()
    original_sampling = model.get_model_object("model_sampling")
    model_sampling = MiniMaxH3MultiRateFlowSamplingEXP(model.model.model_config)
    model_sampling.set_parameters(shift=shift_video)
    if hasattr(original_sampling, "noise_scale"):
        model_sampling.set_noise_scale(original_sampling.noise_scale)
    patched_model.add_object_patch("model_sampling", model_sampling)
    transformer_options = patched_model.model_options.get("transformer_options", {}).copy()
    transformer_options["minimax_h3_sigma_shift_video"] = shift_video
    transformer_options["minimax_h3_sigma_shift_audio"] = shift_audio
    patched_model.model_options["transformer_options"] = transformer_options
    return patched_model


def _build_piece_sampler(*, video_values, packed_values, shift_video, shift_audio,
                         audio_velocity_is_raw, macro_indices=None,
                         extra_options=None, inpaint_options=None):
    """Only geometry changes between pieces; never regenerate clocks or macro indices."""
    def sampler_function(model_wrap, x, schedule, extra_args=None, callback=None, disable=None):
        options = dict(video_values=video_values, packed_values=packed_values,
                       shift_video=shift_video, shift_audio=shift_audio,
                       audio_velocity_is_raw=audio_velocity_is_raw)
        if macro_indices is not None:
            return sample_minimax_h3_multirate_exp_euler(
                model_wrap, x, schedule, extra_args, callback, disable,
                macro_indices=macro_indices, **options,
            )
        return sample_minimax_h3_dual_clock_heun(
            model_wrap, x, schedule, extra_args, callback, disable, **options,
        )

    sampler_function.__name__ = ("sample_minimax_h3_dual_clock_heun" if macro_indices is None
                                 else "sample_minimax_h3_multirate_exp_euler")
    return comfy.samplers.KSAMPLER(
        sampler_function, extra_options=dict(extra_options or {}),
        inpaint_options=dict(inpaint_options or {}),
    )


def setup_dual_clock_heun(model, av_latent, steps, shift_video, shift_audio):
    video, audio = nested_av_parts(av_latent)
    if video.shape[1] != 24 or audio.shape[1] != 32 or audio.shape[2] != 2:
        raise ValueError(f"Heun 需要 MiniMax H3 AV latent，收到 {tuple(video.shape)} / {tuple(audio.shape)}")
    sigmas, _, _ = multirate_flow_schedule(steps, steps, shift_video)
    _dual_clock_heun_schedule(sigmas, shift_video, shift_audio)
    patched_model = _prepare_dual_clock_model(model, shift_video, shift_audio)
    video_values = math.prod(video.shape[1:])
    sampler = _build_piece_sampler(
        video_values=video_values, packed_values=video_values + math.prod(audio.shape[1:]),
        shift_video=shift_video, shift_audio=shift_audio,
        audio_velocity_is_raw=model_uses_raw_audio_velocity(model),
    )
    return patched_model, sampler, sigmas


def setup_multirate_exp_sampling(
    model,
    av_latent: dict,
    video_steps: int,
    audio_steps: int,
    shift_video: float,
    shift_audio: float,
):
    video, audio = nested_av_parts(av_latent)
    if video.shape[1] != 24 or audio.shape[1] != 32 or audio.shape[2] != 2:
        raise ValueError(
            "Unexpected MiniMax H3 AV channels: "
            f"video={tuple(video.shape)}, audio={tuple(audio.shape)}"
        )

    sigmas, macro_indices, _counts = multirate_flow_schedule(
        video_steps, audio_steps, shift_video
    )

    audio_velocity_is_raw = model_uses_raw_audio_velocity(model)
    patched_model = _prepare_dual_clock_model(model, shift_video, shift_audio)

    video_values = math.prod(video.shape[1:])
    sampler = _build_piece_sampler(
        video_values=video_values, packed_values=video_values + math.prod(audio.shape[1:]),
        shift_video=shift_video, shift_audio=shift_audio,
        audio_velocity_is_raw=audio_velocity_is_raw, macro_indices=macro_indices,
    )
    return patched_model, sampler, sigmas
