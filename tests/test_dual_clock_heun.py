"""Analytic and Comfy sampler-node tests for the opt-in H3 Heun solver."""
import asyncio

import pytest
import torch
import comfy.nested_tensor

from h3_audio_t8_pkg import comfy_entrypoint
from h3_audio_t8_pkg.nodes_multirate_exp import MiniMaxH3DualClockHeunEXPT8, MiniMaxH3MultiRateSamplerEXPT8
from h3_audio_t8_pkg.sampling_multirate_exp import (
    multirate_flow_schedule, sample_minimax_h3_multirate_exp_euler, sample_minimax_h3_dual_clock_heun,
    setup_dual_clock_heun,
)
from test_sampling_multirate_exp import FakeModelPatcher, FakeCurrentBaseModel

CONFIG = dict(video_values=1,packed_values=4,shift_video=12.,shift_audio=3.)


def audio_clock(sigma):
    return 3.*sigma/(12.-9.*sigma)


def jacobian(sigma):
    return 36./(12.-9.*sigma).square()


@pytest.mark.parametrize("raw",[True,False])
@pytest.mark.parametrize("end",[0.,.125])
def test_separate_endpoint_weights_and_masks(raw,end):
    sigmas=torch.tensor([1.,.82,.53,.29,end],dtype=torch.float64)
    initial=torch.tensor([[[.5,.25,.8,1.2]],[[.1,-.25,.33,.9]]],dtype=torch.float64)
    mask=torch.tensor([[[1.,0.,.4,1.]],[[1.,1.,.2,0.]]],dtype=torch.float64)
    calls, callbacks=[],[]
    model_options={"probe_token":"shared input","denoise_mask":mask}
    def model(x,s,**options):
        assert options["probe_token"]=="shared input" and options["denoise_mask"] is mask
        calls.append(float(s[0]))
        a=audio_clock(s[:,None,None])
        correction = 1. if raw else jacobian(s[:,None,None])
        dv=.2+.7*x[..., :1]+.3*s[:,None,None]
        da=(.4-.3*x[..., 1:]+.25*a+.11*x[..., :1])*correction
        return x-torch.cat((dv,da),-1)*s[:,None,None]
    actual=sample_minimax_h3_dual_clock_heun(model,initial,sigmas,extra_args=model_options,
        callback=callbacks.append,disable=True,audio_velocity_is_raw=raw,**CONFIG)
    expected=initial.clone()
    def increment(x,s,t):
        dv=t-s
        da=audio_clock(t)-audio_clock(s)
        unscaled=.4-.3*x[..., 1:]+.25*audio_clock(s)+.11*x[..., :1]
        if raw:
            audio=unscaled*((1-mask[...,1:])*dv+mask[...,1:]*da)
        else:
            audio=unscaled*((1-mask[...,1:])*dv*jacobian(s)+mask[...,1:]*da)
        return torch.cat(((.2+.7*x[..., :1]+.3*s)*dv,audio),-1)
    for left,right in zip(sigmas[:-1],sigmas[1:]):
        start_delta=increment(expected,left,right)
        if right==0:
            expected+=start_delta
        else:
            predicted=expected+start_delta
            expected+=(start_delta - increment(predicted,right,left))*.5
    assert torch.allclose(expected,actual,atol=1e-13,rtol=1e-13)
    endpoints=[float(s) for s in sigmas]
    assert calls==[v for a,b in zip(endpoints[:-1],endpoints[1:]) for v in (a,b) if v>0]
    assert len(calls)==(7 if end==0 else 8)
    assert callbacks[-1]['model_evaluations']==len(calls)
    assert len(callbacks)==4
    assert torch.equal(callbacks[0]['x'],initial)
    if end==0:
        assert torch.allclose(callbacks[-1]['denoised'],actual,atol=1e-13)
    assert model_options=={"probe_token":"shared input","denoise_mask":mask}


@pytest.mark.parametrize("raw",[True,False])
def test_equal_nfe_tracks_two_independent_analytic_discretizations(raw):
    shift={**CONFIG,"shift_video":1.0,"shift_audio":2.0}
    x=torch.tensor([[[1.25,.75,1.5,.8]]],dtype=torch.float64)
    lam=torch.tensor([[[.80,.40,-.45,1.4]]],dtype=torch.float64)
    def model(x,s,**_):
        jac=2./(1.+s[:,None,None]).square()
        flow=lam*x
        if not raw:
            flow=torch.cat((flow[..., :1],flow[..., 1:]*jac),-1)
        return x-flow*s[:,None,None]
    sample_args=dict(audio_velocity_is_raw=raw,disable=True,**shift)
    h,_,_=multirate_flow_schedule(5,5,1.)
    e,idx,_=multirate_flow_schedule(9,9,1.)
    heun=sample_minimax_h3_dual_clock_heun(model,x,h.double(),**sample_args)
    euler=sample_minimax_h3_multirate_exp_euler(model,x,e.double(),macro_indices=idx,**sample_args)
    exact=x*torch.exp(-lam)
    def closed_form(samples, heun_method):
        times=samples.double()
        a=2.*times/(1.+times)
        increments=torch.stack((times.diff(),a.diff(),a.diff(),a.diff()),dim=-1)
        rates=increments*lam.reshape(1,4)
        multiplier=1.+rates
        if heun_method:
            multiplier[:-1]+=.5*rates[:-1].square()
        return x*multiplier.prod(0)
    assert torch.allclose(heun,closed_form(h,True),rtol=1e-12,atol=1e-12)
    assert torch.allclose(euler,closed_form(e,False),rtol=1e-12,atol=1e-12)
    # The last interval is deliberately first order. Do not assume a
    # pointwise win over Euler at the same forward-call budget.
    dense,_,_=multirate_flow_schedule(12,12,1.)
    refined=sample_minimax_h3_dual_clock_heun(model,x,dense.double(),**sample_args)
    assert torch.linalg.vector_norm(refined-exact) < torch.linalg.vector_norm(heun-exact)


def test_one_step_zero_terminal_and_true_flat_lock():
    calls=[]
    def model(x,s,**_):
        calls.append(float(s[0]))
        return torch.full_like(x,.25)
    out=sample_minimax_h3_dual_clock_heun(model,torch.ones((1,1,4)),torch.tensor([.73,0.]),
        extra_args={"denoise_mask":torch.zeros((1,1,4))},disable=True,**CONFIG)
    assert torch.allclose(out,torch.full_like(out,.25))
    assert len(calls)==1 and calls[0]>0


@pytest.mark.parametrize("sigmas",[[1.,0.,0.],[.8,1.],[-.1,0.],[float('nan'),0.],[1.25,0.],[0.]])
def test_bad_schedule_rejected_before_model_forward(sigmas):
    def never(*_,**__):
        pytest.fail("invalid sigma called model")
    with pytest.raises(ValueError,match="sigma"):
        sample_minimax_h3_dual_clock_heun(never,torch.zeros(1,1,4),torch.tensor(sigmas),disable=True,**CONFIG)


def test_append_only_registration_and_model_inputs_preserved():
    ids=[n.define_schema().node_id for n in asyncio.run(comfy_entrypoint().get_node_list())]
    assert ids[811]=="MiniMaxH3DualClockHeunEXPT8" and ids.count(ids[811])==1
    schema=MiniMaxH3DualClockHeunEXPT8.define_schema()
    assert schema.is_experimental
    assert [i.id for i in schema.inputs]==["model","av_latent","steps","shift_video","shift_audio"]
    assert [i.id for i in MiniMaxH3MultiRateSamplerEXPT8.define_schema().inputs]==["model","av_latent","video_steps","audio_steps","shift_video","shift_audio"]
    source=FakeModelPatcher(FakeCurrentBaseModel())
    source.objects["model_sampling"].set_noise_scale(.63)
    source.model_options["transformer_options"]={"user_patch":"keep"}
    latent={"samples":comfy.nested_tensor.NestedTensor((torch.zeros(1,24,2,2,2),torch.zeros(1,32,2,8)))}
    model,sampler,sigmas=setup_dual_clock_heun(source,latent,4,12.,3.)
    assert model is not source and source.model_options=={"transformer_options":{"user_patch":"keep"}}
    assert model.model_options["transformer_options"]["user_patch"]=="keep"
    assert model.get_model_object("model_sampling").noise_scale==.63
    assert model.get_model_object("model_sampling").audio_scale==1.
    assert len(sigmas)==5 and sampler.sampler_function.__name__=="sample_minimax_h3_dual_clock_heun"


def _piece(w, frames):
    return {"samples": comfy.nested_tensor.NestedTensor((
        torch.zeros(1, 24, 2, 4, w), torch.zeros(1, 32, 2, frames),
    ))}


@pytest.mark.parametrize("kind", ["euler", "heun", "multirate"])
def test_piece_rebind_agrees_with_fresh_solver_and_keeps_options(kind):
    from h3_audio_t8_pkg.sampling import rebind_dual_clock_sampler, setup_dual_clock_sampling
    from h3_audio_t8_pkg.sampling_multirate_exp import setup_multirate_exp_sampling

    def setup(av):
        model = FakeModelPatcher(FakeCurrentBaseModel())
        if kind == "heun":
            return setup_dual_clock_heun(model, av, 4, 12., 3.)
        if kind == "multirate":
            return setup_multirate_exp_sampling(model, av, 4, 10, 12., 3.)
        return setup_dual_clock_sampling(model, av, 4, 12., 3.)

    def forward(x, sigma, **kwargs):
        return x * (1 - .25 * sigma.reshape(-1, 1, 1))

    source = _piece(9, 13)
    outer, sampler, sigmas = setup(source)
    sampler.extra_options["custom"] = "keep"
    sampler.inpaint_options["choice"] = True
    for piece in (_piece(5, 7), _piece(3, 9), source):
        _, fresh, selected = setup(piece)
        assert torch.equal(sigmas, selected)
        rebound = rebind_dual_clock_sampler(outer, piece, sampler)
        assert rebound is not sampler
        assert rebound.extra_options == {"custom": "keep"}
        assert rebound.inpaint_options == {"choice": True}
        assert rebound.sampler_function.__name__ == sampler.sampler_function.__name__
        v, a = piece["samples"].unbind()
        size = v.numel() + a.numel()
        x = torch.linspace(-1, 1, size).reshape(1, 1, -1)
        mask = torch.ones_like(x)
        mask[..., :v.numel()//2] = 0
        mask[..., -a.numel():] = .2

        def evaluate(s, x=x, mask=mask, sigmas=sigmas):
            return s.sampler_function(forward, x.clone(), sigmas, extra_args={"denoise_mask": mask}, disable=True)

        assert torch.equal(evaluate(rebound), evaluate(fresh))
        if piece is source:
            assert torch.equal(evaluate(sampler), evaluate(fresh))
        else:
            with pytest.raises(ValueError):
                evaluate(sampler)


def test_piece_rebind_does_not_strip_a_user_sampler_with_a_copied_name():
    import functools
    from h3_audio_t8_pkg.sampling import rebind_dual_clock_sampler, setup_dual_clock_sampling

    model, sampler, _ = setup_dual_clock_sampling(
        FakeModelPatcher(FakeCurrentBaseModel()), _piece(9, 13), 4, 12., 3.,
    )
    original = sampler.sampler_function

    @functools.wraps(original)
    def user_sampler(*args, **kwargs):
        return "third party"

    sampler.sampler_function = user_sampler
    result = rebind_dual_clock_sampler(model, _piece(4, 7), sampler)
    assert result is sampler and result.sampler_function() == "third party"


@pytest.mark.parametrize("plan_name", [
    "build_chunked_two_pass_plan", "build_chunked_two_pass_global_noise_plan",
    "build_chunked_two_pass_low_sigma_plan", "build_chunked_two_pass_masked_low_sigma_plan",
])
@pytest.mark.parametrize("restart", [False, True])
def test_two_pass_detail_mixer_spatial_core(plan_name, restart):
    """Real tiny CPU Core; per-tile AV geometry, not a trained seam-quality claim."""
    from comfy_extras.nodes_custom_sampler import RandomNoise
    from h3_audio_t8_pkg import chunked_two_pass_upscale_advanced as chunked
    from h3_audio_t8_pkg.detail_sampling_advanced import setup_two_pass_detail_mixer_sampling
    from test_chunked_two_pass_global_noise_advanced import _plan
    from test_detail_sampling_advanced import _two_pass_mixer_kwargs
    from test_fast_h3_v2_core_sampler import model
    from test_progressive_sampling_runtime import conditioning, latent

    source = latent()
    video, audio = source["samples"].unbind()
    generator = torch.Generator().manual_seed(139)
    video.normal_(generator=generator)
    audio.normal_(generator=generator)
    original = video.clone(), audio.clone()
    schedule = torch.tensor([0.85, 0.6316, 0.3158, 0.])
    config = dict(_two_pass_mixer_kwargs(), enable_tail=True, extra_tail_steps=1,
                  enable_model_time_bias=True, enable_stg=True, stg_double_blocks="0",
                  enable_restart=restart, restart_steps=1)
    selected, sampler, sigmas, nfe, forwards, _ = setup_two_pass_detail_mixer_sampling(
        model(), source, schedule, **config)
    assert nfe == 4 + int(restart) and forwards > nfe
    plan = _plan(getattr(chunked, plan_name))
    plan["tile_width"] = plan["tile_height"] = 64
    noise = RandomNoise.execute(908).result[0]
    video_noise = noise.generate_noise(source).tensors[0]
    sampler_function = sampler.sampler_function
    out, meta = chunked._spatial_resample(
        video, audio, conditioning(), plan, selected, noise, sampler, sigmas, None, 1.0,
        chunk_noise_video=video_noise, chunk_noise_audio=torch.zeros_like(audio),
        audio_sampling_policy="joint_av_preserve_input" if restart else "locked_input_audio",
    )
    assert out.shape == video.shape and torch.isfinite(out).all()
    assert not torch.equal(out, video)
    assert torch.equal(video, original[0]) and torch.equal(audio, original[1])
    assert sampler.sampler_function is sampler_function
    assert len(meta["col_sizes"]) == 2 and len(meta["row_sizes"]) == 1
    assert meta["sampler_rebound_tiles"] == 2

    # Independent reference: set the entire Detail Mixer up anew for each
    # spatial tile, retaining its tail, time bias, STG and optional restart.
    expected = []
    for offset in (0, 4):
        tile = video[..., offset:offset+4].clone()
        samples = comfy.nested_tensor.NestedTensor((tile, audio))
        mask = comfy.nested_tensor.NestedTensor((
            torch.ones(1, 1, *tile.shape[2:]),
            torch.ones_like(audio) if restart else torch.zeros_like(audio),
        ))
        piece = {"samples": samples, "noise_mask": mask}
        fresh, individual, sig, *rest = setup_two_pass_detail_mixer_sampling(
            model(), piece, schedule, **config)
        assert torch.equal(sig, sigmas)
        prepared = comfy.nested_tensor.NestedTensor((
            video_noise[..., offset:offset+4].contiguous(), torch.zeros_like(audio)))
        expected.append(chunked.sample_piece(
            piece, conditioning(), fresh, noise, individual, sig, None, 1.0,
            prepared_noise=prepared,
        ).tensors[0])
    torch.testing.assert_close(out, torch.cat(expected, dim=-1), atol=0, rtol=0)


def test_spatial_negative_keyframes_follow_positive_tile_and_foreign_solver(monkeypatch):
    from h3_audio_t8_pkg import chunked_two_pass_upscale_advanced as chunked
    from test_chunked_two_pass_global_noise_advanced import _plan
    from test_progressive_sampling_runtime import latent

    video, audio = latent()["samples"].unbind()
    plan = _plan(chunked.build_chunked_two_pass_global_noise_plan)
    plan["tile_width"] = plan["tile_height"] = 64
    keyframe = torch.arange(video.numel()).reshape_as(video).float()
    positive = [[None, {"minimax_keyframes": [{"latent": keyframe}]}]]
    negative = [[None, {"minimax_keyframes": [{"latent": -keyframe}]}]]
    foreign, calls = object(), []

    def sample(piece, pos, model, noise, sampler, sigmas, neg, cfg, **kwargs):
        assert sampler is foreign
        a = pos[0][1]["minimax_keyframes"][0]["latent"]
        b = neg[0][1]["minimax_keyframes"][0]["latent"]
        assert a.shape == b.shape == piece["samples"].tensors[0].shape
        assert torch.equal(a, -b)
        calls.append(a)
        return piece["samples"]

    monkeypatch.setattr(chunked, "sample_piece", sample)
    _, meta = chunked._spatial_resample(video, audio, positive, plan, None, None,
                                         foreign, None, negative, 2.)
    assert torch.equal(torch.cat(calls, dim=-1), keyframe)
    assert torch.equal(negative[0][1]["minimax_keyframes"][0]["latent"], -keyframe)
    assert meta["sampler_rebound_tiles"] == 0
