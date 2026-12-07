"""Window fallback gates on the error type, not its string."""
from types import SimpleNamespace

import pytest
import torch
from h3_audio_t8_pkg import chunked_two_pass_upscale_advanced as legacy
from test_chunked_two_pass_parity import harness, _plan


def instrument(harness, monkeypatch, error, *, over=15):
    calls, run = harness
    original = legacy.sample_piece
    shapes = []
    def sample(piece, *args, **kwargs):
        v, _ = piece['samples'].unbind()
        size = v.shape[2]
        shapes.append(size)
        if size > over:
            raise error
        return original(piece, *args, **kwargs)
    monkeypatch.setattr(legacy, 'sample_piece', sample)
    return calls, run, shapes


def options(enable=True):
    plan = _plan(temporal_chunk_frames=68, temporal_overlap_frames=17)
    plan['retry_cuda_oom'] = enable
    return plan


def test_explicit_cuda_oom_retry_keeps_timeline_model_noise_and_sigma(harness, monkeypatch):
    err = torch.cuda.OutOfMemoryError('private allocator test fixture')
    calls, run, attempts = instrument(harness, monkeypatch, err)
    model = SimpleNamespace(load_device=torch.device('cuda'))
    out, report = run(plan=options(), model=model, tokens=20, audio_tokens=113)
    v, a = out['samples'].unbind()
    assert attempts == [20, 10, 15]
    assert torch.equal(v, torch.full_like(v, 2))
    assert torch.equal(a, torch.full_like(a, 3))
    assert v.shape[2] == 20 and a.shape[-1] == 113
    assert calls['noise'] == calls['upscale'] == 1
    assert len(calls['conditions']) == 2
    assert all(row[2] is model for row in calls['conditions'])
    assert torch.equal(calls['conditions'][0][3], calls['conditions'][1][3])
    assert report['segments'][1]['locked_video_overlap_tokens'] == 5
    assert report['segments'][1]['locked_audio_overlap_tokens'] > 0
    assert report['cuda_oom_recovery']['retry_count'] == 1
    one, = report['cuda_oom_recovery']['attempts']
    assert one['failed_video_tokens'] == [0, 20]
    assert one['new_video_token_windows'] == [[0, 10], [5, 20]]
    assert one['exception'] == type(err).__name__
    assert report['total_model_calls_including_coarse_contract'] == 12


@pytest.mark.parametrize('case', ['disabled', 'cpu', 'wording', 'invalid_condition', 'too_short', 'no_overlap'])
def test_other_errors_or_unsplittable_leave_original_exception(harness, monkeypatch, case):
    err = (RuntimeError('CUDA out of memory was mentioned in the previous shot')
           if case == 'wording' else ValueError('Keyframe shape mismatch') if case == 'invalid_condition'
           else torch.cuda.OutOfMemoryError('original actual error object'))
    _, run, attempts = instrument(harness, monkeypatch, err, over=1)
    plan = options(case != 'disabled')
    if case == 'no_overlap':
        plan['temporal_overlap_frames'] = 0
    model = SimpleNamespace(load_device=torch.device('cpu' if case == 'cpu' else 'cuda'))
    n = 10 if case == 'too_short' else 20
    with pytest.raises(type(err)) as ex:
        run(plan=plan, model=model, tokens=n, audio_tokens=57 if n==10 else 113)
    assert ex.value is err and attempts == [n]
