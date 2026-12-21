import torch
import pytest

from comfy.ldm.minimax.model import PackedLayout
from h3_audio_t8_pkg.speed_advanced import StageConditioning
from h3_audio_t8_pkg.speed_references import shrink_spatial, reduce_dense, StageReferences
from h3_audio_t8_pkg.core import empty_av_latent, nested_av_parts


def test_spatial_dct_constant_amplitude_and_frames_preserved():
    scipy = pytest.importorskip("scipy.fft")
    x = torch.arange(6.).view(1, 2, 3, 1, 1).expand(1, 2, 3, 12, 16)
    reduced = shrink_spatial(x, 6, 8, chunk=2)
    torch.testing.assert_close(reduced, x[..., :6, :8])
    x = torch.randn((1, 2, 3, 12, 16))
    spec = scipy.dctn(x.numpy(), axes=(-2, -1), norm="ortho")
    ref = scipy.idctn(spec[..., :6, :8] / 2., axes=(-2, -1), norm="ortho")
    torch.testing.assert_close(shrink_spatial(x, 6, 8), torch.tensor(ref), atol=1e-6, rtol=1e-6)


def image(h=8, w=8):
    return dict(kind="image", latent_h=h, latent_w=w, latent=torch.randn(1, 24, 1, h, w))


@pytest.mark.parametrize("offset,expected", [(1, False), (0, True), (-1, True)])
def test_exact_ten_percent_boundary_and_untouched_full_grid(offset, expected):
    # 16 reference rows plus 16 video rows and 2 audio rows
    full = [[torch.randn(1, 126 + offset, 6), {"minimax_refs": [image()]}]]
    video = torch.zeros(1, 24, 1, 8, 8)
    audio = torch.zeros(1, 32, 2, 1)
    result, info = reduce_dense(full, video, audio, scale=.5)
    assert info['total'] == 160 + offset
    assert (result is not full) == expected
    assert info['after'] == (4 if expected else 16)
    assert full[0][1]['minimax_refs'][0]['latent_h'] == 8
    assert reduce_dense(full, video, audio, scale=1)[0] is full


def test_video_audio_keeps_order_time_and_original_audio():
    av = dict(image(), kind='video_audio', latent_t=2, latent=torch.randn(1, 24, 2, 8, 8),
              audio_latent=torch.randn(1, 32, 2, 4), ref_audio_t=4)
    refs = [image(), av]
    context = torch.randn(1, 6, 7)
    full = [[context, {"minimax_refs": refs}]]
    result, info = reduce_dense(full, torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 3), scale=.5)
    new = result[0][1]['minimax_refs']
    assert info['after'] == 12 and result[0][0] is context
    assert new[1]['audio_latent'] is av['audio_latent']
    assert new[1]['latent'].shape == (1, 24, 2, 4, 4)
    layouts = [PackedLayout(6, 2, 8, 8, 3, refs=items) for items in (refs, new)]
    assert torch.equal(layouts[0].position_ids[-38:], layouts[1].position_ids[-38:])
    av["is_sparse"] = True
    assert reduce_dense(full, torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 3), scale=.5)[0] is full


def test_three_stages_derive_once_from_original_and_restore_full():
    calls = []
    def build(src, width, height):
        calls.append((width, height))
        latent, _ = empty_av_latent(width, height, src["length"])
        return StageConditioning([[torch.zeros(1, 9, 4), {"minimax_refs": [image(48, 48)]}]],
                                 latent, None, "prompt", "map", "report")
    source = dict(length=73, audio_mode="native", ref_images={"ref_image_0": object()})
    stages = StageReferences(source, {"height":384, "width":384}, 4, build)
    low, mid, high = (stages.stage(n, n) for n in (192, 288, 384))
    assert high is stages.full
    assert calls == [(384, 384)]
    assert [s.positive[0][1]["minimax_refs"][0]["latent_h"] for s in (low, mid, high)] == [24, 36, 48]
    assert len({nested_av_parts(s.latent)[1].shape for s in (low, mid, high)}) == 1
    source["first_frame"] = torch.ones(1)
    assert stages.stage(192, 192).route == "full_conditioning_rebuild"


@pytest.mark.parametrize("width,height", [(896,512),(512,896)])
@pytest.mark.parametrize("target", [.27,.35])
def test_multiref_density_preserves_target_and_audio_positions(width,height,target):
    source, _ = empty_av_latent(width,height,73)
    v,a = nested_av_parts(source)
    h,w = v.shape[-2:]
    frame = h*w//4
    target_rows = frame*v.shape[2] + a.shape[-1]*2
    count = int((target_rows+128)*target/((1-target)*frame)) + 1
    text_rows = round(count*frame/target)-target_rows-count*frame
    refs = [image(h,w),dict(kind="video_audio", latent_h=h,latent_w=w,latent_t=count-1,ref_audio_t=8,
                          latent=torch.randn(1,24,count-1,h,w),audio_latent=torch.randn(1,32,2,8))]
    prompt = [[torch.randn(1,text_rows-16,8),{"minimax_refs":refs}]]
    result, info = reduce_dense(prompt,v,a,scale=.5)
    assert info["reason"] == "reduced"
    assert info["before"]/info["total"] == pytest.approx(target, abs=.0001)
    assert info["before"] == info["after"]*4
    smaller = result[0][1]["minimax_refs"]
    assert smaller[1]["audio_latent"] is refs[1]["audio_latent"]
    layouts = [PackedLayout(text_rows-16,*v.shape[2:],a.shape[-1],refs=group) for group in (refs,smaller)]
    assert torch.equal(*(layout.position_ids[-target_rows:] for layout in layouts))
    assert [r["kind"] for r in smaller] == ["image","video_audio"]
    assert smaller[1]["latent_t"] == refs[1]["latent_t"]
    assert not torch.cuda.is_initialized()
