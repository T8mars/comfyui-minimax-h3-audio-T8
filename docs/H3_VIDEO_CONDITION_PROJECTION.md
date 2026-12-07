# MiniMax H3 video: lightweight encoder projection

The opt-in Video Encoder Projection node connects an existing CLIP loader to
the H3 video conditioner. It does not change your diffusion model, audio VAE,
previous workflows or the default stock 32B route. Select a matched
safetensors file from models/clip_projections; this node never fetches models.

- **ClipProj v3.1, linear**: select the 4B projection for a Qwen3-VL 4B
  donor, or the 8B projection for a Qwen3-VL 8B donor. Example loader
  types are Krea2 and BooGu respectively. The connector maps the donor
  layer to the actual 5120-dimensional video conditioning used by H3.
  Ordered reference images use H3's raw presentation, not the donor's
  chat template. A plain text checkpoint is not a vision tower.
- **Plato's Key, folded text ridge**: the tested canonical model cards
  pair Qwen3-VL-2B/4B with their same-width text-only keys. In current
  Core the generic Load CLIP type can initialize the published native
  Qwen3-VL-2B artifact. These keys cannot project image/video rows.
  Use a visual connector or stock 32B if you need visual references.

The bridge preserves the native dialogue markers and modality tags. It
uses the donor's real selectable taps, with projected weights kept on the
output device only for the calculation. A wrong width, missing vision
consumer or unsupported connector layout reports the actual mismatch.
There is no silent fallback to stock 32B. Encoder memory/time savings do
not certify whole-video speed or the quality of any spoken line.

Sources: [ClipProj code (MIT)](https://github.com/nicolab28/ComfyUI-ClipProj),
[published matrices](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3),
and [canonical Plato's Key formulas and limits](https://huggingface.co/kamahara/Qwen3-VL-PK-MiniMax-H3).
Model files are not included. Each publisher's terms remain applicable.

## Example workflows

Copy a workflow JSON from this repository into ComfyUI or drag it onto the canvas.
For a dual-reference example, replace the two sample Load Image selections with your own character and environment images, in that order.
The image and model assets are not bundled. Choose the equivalent installed base, VAEs and sampler if your local names differ.

- [4B FP8 + ClipProj：双图参考（本组对照首选）](../examples/workflows/103-video-projection/2026-12-06_H3_4B_双图参考.json)
- [8B FP8 + ClipProj：双图参考（进阶可选）](../examples/workflows/103-video-projection/2026-12-06_H3_8B_双图参考.json)
- [Plato 2B BF16：纯文本](../examples/workflows/103-video-projection/2026-12-06_H3_Plato_2B_纯文本.json)
- [Plato 4B FP8：纯文本](../examples/workflows/103-video-projection/2026-12-06_H3_Plato_4B_纯文本.json)

In the held two-image comparison (896×512, 124 frames, two languages), 4B reproduced both the illustrated actor
and background tapestry in sampled frames. The 8B variant accepted both image inputs and retained the actor but did
not reproduce that same tapestry in its sampled frames. Neither observation is a guarantee for other prompts.
The built-in 32B path remains the default. The projected route is optional, not a substitute for missing model or input validation.

Both T2VA examples use English and the canonical text-only keys. In the first matched Mandarin comparison,
2B BF16 missed the target line in the local recognition checks. With 4B FP8 the recognizers disagreed.
Use stock 32B when exact dialogue matters; no prompt language is blocked. Human quality has not been signed off.
