# pi-H3 in T8 — experimental

All four nodes are opt-in. They do not alter director defaults, the existing
LoRA loader, other H3 samplers or model files. Place the author's adapter
in ComfyUI `models/loras`. Choose the actual release and step count; the
two releases use different clocks even when both use four evaluations.

| Release | Evaluations | Max raw time | Final-step scale |
| --- | ---: | ---: | ---: |
| 1.0 | 2 | 0.93 | 0.60 |
| 1.0 | 4 | 0.96 | 0.60 |
| 1.5 | 2 | 1.00 | 0.50 |
| 1.5 | 4 | 1.00 | 0.50 |

The reference uses the FL2VA pruned INT8 ConvRot base (both prompt-only and
first/last-image paths), video shift 12, audio shift 3, BasicGuider, Euler,
and the complete schedule. For a custom schedule, the node maps raw time
using the connected model's sampling object after applying the explicitly
selected shifts. No filename claims or refusal based on base model name.
Unknown tensor targets are reported by name; malformed factor pairs and
genuine shape mismatches are errors. Existing user patch order is retained:
full adapter substitutions form a base layer, older user patches stay
ordered above it, then pi-H3 factors apply at the chosen strength. Strength
applies to factors, not the structural substitutions or DWD pixel head.

- **Normal VAE:** send the model to BasicGuider, `SIGMAS` to Sampler Custom
  Advanced and the output to the regular video/audio VAE decoders.
- **DWD:** connect the same BasicGuider, Euler, noise, schedule and AV
  latent to **H3 pi-H3 DWD Sample**. Its `images` output is the last-step
  pixel decode; use the `samples` output for VAE audio decode or
  continuation. The sample result and denoised output are not replaced.
  A missing positive last-step pixel capture is a specific error, not
  silently replaced by ordinary VAE images.

Source: [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) and
[ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow/tree/f259c78d494b16536626617104383ec0d88c0960)
by Hansheng Chen. The Sol pixel decoder is retained from the Apache-2.0
source; see [the included license](third_party/LakonLab-piFlow-LICENSE.txt).
Pairing a different base, LoRA stack or sampler does not inherit the source
workflow's quality results.


## Audio delivery and continuation

The workflow folder is examples/workflows/102-pi-h3. The native VAE and
DWD examples render picture and original audio normally. The FL2VA
examples require your own first and last inputs. The audio examples use a
stock **unadapted** H3 base branch in addition to the pi-H3 picture branch.

- **前置冻音 / audio first:** a 128×64 stock-H3 draft samples audio with
  Euler/Simple, 12 steps and CFG 4. Source AV Prepare freezes that audio
  while the 4-step picture runs. Finalize Frozen Audio checks the exact
  draft, prepared mask and actual sampled result before restoring the
  original audio tensor against floating-point round-trip loss. The
  result reuses the actual video tensor and provides the untouched
  sampled AV as a separate output.
- **锁画面重采音 / audio post:** choose your actual saved VAE or DWD
  picture in Load Video. The workflow encodes a 384×224 guide and
  freezes it during an independent 12-step stock audio run. The small
  guide is not the delivered picture and never replaces a continuation
  latent. The **Replace Soundtrack** output node uses FFmpeg/FFprobe on
  PATH to write a new MP4. It copies the original video packets
  (including their rational timestamps), encodes only the new audio,
  trims the raw PCM tail to the picture duration and validates the
  result before publishing it. It will not overwrite an existing
  output or silently ignore a virtual trim.
- These mutually exclusive examples do not enable experimental frozen
  KV reuse. Start with stock H3 for audio and keep the original AV
  latent; picture and audio quality still require human review.

The distributed workflow JSONs do not bundle media. Replace the example
file selections with your own loaded beginning/end frames or an existing
untrimmed picture file. All setup choices are visible in the graph.

A repeated 1.0 author run with identical graph, weights, seed and settings
was not bit-identical; do not assume identical audio or frames across
runs. The tested 1.5 pairs matched the reference in the measured setup.
