# MiniMax H3 Audio T8

MiniMax H3 video/audio nodes for ComfyUI: reference control, two-pass and long-video workflows, speech and singing, camera editing, and optional enhancement.

[简体中文](README.md) | English · Current version: **1.119.0** · [Changelog](CHANGELOG.md)

[Release notes](docs/RELEASE_1.119.0.md) · [Tela rendering](docs/TELA.md) · [Audio spans and reference outpainting](examples/workflows/111-j20/README.md) · [H3 Motion Q-Norm](docs/RELEASE_1.108.0.md) · [22 reviewed creation workflows](examples/workflows/98-nov12-reviewed/README.md)

[MoBack Turbo (experimental)](docs/MOBACK.md) replaces backgrounds and relights footage in four steps. Connect a video or decoded H3 frames, then guide the edit with text, a background image or an edited keyframe. [Sample workflows](examples/workflows/110-moback/).

## Install

Requires recent native ComfyUI H3 support. Manual installation:

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/T8mars/comfyui-minimax-h3-audio-T8.git minimax-h3-audio-T8
```

Exit and restart ComfyUI after installing/updating, then refresh the page. Manager can search `MiniMax H3 Audio T8`; Registry activation is separate from GitHub publication. Use GitHub if the latest version is not available there.

Windows update reports `Filename too long`? See [path limits and recovery](docs/WINDOWS_PATHS.md); preserve local changes and saved workflows.

## Choose a workflow

Replace placeholder models and media with your own before running.

Use a single complete prompt: [ordinary-prompt workflow index](examples/workflows/PLAIN_PROMPTS.md), including two-pass, chunked and resume variants.

|Goal|Start here|
|---|---|
|Built-in KJ H3 Sage guard for long sequences|[Setup](docs/H3_SAGE_LONG_GUARD.md) · [Single- and two-pass workflows](examples/workflows/113-sage-long/README.md)|
|EverWorld Omni Turbo: native 6 steps or 3D latent 6+2|[Setup](docs/EVERWORLD_OMNI.md) · [Four workflows](examples/workflows/112-everworld-omni/README.md)|
|Sulphur-3 optional corrector network|[Nodes and wiring](docs/SULPHUR3_CORRECTOR.md) · [Candidate graph](examples/workflows/99-sulphur3)|
|2D upscaling / LoRA windows / DMAD / IC / Flash6+3 / audio carry (EXP)|[22 reviewed graphs](examples/workflows/98-nov12-reviewed/README.md) · [Scope and wiring](docs/NOV12_CREATION_EXP.md)|
|TaoMate-HD / paired noise / NAG / stage reuse / local SFX (EXP)|[Experimental wiring](examples/workflows/96-nov05-exp/README.md) · [Usage and validation scope](docs/NOV05_INTEGRATION.md)|
|Pika H3 Flex six-step text / endpoint / reference generation (EXP)|[Three picture-reviewed workflows](examples/workflows/94-pika-flex/README.md) · [Guide](docs/PIKA_H3_FLEX.md)|
|Pika two-pass 4+2 / 3+3, regular and optional 2K 6+3 (EXP)|[Eight reviewed workflows](examples/workflows/95-pika-dual/README.md) · [Guide](docs/PIKA_DOUBLE_SAMPLING.md)|
|Same-condition AudioFirst / ordinary Wuli Hybrid (EXP)|[Two reviewed H13 workflows](examples/workflows/88-h13-reviewed/README.md) · [Wiring and limits](docs/H13_AUDIO_FIRST_HYBRID.md)|
|Spark / Wuli native 4/8-step, audio-only references, phase cards and Bridge sidecars (EXP)|[Eight reviewed H11 workflows](examples/workflows/87-h11-reviewed/README.md) · [Wiring and limits](docs/H11_NATIVE_EXTENSIONS.md)|
|Veda R2VA, FreeVideo INT8, Person Removal, source PCM and proposals (EXP)|[Nine H09 source templates](examples/workflows/86-h09-reviewed/README.md) · [Wiring and limits](docs/RELEASE_1.98.0.md)|
|Generate Foley for an existing video / reviewed H07 recipes (EXP)|[Seven workflows](examples/workflows/85-h07-reviewed/README.md) · [Foley usage](docs/H07_FOLEY_USAGE.md)|
|Box-marked actors and targets in a reference image (EXP)|[Visual marker workflows](examples/workflows/84-visual-marker/README.md) · [Wiring and limits](docs/VISUAL_MARKER_EXP.md)|
|First H3 generation / image-to-video|[Basic generation](examples/workflows/01-basic-generation)|
|Audio references, talking or singing|[Audio control](examples/workflows/02-audio-control) · [Native voice/emotion and Avatar](examples/workflows/36-avatar-voice/README.md)|
|Dual-model 4+4 or segmented long video|[Long-video workflows](examples/workflows/04-long-video)|
|Independent stages and external EAV/Relay|[Separated sampling](docs/MODULAR_SAMPLING_EXP.md) · [Veda eight-step](examples/workflows/63-veda-t2va/README.md)|
|FreeVideo FP8: 8+2 / true 4+4 (EXP)|[Six separated workflows](examples/workflows/72-freevideo-split/README.md) · [Independent runtime](docs/FREEVIDEO_EXP.md)|
|Nine Kijai originals, Acc8 Full/Pruned independent stages|[18 workflows](examples/workflows/71-kijai-experimental-split/README.md) · [Model pairing](docs/KIJAI_EXPERIMENTAL_LORAS_EXP.md)|
|External continuation, visible-face masks, no-face bypass and curve stages|[RADAR workflows and limits](docs/RELEASE_1.89.0.md)|
|Visually arrange shots, media and audio|[Obsidian Director](examples/workflows/39-director-console/README.md) (or use the dedicated `T8 Obsidian Director` entry in the ComfyUI left sidebar)|
|OpenVDN, FastH3, memory-saving patches|[Acceleration](examples/workflows/10-speed) · [Memory nodes](docs/H3_MEMORY_NODES_EXP.md)|
|Meridian camera and source-time editing|[Four-node workflows](examples/workflows/37-meridian/README.md)|
|First-pass dynamic preview / scoped cancellation|[TAEH3 preview](docs/TAEH3_SAMPLING_PREVIEW_EXP.md)|
|Enhancement / frame interpolation|[Topaz](docs/TOPAZ_EXP.md) · [DLSS-NR](examples/workflows/25-dlss-nr) · [DLSS interpolation](examples/workflows/29-dlss-fi)|
|More features and advanced setup|[All workflows](examples/workflows) · [Detailed guide](docs/README_DETAILS_EN.md)|

## Download models

Read each repository's setup and licenses. Do not overwrite different architectures with identically named checkpoints.

|Model / resource|Download and ComfyUI location|
|---|---|
|H3 transformer, Qwen, video/audio VAEs|`models/diffusion_models`, `models/text_encoders`, `models/vae`; [base setup](docs/README_ComfyUI.md)|
|TAEH3 temporal / 2D previews|[Taeh3-Comfy](https://huggingface.co/t8star/Taeh3-Comfy) → `models/vae_approx/`; the 2D file has a separate name|
|Meridian ConvRot INT8 + Omega1B512|[Meridian-Comfy](https://huggingface.co/t8star/Meridian-Comfy) → `models/meridian/`; Omega in `vggt-omega/checkpoints/`; code/assets and H3 VAE are separate|
|Semantic Bridge|[Semantic-Bridge-Comfy](https://huggingface.co/t8star/Semantic-Bridge-Comfy) → `models/semantic_bridge/t8_compat/`|
|OpenVDN bundle|[Vdn-Minimax-H3-Comfy](https://huggingface.co/t8star/Vdn-Minimax-H3-Comfy); retain the repository layout|
|H3-World action LoRA|[Minimax-H3-World-Comfy](https://huggingface.co/t8star/Minimax-H3-World-Comfy); [setup](examples/workflows/26-h3-world)|

Meridian's DMD is already merged: **do not apply the same DMD LoRA again**. Omega is the original PT geometry checkpoint, not INT8 or ordinary VGGT. TAEH3 is approximate preview only, not a final VAE or audio model.

## Important limits

- Use the matching workflows for `Advanced` / `EXP`. Accepted examples are not universal quality, hardware, or long-window guarantees.
- Existing graphs need no forced migration. Unknown LoRA/Sage/Sol stacks receive warnings rather than blanket connection bans; see [patch-stack policy](docs/PATCH_STACK_POLICY.md).
- Exact voice identity, word timing, seamless joins and universal 16GB performance are not promised. Slight seam color changes remain a known limitation.
- Topaz and DLSS are independent postprocessing with their own runtimes and resources; H3 weights alone are insufficient.

For red nodes, audio errors and model compatibility, see the [detailed guide](docs/README_DETAILS_EN.md). [Report issues](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/issues) with the full error, workflow and Core/node versions; remove credentials and private media.

## T8 links

|Platform|Link|
|---|---|
|Bilibili / YouTube|[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/)|
|API / online apps|[API (affiliate)](https://api.seedance.nz/sign-up?aff=5f4w) · [RunningHub (invite)](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121)|
|ComfyUI bundle / model drive|[ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Models](https://pan.quark.cn/s/c9c267081fbf)|
|Models / nodes|[Hugging Face](https://huggingface.co/t8star) · [Node GitHub](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)|

## Licenses and documentation

Node code: [GPL-3.0-or-later](LICENSE). No weights are included in this GitHub repository. Models/external assets retain their own licenses: Meridian weights use the MiniMax H3 Community License; Omega separately uses the FAIR Noncommercial Research License. Conversion grants no additional rights.

[Changelog](CHANGELOG.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Feature list](features.json) · [Homepage policy](docs/README_POLICY.md)
