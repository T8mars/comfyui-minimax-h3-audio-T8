# Third-party notices

## H21 independent runtime and sampling extensions

Thanks to MiniMax, ComfyUI, PTD, FreeVideo / OpenVDN, Veda, HyperFlow and
Kijai authors. The original-precision base converter retains the
[Apache-2.0 license](THIRD_PARTY_NOTICES/H21-PTD-BASE-APACHE2.txt),
[upstream NOTICE](THIRD_PARTY_NOTICES/H21-PTD-BASE-NOTICE.txt) and
[fixed-source conversion boundaries](THIRD_PARTY_NOTICES/H21-PTD-BASE-SOURCES.md).
The independent H21 FreeVideo adapter targets fixed commit
`f2c25e6e4f82d5ad9ed966998423762503d98e5c`; source and model assets are
separately prepared with their original licenses and notices. See
[H21 FreeVideo](docs/H21_FREEVIDEO_RUNTIME_EXP.md),
[PTD expert conversion](docs/H21_PTD_SAFE_CONVERSION.md) and
[experimental MC operators](docs/H21_MC_SEAM_EXP.md) for provenance and limits.
No model weights, personal input media or private integration probe is bundled.
Source acknowledgement does not transfer weight licenses or certify all combinations.

## H14 token-row LoRA scope

Thanks to baslack / Scriptorium for the original token-row LoRA idea and prototype,
and to ComfyUI and Wuli-art / sandpies. See [source boundaries](THIRD_PARTY_NOTICES/H14-SOURCES.md)
and the retained [Scriptorium MIT license](THIRD_PARTY_NOTICES/H14-Scriptorium-LICENSE.txt).
No checkpoint, private reference or review media is bundled. Shared attention can
still affect the other modality; acknowledgement is not an isolation or speed guarantee.

## H13 AudioFirst and ordinary native Hybrid

Thanks to sepiablue-ai / AudioFirst, Wuli-art, sandpies, FlashGen / Kijai,
smhfacct and MiniMax. See [H13 sources and license boundaries](THIRD_PARTY_NOTICES/H13-SOURCES.md).
Code and separately downloaded weights retain their respective terms; neither
models nor private references are bundled, and acknowledgement is not universal
quality or speed certification.

## Optional FreeToken-portable prompt proposal

The independent H09 prompt provider calls FreeVideo's `prompt_vlm` at
`ebc94ecdeec3cbfe74040fe69a5116a62bf01dcd` (Apache-2.0), whose portable
single-request ops credit [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken)
`555efd89447232a555e05d187256b76a51c1aaa0` (Apache-2.0).
Thanks to FreeVideo, FreeToken and Qwen authors. This is not the complete
FreeToken platform, and upstream source is separately prepared with its
original notices, not vendored here. The separate
[Qwen3-VL-4B-Instruct model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
retains Apache-2.0 terms; weights are not bundled. Proposals require explicit
adoption and are not fact or perceptual-quality certification. See
[usage and limits](docs/H09_PROMPT_PROVIDER.md).

## FreeVideo prepared INT8 independent integration

The additive H09 INT8 adapter targets [FlashML-org/FreeVideo](https://github.com/FlashML-org/FreeVideo)
v0.3.20, commit `ebc94ecdeec3cbfe74040fe69a5116a62bf01dcd`, and its
separate prepared rowwise ConvRot INT8 catalog. Thanks to FreeVideo, OpenVDN
and MiniMax authors. Upstream engine code and dependencies are separately
prepared under their original notices; this adapter does not bundle the model,
install the launcher, or replace the existing FP8 implementation.
The [OpenVDN model](https://huggingface.co/OpenVDN/vdn-minimax-h3-edge)
at `da37681f5a1f7015fdb63482142b865111b687d3` retains its own model terms;
public download is not a redistribution grant. See [INT8 boundaries](docs/H09_FREEVIDEO_INT8_EXP.md).

## Veda R2VA predictor integration

The additive R2VA nodes use the predictor format, reference-span layout and
independent reference/generated tile-budget semantics documented in
[`veda-sparse/Veda-on-ComfyUI`](https://github.com/veda-sparse/Veda-on-ComfyUI)
at `8d7ac153ac215d636eaf1b5910b0536c3de9e6ed` (MIT).
Thanks to the Veda-Sparse / Miowtion authors. Existing vendored modules and
their [MIT notice](h3_t8/veda_vendor/LICENSE) are retained unchanged.
The new adapter uses T8 PyTorch Flex, not the upstream Sage-derived INT8 kernel;
that INT8 kernel is not copied or redistributed by this integration.
The [R2VA predictor](https://huggingface.co/Veda-Sparse/Minimax-H3-R2VA-Veda-Preview)
is a separately downloaded MiniMax H3 Community License asset, not an MIT
weight bundled with the plugin. See [R2VA usage and validation limits](docs/VEDA_R2VA_EXP.md).

## Akatz Labs Person Remover V1 (experimental integration)

Thanks to Akatz Labs for [MiniMax H3 Person Remover V1](https://huggingface.co/akatz-ai/MiniMax-H3-Person-Remover-LoRA),
revision `bbc23bf8d6ef833aef43afc0ae740b7cf937d763`, its model card and native workflow.
Powered by MiniMax H3; this modification is not an official MiniMax release.
The separately downloaded weights remain subject to the MiniMax H3 Community License;
they are not included in the plugin. Source, weights and dataset rights remain separate.
The author's [H3 Relay](https://github.com/akatz-ai/h3-relay) is a separate GPL-3.0 project.
T8 implements independent separated window/PCM contracts on native ComfyUI interfaces;
it does not install or replace Relay or copy its global layout patch or cache records.
See [the experimental usage and verification boundary](docs/H09_PERSON_REMOVAL_EXP.md).


## H16-3 chunked PASS2 reference

The optional `DeciiaChunkedPass2Sampler` was designed after reviewing the public
H16-3 discussion and the subsequently supplied thin-wrapper reference in
[`deciia/ComfyUI_Deciia_All`](https://github.com/deciia/ComfyUI_Deciia_All),
which is distributed under the GPL-3.0-or-later license. The reference path is
`minimax_h3/h3_sampling/chunked_pass2.py`; the accompanying test workflow is
`examples/workflows/P8a-T8-H3-ChunkedPASS2-testB.json`. This repository does not
copy that source, workflow, media or model weights. The formal node is a native
adapter over the T8 v4 chunked executor and keeps first-pass audio as the safe
default. Experimental refined audio uses absolute timeline placement, overlap
crossfade and quiet-tail fallback. One documented qualification sample received
user audio/video acceptance; this is not a claim of upstream numerical parity or
universal quality. See [the H16-3 guide](docs/H16_3_CHUNKED_PASS2_EXP.md).

## Optional Meridian and TAEH3 assets

The independent Meridian adapter calls separately installed
[Viggle/Meridian](https://huggingface.co/Viggle/Meridian) source/assets at
`2083d059d8544ff7eaaf86966b83e4964a904737` and separately authorized
[facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega)1B512 source/weights.
Neither upstream source, gated Omega assets nor model weights are redistributed in this repository.
The separately hosted [T8 Meridian model repository](https://huggingface.co/t8star/Meridian-Comfy)
provides the converted checkpoint under the MiniMax H3 Community License and the unchanged
Omega1B512 PT under its separate FAIR Noncommercial Research License, including full licenses
and attribution. Gated upstream access does not itself revoke the license's redistribution grant.
Conversion merges the paired DMD and maps tensors into native ComfyUI ConvRot INT8;
it does not grant new model rights or relicense upstream assets.
The strict standalone2D tiny preview graph corresponds to the separately supplied
[Kijai/MiniMax-H3-TAE](https://huggingface.co/Kijai/MiniMax-H3-TAE) checkpoint and uses
ComfyUI's TAE primitives, without requiring KJNodes. Keep its weights separate from
the temporal TAEH3 decoder. See the Meridian and sampling-preview guides for prerequisites.
The separately hosted [TAEH3 model repository](https://huggingface.co/t8star/Taeh3-Comfy)
preserves the temporal file's MIT license and Kijai2D's Apache-2.0 license; only the2D filename changes.

## H3-to-LTX standard latent adapter

The optional standard LATENT entry calls separately installed NVlabs/Sana source
at `144085566a866f9784f3798d4c8d1603f3adbccf` and separately supplied
[Efficient-Large-Model/H3-to-LTX-Latent-Adapter](https://huggingface.co/Efficient-Large-Model/H3-to-LTX-Latent-Adapter)
weights at `1792c42689a0f22de880eaf57a187c6a373a636d`. Neither source nor weights
are redistributed here. The node's code license does not relicense those assets.
See [the standard latent boundary](docs/H16_STANDARD_LATENT_ADAPTER_EXP.md).

## H3 Semantic Bridge / BUNNY conditioning adapters

The opt-in adapter independently implements the public six-tensor
5120→512→512→5120 SiLU mathematical contract. It does not vendor community-node
source or distribute a teacher model. Separately downloaded weights come from
[Semantic Bridge v1](https://huggingface.co/speach1sdef178/MiniMax-H3-Semantic-Bridge)
at `b9fe58ba6f428d990a59f20f09f719c8fbc67f7d` and
[BUNNY ActionLogic v1](https://huggingface.co/JOKER141/BUNNY_H3_Conditioning_Bridge)
at `658bfbb0c49f6e8f79d727c7d261efa9e3853893`. The
[T8 Compat download](https://huggingface.co/t8star/Semantic-Bridge-Comfy) preserves
tensor values and stored dtypes, adding provenance metadata only. Model terms,
LICENSE and NOTICE remain separate from this code license; conversion does not
grant new rights or make BUNNY a conversion of the first model. Consult the full
downloaded model notices and [integration guide](docs/SEMANTIC_BRIDGE_EXP.md).

## Prepared Tao / LTX candidate integration

The experimental Prepared routes use separately supplied TaoMate-H3, LTX-2 and
Sana source directories and separately supplied model weights. Fixed revisions,
observed upstream license files, tested dependencies and limitations are listed
in [Prepared sources and environment](docs/PREPARED_SOURCES_AND_ENVIRONMENT.md).
No external model weights, isolated Python environment or complete upstream
repository is distributed in this candidate. This project's license does not
relicense those external components. The scoped H16 standard-adapter refinement
and Tao two-request public GPU runs are now qualified separately from historical
original-pilot checkpoint reuse. See [current scope](docs/H16_SOURCE_UPDATE_20260917.md);
other inputs and historical wrappers do not inherit that qualification.

## OpenVDN MiniMax H3 hybrid attention

The optional OpenVDN MiniMax H3 Advanced integration adapts the hybrid-attention
mathematics published by [`OpenVDN/vdn-minimax-h3`](https://huggingface.co/OpenVDN/vdn-minimax-h3)
at model revision `18be6bcc4ee72585eee322ba28b5ccac2cf85ef0` and source revision
`b8cb28fbfca0266d1c7742a9f25ab8b58191de97`. The reviewed source is Apache-2.0;
the separately downloaded model artifacts are governed by the MiniMax H3 Community
License included in that model repository. The upstream Apache license and NOTICE are
preserved at [`OpenVDN-LICENSE.txt`](THIRD_PARTY_NOTICES/OpenVDN-LICENSE.txt) and
[`OpenVDN-NOTICE.txt`](THIRD_PARTY_NOTICES/OpenVDN-NOTICE.txt). The T8 repository does
not redistribute those weights. Users install them separately and remain responsible
for their terms. The weight agreement's Applicable Territory excludes the European
Union, United Kingdom, Republic of Korea, and United States of America; read the full
agreement in the downloaded model directory before use.

The integration is rewritten for ComfyUI's native fused-QKV H3 model, PackedLayout,
ModelPatcher lifecycle, and grouped PyTorch SDPA. It does not vendor or import the
upstream Diffusers transformer patch, FlashAttention-4/Triton kernels, or model weights.
The runtime never downloads files.

## FastVideo FastH3 Preview VSA and Comfy Kitchen

The optional FastH3 VSA route is a ComfyUI integration informed by the Apache-2.0
[`hao-ai-lab/FastVideo`](https://github.com/hao-ai-lab/FastVideo) MiniMax H3 VSA implementation and
the Apache-2.0 [`Comfy-Org/comfy-kitchen`](https://github.com/Comfy-Org/comfy-kitchen) VSA API proposed
in PR #117. This repository does not copy or redistribute their source, compiled wheels, or model weights.
Users install a compatible Comfy Kitchen build and the official FastVideo VSA/Data-Free adapter separately.
The dense fallback does not import or claim this sparse route.

## FlashVSR / TE-Speed public core

The optional FlashVSR nodes include a modified copy of the public Apache-2.0 FlashVSR inference core.
Source revisions, local modifications and the separately installed Sparse Sage dependency are documented
in [`THIRD_PARTY_NOTICES/FlashVSR.md`](THIRD_PARTY_NOTICES/FlashVSR.md). No model weight or compiled
`spas_sage_attn` wheel is redistributed by this repository.

## Alibaba PAI MiniMax-H3 PDD acceleration adapters

The optional `MiniMax H3 PDD 8-Step Setup (T8 Advanced EXP)` node implements a clean-room ComfyUI
integration of the Parallel Decoding Distillation schedule and dynamic output-head behavior published
with [`alibaba-pai/MiniMax-H3-Acc-LoRAs`](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs).
The implementation was reviewed against upstream revision
`78db175437ee05df7ec492ee366f01b68b8d20e6`, whose reference code is distributed under the
Apache License 2.0. No PDD model weight is committed or redistributed by this repository. Users must
install the matching FL2VA or Ref2VA adapter and base model themselves. The node is optional and does
not alter stable nodes or legacy workflows when it is not connected.

## LightX2V MiniMax H3 Turbo-SLA and SpargeAttn kernel

The optional MiniMax H3 LightX2V SLA Advanced node implements a clean-room ComfyUI adapter for the
dynamic sparse-attention routing math reviewed at fixed LightX2V revision
[`lightx2v/LightX2V@f8aee98b`](https://github.com/ModelTC/LightX2V/tree/f8aee98b5462cca8d7288888146ebd95592bf266).
It authenticates a user-installed LoRA from fixed Hugging Face model revision
[`lightx2v/Minimax-h3-Turbo-SLA@10ade67c`](https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA/tree/10ade67cd15ff7a135fa35c2a0673ea96c839247).
Neither model weights nor LightX2V source files are redistributed by this repository.

Sparse execution optionally calls the separately installed
[`thu-ml/SpargeAttn`](https://github.com/thu-ml/SpargeAttn) `spas-sage-attn` package, which is
distributed under the BSD 3-Clause License. The package is loaded only by the explicit sparse SLA
route; stable nodes and the SLA disabled path do not depend on it. Users remain responsible for
installing a wheel compatible with their ComfyUI Torch, CUDA and GPU architecture.

The optional SLA + KJ Sage Composer interoperates with a separately installed
[`kijai/ComfyUI-KJNodes`](https://github.com/kijai/ComfyUI-KJNodes) MiniMax H3 memory-efficient
SageAttention patch, distributed under GPL-3.0. The composer authenticates and conditionally
delegates that installed bound forward at runtime; no KJNodes source file is copied or redistributed
by this repository. The ordinary SLA node remains independent of KJNodes.

The independent T8 Low VRAM Attention and Chunk FeedForward nodes were designed after reviewing
the behavior of KJNodes' MiniMax H3 memory helpers at fixed revision
`d3cfe21625e5170126ce06fbfcfe1d88108688c3` (`nodes/minimax_nodes.py`, SHA-256
`acbfdd2c25ebec34b1ade23d4856931209a9e1d5b690b810f2cef0af47832642`). The T8 implementation is
maintained in this GPL-3.0-or-later repository, imports no KJNodes module, and redistributes no
KJNodes file. KJ's object-patched memory nodes and the independent T8 nodes must not be stacked on
the same MODEL branch because they own overlapping forwards.

## ComfyUI-ClipProj interoperability

The optional ClipProj audit and bridge workflows interoperate with a separately installed
[`nicolab28/ComfyUI-ClipProj`](https://github.com/nicolab28/ComfyUI-ClipProj) tree. Local validation
used version 0.1.13 at fixed revision `c01ba8fb8f41b4f2094dbd0b185cdc238fb6134c`, whose source is
distributed under the MIT License. This repository does not copy or redistribute its source or any
Qwen/ClipProj model weights. Stable MiniMax H3 workflows do not import it; the external
`ClipProjApply` node and a user-supplied dimension-matched projection matrix are required only by
explicitly selected ClipProj workflows.

The in-tree optional H3 Video Encoder Projection node uses the ClipProj v3.1 matrix
format and the canonical Plato's Key text-only connector format. It does not
require the external ClipProj extension, ship its model weights, or change the
requirements of the older bridge examples. Sources and model links are listed in
[H3 video projection](docs/H3_VIDEO_CONDITION_PROJECTION.md).

## ComfyUI-sol-attn interoperability

The optional Sol-Attn audit and conservative workflow interoperate with a separately installed
[`Saganaki22/ComfyUI-sol-attn`](https://github.com/Saganaki22/ComfyUI-sol-attn) tree. Local validation
used version 0.6.2 at fixed revision `930a4d6e432ff8b8ed5e30ff2f72519b92d69bdf`, whose source is
distributed under the Apache License 2.0. No upstream source or compiled kernel is redistributed by
this repository. Stable, dense and disabled routes do not import Sol-Attn; users must install a
Torch/CUDA/GPU-compatible build and explicitly select the Sol workflow.

## MiniMax H3 RAVEN Streaming interoperability

The optional guarded RAVEN workflow interoperates with a separately installed
[`YanzuoLu/ComfyUI-MiniMax-H3-RAVEN-Streaming`](https://github.com/YanzuoLu/ComfyUI-MiniMax-H3-RAVEN-Streaming)
version 0.1.0 at fixed revision `bcfa38138ddf1a5041af9880760815874138d4e1`, which is
distributed under the MIT License. This repository does not copy its causal DiT, KV-cache,
streaming VAE/preview implementation or any model weights. The external `RAVENStreamingSampler`
remains the execution node; the T8 integration only delegates loading after a preflight and audits
the request through the external runtime's own contracts.

The research repository
[`mvp-ai-lab/RAVEN`](https://github.com/mvp-ai-lab/RAVEN) was reviewed at revision
`5a71a3cb0588ce2a9696ac23af6c78ac3f9929f3` and is licensed CC BY-NC 4.0. No source from that
repository is included or adapted into this GPL package. Users must separately review the licenses
and terms of the full MiniMax H3 base model and mandatory RAVEN Streaming LoRA.

## Enhance-A-Video / FETA research

The isolated MiniMax H3 Enhance-A-Video Advanced implementation is a clean-room H3 adaptation of
the equations described in [`Enhance-A-Video` (arXiv:2502.07508v3)](https://arxiv.org/abs/2502.07508v3).
The reference implementation was reviewed at fixed revision
[`NUS-HPC-AI-Lab/Enhance-A-Video@16a7899e`](https://github.com/NUS-HPC-AI-Lab/Enhance-A-Video/tree/16a7899e6f55f85ea19f1d3a415c6dc0c4096176),
which is licensed under Apache-2.0. That repository is not a runtime dependency, no source file is
copied, and the H3 joint audio-video adapter is explicitly experimental because the paper did not
evaluate MiniMax H3 or joint audio-video generation.

## Prompt Relay research and community implementations

The MiniMax H3 Prompt Relay Advanced implementation derives the temporal-penalty equation from
[`Prompt Relay` (arXiv:2604.10030v1)](https://arxiv.org/abs/2604.10030v1) and was designed after
reviewing the public interaction and implementation approaches in the following fixed revisions:

- [`GordonChen19/Prompt-Relay@0ad2b227`](https://github.com/GordonChen19/Prompt-Relay/tree/0ad2b22741ab09e89e7981aba8980ced29a707b9)
- [`kijai/ComfyUI-PromptRelay@ca5d4e3e`](https://github.com/kijai/ComfyUI-PromptRelay/tree/ca5d4e3edb6abd9c2a4c68a3a6798eec1980f450)
- [`yichengup/ComfyUI-YCNodes-MiniMax-H3@ca9447bd`](https://github.com/yichengup/ComfyUI-YCNodes-MiniMax-H3/tree/ca9447bd21048f37539f9f15250831fcfdf481c7)

The runtime code in this repository is H3-specific: it binds the exact native Qwen token stream,
targets MiniMax H3 packed joint audio-video self-attention, streams target-video query chunks, and
does not copy a whole Wan/LTX/H3 Transformer forward or create a dense sequence-squared mask. The
three community repositories are not runtime dependencies and no model weights are redistributed.

## SPEED: Spectral Progressive Diffusion

The isolated MiniMax H3 SPEED Advanced implementation is a clean-room adaptation of the public
equations and reference algorithms in
[`howardhx/speed@ca7801c9`](https://github.com/howardhx/speed/tree/ca7801c9bdffe681742e9592345bcf4885959be5).
No source code is copied from `StanLukuvka/ComfyUI-MiniMax-H3-SPEED`; its WIP implementation and
defaults are not runtime dependencies.

Copyright (c) 2026 Howard Xiao

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## ComfyUI-H3-FaceRefine

The isolated Face Refine Parity Advanced implementation is a clean-room adaptation of the public
node contracts and algorithms in
[`Carasibana/ComfyUI-H3-FaceRefine@79a97ce5`](https://github.com/Carasibana/ComfyUI-H3-FaceRefine/tree/79a97ce5ee4b393ce26313bd1280b706fe8b4f2c).
The append-only sampler-mask correction adapts the two model-patch mechanisms published in
[`ComfyUI-H3-FaceRefine v1.1.1@d7ae3ee`](https://github.com/Carasibana/ComfyUI-H3-FaceRefine/tree/d7ae3ee1ec445ea29fff7fc7366fa6fe85bdc2f5):
the video mask is withheld from H3's model-side timestep condition while its audio-mask condition is
preserved, and held video latents are re-noised to the sampler's current sigma. No upstream model,
detector, reference media or compiled binary is redistributed.

Copyright (c) 2026 Carasibana

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## ComfyUI_CineStyle interaction reference and Skin Finish provenance

The T8 Skin Finish node interaction and product boundary were designed after reviewing
[`chflame163/ComfyUI_CineStyle@e7d5fac`](https://github.com/chflame163/ComfyUI_CineStyle/tree/e7d5facafd95c97190fcf54171960f25c21b3043),
whose top-level repository is licensed under MIT. The T8 implementation does not import that
repository, copy or vendor its Beauty implementation, download its models, or depend on its Python
requirements.

In particular, CineStyle's `py/vfx_beauty.py` describes itself as a Torch port of the
`crok_beauty` Matchbox shader and points through a public shader lineage that includes
`Ls_Dollface`. The per-item provenance and license of that shader lineage were not sufficiently
clear for direct reuse. T8 therefore uses an independently written, generic masked low-frequency
tone/highlight correction with explicit source fallback, rather than the referenced 19-pass shader
code or constants. No CineStyle Beauty, BiSeNet, ParseNet or Matchbox source/weights are redistributed.

The optional `face_refine_plan` route only derives a conservative inner-face proxy mask from this
repository's existing plan geometry. It is explicitly not a semantic skin parser. Users who supply
external masks or separately installed model outputs remain responsible for the licenses and usage
terms of those inputs.

## VRetouchEr CVPR 2024 research bridge

The unregistered Skin Finish research bridge includes the minimal Python inference source from
[`Davidcoach/VRetouchEr_CVPR_2024`](https://github.com/Davidcoach/VRetouchEr_CVPR_2024) at fixed
revision `ae25b5475680ed01958c017b32b669b4e46d7f9b`. The upstream repository and bundled source are
licensed under the MIT License; the complete upstream notice is retained at
`h3_t8/vendor/vretoucher_upstream/LICENSE`.

Copyright (c) 2025 Wen Xue

The source is bundled with CRLF line endings normalized to LF and otherwise kept as the pinned
minimal inference files. T8 does not include the official `gen_best.pth`, training data, sample
media, compiled native operators or a separate SPyNet checkpoint. The two upstream operator Python
files are retained as formula provenance, while the T8 bridge uses audited pure-PyTorch equivalents
and does not compile their CUDA/C++ extensions. The bridge remains unregistered until a separately
installed official checkpoint passes identity, structure, numerical, perceptual, temporal and
memory validation.

## Optional FaceXLib ParseNet semantic-mask runtime

The opt-in `MiniMaxH3SkinFinishSemanticMaskT8Advanced` and
`MiniMaxH3SkinFinishMultiPersonSemanticMaskT8Advanced` nodes import the user's separately installed
[FaceXLib](https://github.com/xinntao/facexlib) ParseNet implementation. FaceXLib source code is
published under the MIT License. T8 does not copy or vendor that source and does not make FaceXLib a
mandatory dependency.

The node accepts only the separately installed FaceXLib v0.2.2 release checkpoint
`parsing_parsenet.pth`, placed at `ComfyUI/models/facedetection/parsing_parsenet.pth`. It requires an
exact size of 85,331,193 bytes and SHA-256
`3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2`, performs no runtime download,
and requires PyTorch `weights_only=True` loading. The checkpoint release page does not explicitly
state a checkpoint-specific license, and training-data terms may impose additional restrictions.
Users must review those terms before installation or use. T8 does not redistribute the checkpoint
or claim that the FaceXLib source-code license automatically licenses the checkpoint or its training
data.

The 19-class indices are interpreted using the ParseNet/CelebAMask-HQ mapping documented by the
[CelebAMask-HQ face parsing project](https://github.com/switchablenorms/CelebAMask-HQ/blob/master/face_parsing/README.md).
This differs from the BiSeNet label ordering shown in some FaceXLib examples; the two lists must not
be interchanged.

The multi-person node includes the standard five FFHQ alignment coordinates published in FaceXLib's
MIT-licensed [`face_restoration_helper.py` at v0.2.2](https://github.com/xinntao/facexlib/blob/v0.2.2/facexlib/utils/face_restoration_helper.py).
Those five numeric points are used only as the 512x512 alignment target for OpenCV's independently
called similarity transform. T8 does not vendor FaceXLib's restoration helper, detector, warping or
restoration implementation. YuNet eye and mouth pairs are normalized by image x-coordinate before
alignment, and missing or unstable landmarks fail closed rather than being propagated.

## OpenCV Zoo YuNet and SFace models

The optional local multi-person identity-suggestion route uses OpenCV Zoo's YuNet face detector and SFace
face-recognition model through the user's OpenCV installation. SFace is distributed by OpenCV Zoo under the
Apache License 2.0; YuNet's model directory carries its own MIT notice. Model weights are installed under the
user's ComfyUI model directories and are not distributed in this repository.

OpenCV Zoo: https://github.com/opencv/opencv_zoo

Copyright 2020-2026 OpenCV

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
with the License. You may obtain a copy of the License at https://www.apache.org/licenses/LICENSE-2.0 . Unless
required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License
for the specific language governing permissions and limitations under the License.

## ComfyUI native SAM3.1

The multi-person tracker calls the SAM3.1 implementation supplied by the installed ComfyUI version. This
repository does not copy that implementation or distribute `sam3.1_multiplex_fp16.safetensors`. Users remain
responsible for the upstream checkpoint license and applicable use restrictions.

## MiniMax H3 Fun ControlNet research and compatibility references

The append-only H3 Fun ControlNet Advanced nodes were implemented against the public native-core
design in [`Comfy-Org/ComfyUI#15860`](https://github.com/Comfy-Org/ComfyUI/pull/15860) and the
documented interaction and packed-video-row findings in
[`wyzborrero/ComfyUI-H3-FunControl`](https://github.com/wyzborrero/ComfyUI-H3-FunControl), which is
published under the Apache License 2.0. The T8 compatibility implementation is independently
integrated with this repository's current ComfyUI extension API; the community package is not a
runtime dependency.

ControlNet weights are not distributed in this repository. Users may separately obtain Kijai's
MiniMax H3 experimental ControlNet checkpoint under the terms stated on its Hugging Face model
page. Filename, byte size and fingerprint are diagnostic only: the installed ComfyUI framework
loader and the checkpoint tensor structure are authoritative. The fallback keeps the five-block
control tower dense, injects only into target-video rows and rejects Sol-Attn Morton token
reordering because it changes the row order that the ControlNet was trained against.

## RAFT and RealBasicVSR optional runtimes

The motion-audit nodes call torchvision's RAFT Small/Large implementation and load user-installed
weights from `ComfyUI/models/optical_flow`. Torchvision and its model weights remain subject to
their upstream terms; neither is copied or downloaded at runtime by this repository.

The optional RealBasicVSR node contains a dependency-light inference adaptation of OpenMMLab
MMagic's RealBasicVSR, BasicVSR and SPyNet architectures under Apache License 2.0. The detailed
notice is in [`THIRD_PARTY_NOTICES/RealBasicVSR.md`](THIRD_PARTY_NOTICES/RealBasicVSR.md). Model
weights are not bundled or downloaded at runtime, and filename, size or hash is never an execution
allowlist.

## NVIDIA Sol-Engine H3 Super Acceleration reference

The append-only H3 Super Stage-2 nodes implement the public pipeline contract documented by
[NVIDIA Sol-Engine H3 Super Acceleration](https://nvlabs.github.io/Sana/Sol-Engine/H3-Super-Acceleration/)
and audited against the `sol-engine` branch of [`NVlabs/Sana`](https://github.com/NVlabs/Sana) at
commit `d0c0a4685ab5dc2336d18b7213d85f13def92418`. No NVIDIA model weights, LTX model weights,
Sol-Engine runtime, or CUDA kernel source is copied into this repository.

`sol_engine_taehv.py` is a reduced adaptation of [`madebyollin/taehv`](https://github.com/madebyollin/taehv)
commit `32ac0146b11007cda5a57b60a3b35653361fb8a4`, used by NVIDIA's published Stage-2 path.
It is distributed under the MIT License:

> Copyright (c) 2025 Ollin Boer Bohan
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software
> and associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions: The above copyright notice and this
> permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
> BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The optional sparse-attention route interoperates at runtime with a separately installed
[`kijai/ComfyUI-SolAttn_triton`](https://github.com/kijai/ComfyUI-SolAttn_triton). T8 discovers only
an already-loaded module and does not install, download, reload, or redistribute it. When it is not
available, the LTX refiner stays dense and the node reports that fallback. Users are responsible for
the licenses and terms of all separately installed code and model assets.

## MiniMax-H3-lipsync-mv orchestration reference

The all-local MV/lip-scene workflow was designed after reviewing the public interaction and
audio-scene planning ideas in
[`animede/Minimax-H3-lipsync-mv@7941091`](https://github.com/animede/Minimax-H3-lipsync-mv/tree/7941091cdf11497df7e8ebf4404f45c7a37099d4),
published under Apache-2.0. The T8 implementation is independently written for this repository's
native ComfyUI H3 conditioning, dual-clock sampler, accepted-segment resume and file delivery
contracts. It does not copy or vendor the FastAPI application, remote H3 gateway, local 31B LLM,
Demucs or AivisSpeech runtime.

Unlike that reference application, the T8 renderer never submits remote or local HTTP generation
jobs: every scene is sampled directly through the connected ComfyUI MODEL. The complete original
song is muxed once after video assembly. No upstream model weights or example media are included.
## FreeVideo / VDN independent-engine adapter

FreeVideo: https://github.com/FlashML-org/FreeVideo at `98b3550ae551a70ae3f0a9a463f9dfc9a23b21a7`; VDN at `30b6b380c2482f3519469350810c2955d8847fd9`. Upstream code is Apache-2.0; see [FreeVideo license](THIRD_PARTY_NOTICES/FreeVideo-LICENSE.txt) and the existing OpenVDN notices. The T8 adapter adds independent stages, explicit MID storage and external EAV/Relay descriptors. The pinned engine and rowwise model run in a separate environment and are not bundled. Model weights remain subject to the MiniMax H3 Community License; the code license does not replace the model license.

## PlagueKind MiniMax H3 SLA Attention

The files under `h3_t8/sla_precision_v2_vendor/` are derived from
`PlagueKind/ComfyUI-PlagueKind-Nodes` commit
`066ada9eb2378f392cc815663f63c4eef1060b4a`, specifically its
`ComfyUI-H3-SLA-Attention/sla/` package.

Copyright (c) 2026 PlagueKind

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The upstream files themselves also identify portions derived from LightX2V
(Apache-2.0). Those source annotations and links are retained in the vendored
files.

## H11 additive adapters and resource recipes

See [H11 source acknowledgements](THIRD_PARTY_NOTICES/H11-SOURCES.md) for Spark-H3 (zechengtang), Wuli-art and sandpies, FlashML FreeVideo/FreeToken, T8 Semantic Bridge Trainer and Sam Wasserman. Separately downloaded source, wheels and model weights retain their respective licenses; no weights are bundled, and acknowledgement is not general quality or speed qualification.

## Creation interfaces and optional IC assets

The extracted LBH 2D model definitions retain the [MIT license](THIRD_PARTY_NOTICES/LBH-2D-LICENSE.txt). IC adapters retain [upstream notices](THIRD_PARTY_NOTICES/IC-UPSTREAM-NOTICE.txt) and the [Apache-2.0 text](THIRD_PARTY_NOTICES/IC-APACHE2.txt). No model or silence-latent weights are bundled; separately obtained assets retain their own model licenses.

## CodecOPSD external research workflow

The optional long-reference comparison uses the separately installed upstream CodecOPSD
interface and separately acquired weights. No CodecOPSD/SelfLift source, codec binary,
trained weights or reference media are included. The workflow research directory is
excluded from the Comfy Registry archive. See [scope and external licenses](docs/H3_CODECOPSD_RESEARCH.md).

## MoBack-Turbo background replacement and relighting

The optional T8 MoBack nodes adapt [MoBack](https://github.com/Orange-3DV-Team/MoBack)
and [ShaoDingBao/ComfyUI-MoBack](https://github.com/ShaoDingBao/ComfyUI-MoBack/tree/dea9942910ab5c14ba69bcf57b17f8b55cb15f0b)
by Dingbao Shao and contributors. The private inference runtime and moback_core in
`h3_t8/moback_vendor` are from commit dea9942910ab5c14ba69bcf57b17f8b55cb15f0b
under [Apache-2.0](h3_t8/moback_vendor/LICENSE), including the retained
[FastVideo license](h3_t8/moback_vendor/moback_core/ops/fastvideo/LICENSE).
T8 changes: private packaging, short-lived model references in runtime.py,
adapter-local PEFT dense LoRA compatibility in models/query.py, and independent
V3 nodes, clip/audio handling and workflows. The public classes do not require
the upstream plugin. No pretrained weights, demo footage or third-party model
licenses are redistributed as part of this plugin.
