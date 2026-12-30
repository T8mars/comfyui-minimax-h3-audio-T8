"""Finite M3 -> current deltas. No changes to inputs or frozen schema files.

These are test-only review expectations for the six archived M3 registries.
A changed dynamic menu must match its actual provider, not just be nonempty.
Only a listed optional suffix may be stripped, including exact metadata/types.
"""
import json

import folder_paths

from community_schema_compat import REVIEWED_FIELDS
from tools.diagnose_modular_menu_drift import _is_ordered_subsequence

METADATA = {
    'MiniMaxH3HyperFlowHeadStageEXPT8': [
        (('description',),
         'Only absolute0:split, capturing the exact raw model-space AV x_sigma. Independent MODEL/content '
         'LoRAs/conditions/NOISE. No TAIL or upscale. Requires dedicated HyperFlow Loader. No denoise masks '
         'in this continuous contract. Boundary is not clean x0 or a Progressive boundary. Current identity '
         'is process-local; disk resume and stage EAV/Relay adapters remain pending.',
         'Only absolute0:split, capturing the exact raw model-space AV x_sigma. Independent MODEL/content '
         'LoRAs/conditions/NOISE. No TAIL or upscale. Requires dedicated HyperFlow Loader. Valid native masks '
         'retain the original source and prepared noise in the boundary, separately from raw x_sigma. This '
         'is not clean x0 or a Progressive boundary. Disk resume requires an authenticated portable owner; '
         'unknown user owners can execute live without that qualification.'),
    ],
    'MiniMaxH3LongVideoComposeAcceptedT8': [
        (('description',),
         'Verifies every accepted file and streams them into one MP4. Memory is bounded to one video frame plus one segment of PCM; cosine_bridge preserves the exact sample count.',
         'Verifies every accepted file and streams them into one MP4. Memory is bounded to one video frame plus one segment of PCM; cosine_bridge preserves the exact sample count. Use resumable_windows to keep verified per-window assets and redeliver without sampling.'),
    ],
    'MiniMaxH3LoRACompatibilityLoaderT8Advanced': [
        (('description',),
         'MODEL-only H3 LoRA loader supporting native ComfyUI plus direct DiffSynth-Studio/ModelScope module names. It uses structural key mapping only; filenames and sizes are display-only, with no hash scan or model-file execution gate. Select disabled to pass the MODEL through, which makes an optional per-stage external LoRA safe.',
         'MODEL-only H3 LoRA loader supporting native ComfyUI plus direct DiffSynth-Studio/ModelScope module names. It uses structural key mapping only; file digests invalidate stale cached results, never select or disallow a model. Select disabled to pass the MODEL through, which makes an optional per-stage external LoRA safe.'),
    ],
    'MiniMaxH3FaceRefineWindowPlanT8Advanced': [
        (('description',),
         'Plans explicit shot-local 24fps H3 windows around 0-based inclusive repair ranges. It binds the source, rejects hard-cut crossings and overlap ambiguity, and never loads a model or accepts a candidate automatically. Empty or disabled plans are exact no-op routes.',
         'Plans face or non-face object work with explicit shot-local 24fps H3 windows around 0-based inclusive repair ranges. It binds the source, rejects hard-cut crossings and overlap ambiguity, and never loads a model or accepts a candidate automatically. Empty or disabled plans are exact no-op routes.'),
        (('display_name',),
         'MiniMax H3 Face Refine Window Plan / 局部修脸窗口规划 (Advanced)',
         'MiniMax H3 Face / Object Window Plan · 局部返工窗口规划 (Advanced)'),
    ],
    'MiniMaxH3FaceRefineWindowExtractT8Advanced': [
        (('display_name',),
         'MiniMax H3 Face Refine Window Extract / 合法窗口提取 (Advanced)',
         'MiniMax H3 Face / Object Window Extract · 局部返工窗口提取 (Advanced)'),
    ],
    'MiniMaxH3FaceRefineManualReviewT8Advanced': [
        (('description',),
         'Shows the source window beside the candidate and keeps the complete source timeline by default. Acceptance requires an explicit confirmation and can only touch selected source repair frames inside the supplied changed mask. Context, padding and candidate audio are never accepted automatically.',
         'Accepts a per-frame MASK for faces, objects or other regions. Shows the source window beside the candidate and keeps the complete source timeline by default. Acceptance requires an explicit confirmation and can only touch selected source repair frames inside the supplied changed mask. Context, padding and candidate audio are never accepted automatically.'),
        (('display_name',),
         'MiniMax H3 Face Refine Manual Review / 人工选择回贴 (Advanced)',
         'MiniMax H3 Face / Object Review · 局部返工选择回贴 (Advanced)'),
    ],
    'MiniMaxH3TAEH3SamplingPreviewEXPT8': [
        (('description',),
         'MODEL串联到原采样器。预览实际x0的连续开头片段，仅近似观察运动，不是最终画质／声音。不会增加扩散步；有少量解码开销。LOW/HIGH来自实际阶段；普通采样标为未识别。取消仅作用于本面板绑定的请求，不清队列、不结束服务。缺少预览模型时原采样继续。模型下载：https://huggingface.co/t8star/Taeh3-Comfy；保留models/vae_approx目录。',
         'MODEL串联到原采样器。预览实际x0开头或抽查首中尾、指定接缝，仅近似观察运动，不是最终画质／声音。不会增加扩散步；有少量解码开销。LOW/HIGH来自实际阶段；普通采样标为未识别。取消仅作用于本面板绑定的请求，不清队列、不结束服务。缺少预览模型时原采样继续。模型下载：https://huggingface.co/t8star/Taeh3-Comfy；保留models/vae_approx目录。'),
    ],
}
for _owner in ('MiniMaxH3ContextIRProviderT8Advanced',
               'MiniMaxH3AVSigmaSameNFERedistributionT8Advanced',
               'MiniMaxH3AVSigmaTailSubdivisionT8Advanced'):
    METADATA[_owner] = [REVIEWED_FIELDS[_owner]]

OPTIONAL_SUFFIX = {
    'MiniMaxH3OutputTrimT8': {
        'frame_count': ['INT', {
            'tooltip': 'Exact video frame count; 0 keeps duration rounding. Audio still uses the requested seconds.',
            'advanced': True,
            'default': 0,
            'min': 0,
        }],
        'source_time_origin_seconds': ['FLOAT', {
            'tooltip': 'Source frame/audio zero on the shared timeline. Start seconds uses that timeline; the default keeps old coordinates.',
            'advanced': True,
            'default': 0.0,
        }],
        'audio_boundary_policy': ['COMBO', {
            'tooltip': 'absolute_endpoints maps shared timeline endpoints once so adjacent audio windows meet without double rounding.',
            'advanced': True,
            'default': 'legacy_duration',
            'multiselect': False,
            'options': ['legacy_duration', 'absolute_endpoints'],
        }],
    },
    'MiniMaxH3LongVideoComposeAcceptedT8': {
        'delivery_mode': ['COMBO', {
            'advanced': True,
            'default': 'stream_reencode',
            'multiselect': False,
            'options': ['stream_reencode', 'resumable_windows'],
        }],
    },
    'MiniMaxH3CreatorRunReceiptT8Advanced': {
        'stage_result': ['T8_STAGE_RESULT', {
        }],
    },
    'MiniMaxH3LoRACompatibilityLoaderT8Advanced': {
        'file_alpha_policy': ['COMBO', {
            'tooltip': 'Default keeps old tensor-only scaling. Explicit metadata_alpha_per_rank uses literal ss_network_alpha / actual rank only for mapped linear pairs without per-key alpha. Metadata is not proof of the training scale; zero means zero here. User strength and order remain unchanged.',
            'advanced': True,
            'default': 'legacy_tensor_only',
            'multiselect': False,
            'options': ['legacy_tensor_only', 'metadata_alpha_per_rank'],
        }],
        'prefix_policy': ['COMBO', {
            'tooltip': 'Default keeps existing Core mappings. Explicit unique_double_prefix adds an alias only for a complete matching linear pair with exactly one known target. No key rewriting, cross-namespace pair joining or collision overwriting.',
            'advanced': True,
            'default': 'legacy',
            'multiselect': False,
            'options': ['legacy', 'unique_double_prefix'],
        }],
    },
    'MiniMaxH3ChunkedTwoPassPlanT8Advanced': {
        'retry_cuda_oom': ['BOOLEAN', {
            'display_name': 'CUDA显存不足时缩窗',
            'tooltip': '仅标准4+4：收到CUDA显存不足异常才切分失败窗口；保留模型、sigma、噪声与交叠区。默认关闭。',
            'advanced': True,
            'default': False,
        }],
    },
    'MiniMaxH3VideoOutpaintPrepareT8': {
        'ref_image_1': ['IMAGE', {
        }],
        'ref_image_2': ['IMAGE', {
        }],
        'ref_image_3': ['IMAGE', {
        }],
        'reference_megapixels': ['FLOAT', {
            'tooltip': '每张参考图的独立预算，不改变输出画布。空槽跳过；只接第三槽也是 <Picture 1>。',
            'default': 0.4,
            'min': 0.01,
            'max': 64,
            'step': 0.01,
        }],
    },
    'MiniMaxH3SafeAVSaveT8Advanced': {
        'preserve_audio_length': ['BOOLEAN', {
            'tooltip': 'Preserve an already trimmed audio interval instead of padding it to the video endpoint.',
            'advanced': True,
            'default': False,
        }],
        'output_mode': ['COMBO', {
            'tooltip': 'legacy keeps the existing encoder. bt709_sdr explicitly converts known sRGB IMAGE to limited BT.709. Not HDR tone mapping or alpha preservation.',
            'advanced': True,
            'default': 'legacy',
            'multiselect': False,
            'options': ['legacy', 'bt709_sdr'],
        }],
    },
    'MiniMaxH3TAEH3SamplingPreviewEXPT8': {
        'inspection': ['COMBO', {
            'tooltip': '连续开头 / 首中尾 / 接缝附近。抽查独立解码，低频显示；时序版建议 7 或 12 个潜帧。',
            'default': 'prefix',
            'multiselect': False,
            'options': ['prefix', 'start_middle_end', 'seam'],
        }],
        'seam_frame': ['INT', {
            'tooltip': '本次采样窗口内的帧号，从 0 开始，不是整片时间。',
            'default': 0,
            'min': 0,
        }],
    },
}

SAMPLER_OWNERS = {
    'MiniMaxH3DualClockAYSScheduleT8Advanced',
    'MiniMaxH3DualClockSamplerT8',
    'MiniMaxH3FaceRefineSamplerT8Advanced',
    'MiniMaxH3LocalMVInNodeRendererT8Advanced',
    'MiniMaxH3LocalMVVocalLockRendererV2T8Advanced',
    'MiniMaxH3LocalMVVocalLockVisualRendererV3T8Advanced',
    'MiniMaxH3LongVideoInNodeLoopEffectsT8Advanced',
    'MiniMaxH3LongVideoInNodeLoopT8Advanced',
    'MiniMaxH3LongVideoOrchestratorT8',
    'MiniMaxH3ManualPassStageSetupEXPT8',
    'MiniMaxH3SpeechStudioT8',
}


def _provider(node_id, name):
    if name == 'sampler_name' and node_id in SAMPLER_OWNERS:
        if node_id == 'MiniMaxH3SpeechStudioT8':
            from h3_audio_t8_pkg.nodes_speech_exp import SPEECH_SAMPLERS
            return list(SPEECH_SAMPLERS)
        from h3_audio_t8_pkg.sampling import SAMPLER_OPTIONS
        return list(SAMPLER_OPTIONS)
    if node_id in ('MiniMaxH3TRTVAEFullEXPT8', 'MiniMaxH3TRTVAEDecoderEXPT8') and name in (
            'decoder_engine', 'image_encoder_engine', 'video_encoder_engine'):
        from h3_audio_t8_pkg.trt_vae_loader import bundle_options
        return bundle_options(folder_paths.models_dir, 'decoder' if name == 'decoder_engine' else 'encoder')
    if name == 'detector_model' and node_id in (
            'MiniMaxH3FaceRefinePlanT8Advanced', 'MiniMaxH3FaceRefineParityPlanT8Advanced'):
        from h3_audio_t8_pkg.face_refine_advanced import local_face_detector_options
        return local_face_detector_options()
    if (node_id, name) == ('MiniMaxH3SemanticBridgeConfigT8', 'model_name'):
        from h3_audio_t8_pkg.nodes_semantic_bridge import model_paths
        return list(model_paths()) or ['No Semantic Bridge models installed']
    if (node_id, name) == ('MiniMaxH3SolEngineTAEHVLoaderT8Advanced', 'model_name'):
        from h3_audio_t8_pkg.nodes_sol_engine_h3_super_advanced import _taehv_names
        return _taehv_names()
    if (node_id, name) == ('MiniMaxH3FlashVSRModelT8Advanced', 'model_directory'):
        from h3_audio_t8_pkg.nodes_flashvsr_advanced import _model_directories
        return _model_directories()
    return None


def review_successor(node_id, old, new, changes):
    """Normalize only the copy used by assert_reviewed_legacy_schemas."""
    suffix = OPTIONAL_SUFFIX.get(node_id)
    if suffix and old['input_order'] != new['input_order']:
        original = old['input_order'].get('optional', [])
        assert not set(original).intersection(suffix)
        assert new['input_order']['optional'] == original + list(suffix), node_id
        actual = new['input']['optional']
        assert list(actual) == original + list(suffix), node_id
        for field, spec in suffix.items():
            assert json.dumps(actual.pop(field), sort_keys=True) == json.dumps(spec, sort_keys=True), (node_id, field)
        if 'optional' in old['input']:
            new['input_order']['optional'] = list(original)
        else:
            assert not actual
            del new['input']['optional'], new['input_order']['optional']
        changes.append({'id': node_id, 'review': 'exact_optional_suffix', 'fields': list(suffix)})
    if node_id == 'MiniMaxH3LoRACompatibilityLoaderT8Advanced':
        before = old['input']['required']['strength_model'][1]
        after = new['input']['required']['strength_model'][1]
        if ('min' in before or 'max' in before) and ('min' not in after or 'max' not in after):
            for key, value in (('min', -10.), ('max', 10.)):
                assert type(before[key]) is float and before[key] == value and key not in after
                after[key] = value
            changes.append({'id': node_id, 'review': 'strength_bounds_removed'})
    for group in ('required', 'optional'):
        for field, spec in old['input'].get(group, {}).items():
            if spec[0] != 'COMBO':
                continue
            current = new['input'][group][field]
            before, after = spec[1].get('options'), current[1].get('options')
            if before == after:
                continue
            expected = _provider(node_id, field)
            if expected is None:
                continue
            assert type(before) is list and type(after) is list and after == expected
            assert all(type(item) is str for item in before + after)
            assert len(before) == len(set(before)) and len(after) == len(set(after))
            retained = before if field == 'sampler_name' else [item for item in before if item in after]
            assert _is_ordered_subsequence(retained, after), (node_id, field)
            changes.append({'id': node_id, 'field': field, 'review': 'exact_current_provider',
                            'added': [item for item in after if item not in before],
                            'removed': [item for item in before if item not in after]})
            current[1]['options'] = before
