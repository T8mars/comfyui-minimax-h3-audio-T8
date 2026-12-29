"""The live extension retains its complete prefix and finalizes actual schemas."""

import asyncio
import json
from pathlib import Path

import h3_audio_t8_pkg as package
from h3_audio_t8_pkg import nodes_reference_temporal_pack as packed
from h3_audio_t8_pkg import nodes_int8_row_chunk as quantized
from h3_audio_t8_pkg import nodes_ptd_advanced as ptd
from h3_audio_t8_pkg import nodes_reference_step_cache as cached
from h3_audio_t8_pkg.freevideo_h21 import nodes as freevideo
from h3_audio_t8_pkg import nodes_mc_seam_experimental as seam
from h3_audio_t8_pkg import nodes_ptd_continuous as continuous
from h3_audio_t8_pkg import nodes_av_loop as periodic
from h3_audio_t8_pkg import nodes_solar_structural as solar


ROOT = Path(__file__).resolve().parents[1]


def test_reference_pack_append_keeps_complete_original745_registered_prefix():
    previous = asyncio.run(package._ProjectionChunkExtension().get_node_list())
    selected = asyncio.run(package._ReferenceTemporalPackExtension().get_node_list())
    assert len(previous) == 745 and selected[:-2] == previous
    assert selected[-2:] == packed.NODES and len(selected) == 747


def test_int8_append_keeps_complete747_prefix_including_both_prior_features():
    previous = asyncio.run(package._ReferenceTemporalPackExtension().get_node_list())
    selected = asyncio.run(package._Int8RowChunkExtension().get_node_list())
    assert len(previous) == 747 and selected[:-2] == previous
    assert selected[-2:] == quantized.NODES and len(selected) == 749


def test_ptd_append_keeps_complete749_prefix_and_all_original_schemas():
    previous = asyncio.run(package._Int8RowChunkExtension().get_node_list())
    selected = asyncio.run(package._PTDExtension().get_node_list())
    assert len(previous) == 749 and selected[:-3] == previous
    assert selected[-3:] == ptd.NODES and len(selected) == 752


def test_reference_step_cache_append_keeps_complete752_prefix():
    previous = asyncio.run(package._PTDExtension().get_node_list())
    selected = asyncio.run(package._ReferenceStepCacheExtension().get_node_list())
    assert len(previous) == 752 and selected[:-2] == previous
    assert selected[-2:] == cached.NODES and len(selected) == 754


def test_freevideo_h21_append_keeps_complete754_prefix_and_old_family():
    previous = asyncio.run(package._ReferenceStepCacheExtension().get_node_list())
    selected = asyncio.run(package._FreeVideoH21Extension().get_node_list())
    assert len(previous) == 754 and selected[:-8] == previous
    assert selected[-8:] == freevideo.NODES and len(selected) == 762
    assert [cls.__name__ for cls in selected[620:632]] == [
        cls.__name__ for cls in package._freevideo_node_classes]


def test_mc_append_keeps_complete762_prefix_and_default_disabled_operators():
    previous = asyncio.run(package._FreeVideoH21Extension().get_node_list())
    selected = asyncio.run(package._MCSeamExtension().get_node_list())
    assert len(previous) == 762 and selected[:-3] == previous
    assert selected[-3:] == seam.NODES and len(selected) == 765
    for cls in seam.NODES:
        enabled, = [item for item in cls.define_schema().inputs if item.id == "enabled"]
        assert enabled.default is False


def test_continuous_ptd_append_keeps_complete765_prefix_and_old_full_sampler():
    previous = asyncio.run(package._MCSeamExtension().get_node_list())
    selected = asyncio.run(package._PTDContinuousExtension().get_node_list())
    assert len(previous) == 765 and selected[:-3] == previous
    assert selected[-3:] == continuous.NODES and len(selected) == 768
    assert selected[749:752] == ptd.NODES


def test_periodic_av_append_keeps_complete768_prefix_and_off_default():
    previous = asyncio.run(package._PTDContinuousExtension().get_node_list())
    selected = asyncio.run(package._PeriodicAVExtension().get_node_list())
    assert len(previous) == 768 and selected[:-3] == previous
    assert selected[-3:] == periodic.NODES and len(selected) == 771
    enabled, = [item for item in periodic.NODES[0].define_schema().inputs if item.id == "enabled"]
    assert enabled.default is False


def test_solar_append_keeps_complete771_prefix_and_off_default():
    previous = asyncio.run(package._PeriodicAVExtension().get_node_list())
    selected = asyncio.run(package._SolarStructuralExtension().get_node_list())
    assert len(previous) == 771 and selected[:-3] == previous
    assert selected[-3:] == solar.NODES and len(selected) == 774
    enabled, = [item for item in solar.NODES[1].define_schema().inputs if item.id == "enabled"]
    assert enabled.default is False


def test_live_registry_all_actual_schemas_are_unique_and_match_feature_metadata():
    classes = asyncio.run(package.comfy_entrypoint().get_node_list())
    ids = [cls.GET_SCHEMA().node_id for cls in classes]
    features = json.loads((ROOT / "features.json").read_text(encoding="utf-8"))
    metadata = json.loads((ROOT / "meta.json").read_text(encoding="utf-8"))
    assert len(ids) == len(set(ids))
    assert ids == features["nodes"]
    h24 = asyncio.run(package._SolarStructuralExtension().get_node_list())
    previously_live = asyncio.run(package._LatentSpatialGeometryExtension().get_node_list())
    d20 = asyncio.run(package._PromptEditScopeExtension().get_node_list())
    assert len(h24) == 774 and classes[:len(h24)] == h24
    assert len(previously_live) == 815 and d20[:-1] == previously_live
    assert len(d20) == 816 and ids[815] == "MiniMaxH3PromptEditScopeT8"
    assert classes[:len(d20)] == d20 and ids[816] == "MiniMaxH3RuntimeDiagnosticsT8Advanced"
    shot_stability = asyncio.run(package._ShotStabilityExtension().get_node_list())
    assert len(shot_stability) == 832 and classes[:832] == shot_stability
    anyflow2 = asyncio.run(package._AnyFlow2Extension().get_node_list())
    assert len(anyflow2) == 834 and classes[:834] == anyflow2
    assert ids[817] == "MiniMaxH3LongVideoRecoveryPlanT8"
    previous = anyflow2
    for extension, appended_ids in (
        (package._PiH3Extension, ("MiniMaxH3PiH3SetupEXPT8", "MiniMaxH3PiH3DWDSampleEXPT8")),
        (package._PiH3AudioDeliveryExtension,
         ("MiniMaxH3LockedPictureAudioSaveEXPT8", "MiniMaxH3PiH3FreezeAudioFinalizeEXPT8")),
        (package._ProjectedVideoConditionExtension, ("MiniMaxH3VideoConditionProjectionEXPT8",)),
        (package._ReferenceIsolationExtension,
         ("MiniMaxH3ReferenceIsolationEXPT8", "MiniMaxH3ReferenceIsolationAuditEXPT8")),
        (package._MotionReferenceSteerExtension,
         ("MiniMaxH3MotionReferenceSteerEXPT8", "MiniMaxH3MotionReferenceSteerAuditEXPT8")),
        (package._MoBackExtension,
         ("MiniMaxH3MoBackLoaderT8", "MiniMaxH3MoBackAnchorsT8", "MiniMaxH3MoBackEditT8")),
    ):
        registered = asyncio.run(extension().get_node_list())
        assert registered[:len(previous)] == previous
        assert tuple(node.GET_SCHEMA().node_id for node in registered[len(previous):]) == appended_ids
        previous = registered
    assert len(previous) == 846 and classes[:846] == previous
    assert ids[846:849] == ["MiniMaxH3StereoFoldT8", "MiniMaxH3AudioSpansT8", "MiniMaxH3SpanMasterT8"]
    for manifest in (features, metadata):
        tela = manifest["tela_optional_backend"]
        assert tela["registered_nodes"] == 856
        assert ids[849:856] == tela["nodes"]
        omni = manifest["everworld_omni_turbo"]
        assert omni["registered_nodes"] == 859
        assert omni["preserved_registered_prefix"] == 856
        assert ids[856:859] == omni["nodes"]
        guard = manifest["sage_long_guard"]
        assert len(ids) == guard["registered_nodes"] == 860
        assert guard["preserved_registered_prefix"] == 859
        assert ids[859:] == guard["nodes"] == ["MiniMaxH3SageLongGuardT8"]
        assert ids[855] == "MiniMaxH3TelaResourcesT8"
    assert ids[818] == "MiniMaxH3SpriteAtlasExportT8"
    for value in (features, metadata):
        selected = value["h21_working_tree_development"]
        assert selected["registered_nodes"] == 768
        assert selected["registered_nodes"] == selected["preserved_registered_prefix"] + selected["appended_nodes"]
        assert selected["whole_scope_completed"] is False
        current = value["h24_working_tree_development"]
        assert current["registered_nodes"] == len(h24)
        assert current["preserved_registered_prefix"] == selected["registered_nodes"]
        assert current["registered_nodes"] == current["preserved_registered_prefix"] + current["appended_nodes"]
        reviewed = json.loads((ROOT / "examples/workflows/91-h24-reviewed/index.json").read_text(encoding="utf-8"))
        assert current["published"] is True and current["human_quality_accepted"] is True
        assert current["publication_kind"] == "github_source"
        assert current["production_deployed"] is False
        assert current["human_feedback_sha256"] == reviewed["human_feedback_sha256"]
        assert set(current["human_review_case_ids"]) == {row["case_id"] for row in reviewed["workflows"]}
        scope = value["prompt_edit_scope_development"]
        assert scope["preserved_registered_prefix"] == len(previously_live)
        assert scope["registered_nodes"] == len(d20)
        assert scope["node"] == ids[815] and scope["required_for_existing_guidance"] is False
        diagnostics = value["runtime_diagnostics_development"]
        assert diagnostics["preserved_registered_prefix"] == len(d20)
        assert diagnostics["registered_nodes"] == 817
        assert diagnostics["node"] == ids[816] and diagnostics["mutates_user_settings"] is False
        recovery = value["long_video_redelivery_development"]
        assert recovery["registered_nodes"] == 818
        assert recovery["preserved_registered_prefix"] == 817
        assert recovery["node"] == ids[817] and recovery["starts_sampling_or_queue"] is False
        atlas = value["sprite_atlas_development"]
        assert atlas["registered_nodes"] == 819
        assert atlas["preserved_registered_prefix"] == recovery["registered_nodes"]
        assert atlas["node"] == ids[818] and atlas["generates_missing_directions"] is False
        reframe = value["reframe_development"]
        assert reframe["preserved_registered_prefix"] == 819 and reframe["registered_nodes"] == 823
        assert reframe["nodes"] == ids[819:823] and reframe["redistributes_weights"] is False
        performance = value["performance_transfer_development"]
        assert performance["preserved_registered_prefix"] == 823 and performance["registered_nodes"] == 828
        assert performance["nodes"] == ids[823:828]
        blocking = value["blocking_cue_development"]
        assert blocking["preserved_registered_prefix"] == 828 and blocking["registered_nodes"] == 831
        assert blocking["nodes"] == ids[828:831]
        stability = value["shot_stability_development"]
        assert stability["preserved_registered_prefix"] == 831 and stability["registered_nodes"] == len(shot_stability)
        assert stability["node"] == ids[831] and stability["retimes_media"] is False
        af = value["anyflow2_development"]
        assert af["preserved_registered_prefix"] == 832 and af["registered_nodes"] == 834
        assert af["nodes"] == ids[832:834] and not af["changes_existing_defaults"]
    assert shot_stability[:-1] == asyncio.run(package._BlockingCueExtension().get_node_list())
    expected = asyncio.run(package._ReferenceTemporalPackExtension().get_node_list())
    assert classes[:747] == expected
