from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest
import torch

from h3_audio_t8_pkg.context_ir_advanced import (
    CONTEXT_IR_SCHEMA,
    build_context_ir,
    context_ir_creative_brief,
    validate_context_ir,
)
from h3_audio_t8_pkg.nodes_context_ir_advanced import CONTEXT_IR_ADVANCED_NODE_CLASSES
from h3_audio_t8_pkg.nodes_context_ir_advanced import (
    MiniMaxH3ContextIRPromptCompilerT8Advanced,
)


def _args(**overrides):
    values = {
        "provider_mode": "validate_local",
        "local_context_ir_json": json.dumps(
            {
                "context": {
                    "scene": "A verified rain-soaked station",
                    "camera": "slow push-in",
                    "continuity": "keep the red umbrella",
                }
            }
        ),
        "creative_brief": "A commuter waits in the station",
        "exact_dialogue": "We leave now.",
        "audio_transcript": "",
        "endpoint": "https://example.invalid/v1/chat/completions",
        "provider_model": "vision-model",
        "api_key_env": "T8_TEST_PROVIDER_KEY",
        "confirm_external_upload": False,
        "maximum_visual_frames": 8,
        "maximum_image_edge": 768,
        "jpeg_quality": 85,
        "timeout_seconds": 120.0,
        "maximum_response_bytes": 262144,
        "reference_images": None,
    }
    values.update(overrides)
    return values


def test_local_ir_is_safe_default_and_compiler_compatible():
    result, report = build_context_ir(**_args())
    assert result["schema"] == CONTEXT_IR_SCHEMA
    assert result["exact_dialogue"] == "We leave now."
    assert report["network_used"] is False
    assert report["external_media_uploaded"] is False
    assert result["provenance"]["api_key_serialized"] is False
    assert context_ir_creative_brief(result)["camera"] == "slow push-in"


@pytest.mark.parametrize(
    "payload",
    [
        {"context": {"scene": "x", "model_path": "C:/secret/model.safetensors"}},
        {"context": {"scene": "x"}, "node_id": 42},
        {"context": {"scene": "x", "exact_dialogue": "Changed words"}},
    ],
)
def test_remote_control_or_dialogue_rewrite_is_rejected(payload):
    with pytest.raises(ValueError):
        validate_context_ir(
            payload,
            source_mode="openai_compatible_visual",
            exact_dialogue="Original words",
            provider_model="test",
            visual_frame_count=0,
            audio_transcript_supplied=False,
        )


def test_external_provider_requires_confirmation_before_key_or_network(monkeypatch):
    called = False

    def fail_call(**_kwargs):
        nonlocal called
        called = True
        raise AssertionError("network must not be reached")

    monkeypatch.setattr(
        "h3_audio_t8_pkg.context_ir_advanced._call_openai_compatible",
        fail_call,
    )
    with pytest.raises(ValueError, match="confirm_external_upload"):
        build_context_ir(
            **_args(provider_mode="openai_compatible_visual")
        )
    assert called is False


def test_external_provider_samples_frames_and_never_serializes_key(monkeypatch):
    monkeypatch.setenv("T8_TEST_PROVIDER_KEY", "secret-value-not-for-report")
    observed = {}

    def fake_call(**kwargs):
        observed.update(kwargs)
        return json.dumps(
            {
                "context": {
                    "scene": "two sampled views of the station",
                    "lighting": "cool overhead light",
                },
                "uncertainties": ["motion between sampled frames is unknown"],
            }
        )

    monkeypatch.setattr(
        "h3_audio_t8_pkg.context_ir_advanced._call_openai_compatible",
        fake_call,
    )
    images = torch.linspace(0, 1, 6 * 32 * 48 * 3).reshape(6, 32, 48, 3)
    result, report = build_context_ir(
        **_args(
            provider_mode="openai_compatible_visual",
            confirm_external_upload=True,
            maximum_visual_frames=3,
            reference_images=images,
        )
    )
    assert len(observed["images"]) == 3
    assert all(value.startswith("data:image/jpeg;base64,") for value in observed["images"])
    packed = json.dumps({"result": result, "report": report})
    assert "secret-value-not-for-report" not in packed
    assert report["sampled_visual_frame_indices"] == [0, 2, 5]
    assert report["raw_audio_uploaded"] is False
    assert result["remote_control_authority"] is False


def test_cleartext_remote_endpoint_is_rejected(monkeypatch):
    monkeypatch.setenv("T8_TEST_PROVIDER_KEY", "secret")
    with pytest.raises(ValueError, match="loopback"):
        build_context_ir(
            **_args(
                provider_mode="openai_compatible_visual",
                confirm_external_upload=True,
                endpoint="http://remote.example/v1/chat/completions",
            )
        )


def test_context_ir_nodes_are_isolated_and_safe_by_default():
    schemas = [node.define_schema() for node in CONTEXT_IR_ADVANCED_NODE_CLASSES]
    assert [schema.node_id for schema in schemas] == [
        "MiniMaxH3ContextIRProviderT8Advanced",
        "MiniMaxH3ContextIRPromptCompilerT8Advanced",
    ]
    assert all(schema.is_experimental for schema in schemas)
    provider_inputs = {item.id: item for item in schemas[0].inputs}
    assert provider_inputs["provider_mode"].default == "validate_local"
    assert provider_inputs["confirm_external_upload"].default is False


def test_context_ir_compiler_node_matches_schema_keyword_order():
    context_ir, _report = build_context_ir(**_args())
    result = MiniMaxH3ContextIRPromptCompilerT8Advanced.execute(
        context_ir=context_ir,
        prompt="A restrained close-up",
        backend="minimax_h3",
        duration_seconds=5.167,
        aspect_ratio="16:9",
        dialogue="We leave now.",
        negative_prompt="plastic skin",
        strict_exact_dialogue=True,
        cast=None,
        sound_canvas=None,
        cast_ids="",
    )
    assert "We leave now." in result[1]


def test_provider_defaults_agree_with_workflow_and_api_fixture():
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "features.json").read_bytes())["experimental_context_ir_provider_advanced"]
    example = json.loads((root / spec["frontend_workflow"]).read_bytes())["nodes"][0]
    inputs = json.loads((root / spec["api_example"]).read_bytes())["1"]["inputs"]
    provider = CONTEXT_IR_ADVANCED_NODE_CLASSES[0]
    schema = {item.id: item for item in provider.define_schema().inputs}
    assert example["type"] == provider.define_schema().node_id
    assert schema["provider_model"].default == inputs["provider_model"] == "gpt-6-luna"
    assert schema["endpoint"].default == inputs["endpoint"] == _OPENAI
    assert example["widgets_values"][3:7] == [_OPENAI, "gpt-6-luna", "OPENAI_API_KEY", False]
    assert example["widgets_values"][0] == inputs["provider_mode"] == "validate_local"
    assert inputs["confirm_external_upload"] is False


_OPENAI = "https://api.openai.com/v1/chat/completions"


@pytest.mark.parametrize(
    "overrides, expected_model, luna_options, migration",
    [
        ({}, "gpt-6-luna", True, False),
        ({"endpoint": "https://API.OPENAI.COM:443/v1/chat/completions/?x=1"}, "gpt-6-luna", True, False),
        ({"provider_model": "gpt-4.1-mini"}, "gpt-4.1-mini", False, True),
        ({"provider_model": "gpt-4.1-mini-2025-04-14"}, "gpt-4.1-mini-2025-04-14", False, True),
        ({"provider_model": "custom-vision"}, "custom-vision", False, False),
        ({"provider_model": "gpt-6-luna-vendor"}, "gpt-6-luna-vendor", False, False),
        ({"endpoint": _OPENAI + "/custom"}, "gpt-6-luna", False, False),
        ({"endpoint": "https://api.openai.com:8443/v1/chat/completions"}, "gpt-6-luna", False, False),
        ({"endpoint": "https://api.openai.com.example.org/v1/chat/completions"}, "gpt-6-luna", False, False),
        ({"endpoint": "http://127.0.0.1:9000/v1/chat/completions"}, "gpt-6-luna", False, False),
        ({"endpoint": "https://example.org/v1/chat/completions", "provider_model": "gpt-4.1-mini"},
         "gpt-4.1-mini", False, False),
    ],
)
def test_context_ir_wire_contract(monkeypatch, overrides, expected_model, luna_options, migration):
    calls = []

    def capture(request, timeout):
        calls.append((request.full_url, json.loads(request.data)))
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer offline-only"
        assert timeout == 120.0
        msg = {"content": json.dumps({"context": {"scene": "a train station"}})}
        return BytesIO(json.dumps({"choices": [{"message": msg}]}).encode())

    monkeypatch.setenv("T8_TEST_PROVIDER_KEY", "offline-only")
    monkeypatch.setattr("h3_audio_t8_pkg.context_ir_advanced.urlopen", capture)
    ir, text, report_json = CONTEXT_IR_ADVANCED_NODE_CLASSES[0].execute(
        provider_mode="openai_compatible_visual",
        local_context_ir_json="{}",
        creative_brief="A commuter",
        api_key_env="T8_TEST_PROVIDER_KEY",
        confirm_external_upload=True,
        reference_images=torch.zeros(1, 8, 8, 3),
        **overrides,
    ).result
    assert len(calls) == 1
    url, body = calls[0]
    assert url == overrides.get("endpoint", _OPENAI)
    assert body["model"] == ir["provenance"]["provider_model"] == expected_model
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    if luna_options:
        assert body.pop("reasoning_effort") == "none"
    assert set(body) == {"model", "temperature", "response_format", "messages"}
    report = json.loads(report_json)
    assert "offline-only" not in report_json + text
    assert bool(report.get("warnings")) is migration
    if migration:
        assert all(word in report["warnings"][0] for word in ("2027-01-14", "provider_model", "gpt-6-luna"))


@pytest.mark.parametrize(
    "endpoint, model, status, hint",
    [
        (_OPENAI, "gpt-4.1-mini", 404, True),
        (_OPENAI, "gpt-4.1-mini-2025-04-14", 410, True),
        (_OPENAI, "gpt-4.1-mini", 401, False),
        (_OPENAI, "gpt-4.1-mini", 429, False),
        (_OPENAI, "gpt-6-luna", 404, False),
        ("https://example.org/v1/chat/completions", "gpt-4.1-mini", 404, False),
    ],
)
def test_no_silent_retry_or_model_replacement_on_http_error(monkeypatch, endpoint, model, status, hint):
    calls = []
    provider_error = HTTPError(endpoint, status, "test error", {}, None)

    def fail(request, timeout):
        calls.append(json.loads(request.data)["model"])
        raise provider_error

    monkeypatch.setenv("T8_TEST_PROVIDER_KEY", "not-for-logs")
    monkeypatch.setattr("h3_audio_t8_pkg.context_ir_advanced.urlopen", fail)
    with pytest.raises(ValueError if hint else HTTPError) as caught:
        build_context_ir(**_args(provider_mode="openai_compatible_visual", endpoint=endpoint,
                                 provider_model=model, confirm_external_upload=True))
    assert calls == [model]
    if hint:
        assert caught.value.__cause__ is provider_error
        assert str(status) in str(caught.value) and "gpt-6-luna" in str(caught.value)
    else:
        assert caught.value is provider_error
