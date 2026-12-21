import runpy
import sys
from pathlib import Path
import pytest
from h3_audio_t8_pkg.acceleration_campaign import make_schedule, decision


def test_sparse_reuse_remains_an_explicit_arm(monkeypatch):
    parse = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/benchmark_h3_native.py"))["options"]
    argv = ["benchmark", "--output", "private", "--core", "core", "--reserve-gib", "8"]
    for flags in (["--series", "native,core-sol", "--attention", "core-sol"],
                  ["--series", "native,core-sol", "--reuse-producer-cast"],
                  ["--save-conditioning", "--replay-conditioning", "unused"]):
        monkeypatch.setattr(sys, "argv", argv+flags)
        with pytest.raises(SystemExit, match="2"):
            parse()
    monkeypatch.setattr(sys, "argv", argv + ["--attention", "core-spark", "--reuse-producer-cast"])
    assert parse().reuse_producer_cast
    sequence = make_schedule("native,core-sol-reuse,core-spark-reuse", repeats=1)
    assert [row[2]["reuse_producer_cast"] for row in sequence] == [False, True, True, True, True, False]
    for _, _, route in sequence[1:3]:
        exp = dict(route, requested_attention=route["attention"], python_returns={"dit":8,"attention.sparse_h3":400},
                   residency={"placements":[dict(placement_sha256="observed")]})
        items = [(dict(experiment=exp),None)]
        def reasons():
            return decision(items, items, [{"input_noise.safetensors":{"numeric_pass":True}}],
                            dict(meets_time_target=True))["reasons"]
        assert "producer_reuse_zero_hits" in reasons()
        exp["producer_session"] = dict(reused_casts=800)
        assert reasons() == []


@pytest.mark.parametrize("recipe,steps", [("pika24", 2), ("pika42", 4)])
def test_ladder_uses_edges_not_node_order(tmp_path, monkeypatch, recipe, steps):
    import torch
    from types import SimpleNamespace
    from h3_audio_t8_pkg.core import empty_av_latent
    driver = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/benchmark_h3_dual.py"))
    def endpoint():
        return dict(class_type="MiniMaxH3AudioConditioningT8",
                    inputs=dict(width=512, height=384, first_frame=["13",0], last_frame=["14",0],
                                audio_mode="native"))
    edges = dict(positive_low=["15",0], av_latent_low=["15",1],
                 positive_high=["8",0], av_latent_high=["8",1])
    nodes = {"13":dict(class_type="LoadImage", inputs={}), "14":dict(class_type="LoadImage", inputs={}),
             "8":endpoint(), "15":endpoint(),
             "9":dict(class_type="MiniMaxH3PikaTwoPassSamplerEXPT8", inputs=edges)}
    monkeypatch.setitem(sys.modules, "qualify_selflift_interfaces_cpu",
                        SimpleNamespace(api_from_workflow=lambda *args:nodes))
    g = driver["configure"](dict(nodes=[]), recipe, None,"a.png", "b.png", "photo", 73)
    assert edges["low_evaluations"] == steps
    assert set(driver["endpoint_sources"](g)) == {"8","15","13","14"}
    cache = {}
    for k,w,h in (("15",896,512), ("8",1120,640)):
        assert [g[k]["inputs"][x] for x in ("width","height")] == [w,h]
        cache[k] = ([[torch.tensor([w]),{}]], empty_av_latent(w,h,73)[0])
    state = driver["endpoint_state"]
    state(g,tmp_path,"a"*64,cache,restore=False)
    fresh = {}
    state(g,tmp_path,"a"*64,fresh,restore=True)
    for k, (positive, latent) in fresh.items():
        assert positive[0][0].item() == g[k]["inputs"]["width"]
        assert torch.equal(latent["samples"].unbind()[0], cache[k][1]["samples"].unbind()[0])
    with pytest.raises(ValueError,match="mismatch"):
        state(g,tmp_path,"b"*64,{},restore=True)
    cache["15"][1]["samples"].unbind()[0].fill_(1)
    with pytest.raises(ValueError,match="empty"):
        state(g,tmp_path,"b"*64,cache,restore=False)
    edges["positive_low"]=["8",0]
    with pytest.raises(ValueError,match="paired"):
        driver["endpoint_nodes"](g)
