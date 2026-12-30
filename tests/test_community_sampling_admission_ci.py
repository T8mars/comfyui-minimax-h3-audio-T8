"""The current source gate and real negative mutations. No model or CUDA needed."""
import copy
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import audit_modular_new_sampling as gate  # noqa: E402
from tools import sampling_admission_successor as successor  # noqa: E402


class CommunityAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(gate.BASELINE.read_text(encoding="utf-8"))
        cls.review = successor.read(ROOT)
        assert cls.review is not None
        cls.temp = tempfile.TemporaryDirectory(prefix="t8-admission-negative-")
        cls.root = Path(cls.temp.name).resolve()
        shutil.copytree(ROOT / "h3_t8", cls.root / "h3_t8",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        names = set(cls.review["history"]) | set(cls.review["replacements"]) | set(cls.review["additional_inputs"])
        names.add(successor.RECORD)
        names.update(p.name for p in ROOT.glob("*.py"))
        for name in cls.review["history"]:
            j = json.loads((ROOT / name).read_text(encoding="utf-8"))
            names.update(j.get("files", {}).keys())
        for name in names:
            target = cls.root / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)

    @classmethod
    def tearDownClass(cls):
        assert cls.root.parent == Path(tempfile.gettempdir()).resolve()
        cls.temp.cleanup()

    @contextmanager
    def mutate(self, *paths):
        files = {n: (self.root / n).read_bytes() for n in paths}
        try:
            yield
        finally:
            for name, data in files.items():
                (self.root / name).write_bytes(data)

    def set_review(self, row):
        (self.root / successor.RECORD).write_text(json.dumps(row), encoding="utf-8")

    def test_live_exact_129_sites_plus_moback_input_posterior(self):
        report = gate.guard(ROOT, self.base)
        self.assertEqual(
            (report["status"], report["baseline_sites"], report["current_sites"],
             report["new_sites"], report["removed_sites"], report["reviewed_absent_root_alias_sites"]),
            ("pass", 130, 130, 0, 0, 21),
        )

    def test_post_116_exact_predecessors_and_live_inputs_are_still_required(self):
        for name, (before, current) in successor.POST_116_REVIEW.items():
            with self.subTest(name=name):
                self.assertEqual(successor.current_source(self.review, name, before), current)
                with self.assertRaisesRegex(ValueError, "exact predecessor"):
                    successor.current_source(self.review, name, "0" * 64)
        for name in ("h3_t8/chunked_two_pass_upscale_advanced.py", "h3_t8/tela_client.py", "h3_t8/tela_plan.py",
                     "h3_t8/h3_world_advanced.py", "h3_t8/speech_verification.py"):
            with self.subTest(name=name), self.mutate(name):
                source = self.root / name
                source.write_bytes(source.read_bytes() + b"\n# byte drift\n")
                with self.assertRaises(ValueError):
                    gate.guard(self.root, self.base)

    def test_everworld_keeps_exact_tela_parent_and_recipe(self):
        self.assertEqual(successor.TELA_SOURCE["__init__.py"], successor.EVERWORLD_PARENT)
        self.assertEqual(successor.EVERWORLD_SOURCE["__init__.py"], successor.SAGE_GUARD_PARENT)
        for name in successor.EVERWORLD_SOURCE:
            with self.subTest(name=name), self.mutate(name):
                source = self.root / name
                data = source.read_bytes()
                before, after = ((b"0.571428571", b"0.51") if name.endswith("nodes_everworld.py")
                                 else (b"class _SageLongGuardExtension(_EverWorldExtension)",
                                       b"class _SageLongGuardExtension(_TelaExtension)"))
                self.assertEqual(data.count(before), 1)
                source.write_bytes(data.replace(before, after))
                with self.assertRaisesRegex(ValueError, "source changed"):
                    gate.guard(self.root, self.base)

    def test_guard_registration_and_implementation_are_pinned(self):
        for name in successor.SAGE_GUARD_SOURCE:
            with self.subTest(name=name), self.mutate(name):
                source = self.root / name
                data = source.read_bytes()
                before, after = ((b"_LIMIT = 1 << 32", b"_LIMIT = 1 << 31")
                                 if name.endswith("nodes_sage_long_guard.py")
                                 else (b"return _SageLongGuardExtension()", b"return _EverWorldExtension()"))
                self.assertEqual(data.count(before), 1)
                source.write_bytes(data.replace(before, after))
                with self.assertRaisesRegex(ValueError, "source changed"):
                    gate.guard(self.root, self.base)

    def test_moback_posterior_and_turbo_schedule_are_bound(self):
        for name, before, after in (
            (successor.MOBACK_VAE, b"posterior.sample()", b"posterior.sample(None)"),
            ("h3_t8/moback_vendor/runtime.py", b"LightX2VFourStep(device, shift=5)",
             b"LightX2VFourStep(device, shift=6)"),
        ):
            with self.subTest(name=name), self.mutate(name):
                target = self.root / name
                data = target.read_bytes()
                self.assertEqual(data.count(before), 1)
                target.write_bytes(data.replace(before, after))
                with self.assertRaisesRegex(ValueError, "MoBack reviewed source changed"):
                    gate.guard(self.root, self.base)

    def test_current_tree_rejects_an_alternate_baseline(self):
        renamed = {**self.base, "scope": "not the reviewed historical baseline"}
        with self.assertRaisesRegex(ValueError, "requires the immutable sampling baseline"):
            gate.guard(self.root, renamed)

    def test_actual_unlisted_new_sampler_call_fails(self):
        file = self.root / "h3_t8/t8_test_unknown_sampler.py"
        try:
            file.write_text("def unseen(model):\n    return model.sample()\n", encoding="utf-8")
            report = gate.guard(self.root, self.base)
            self.assertEqual((report["status"], report["new_sites"]), ("fail", 1))
            self.assertEqual(report["issues"][-1]["site"]["path"], "h3_t8/t8_test_unknown_sampler.py")
        finally:
            file.unlink(missing_ok=True)

    def test_rehashed_source_cannot_change_known_dwd_call(self):
        name = "h3_t8/pih3_dwd.py"
        with self.mutate(name, successor.RECORD):
            target = self.root / name
            text = target.read_text(encoding="utf-8")
            # AST changes even though the call keeps the same surrounding symbol.
            original = text.count("result=sample()")
            self.assertEqual(original, 1)
            altered = text.replace("result=sample()", "result=sample(None)", 1)
            data = altered.encode()
            target.write_bytes(data)
            row = copy.deepcopy(self.review)
            row["additional_inputs"][name] = sha256(data).hexdigest()
            self.set_review(row)
            report = gate.guard(self.root, self.base)
            self.assertEqual((report["status"], report["new_sites"], report["removed_sites"]), ("fail", 1, 1))

    def test_d02_rehashed_builder_still_cannot_add_a_sampler_change(self):
        name = "h3_t8/director_generation.py"
        with self.mutate(name, successor.RECORD):
            target = self.root / name
            text = target.read_text(encoding="utf8")
            old = '"steps": 4 if lora_names and legacy_turbo_route else 8'
            self.assertEqual(text.count(old), 1)
            data = text.replace(old, old.replace("else 8", "else 9")).encode("utf8")
            target.write_bytes(data)
            row = copy.deepcopy(self.review)
            row["replacements"][name]["current"] = sha256(data).hexdigest()
            self.set_review(row)
            report = gate.guard(self.root, self.base)
            self.assertEqual((report["status"], report["new_sites"], report["removed_sites"]), ("fail", 1, 1))

    def test_layout_and_full_source_drift_cannot_inherit_review(self):
        for name in ("h3_t8/long_video_in_node_loop_effects_advanced.py", "h3_t8/director_hyperflow.py"):
            with self.subTest(name=name), self.mutate(name):
                path = self.root / name
                path.write_bytes(path.read_bytes() + b"\n# different source identity\n")
                with self.assertRaisesRegex(ValueError, "reviewed (input|terminal source) changed"):
                    gate.guard(self.root, self.base)

    def test_previous_layout_site_and_human_flag_are_not_reassignable(self):
        for edit, expected in (
            (lambda r: r["previous_sites"][0].update(call_sha256="0" * 64), "tracked review scope changed"),
            (lambda r: next(iter(r["layouts"].values())).update(previous="0" * 64), "tracked review scope changed"),
            (lambda r: r.update(human_quality_accepted=True), "Invalid bounded community"),
        ):
            with self.mutate(successor.RECORD):
                row = copy.deepcopy(self.review)
                edit(row)
                self.set_review(row)
                with self.assertRaisesRegex(ValueError, expected):
                    gate.guard(self.root, self.base)

    def test_old_human_ledger_cannot_be_rewritten(self):
        name = "tests/fixtures/h27_reviewed_sampling_source.json"
        with self.mutate(name):
            target = self.root / name
            row = json.loads(target.read_bytes())
            row["accepted_media_sha256"][0] = "0" * 64
            target.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "historical fixture changed"):
                gate.guard(self.root, self.base)

    def test_missing_successor_does_not_disable_guard(self):
        with self.mutate(successor.RECORD):
            (self.root / successor.RECORD).unlink()
            with self.assertRaisesRegex(ValueError, "Reviewed actual runtime replacement AST changed"):
                gate.guard(self.root, self.base)

    def test_rehashed_dwd_canvas_still_needs_the_saved_output_path(self):
        name = next(iter(self.review["dwd_canvas"]))
        with self.mutate(name, successor.RECORD):
            target = self.root / name
            canvas = json.loads(target.read_bytes())
            sink = self.review["dwd_canvas"][name]["sink"]
            canvas["links"] = [edge for edge in canvas["links"] if edge[3] != sink]
            data = json.dumps(canvas).encode()
            target.write_bytes(data)
            row = copy.deepcopy(self.review)
            row["additional_inputs"][name] = sha256(data).hexdigest()
            self.set_review(row)
            with self.assertRaisesRegex(ValueError, "standalone stage topology changed"):
                gate.guard(self.root, self.base)


if __name__ == "__main__":
    unittest.main()

