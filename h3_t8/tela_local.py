"""Run a user-installed Tela binary for ONE job. No shell, server or global VRAM management."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from .tela_client import TelaError


def _configuration():
    raw = os.environ.get("T8_TELA_EXE", "")
    exe = Path(raw)
    if not exe.is_absolute() or not exe.is_file():
        raise TelaError("请在启动 ComfyUI 前设置 T8_TELA_EXE，指向已安装的 tela.exe 或 tela 的绝对路径。")
    if os.name == "nt" and exe.suffix.lower() != ".exe":
        raise TelaError("T8_TELA_EXE 必须指向可执行的 .exe 文件。")
    root = os.getenv("T8_TELA_MODELS", "")
    if not root:
        import folder_paths
        root = folder_paths.models_dir
    models = Path(root)
    if not models.is_absolute() or not models.is_dir():
        raise TelaError("T8_TELA_MODELS 必须指向已存在的模型根目录。")
    budget = os.getenv("T8_TELA_VRAM_MB", "")
    if budget and not re.fullmatch(r"[1-9][0-9]*", budget):
        raise TelaError("T8_TELA_VRAM_MB 应填写正整数 MiB 或留空。")
    return exe, models, budget


def _env():
    env = dict(os.environ, TELA_OFFLINE="1")
    for key in ("T8_TELA_API_KEY", "TELA_API_KEY"):
        env.pop(key, None)
    return env


_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def inspect(timeout=30):
    exe, models, budget = _configuration()
    try:
        r = subprocess.run([str(exe), "--version"], env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           cwd=exe.parent, timeout=timeout, creationflags=_FLAGS, check=True)
    except subprocess.TimeoutExpired as exc:
        raise TelaError("本地 Tela 版本检查超时，未启动渲染。") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise TelaError("无法运行 Tela --version，请检查可执行文件和动态库。") from exc
    version = r.stdout.decode("utf8", "replace").strip().splitlines()
    if not version or "tela" not in version[0].lower():
        raise TelaError("未识别 Tela 版本输出。")
    return dict(version=version[0][:120], vram_mb=budget or "auto", model_roots={
        name: (models / name).is_dir() for name in ("diffusion_models", "text_encoders", "loras", "vae")})


def _command(recipe, folder):
    exe, models, budget = _configuration()
    if not recipe.fields.get("model"):
        raise ValueError("本地直跑请明确填写底模文件名。不会自动下载或改用默认模型。")
    cmd = [str(exe), "render", "--offline", "--models", str(models), "--checkpoint", recipe.fields["model"],
           "--metadata", "none", "--preview", "off"]
    if budget:
        cmd += ["--vram-budget", budget + "mb"]
    text = os.getenv("T8_TELA_TEXT_ENCODER")
    if text:
        from .tela_plan import asset
        cmd += ["--text-encoder", asset(text, "T8_TELA_TEXT_ENCODER")]
    for value in recipe.quant:
        cmd += ["--quant", value]
    for value in recipe.loras:
        cmd += ["--lora", value]
    for key, value in recipe.fields.items():
        if key == "model":
            continue
        if key in ("prompt", "prompt-neg"):
            # Even @file-like prompt text is literal data, never a user-chosen input path.
            prompt = folder / (key + ".txt")
            prompt.write_bytes(value.encode("utf8"))
            value = "@" + str(prompt)
        cmd += ["--" + key, str(value)]
    for index, media in enumerate(recipe.media):
        path = folder / f"media_{index}.{media.extension}"
        path.write_bytes(media.data)
        cmd += ["--ref" if media.field == "refs" else "--" + media.field, str(path)]
    return [*cmd, "-o", str(folder / "result.mp4")]


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _observed(path):
    """Expose only typed worker counters. A requested Spark flag isn't a hit."""
    with path.open("rb") as fh:
        fh.seek(max(0, path.stat().st_size - 131072))
        lines = fh.read().decode("utf8", "replace").splitlines()
    out = {}
    for line in lines:
        if line.startswith("[tela:perf] "):
            for key, flag in re.findall(
                r"\b(quant_norm|attn_gate|mlp_gate|swiglu_quant|cuda_graph|pdl|qkv_chunk)=(ON|OFF)\b", line
            ):
                out[key] = flag == "ON"
        elif line.startswith("clip i="):
            for key, val in re.findall(r"\b(encode_ms|sample_ms|decode_ms)=([0-9]{1,14}(?:\.[0-9]+)?)\b", line):
                out[key] = float(val)
            match = re.search(r"\bhit=([01])\b", line)
            if match:
                out["clip_cache_hit"] = match[1] == "1"
        elif line.startswith("plan spark_skipped="):
            out["spark_skipped"] = True
            for key, val in re.findall(r"\b(rows|min_rows)=(\d{1,12})\b", line):
                out[key] = int(val)
    return out


def _diagnostics(path, recipe):
    with path.open("rb") as fh:
        fh.seek(max(0, path.stat().st_size - 16384))
        tail = fh.read().decode("utf8", "replace")
    for name in ("prompt", "prompt-neg"):
        prompt = recipe.fields.get(name)
        if prompt:
            tail = tail.replace(prompt, "[prompt]")
    lines = [s.strip() for s in tail.splitlines() if s.strip()]
    return " ".join(lines[-2:])[-600:]


def render(recipe, *, timeout, interrupt, progress):
    started = time.monotonic()
    interrupt()
    def check_time():
        if time.monotonic() - started >= timeout:
            raise TelaError("本地 Tela 超时，已停止本次任务。")

    check_time()
    settings = inspect(timeout=min(30, timeout))
    with tempfile.TemporaryDirectory(prefix="t8-tela-") as tmp:
        folder = Path(tmp)
        cmd = _command(recipe, folder)
        interrupt()
        log = folder / "worker.log"
        progress(1)
        check_time()
        with log.open("wb") as out:
            try:
                proc = subprocess.Popen(cmd, cwd=folder, env=_env(), stdin=subprocess.DEVNULL,
                                        stdout=out, stderr=subprocess.STDOUT, creationflags=_FLAGS)
            except OSError as exc:
                raise TelaError("本地 Tela 启动失败；请检查安装和运行依赖。") from exc
            try:
                while proc.poll() is None:
                    interrupt()
                    check_time()
                    time.sleep(.2)
            finally:
                _stop(proc)
        interrupt()
        path = folder / "result.mp4"
        if proc.returncode or not path.is_file() or path.is_symlink():
            raise TelaError(f"Tela 本地渲染失败，退出码 {proc.returncode}: {_diagnostics(log, recipe)}")
        check_time()
        progress(98)
        video, info = recipe.decode(path.read_bytes())
        interrupt()
        check_time()
        progress(100)
        return video, dict(backend="tela_local", engine=settings, result=info, observed=_observed(log),
                           elapsed_s=round(time.monotonic()-started, 4))
