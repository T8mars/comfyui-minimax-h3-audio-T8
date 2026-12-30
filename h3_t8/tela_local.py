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
    return exe, models, _budget("T8_TELA_VRAM_MB"), _budget("T8_TELA_RAM_MB")


def _budget(name):
    value = os.getenv(name, "")
    if value and (not re.fullmatch(r"[1-9][0-9]{0,9}", value) or int(value) > 2147483647):
        raise TelaError(f"{name} 应填写正整数 MiB 或留空。")
    return value


def _env():
    env = dict(os.environ, TELA_OFFLINE="1")
    for key in ("T8_TELA_API_KEY", "TELA_API_KEY"):
        env.pop(key, None)
    return env


_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run_version(cmd, *, timeout, interrupt, cwd):
    # Only this process is ours to stop. Drain the pipe while waiting (a
    # DLL loader can write to stderr); never block cancellation for 30/60s.
    deadline = time.monotonic() + timeout
    with subprocess.Popen(cmd, env=_env(), cwd=cwd, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=_FLAGS) as proc:
        try:
            while True:
                interrupt()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    stdout, _ = proc.communicate(timeout=min(.2, remaining))
                except subprocess.TimeoutExpired:
                    continue
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
                return subprocess.CompletedProcess(cmd, proc.returncode, stdout)
        finally:
            _stop(proc)


def inspect(timeout=30, *, interrupt=lambda: None):
    exe, models, budget, ram = _configuration()
    try:
        r = _run_version([str(exe), "--version"], timeout=timeout, interrupt=interrupt, cwd=exe.parent)
    except InterruptedError:
        raise
    except subprocess.TimeoutExpired as exc:
        raise TelaError("本地 Tela 版本检查超时，未启动渲染。") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise TelaError("无法运行 Tela --version，请检查可执行文件和动态库。") from exc
    version = r.stdout.decode("utf8", "replace").strip().splitlines()
    if not version or "tela" not in version[0].lower():
        raise TelaError("未识别 Tela 版本输出。")
    return dict(version=version[0][:120], vram_mb=budget or "auto", ram_mb=ram or "auto",
                model_roots=_model_roots(models))


def _model_roots(models):
    return {name: (models / name).is_dir() for name in ("diffusion_models", "text_encoders", "loras", "vae")}


def _registered_path(category, name):
    import folder_paths
    # Match the official loaders, including configured extra_model_paths and subfolders.
    resolve = getattr(folder_paths, "get_full_path_or_raise", None) or folder_paths.get_full_path
    result = resolve(category, name)
    if not result or not Path(result).is_file():
        raise FileNotFoundError(f"ComfyUI {category} 中找不到 {name}，请刷新模型列表后重选。")
    return str(result)


def _command(recipe, folder, *, resources=None, before_reclaim=None):
    exe, models, budget, ram = _configuration()
    if not recipe.fields.get("model"):
        raise ValueError("本地直跑请从 unet_name 选择底模或填写底模文件名。不会自动下载或改用默认模型。")
    model_file = getattr(recipe, "model_file", None)
    upscaler_file = getattr(recipe, "upscaler_file", None)
    lora_files = getattr(recipe, "lora_files", ())
    checkpoint = _registered_path("diffusion_models", model_file) if model_file else recipe.fields["model"]
    cmd = [str(exe), "render", "--offline", "--models", str(models), "--checkpoint", checkpoint,
           "--metadata", "none", "--preview", "off"]
    text = os.getenv("T8_TELA_TEXT_ENCODER")
    if text:
        from .tela_plan import asset
        cmd += ["--text-encoder", asset(text, "T8_TELA_TEXT_ENCODER")]
    for value in recipe.quant:
        cmd += ["--quant", value]
    for i, value in enumerate(recipe.loras):
        if lora_files and lora_files[i]:
            path = _registered_path("loras", lora_files[i])
            value = path + ":" + value.split(":", 1)[1]
        cmd += ["--lora", value]
    for key, value in recipe.fields.items():
        if key == "model":
            continue
        if key == "latent-upscaler" and upscaler_file:
            path = _registered_path("latent_upscale_models", upscaler_file)
            value = path + ":" + value.split(":", 1)[1]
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
    if resources is not None:
        if before_reclaim is not None:
            before_reclaim()
        budget, ram = resources.local_budgets(budget, ram)
    if budget:
        cmd += ["--vram-budget", f"{budget}mb"]
    if ram:
        cmd += ["--ram-budget", f"{ram}mb"]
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
        # Preflight warnings are at the start, perf counters at the end. Do not parse
        # a partial line at either side of the gap as a real engine observation.
        size = path.stat().st_size
        if size > 262144:
            head = fh.read(131072).rpartition(b"\n")[0]
            fh.seek(size - 131072)
            raw = head + b"\n" + fh.read().partition(b"\n")[2]
        else:
            raw = fh.read()
        lines = raw.decode("utf8", "replace").splitlines()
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
        elif line.startswith("lora "):
            # v0.6.1 can emit the same warning at preflight and load. Never count it twice or
            # include local paths / weight keys in the receipt. Missing warning != proof of full coverage.
            match = re.search(r": loaded (\d{1,10}) adapter\(s\); skipped ([1-9]\d{0,9}) "
                              r"unmatched/incompatible tensor\(s\)", line)
            if match:
                record = dict(loaded_adapters=int(match[1]), skipped_tensors=int(match[2]))
                warnings = out.setdefault("partial_lora_loads", [])
                if record not in warnings:
                    warnings.append(record)
        elif line.startswith("tela: warning: video-only LoRA ") and "audio latents are unguided" in line:
            out["unguided_audio_warning"] = True
        elif (line.startswith("tela: warning: running ")
              and "with no LoRA can produce under-denoised video and quiet audio" in line):
            out["base_short_schedule_warning"] = True
        elif line.startswith("latent_upscaler stage2 "):
            match = re.fullmatch(r"latent_upscaler stage2 sampler=([a-z][a-z0-9_]{0,31}) "
                                 r"\(stage1 ([a-z][a-z0-9_]{0,31})\)", line)
            if match:
                out.update(stage1_sampler=match[2], stage2_sampler=match[1])
        elif line.startswith("latent_upscaler "):
            match = re.fullmatch(r"latent_upscaler src=(\d{1,10}x\d{1,10}) dst=(\d{1,10}x\d{1,10}) "
                                 r"t=\d{1,10} ms=(\d{1,14}(?:\.\d+)?)", line)
            if match:
                out.update(upscale_from=match[1], upscale_to=match[2], upscale_ms=float(match[3]))
        elif match := re.match(r"^(?:text_encoder prompt_cache|cache prompt)=(hit|miss)(?:\s|$)", line):
            out["prompt_cache_hit"] = match[1] == "hit"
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
    detail = " ".join(lines[-2:])[-600:]
    if "requires a non-empty --prompt-neg" in detail:
        detail += "；当前引擎要求 CFG > 1 时在 negative 填写负面提示词。未自动修改 CFG。"
    return detail


# Cache a successful read-only probe, not a command, recipe, model or process.
# The explicit environment Check always invokes --version.
_last_probe = None


def _render_settings(started, timeout, interrupt):
    global _last_probe
    exe, models, vram, ram = _configuration()
    stat = exe.stat()
    key = (exe.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ino, exe.parent.stat().st_mtime_ns)
    previous = _last_probe
    if previous and previous[0] == key and 0 <= started - previous[1] < 300:
        return dict(version=previous[2], version_check_cached=True, vram_mb=vram or "auto",
                    ram_mb=ram or "auto", model_roots=_model_roots(models))
    settings = _probe(started, timeout, interrupt)
    _last_probe = (key, time.monotonic(), settings["version"])
    return settings


def _probe(started, timeout, interrupt):
    # A cold Windows process can spend the first 30 s paging in engine DLLs.
    # Retry only this read-only --version probe, never a render or an HTTP job.
    try:
        return inspect(timeout=min(30, timeout), interrupt=interrupt)
    except TelaError as exc:
        if timeout <= 30 or not isinstance(exc.__cause__, subprocess.TimeoutExpired):
            raise
        interrupt()
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise
    settings = inspect(timeout=min(60, remaining), interrupt=interrupt)
    settings["version_check_retried"] = True
    return settings


def render(recipe, *, timeout, interrupt, progress, resources=None):
    started = time.monotonic()
    def checkpoint():
        interrupt()
        if time.monotonic() - started >= timeout:
            raise TelaError("本地 Tela 超时，已停止本次任务。")

    checkpoint()
    if resources is not None and resources.send is not None:
        resources.tick("checking")
    settings = _render_settings(started, timeout, interrupt)
    checkpoint()
    with tempfile.TemporaryDirectory(prefix="t8-tela-") as tmp:
        folder = Path(tmp)
        cmd = _command(recipe, folder, resources=resources, before_reclaim=checkpoint)
        if resources is not None:
            settings["vram_mb"] = str(resources.report["effective_vram_mb"] or "auto")
            settings["ram_mb"] = str(resources.report["effective_ram_mb"] or "auto")
        interrupt()
        log = folder / "worker.log"
        progress(1)
        checkpoint()
        with log.open("wb") as out:
            try:
                proc = subprocess.Popen(cmd, cwd=folder, env=_env(), stdin=subprocess.DEVNULL,
                                        stdout=out, stderr=subprocess.STDOUT, creationflags=_FLAGS)
            except OSError as exc:
                raise TelaError("本地 Tela 启动失败；请检查安装和运行依赖。") from exc
            try:
                while proc.poll() is None:
                    checkpoint()
                    if resources is not None:
                        resources.tick()
                    try:
                        proc.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                _stop(proc)
        interrupt()
        path = folder / "result.mp4"
        if proc.returncode or not path.is_file() or path.is_symlink():
            raise TelaError(f"Tela 本地渲染失败，退出码 {proc.returncode}: {_diagnostics(log, recipe)}")
        checkpoint()
        progress(98)
        if resources is not None:
            resources.phase("verifying")
        blob = path.read_bytes()
        checkpoint()
        video, info = recipe.decode(blob)
        checkpoint()
        observed = _observed(log)
        report = dict(backend="tela_local", engine=settings, result=info, observed=observed,
                      elapsed_s=round(time.monotonic()-started, 4))
        warnings = []
        if observed.get("partial_lora_loads"):
            warnings.append("Tela 报告部分 LoRA 张量不匹配或未加载。成片不代表全部权重已生效，未替换模型。")
        if observed.get("unguided_audio_warning"):
            warnings.append("Tela 提示所用 LoRA 仅针对视频，当前声音缺少引导，音质可能下降。")
        if observed.get("base_short_schedule_warning"):
            warnings.append("Tela 提示纯底模在当前步数下可能去噪不足、声音偏轻。未自动加 LoRA 或改步数。")
        if warnings:
            report["warning"] = " ".join(warnings)
        if resources is not None:
            resources.phase("cleanup")
    report["elapsed_s"] = round(time.monotonic()-started, 4)
    progress(100)
    return video, report
