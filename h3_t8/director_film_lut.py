"""Optional, video-only BT.709 .cube grading for frozen Director films."""
from __future__ import annotations

from hashlib import sha256
import math
import os
from pathlib import Path
import re
import tempfile

from .director_project import contained, file_sha, identity

# Explicit per-upload memory budget, separate from the model/Stage loaders.
MAX_UPLOAD = 16 * 1024 * 1024
PIPELINE = "bt709_rgbf32_tetrahedral_bt709_tv_420_v1"
_SHA = re.compile(r"[a-f0-9]{64}")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
VIDEO_TAGS = ("-color_range", "tv", "-colorspace", "bt709",
              "-color_primaries", "bt709", "-color_trc", "bt709")
RANGES = {"limited", "full"}


def _values(tokens, count):
    if len(tokens) != count or any(not _NUMBER.fullmatch(token) for token in tokens):
        raise ValueError("LUT 数值列或表头格式无效")
    values = tuple(float(token) for token in tokens)
    if not all(math.isfinite(v) and abs(v) <= 3.4028234663852886e38 for v in values):
        raise ValueError("LUT 数值必须可用有限的 float32 表示")
    return values


def parse_cube(data):
    """Canonicalize supported headers; preserve ordering and decimal values."""
    if not isinstance(data, bytes) or not data or len(data) > MAX_UPLOAD:
        raise ValueError("请选择不超过 16 MiB 的 .cube 文本")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("LUT 必须是 UTF‑8/ASCII .cube 文本") from None
    size = None
    title = ""
    bounds = {}
    rows = []
    minimum, maximum = math.inf, -math.inf
    titles = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"TITLE\s",line):
            titles += 1
            match = re.fullmatch(r'TITLE\s+"([^"]{0,200})"\s*(?:#.*)?',line)
            if not match or titles != 1 or rows:
                raise ValueError("LUT TITLE 无效或重复")
            title = match[1]
            continue
        name, *tokens = line.split("#",1)[0].split()
        if name == "LUT_3D_SIZE" and size is None and not rows:
            if len(tokens) != 1 or not tokens[0].isascii() or not tokens[0].isdigit() or len(tokens[0]) > 3:
                raise ValueError("LUT_3D_SIZE 必须是整数")
            size = int(tokens[0])
            if not 2 <= size <= 256 or 6*size**3 > MAX_UPLOAD:
                raise ValueError("LUT_3D_SIZE 不在此解析器／上传预算可容纳的范围内")
        elif name in {"DOMAIN_MIN", "DOMAIN_MAX", "LUT_3D_INPUT_RANGE"} and not rows and name not in bounds:
            bounds[name] = _values(tokens, 2 if name == "LUT_3D_INPUT_RANGE" else 3)
        elif size is not None and _NUMBER.fullmatch(name):
            sample = _values([name,*tokens], 3)
            minimum, maximum = min(minimum,*sample), max(maximum,*sample)
            rows.append(" ".join([name,*tokens]))
            if len(rows) > size**3:
                raise ValueError("3D .cube 采样点比声明的尺寸更多")
        else:
            raise ValueError("此调色路径只支持独立 3D .cube；不支持 1D、组合曲线或未知表头")
    if size is None or len(rows) != size**3:
        raise ValueError("3D .cube 采样点数量与声明尺寸不符")
    if "LUT_3D_INPUT_RANGE" in bounds:
        if len(bounds) != 1:
            raise ValueError("LUT 声明了多套输入域，请保留一套")
        start, end = bounds["LUT_3D_INPUT_RANGE"]
        lo, hi = (start,)*3, (end,)*3
    else:
        lo = bounds.get("DOMAIN_MIN", (0.,0.,0.))
        hi = bounds.get("DOMAIN_MAX", (1.,1.,1.))
    if any(not math.isfinite(b-a) or b <= a for a,b in zip(lo,hi)):
        raise ValueError("LUT 输入域必须严格递增")
    # FFmpeg sees only generated headers and numeric data, never a filename
    # or metadata string from the upload interpreted as part of a filtergraph.
    # The FFmpeg .cube parser does not offset DOMAIN_MIN and can cap the
    # inverse-domain scale at 1. Apply the actual affine domain explicitly in
    # the shared float RGB graph instead, and feed a unit-domain table.
    prefix = [f"LUT_3D_SIZE {size}"]
    cube = ("\n".join(prefix + rows)+"\n").encode("ascii")
    metadata = {"title":title, "size":size, "input_min":list(lo), "input_max":list(hi),
                "table_min":minimum, "table_max":maximum, "table_outside_sdr":minimum < 0. or maximum > 1.}
    return cube, metadata


def _cube_path(store, owner, digest):
    if not isinstance(digest,str) or not _SHA.fullmatch(digest):
        raise ValueError("LUT SHA‑256 无效")
    return contained(store.root, f"film_luts/{identity(owner)}/{digest}.cube")


def register_cube(store, owner, data):
    cube, info = parse_cube(data)
    digest, checksum = sha256(data).hexdigest(), sha256(cube).hexdigest()
    path = _cube_path(store,owner,digest)
    path.parent.mkdir(parents=True,exist_ok=True)
    from .director_project import _LOCK
    result = {"sha256":digest, "normalized_sha256":checksum, "pipeline":PIPELINE, **info}
    with _LOCK:
        if path.is_file():
            if file_sha(path)!=digest:
                raise ValueError("已保存的 LUT 字节损坏；拒绝覆盖")
        else:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix="upload-", delete=False) as output:
                temporary = Path(output.name)
                output.write(data)
            try:
                os.replace(temporary,path)
            finally:
                temporary.unlink(missing_ok=True)
    return result


def lut_options(value):
    if not isinstance(value,dict) or set(value) != {"sha256", "untagged_range"}:
        raise ValueError("LUT 设置需要表格 SHA 和未标记素材的显式解释方式")
    digest = value["sha256"]
    fallback = value["untagged_range"]
    if not isinstance(digest,str) or not _SHA.fullmatch(digest) or not isinstance(fallback,str) or fallback not in ("deny","limited","full"):
        raise ValueError("LUT 设置不合法")
    return {"sha256":digest,"untagged_range":fallback}


def load_cube(store, owner, options, output: Path | None=None):
    options = lut_options(options)
    path = _cube_path(store,owner,options["sha256"])
    with path.open("rb") as source:
        data = source.read(MAX_UPLOAD+1)
    if sha256(data).hexdigest()!=options["sha256"]:
        raise ValueError("LUT 原件已变化；请重新选择正确文件")
    normalized, meta = parse_cube(data)
    if output is not None:
        with output.open("xb") as target:
            target.write(normalized)
    return {"pipeline":PIPELINE,"sha256":options["sha256"],
            "normalized_sha256":sha256(normalized).hexdigest(),**meta}


def color_input(path, fallback):
    """Reject conflicting / non-SDR signal rather than trusting the container."""
    from .director_media import video_colour_probe

    probe = video_colour_probe(path)
    pix, bits = probe['pixel_format'], probe['bit_depth']
    stream, decoded = probe['stream'], probe['decoded']
    fields = ("matrix", "primaries", "transfer", "range")
    unspecified = {k: (0 if k == "range" else 2) for k in fields}
    def unmarked(k, v):
        return v is None or v == unspecified[k]

    for observed in (stream, decoded):
        if (any(not unmarked(k, observed[k]) and observed[k] != 1 for k in fields[:-1])
                or observed["range"] not in {None, 0, 1, 2}):
            raise ValueError(f"LUT 此路径仅支持 BT.709 SDR；容器颜色 {stream}，解码颜色 {decoded}；不会重标 HDR")
    if any(not unmarked(k, stream[k]) and not unmarked(k, decoded[k]) and stream[k] != decoded[k]
           for k in fields):
        raise ValueError(f"LUT 仅支持信号一致的 BT.709 SDR；容器颜色与解码画面冲突：{stream} / {decoded}")
    codes = {k: ((stream[k] if not unmarked(k, stream[k]) else unspecified[k])
                 if unmarked(k, decoded[k]) else decoded[k]) for k in fields}
    if not pix.startswith(("yuv420p","yuv422p","yuv444p","yuvj420p","yuvj422p","yuvj444p","nv12","p010","p016")):
        raise ValueError(f"LUT 仅支持受支持的 SDR YUV 输入；当前像素格式 {pix or '未知'}")
    missing = [name for name in ("matrix","primaries","transfer") if codes[name]==2]
    color_range = {1:"limited",2:"full"}.get(codes["range"])
    if color_range is None and pix.startswith("yuvj"):
        color_range = "full"
    if color_range is None:
        missing.append("range")
    if missing and fallback not in RANGES:
        raise ValueError("素材有未标记的颜色属性，请核实后显式选择 BT.709 与源范围，或关闭 LUT："
                         + "、".join(missing))
    return {"format":pix,"bits":bits,"signal":codes,"container_signal":stream,"decoded_first_signal":decoded,"assigned":missing,
            "range":color_range or fallback,"working_space":"BT.709 RGB float32",
            "output_space":"BT.709 limited YUV420 8-bit"}


def verify_graded_output(path):
    output = color_input(path, "deny")
    if output["signal"] != {"matrix":1,"primaries":1,"transfer":1,"range":1} or output["format"] != "yuv420p" or output["bits"] != 8:
        raise ValueError("成片回读的实际像素格式、深度或 BT.709 色彩标记不一致")
    return {k:output[k] for k in ("signal","format","bits")}


def _input_domain(table):
    lows, highs = table["input_min"], table["input_max"]
    if lows == [0.,0.,0.] and highs == [1.,1.,1.]:
        return ""
    channels = ":".join(f"{c}='clip(({c}(X,Y)-({a:.17g}))/({b-a:.17g}),0,1)'"
                        for c,a,b in zip("rgb",lows,highs))
    return f"geq={channels}:interpolation=nearest,format=gbrpf32le"


def video_filter(start, end, width, height, color=None, table=None):
    initial = f"trim=start_frame={start}:end_frame={end},setpts=N/(24*TB)"
    size = f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2"
    pad = f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    if color is None:
        return ",".join((initial,size,pad))
    rgb = ("zscale=matrixin=709:primariesin=709:transferin=709:"
           f"rangein={color['range']}:primaries=709:transfer=709:range=full,format=gbrpf32le")
    lut = "lut3d=file=t8-grade.cube:interp=tetrahedral"
    # Keep out-of-range table values in float until this SDR conversion.
    yuv = ("zscale=matrix=709:primariesin=709:primaries=709:transferin=709:"
           "transfer=709:rangein=full:range=limited:dither=none,format=yuv444p16le")
    resize = size+":in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p"
    return ",".join(part for part in (initial,rgb,_input_domain(table),lut,yuv,resize,pad) if part)
