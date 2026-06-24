"""矢量图纸（DXF / DWG）墙体解析。

与位图 CV 不同：DXF/DWG 里墙体是真实的几何实体（LINE / LWPOLYLINE），坐标精确。
流程：
  DWG --(外部转换器)--> DXF --(ezdxf 解析)--> 墙图层线段
       --> 合并碎段 --> 双线配对求中心线与厚度 --> 内/外墙分类 --> JSON

坐标约定：与位图一致，输出左上角原点的"像素"坐标（X 右增、Y 下增）。DXF 模型坐标 Y 朝上，
这里按图形外接框缩放到像素空间并翻转 Y。

DWG 为闭源二进制，需外部转换器把 DWG 转 DXF。支持两类（按顺序自动探测，也可用环境变量
WALL_DWG_CONVERTER 指定可执行文件）：
  - LibreDWG 的 dwg2dxf
  - ODA File Converter（ODAFileConverter）
"""
import glob
import math
import os
import shutil
import subprocess
import tempfile

import ezdxf

# 内置转换器搜索目录：cv-service/vendor/（用户可把 LibreDWG/ODA 解压到此处）
VENDOR_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vendor")


# 输出像素空间：图形长边缩放到该像素数
TARGET_LONG_SIDE = 1600
# 墙图层名关键字（小写匹配）
WALL_LAYER_KEYWORDS = ("wall", "墙", "qt", "arch-wall", "a-wall", "w-wall")
# 明显非墙的图层关键字（标注/轴线/文字/家具），fallback 时排除
NON_WALL_KEYWORDS = ("dim", "标注", "text", "文字", "axis", "轴", "furn", "家具",
                     "hatch", "填充", "door", "门", "window", "窗", "stair", "楼梯")
# 双线墙配对：两条平行线间距上限（像素）
MAX_WALL_THICKNESS = 55
# 配对要求的最小投影重叠率（重叠长度 / 较短墙面长度）
MIN_OVERLAP_RATIO = 0.35
# 合并/配对的方向与距离容差（像素）
ANGLE_TOL_DEG = 6
PERP_TOL = 6
GAP_TOL = 20
MIN_SEG_LEN = 15
DEFAULT_THICKNESS = 6


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def detect_walls_vector(raw: bytes, filename: str) -> dict:
    name = (filename or "").lower()
    dxf_path = None
    tmp_dir = tempfile.mkdtemp(prefix="wall_vec_")
    try:
        src = os.path.join(tmp_dir, os.path.basename(name) or "input")
        with open(src, "wb") as f:
            f.write(raw)

        if name.endswith(".dwg"):
            dxf_path = convert_dwg_to_dxf(src, tmp_dir)
        else:  # .dxf
            dxf_path = src

        doc = ezdxf.readfile(dxf_path)
        return _walls_from_doc(doc)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# DWG -> DXF 转换（外部转换器）
# ---------------------------------------------------------------------------
def find_converter():
    """返回 (kind, exe) 或 None。kind ∈ {'libredwg','oda'}。"""
    # 1) 环境变量显式指定
    env = os.environ.get("WALL_DWG_CONVERTER")
    if env and os.path.isfile(env):
        kind = "oda" if "odafileconverter" in env.lower() else "libredwg"
        return kind, env
    # 2) PATH 中的可执行文件
    exe = shutil.which("dwg2dxf")
    if exe:
        return "libredwg", exe
    for cand in ("ODAFileConverter", "ODAFileConverter.exe"):
        exe = shutil.which(cand)
        if exe:
            return "oda", exe
    # 3) 内置 vendor 目录（递归查找）
    for pat, kind in (("dwg2dxf*", "libredwg"), ("ODAFileConverter*", "oda")):
        hits = glob.glob(os.path.join(VENDOR_DIR, "**", pat), recursive=True)
        hits = [h for h in hits if os.path.isfile(h) and os.access(h, os.X_OK)]
        if hits:
            return kind, hits[0]
    return None


def convert_dwg_to_dxf(src_dwg: str, work_dir: str) -> str:
    conv = find_converter()
    if conv is None:
        raise ValueError(
            "未找到 DWG 转换器。DWG 为闭源二进制，需安装 LibreDWG(dwg2dxf) 或 "
            "ODA File Converter，并将其加入 PATH 或用环境变量 WALL_DWG_CONVERTER 指定路径。"
        )
    kind, exe = conv
    out_dxf = os.path.join(work_dir, "converted.dxf")
    if kind == "libredwg":
        # dwg2dxf -o out.dxf in.dwg
        subprocess.run([exe, "-y", "-o", out_dxf, src_dwg],
                       check=True, capture_output=True, timeout=120)
    else:
        # ODAFileConverter inDir outDir outVer outType recurse audit filter
        in_dir, out_dir = os.path.dirname(src_dwg), work_dir
        subprocess.run([exe, in_dir, out_dir, "ACAD2018", "DXF", "0", "1", "*.DWG"],
                       check=True, capture_output=True, timeout=120)
        base = os.path.splitext(os.path.basename(src_dwg))[0]
        out_dxf = os.path.join(out_dir, base + ".dxf")
    if not os.path.isfile(out_dxf):
        raise ValueError("DWG 转 DXF 失败：转换器未产出 DXF 文件")
    return out_dxf


# ---------------------------------------------------------------------------
# DXF 解析
# ---------------------------------------------------------------------------
def _walls_from_doc(doc) -> dict:
    msp = doc.modelspace()
    raw_segments = _collect_wall_segments(msp)
    if not raw_segments:
        return {"walls": [], "image_width": 0, "image_height": 0}

    # 模型坐标外接框 → 像素空间映射（Y 翻转到左上角原点）
    xs = [p for s in raw_segments for p in (s[0], s[2])]
    ys = [p for s in raw_segments for p in (s[1], s[3])]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y) or 1.0
    scale = TARGET_LONG_SIDE / span
    width = int(round((max_x - min_x) * scale)) + 1
    height = int(round((max_y - min_y) * scale)) + 1

    def to_px(x, y):
        return (int(round((x - min_x) * scale)),
                int(round((max_y - y) * scale)))  # 翻转 Y

    px_segs = []
    for x1, y1, x2, y2 in raw_segments:
        a, b = to_px(x1, y1), to_px(x2, y2)
        if math.hypot(b[0] - a[0], b[1] - a[1]) >= MIN_SEG_LEN:
            px_segs.append((a[0], a[1], b[0], b[1]))

    walls = _segments_to_walls(px_segs, width, height)
    return {"walls": walls, "image_width": width, "image_height": height}


def _collect_wall_segments(msp):
    """从模型空间提取墙图层的线段 [(x1,y1,x2,y2), ...]（模型坐标）。"""
    wall_layers, all_layers = set(), set()

    def emit(container, store):
        for e in container:
            layer = str(getattr(e.dxf, "layer", "")).lower()
            all_layers.add(layer)
            t = e.dxftype()
            if t == "LINE":
                store.append((layer, (e.dxf.start.x, e.dxf.start.y,
                                      e.dxf.end.x, e.dxf.end.y)))
            elif t in ("LWPOLYLINE", "POLYLINE"):
                pts = _polyline_points(e)
                for i in range(len(pts) - 1):
                    store.append((layer, (pts[i][0], pts[i][1],
                                          pts[i + 1][0], pts[i + 1][1])))

    collected = []
    emit(msp, collected)

    for layer, _ in collected:
        if any(k in layer for k in WALL_LAYER_KEYWORDS):
            wall_layers.add(layer)

    if wall_layers:
        return [seg for layer, seg in collected if layer in wall_layers]

    # 回退：没有明确墙图层时，取非标注/非家具图层的线段
    return [seg for layer, seg in collected
            if not any(k in layer for k in NON_WALL_KEYWORDS)]


def _polyline_points(e):
    t = e.dxftype()
    pts = []
    if t == "LWPOLYLINE":
        for p in e.get_points("xy"):
            pts.append((p[0], p[1]))
        if e.closed and pts:
            pts.append(pts[0])
    else:  # POLYLINE
        for v in e.vertices:
            pts.append((v.dxf.location.x, v.dxf.location.y))
        if getattr(e, "is_closed", False) and pts:
            pts.append(pts[0])
    return pts


# ---------------------------------------------------------------------------
# 像素段 → 墙体（合并 + 双线配对求厚度 + 内外墙分类）
# ---------------------------------------------------------------------------
def _orient(x1, y1, x2, y2):
    ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
    if ang > 90:
        ang = 180 - ang
    if ang <= ANGLE_TOL_DEG:
        return "h"
    if ang >= 90 - ANGLE_TOL_DEG:
        return "v"
    return "d"


def _segments_to_walls(px_segs, width, height):
    horiz, vert, diag = [], [], []
    for x1, y1, x2, y2 in px_segs:
        o = _orient(x1, y1, x2, y2)
        (horiz if o == "h" else vert if o == "v" else diag).append((x1, y1, x2, y2))

    # 厚度为 None = 未配对的单面墙，稍后统一用"已配对墙的中位厚度"回填
    centerlines = []  # (x1,y1,x2,y2,thickness|None)
    centerlines += _pair_axis(horiz, axis="h")
    centerlines += _pair_axis(vert, axis="v")
    for x1, y1, x2, y2 in diag:
        centerlines.append((x1, y1, x2, y2, None))

    paired = sorted(t for *_, t in centerlines if t is not None)
    fallback = paired[len(paired) // 2] if paired else DEFAULT_THICKNESS

    # 内/外墙：墙线本身贴着外接框边缘的才算外墙（按朝向判断，而非端点触边）
    border = max(8, int(0.03 * max(width, height)))
    walls = []
    for i, (x1, y1, x2, y2, th) in enumerate(centerlines, start=1):
        if th is None:
            th = fallback
        walls.append({
            "id": f"wall_{i}",
            "type": "outer_wall" if _is_outer(x1, y1, x2, y2, width, height, border)
                    else "inner_wall",
            "start": {"x": x1, "y": y1},
            "end": {"x": x2, "y": y2},
            "thickness": int(th),
        })
    return walls


def _is_outer(x1, y1, x2, y2, width, height, border):
    o = _orient(x1, y1, x2, y2)
    if o == "h":  # 水平墙：所在行贴近上/下边
        y = (y1 + y2) / 2.0
        return y <= border or y >= height - border
    if o == "v":  # 垂直墙：所在列贴近左/右边
        x = (x1 + x2) / 2.0
        return x <= border or x >= width - border
    # 斜墙：中点贴近任一边
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (mx <= border or mx >= width - border or
            my <= border or my >= height - border)


def _pair_axis(segs, axis):
    """同向线段：先按行/列聚类合并碎段，再把相邻两条墙面配成中心线并求厚度。"""
    if not segs:
        return []

    # 规范化为 (lo, hi, level)
    norm = []
    for x1, y1, x2, y2 in segs:
        if axis == "h":
            lo, hi = sorted((x1, x2))
            level = (y1 + y2) / 2.0
        else:
            lo, hi = sorted((y1, y2))
            level = (x1 + x2) / 2.0
        norm.append([lo, hi, level])
    norm.sort(key=lambda r: r[2])

    # 同一条墙面（level 接近）合并 span
    faces = []  # (level, [(lo,hi),...])
    for lo, hi, level in norm:
        for f in faces:
            if abs(level - f["level"]) <= PERP_TOL:
                f["spans"].append((lo, hi))
                f["level"] = (f["level"] * f["n"] + level) / (f["n"] + 1)
                f["n"] += 1
                break
        else:
            faces.append({"level": level, "spans": [(lo, hi)], "n": 1})
    for f in faces:
        f["spans"] = _merge_spans(f["spans"])
    faces.sort(key=lambda f: f["level"])

    # 双线配对（互为最近 + 投影重叠率达标）：避免把跨房间的远处平行墙错配
    n = len(faces)
    best = [None] * n
    for i in range(n):
        bj, bgap = None, 1e9
        for j in range(n):
            if j == i:
                continue
            gap = abs(faces[j]["level"] - faces[i]["level"])
            if gap < 1 or gap > MAX_WALL_THICKNESS:
                continue
            if _overlap_ratio(faces[i]["spans"], faces[j]["spans"]) < MIN_OVERLAP_RATIO:
                continue
            if gap < bgap:
                bgap, bj = gap, j
        best[i] = bj

    out, used = [], set()
    for i in range(n):
        if i in used:
            continue
        j = best[i]
        if j is not None and j not in used and best[j] == i:  # 互为最近 → 配成一道墙
            used.update((i, j))
            a, b = faces[i], faces[j]
            level = (a["level"] + b["level"]) / 2.0
            th = max(1, int(round(abs(b["level"] - a["level"]))))
            for lo, hi in _merge_spans(a["spans"] + b["spans"]):
                out.append(_emit(axis, lo, hi, level, th))
        else:  # 单面墙：厚度留空(None)，由上层用中位厚度回填
            used.add(i)
            for lo, hi in faces[i]["spans"]:
                out.append(_emit(axis, lo, hi, faces[i]["level"], None))
    return out


def _emit(axis, lo, hi, level, th):
    level = int(round(level))
    if axis == "h":
        return (int(lo), level, int(hi), level, th)
    return (level, int(lo), level, int(hi), th)


def _merge_spans(spans):
    spans = sorted(spans)
    merged = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1] + GAP_TOL:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _overlap_ratio(a, b):
    """两组一维区间的重叠长度 / 较短一组的总长度。"""
    overlap = 0
    for alo, ahi in a:
        for blo, bhi in b:
            overlap += max(0, min(ahi, bhi) - max(alo, blo))
    len_a = sum(hi - lo for lo, hi in a)
    len_b = sum(hi - lo for lo, hi in b)
    shorter = min(len_a, len_b)
    return overlap / shorter if shorter > 0 else 0.0
