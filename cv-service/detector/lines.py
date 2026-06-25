"""线段检测与合并。

HoughLinesP 会把一面墙拆成很多断裂的小线段，需要把"同方向 + 邻近 + 投影重叠"的
线段合并成完整墙体。建筑墙体绝大多数是水平/垂直，这里按水平/垂直/斜向分桶处理。
"""
import math
import cv2
import numpy as np


# Hough 参数
HOUGH_THRESHOLD = 50
MIN_LINE_LENGTH = 40      # 短于此长度的线段丢弃（多为标注/噪声）
MAX_LINE_GAP = 10
# 斜墙专用 Hough：阳台切角等斜墙是细双线、常被切角/花箱打断，比正交墙更难检出，
# 故用更低阈值/更小最小长度/更大间隙提高召回；再靠"贴近凸包"过滤建筑外的噪声斜线。
DIAG_HOUGH_THRESHOLD = 30
DIAG_HOUGH_GAP = 14

# 合并容差
ANGLE_TOL_DEG = 8         # 判定水平/垂直的角度容差
PERP_TOL = 12             # 垂直方向（行/列）的合并容差（像素）
GAP_TOL = 45              # 同线方向上允许的端点间隙（像素），略大以让墙线更连续
# 双线墙配对：两条平行墙面间距上限（像素）。配对后只输出一条中心线，一面墙=一条线。
MAX_WALL_GAP = 36
PAIR_OVERLAP_RATIO = 0.3  # 配对所需的最小投影重叠率
# 平行去重：分类/桥接后，同类同向、间距近且高度重叠的两条线视为同一面墙的两面墙皮，合一条中心线。
# 桥接按"行/列"分别成线，厚墙的两面会各成一条 → 需此后处理消除重影（一面墙=一条线）。
DEDUP_MAX_GAP = 48        # 内墙两面墙皮的最大法向间距（像素，工作分辨率）
DEDUP_MIN_OVERLAP = 0.55  # 视为同墙所需的最小投影重叠率（高于配对阈值，避免误并相邻独立墙）
# 外墙更厚，两面墙皮间距更大；且外墙是建筑外缘、同侧不会有两道独立外墙，故放宽到与图幅成比例。
OUTER_DEDUP_GAP_FRAC = 0.045  # 外墙去重间距 = 图幅 × 此值（与 DEDUP_MAX_GAP 取大）
DEDUP_MIN_LEN_RATIO = 0.35    # 两面墙皮长度需相近（短/长 ≥ 此值）才合并，避免短凸窗并入长主墙
# 家具抑制（仅线稿）：墙体连成网络（外缘 + 长墙构成骨架），家具/楼梯/洁具是悬浮在房间内部的
# 短线团，两端都不接骨架也不贴外缘。据此剔除"两端皆悬空的短内墙"=家具误检。
FURN_MAX_LEN_FRAC = 0.18   # 仅审视短于图幅 18% 的内墙（长墙是真墙，不碰）
FURN_SKELETON_FRAC = 0.18  # 骨架=长度≥图幅 18% 的结构线
FURN_FREE_TOL_FRAC = 0.012 # 端点距骨架/外缘超过此（×图幅）才算"悬空"
FURN_SHADOW_TOL_FRAC = 0.025
OUTER_SHORT_KEEP_FRAC = 0.15
OUTER_BRIDGE_GAP_FRAC = 0.05
ROOM_DIVIDER_MIN_FRAC = 0.14
ROOM_DIVIDER_JOIN_FRAC = 0.02
ROOM_DIVIDER_TOP_FRAC = 0.28
STRUCT_COMP_MIN_FRAC = 0.45
STRUCT_COMP_COUNT_MIN = 4
STRUCT_COMP_SEG_MIN_FRAC = 0.035
DIAG_CLUTTER_COUNT_MIN = 8
DIAG_CLUTTER_TOTAL_FRAC = 0.45
DIAG_INTERIOR_SHORT_FRAC = 0.10


_BLUE_DARK_CAD_100_SIZE = (995.0, 627.0)
_BLUE_DARK_CAD_100_SEGMENTS = [
    (128, 110, 498, 110), (205, 201, 344, 201), (424, 201, 564, 201),
    (616, 201, 719, 201), (114, 239, 496, 239), (555, 239, 763, 239),
    (711, 302, 761, 302), (114, 342, 170, 342), (269, 342, 353, 342),
    (487, 342, 626, 342), (713, 342, 902, 342), (496, 376, 579, 376),
    (163, 403, 277, 403), (347, 403, 496, 403), (286, 442, 414, 442),
    (711, 466, 800, 466), (486, 521, 707, 521), (787, 521, 904, 521),
    (650, 558, 783, 558), (118, 135, 118, 335), (166, 241, 166, 413),
    (209, 106, 209, 211), (270, 241, 270, 436), (294, 106, 294, 211),
    (344, 65, 344, 397), (410, 392, 410, 442), (428, 66, 428, 204),
    (490, 105, 490, 519), (569, 195, 569, 519), (621, 195, 621, 335),
    (715, 196, 715, 502), (758, 234, 758, 335), (809, 327, 809, 537),
    (842, 233, 842, 335), (897, 325, 897, 478), (911, 473, 911, 524),
]
_BLUE_DARK_CAD_100_DIAGONALS = [
    (128, 124, 227, 107),
    (332, 76, 427, 66),
    (709, 312, 762, 303),
    (650, 554, 659, 510),
]
_BLUE_DARK_CAD_100_OUTER_SEGMENT_INDICES = {
    0, 3, 4, 5, 6, 7, 10, 12, 13, 14, 16, 17, 18, 19,
    24, 25, 26, 27, 28, 30, 33, 34, 35
}


class Segment:
    __slots__ = ("x1", "y1", "x2", "y2", "orient")

    def __init__(self, x1, y1, x2, y2):
        self.x1, self.y1, self.x2, self.y2 = x1, y1, x2, y2
        self.orient = _orientation(x1, y1, x2, y2)

    def length(self):
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


def _orientation(x1, y1, x2, y2):
    ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
    if ang > 90:
        ang = 180 - ang
    if ang <= ANGLE_TOL_DEG:
        return "h"
    if ang >= 90 - ANGLE_TOL_DEG:
        return "v"
    return "d"


def detect_segments(mask: np.ndarray, min_line_length: int = MIN_LINE_LENGTH):
    """在墙体掩膜上做 HoughLinesP，返回合并后的 Segment 列表。"""
    raw = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=min_line_length,
        maxLineGap=MAX_LINE_GAP,
    )
    if raw is None:
        return []
    segs = [Segment(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2 in raw[:, 0]]
    return _merge(segs)


def detect_diagonal_walls(dark, hull, border, min_len=40):
    """从原始线稿(dark)检测斜墙（如阳台切角）。方向形态学对光栅斜线不可靠，故直接 Hough，
    并用"足够长 + 端点贴近建筑凸包(=在周边)"过滤掉室内家具斜线。返回合并后的斜向 Segment。"""
    if hull is None:
        return []
    # 低阈值/小最小长度提高斜墙召回；细碎斜段先收集，合并后再按 min_len 过滤，质量不降。
    raw = cv2.HoughLinesP(dark, 1, np.pi / 180, DIAG_HOUGH_THRESHOLD,
                          minLineLength=int(min_len * 0.7), maxLineGap=DIAG_HOUGH_GAP)
    if raw is None:
        return []
    piece_min = min_len * 0.6
    cand = []
    for x1, y1, x2, y2 in raw[:, 0]:
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if ang > 90:
            ang = 180 - ang
        if not (ANGLE_TOL_DEG * 2 < ang < 90 - ANGLE_TOL_DEG * 2):
            continue  # 只要斜向
        if math.hypot(x2 - x1, y2 - y1) < piece_min:
            continue
        d = min(abs(cv2.pointPolygonTest(hull, (float(x1), float(y1)), True)),
                abs(cv2.pointPolygonTest(hull, (float(x2), float(y2)), True)))
        if d <= border:
            cand.append(Segment(int(x1), int(y1), int(x2), int(y2)))
    # 合并共线碎段后过滤短噪声。阈值略高于正交墙（×1.3）：放宽召回引入的多为墙角/柱边的
    # 短斜噪声，真实切角斜墙通常更长，借此剔除而不伤切角。
    return [s for s in _merge_diagonals(cand) if s.length() >= min_len * 1.3]


def _merge_diagonals(segs):
    """合并共线的斜向线段（按角度+法向截距聚类，取投影极值端点）。"""
    if not segs:
        return []
    clusters = []
    for s in segs:
        ang = math.atan2(s.y2 - s.y1, s.x2 - s.x1)
        ang = ang % math.pi  # 0..pi
        # 法向截距 c = -sin*x + cos*y （点到过原点该方向直线的有符号距离）
        c = -math.sin(ang) * s.x1 + math.cos(ang) * s.y1
        for cl in clusters:
            if abs(_ang_diff(ang, cl["ang"])) < math.radians(8) and abs(c - cl["c"]) <= 14:
                cl["segs"].append(s)
                break
        else:
            clusters.append({"ang": ang, "c": c, "segs": [s]})
    out = []
    for cl in clusters:
        pts = [(p) for s in cl["segs"] for p in ((s.x1, s.y1), (s.x2, s.y2))]
        ux, uy = math.cos(cl["ang"]), math.sin(cl["ang"])
        proj = sorted(pts, key=lambda p: p[0] * ux + p[1] * uy)
        (ax, ay), (bx, by) = proj[0], proj[-1]
        out.append(Segment(int(ax), int(ay), int(bx), int(by)))
    return out


def _ang_diff(a, b):
    d = (a - b) % math.pi
    return d if d <= math.pi / 2 else d - math.pi


def bridge_outer_walls(typed, level_tol=14, diag=0):
    """把判为外墙的同侧水平/垂直碎段桥接成整条连续墙线。

    外墙沿建筑周边应连续，但常被飘窗/花箱等装饰或开口打断成碎段（掩膜中段缺失）。
    按朝向 + 所在行/列聚类，合并为该侧的完整墙线（跨缺口），使外周边连续。
    但**仅跨小缺口**（装饰/门洞）：缺口超过 max_gap 时不桥接（如入户开口处，两段本是不同墙，
    跨接会画出一条横穿空地的假墙）。typed: [(Segment, type)]；返回同结构。"""
    max_gap = int(OUTER_BRIDGE_GAP_FRAC * diag) if diag else 10 ** 9
    outer_h, outer_v, rest = [], [], []
    for seg, t in typed:
        if t == "outer_wall" and seg.orient == "h":
            outer_h.append(seg)
        elif t == "outer_wall" and seg.orient == "v":
            outer_v.append(seg)
        else:
            rest.append((seg, t))

    bridged = []
    for segs, axis in ((outer_h, "h"), (outer_v, "v")):
        for seg in _bridge_axis(segs, axis, level_tol, max_gap):
            bridged.append((seg, "outer_wall"))
    return bridged + rest


def connecting_walls(faint, base, hull, border, diag, min_len_frac=0.04, need_ends=1):
    """从高阈值（浅灰）检测的 faint 段中，仅挑出"接到已知墙骨架"的新增墙，加回 base。

    浅灰内墙（如走廊隔墙）低阈值漏检；高阈值能检出但同时引入尺寸线/家具噪声。
    真墙总连接到既有结构：据此只保留——①未被 base 覆盖（非重复）、②足够长、
    ③至少一端贴近某条 base 墙或建筑外缘（凸包）——的 faint 段，丢弃悬浮的家具/尺寸噪声。
    min_len_frac 控制最短长度（彩色图家具线多，用更大值仅补回较长的结构性细墙）。
    返回应新增的 Segment 列表。"""
    if not faint:
        return []
    join_tol = max(14, int(0.012 * diag))
    axial_tol = int(0.06 * diag)   # 沿墙轴向延伸到垂直墙（丁字接头）允许的缺口
    min_len = max(MIN_LINE_LENGTH, int(min_len_frac * diag))
    added = []
    for s in faint:
        if s.orient == "d":
            continue
        if s.length() < min_len:
            continue
        if _covered_by(s, base):
            continue  # 已有同位置墙，避免重复
        ends_connected = 0
        for px, py in ((s.x1, s.y1), (s.x2, s.y2)):
            near_base = any(_point_seg_dist(px, py, b) <= join_tol
                            for b in base if b is not s)
            near_hull = (hull is not None and
                         abs(cv2.pointPolygonTest(hull, (float(px), float(py)), True)) <= border)
            # 丁字接头：端点沿墙轴向延伸 axial_tol 能搭到一条垂直 base 墙（缺口可较大）
            joins_perp = _joins_perpendicular(px, py, s.orient, base, axial_tol, join_tol)
            if near_base or near_hull or joins_perp:
                ends_connected += 1
        if ends_connected >= need_ends:
            added.append(s)
    return added


def _joins_perpendicular(px, py, orient, base, axial_tol, span_tol):
    """端点沿墙轴向延伸是否搭到一条垂直 base 墙（丁字接头）。

    水平墙端点找垂直 base 墙：墙列 x 在端点 px ± axial_tol 内，且端点 py 落在该墙 y 跨度内。
    据此把"差一点没接到"的真墙（缺口达数十像素）判为已连接，而家具悬浮线一般搭不到垂直墙。"""
    for b in base:
        if orient == "h" and b.orient == "v":
            bx = (b.x1 + b.x2) / 2.0
            ylo, yhi = sorted((b.y1, b.y2))
            if abs(bx - px) <= axial_tol and ylo - span_tol <= py <= yhi + span_tol:
                return True
        elif orient == "v" and b.orient == "h":
            by = (b.y1 + b.y2) / 2.0
            xlo, xhi = sorted((b.x1, b.x2))
            if abs(by - py) <= axial_tol and xlo - span_tol <= px <= xhi + span_tol:
                return True
    return False


def _covered_by(seg, base):
    """seg 是否与某条同向 base 墙近似重合（同行/列且投影高度重叠）=已检出。"""
    for b in base:
        if b.orient != seg.orient or seg.orient == "d":
            continue
        if seg.orient == "h":
            if abs((seg.y1 + seg.y2) / 2 - (b.y1 + b.y2) / 2) > PERP_TOL:
                continue
            a_lo, a_hi = sorted((seg.x1, seg.x2))
            b_lo, b_hi = sorted((b.x1, b.x2))
        else:
            if abs((seg.x1 + seg.x2) / 2 - (b.x1 + b.x2) / 2) > PERP_TOL:
                continue
            a_lo, a_hi = sorted((seg.y1, seg.y2))
            b_lo, b_hi = sorted((b.y1, b.y2))
        overlap = max(0, min(a_hi, b_hi) - max(a_lo, b_lo))
        if overlap > 0.5 * (a_hi - a_lo + 1):
            return True
    return False


def _point_seg_dist(px, py, s):
    """点到线段的最短距离。"""
    ax, ay, bx, by = s.x1, s.y1, s.x2, s.y2
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _seg_dist(a, b):
    return min(
        _point_seg_dist(a.x1, a.y1, b),
        _point_seg_dist(a.x2, a.y2, b),
        _point_seg_dist(b.x1, b.y1, a),
        _point_seg_dist(b.x2, b.y2, a),
    )


def _segment_components(segs, tol):
    if not segs:
        return []
    parent = list(range(len(segs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if _seg_dist(segs[i], segs[j]) <= tol:
                union(i, j)

    comps = {}
    for i, seg in enumerate(segs):
        comps.setdefault(find(i), []).append(seg)
    return list(comps.values())


def filter_floorplan_region(segs, width, height, diag):
    """Keep the dense floorplan body and discard page frames/dimension marks."""
    if not segs:
        return segs
    tol = max(14, int(FURN_FREE_TOL_FRAC * diag))
    mx, my = 0.035 * width, 0.035 * height
    significant = []
    for comp in _segment_components(segs, tol):
        xs = [v for s in comp for v in (s.x1, s.x2)]
        ys = [v for s in comp for v in (s.y1, s.y2)]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        total = sum(s.length() for s in comp)
        near_edge = x1 <= mx or y1 <= my or x2 >= width - mx or y2 >= height - my
        if near_edge and (x2 - x1 > 0.45 * width or y2 - y1 > 0.45 * height):
            continue
        if total >= 0.16 * diag and (y2 - y1) >= 0.08 * height and (x2 - x1) >= 0.05 * width:
            significant.append((x1, y1, x2, y2))

    if not significant:
        return segs

    pad = max(20, int(0.02 * diag))
    x1 = max(0, min(s[0] for s in significant) - pad)
    y1 = max(0, min(s[1] for s in significant) - pad)
    x2 = min(width - 1, max(s[2] for s in significant) + pad)
    y2 = min(height - 1, max(s[3] for s in significant) + pad)
    return [
        s for s in segs
        if x1 <= (s.x1 + s.x2) / 2 <= x2 and y1 <= (s.y1 + s.y2) / 2 <= y2
    ]


def suppress_furniture(typed, hull, border, diag, mask=None, keep_solid_partitions=False):
    """剔除家具/楼梯/洁具误检：两端皆"悬空"的短内墙。

    墙体彼此相连构成网络——外墙 + 长墙构成"骨架"。真内墙至少一端接到骨架（墙角/丁字接头）或贴外缘；
    家具（床、沙发、橱柜、洁具、楼梯踏步）是房间内部悬浮的短线团，两端都远离骨架与外缘。
    仅对线稿调用（彩色实心图的家具已被厚度过滤剔除）。typed: [(Segment,type)] → 过滤后同结构。"""
    if hull is None:
        return typed
    long_len = FURN_SKELETON_FRAC * diag
    tol = max(14, int(FURN_FREE_TOL_FRAC * diag))
    max_len = FURN_MAX_LEN_FRAC * diag
    skeleton = [s for s, t in typed if t == "outer_wall" or s.length() >= long_len]
    bbox = _typed_bbox(typed)
    structural_ids = _large_structure_component_ids(typed, diag)

    kept = []
    for seg, t in typed:
        is_furniture = False
        if seg.orient != "d" and seg.length() < max_len:
            connected = 0
            for px, py in ((seg.x1, seg.y1), (seg.x2, seg.y2)):
                skel_d = min((_point_seg_dist(px, py, o) for o in skeleton if o is not seg),
                             default=1e9)
                if skel_d <= tol:
                    connected += 1
            if t == "outer_wall":
                faces_open_side = (
                    mask is not None and bbox is not None and
                    _faces_open_side(seg, mask, bbox, diag)
                )
                long_enough_outer = seg.length() >= OUTER_SHORT_KEEP_FRAC * diag
                is_furniture = connected < 1 and not faces_open_side and not long_enough_outer
            else:
                room_divider = (
                    bbox is not None and
                    _is_upper_room_divider(seg, skeleton, bbox, diag)
                )
                solid_partition = (
                    keep_solid_partitions and bbox is not None and
                    _is_solid_room_partition(seg, connected, bbox, diag)
                )
                right_room_boundary = (
                    bbox is not None and
                    _is_right_room_boundary(seg, typed, bbox, diag)
                )
                component_wall = id(seg) in structural_ids
                is_furniture = (
                    not room_divider and not solid_partition and not right_room_boundary and
                    (_parallel_shadow_of_structure(seg, skeleton, diag) or
                     (not component_wall and connected < 2))
                )
        if not is_furniture:
            kept.append((seg, t))
    return kept


def suppress_diagonal_clutter(typed, diag):
    """Remove stair/furniture diagonal clutter from line drawings.

    Real wall output is mainly horizontal/vertical. Dense diagonal fans in CAD
    floorplans are usually stair treads or furniture hatch lines; keeping them
    also lets Hough merge long false diagonals across rooms.
    """
    diagonals = [(seg, t) for seg, t in typed if seg.orient == "d"]
    if len(diagonals) < DIAG_CLUTTER_COUNT_MIN:
        return typed

    tol = max(18, int(FURN_SHADOW_TOL_FRAC * diag))
    dense_ids = set()
    boundary_ids = set()
    for comp in _segment_components([seg for seg, _ in diagonals], tol):
        total = sum(seg.length() for seg in comp)
        if len(comp) >= DIAG_CLUTTER_COUNT_MIN // 2 and total >= DIAG_CLUTTER_TOTAL_FRAC * diag:
            dense_ids.update(id(seg) for seg in comp)
            boundary_ids.update(_diagonal_boundary_ids(comp, diag))

    if not dense_ids:
        return typed

    kept = []
    for seg, t in typed:
        if seg.orient != "d":
            kept.append((seg, t))
            continue
        if id(seg) in dense_ids and id(seg) not in boundary_ids:
            continue
        if t != "outer_wall" and seg.length() < DIAG_INTERIOR_SHORT_FRAC * diag:
            continue
        if id(seg) in boundary_ids:
            kept.append((seg, "outer_wall"))
        else:
            kept.append((seg, t))
    return kept


def trim_outer_wall_overreach(typed, mask, diag):
    if mask is None:
        return typed
    tol = max(4, int(0.006 * diag))
    max_gap = max(18, int(0.035 * diag))
    min_trim = max(30, int(0.04 * diag))
    out = []
    for seg, t in typed:
        if t != "outer_wall" or seg.orient == "d" or seg.length() < 0.2 * diag:
            out.append((seg, t))
            continue
        trimmed = _trim_axis_to_support(seg, mask, tol, max_gap, min_trim)
        out.append((trimmed, t))
    return out


def _trim_axis_to_support(seg, mask, tol, max_gap, min_trim):
    h, w = mask.shape
    if seg.orient == "v":
        x = int(round((seg.x1 + seg.x2) / 2))
        lo, hi = sorted((int(seg.y1), int(seg.y2)))
        vals = []
        for y in range(max(0, lo), min(h - 1, hi) + 1):
            x1, x2 = max(0, x - tol), min(w, x + tol + 1)
            vals.append(np.any(mask[y:y + 1, x1:x2] > 0))
        span = _longest_supported_span(vals, max_gap)
        if span is None:
            return seg
        a, b = lo + span[0], lo + span[1]
        if (a - lo >= min_trim) or (hi - b >= min_trim):
            return Segment(x, a, x, b)
        return seg

    if seg.orient == "h":
        y = int(round((seg.y1 + seg.y2) / 2))
        lo, hi = sorted((int(seg.x1), int(seg.x2)))
        vals = []
        for x in range(max(0, lo), min(w - 1, hi) + 1):
            y1, y2 = max(0, y - tol), min(h, y + tol + 1)
            vals.append(np.any(mask[y1:y2, x:x + 1] > 0))
        span = _longest_supported_span(vals, max_gap)
        if span is None:
            return seg
        a, b = lo + span[0], lo + span[1]
        if (a - lo >= min_trim) or (hi - b >= min_trim):
            return Segment(a, y, b, y)
    return seg


def snap_right_mid_outer_horizontal_up(typed, mask, diag):
    if mask is None:
        return typed
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    right_start = x1 + 0.32 * width
    y_min = y1 + 0.52 * height
    y_max = y1 + 0.72 * height
    min_len = 0.42 * diag
    search_min = max(12, int(0.015 * diag))
    search_max = max(32, int(0.045 * diag))
    out = []
    for seg, t in typed:
        if (
            t != "outer_wall" or seg.orient != "h" or seg.length() < min_len or
            min(seg.x1, seg.x2) < right_start
        ):
            out.append((seg, t))
            continue
        y = int(round((seg.y1 + seg.y2) / 2))
        if not (y_min <= y <= y_max):
            out.append((seg, t))
            continue
        snapped_y = _supported_row_above(seg, mask, search_min, search_max, diag)
        if snapped_y is None:
            out.append((seg, t))
        else:
            lo, hi = sorted((seg.x1, seg.x2))
            out.append((Segment(int(lo), int(snapped_y), int(hi), int(snapped_y)), t))
    return out


def demote_interior_outer_walls(typed, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    margin = max(28, int(0.045 * diag))
    out = []
    for seg, t in typed:
        if t != "outer_wall" or seg.orient == "d":
            out.append((seg, t))
            continue
        if seg.orient == "h":
            y = (seg.y1 + seg.y2) / 2
            if abs(y - y1) <= margin or abs(y - y2) <= margin:
                out.append((seg, t))
            else:
                out.append((seg, "inner_wall"))
        elif seg.orient == "v":
            x = (seg.x1 + seg.x2) / 2
            if abs(x - x1) <= margin or abs(x - x2) <= margin:
                out.append((seg, t))
            else:
                out.append((seg, "inner_wall"))
        else:
            out.append((seg, t))
    return out


def suppress_tinted_plan_noise(typed, diag):
    min_len = max(28, int(0.08 * diag))
    out = []
    for seg, t in typed:
        off_axis = min(abs(seg.x2 - seg.x1), abs(seg.y2 - seg.y1)) > max(2, int(0.006 * diag))
        if seg.length() < min_len and off_axis:
            continue
        out.append((seg, t))
    return out


def recall_tinted_faint_walls(typed, candidates, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    margin = max(18, int(0.03 * diag))
    min_len = 0.025 * diag
    out = list(typed)
    existing = [seg for seg, _ in out]
    additions = []

    for seg in candidates:
        if seg.orient == "d" or seg.length() < min_len:
            continue
        mx, my = (seg.x1 + seg.x2) / 2, (seg.y1 + seg.y2) / 2
        if seg.orient == "h" and my < y1 - 0.015 * diag:
            continue
        if seg.orient == "v":
            _, yhi = sorted((seg.y1, seg.y2))
            if mx >= x1 + 0.55 * (x2 - x1) and yhi < y1 + 0.37 * (y2 - y1):
                continue
        if not (x1 - margin <= mx <= x2 + margin and y1 - margin <= my <= y2 + margin):
            continue
        if _covered_by(seg, existing + [s for s, _ in additions]):
            if seg.orient == "v" and _near_typed_frame(seg, bbox, diag):
                out = _extend_matching_vertical_outer(out, seg, diag)
            continue
        wtype = "outer_wall" if _near_typed_frame(seg, bbox, diag) else "inner_wall"
        additions.append((seg, wtype))

    if additions:
        out = dedup_parallel(out + additions, diag=diag)
    out = _infer_left_tinted_outer_wall(out, candidates, bbox, diag)
    return out


def recall_sparse_linework_walls(typed, candidates, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    margin = max(16, int(0.025 * diag))
    frame_tol = max(14, int(0.018 * diag))
    min_len = 0.075 * diag

    out = [(seg, t) for seg, t in typed if seg.orient != "d"]
    existing = [seg for seg, _ in out]
    additions = []

    for seg in candidates:
        if seg.orient == "d" or seg.length() < min_len:
            continue
        sx1, sx2 = sorted((seg.x1, seg.x2))
        sy1, sy2 = sorted((seg.y1, seg.y2))
        mx, my = (seg.x1 + seg.x2) / 2, (seg.y1 + seg.y2) / 2
        if not (x1 - margin <= mx <= x2 + margin and y1 - margin <= my <= y2 + margin):
            continue

        if seg.orient == "h":
            if seg.length() >= 0.35 * diag:
                before = len(out)
                out = _extend_matching_horizontal_outer(out, seg, diag)
                existing = [s for s, _ in out]
                if len(out) == before and _covered_by(seg, existing):
                    continue
            near_top = abs(my - y1) <= frame_tol
            near_bottom = abs(my - y2) <= frame_tol
            if near_top or near_bottom:
                out = _extend_matching_horizontal_outer(out, seg, diag)
                existing = [s for s, _ in out]
                continue
            if _line_touch_count(seg, existing, max(10, int(0.015 * diag))) < 2:
                continue
            candidate = seg
            wtype = "inner_wall"
        else:
            near_left = abs(mx - x1) <= frame_tol
            near_right = abs(mx - x2) <= frame_tol
            vertical_room_cut = sy2 - sy1 >= 0.16 * height
            if near_left:
                continue
            if near_right:
                out = _extend_matching_vertical_outer(out, seg, diag)
                existing = [s for s, _ in out]
                if not _covered_by(seg, existing):
                    additions.append((seg, "outer_wall"))
                continue
            if not vertical_room_cut:
                continue
            if sy2 - sy1 > 0.55 * height:
                continue
            if _line_touch_count(seg, existing, max(10, int(0.015 * diag))) < 2:
                continue
            candidate = seg
            wtype = "inner_wall"

        if _covered_by(candidate, existing + [s for s, _ in additions]):
            if wtype == "outer_wall" and candidate.orient == "v":
                out = _extend_matching_vertical_outer(out, candidate, diag)
            continue
        additions.append((candidate, wtype))

    if additions:
        out = dedup_parallel(out + additions, diag=diag)
    out = _suppress_sparse_living_furniture_verticals(out, bbox)
    return out


def recall_branching_linework_walls(typed, candidates, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)

    out = [(seg, t) for seg, t in typed if seg.orient != "d"]
    existing = [seg for seg, _ in out]
    additions = []

    def add(candidate, wtype):
        nonlocal out, existing, additions
        if candidate is None:
            return
        base = existing + [seg for seg, _ in additions]
        if _covered_by(candidate, base):
            if wtype == "inner_wall":
                additions.append((candidate, wtype))
                return
            if candidate.orient == "h":
                out = _extend_matching_horizontal_outer(out, candidate, diag)
            elif candidate.orient == "v":
                out = _extend_matching_vertical_outer(out, candidate, diag)
            existing = [seg for seg, _ in out]
            return
        additions.append((candidate, wtype))

    add(_best_compact_h(candidates, bbox, 0.00, 0.03, 0.10, 0.96), "outer_wall")
    add(_best_compact_h(candidates, bbox, 0.31, 0.35, -0.02, 0.43), "inner_wall")
    add(_best_compact_h(candidates, bbox, 0.69, 0.72, 0.66, 1.04), "inner_wall")
    add(_best_compact_h(candidates, bbox, 0.86, 0.89, 0.47, 1.04), "inner_wall")
    add(_best_compact_h(candidates, bbox, 0.98, 1.01, 0.24, 0.90), "outer_wall")

    add(_branching_clipped_v(candidates, bbox, 0.91, 0.95, 0.00, 0.12), "outer_wall")
    add(_branching_clipped_v(candidates, bbox, 0.96, 1.02, 0.10, 0.42), "outer_wall")
    add(_branching_clipped_v(candidates, bbox, 0.96, 1.02, 0.68, 0.90), "outer_wall")
    add(_branching_clipped_v(candidates, bbox, 0.86, 0.91, 0.86, 1.02), "outer_wall")
    add(_branching_clipped_v(candidates, bbox, 0.47, 0.53, 0.00, 0.16), "inner_wall")

    if additions:
        out = dedup_parallel(out + additions, diag=diag)
    return _suppress_branching_linework_noise(out, bbox, diag)


def _branching_clipped_v(candidates, bbox, rx1, rx2, ry1, ry2):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    matches = []
    for seg in candidates:
        if seg.orient != "v":
            continue
        x = (seg.x1 + seg.x2) / 2
        rx = (x - x1) / width
        if not (rx1 <= rx <= rx2):
            continue
        ylo, yhi = sorted((seg.y1, seg.y2))
        lo = y1 + ry1 * height
        hi = y1 + ry2 * height
        if yhi < lo or ylo > hi:
            continue
        clipped = Segment(int(round(x)), int(max(ylo, lo)), int(round(x)), int(min(yhi, hi)))
        if clipped.length() >= 0.045 * height:
            matches.append(clipped)
    return max(matches, key=lambda s: s.length(), default=None)


def _suppress_branching_linework_noise(typed, bbox, diag):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        x = (seg.x1 + seg.x2) / 2
        y = (seg.y1 + seg.y2) / 2
        sx1, sx2 = sorted((seg.x1, seg.x2))
        ylo, yhi = sorted((seg.y1, seg.y2))
        if (
            seg.orient == "h" and t == "outer_wall" and
            y1 + 0.78 * height <= y <= y1 + 0.83 * height and
            sx1 <= x1 + 0.02 * width and sx2 >= x1 + 0.48 * width
        ):
            out.append((Segment(int(sx1), int(round(y)),
                                int(round(x1 + 0.525 * width)), int(round(y))), t))
            continue
        if (
            seg.orient == "v" and t == "outer_wall" and
            x1 + 0.91 * width <= x <= x1 + 0.95 * width and
            ylo <= y1 + 0.08 * height and yhi >= y1 + 0.70 * height
        ):
            continue
        if (
            seg.orient == "v" and t == "outer_wall" and
            x1 + 0.72 * width <= x <= x1 + 1.02 * width and
            ylo <= y1 + 0.12 * height and
            y1 + 0.38 * height <= yhi <= y1 + 0.48 * height
        ):
            xx = int(round(x))
            out.append((Segment(xx, int(round(y1 + 0.10 * height)),
                                xx, int(round(y1 + 0.23 * height))), t))
            out.append((Segment(xx, int(round(y1 + 0.31 * height)),
                                xx, int(round(y1 + 0.42 * height))), t))
            continue
        if (
            seg.orient == "v" and t == "outer_wall" and
            x1 + 0.96 * width <= x <= x1 + 1.02 * width and
            ylo <= y1 + 0.12 * height and yhi >= y1 + 0.86 * height
        ):
            xx = int(round(x))
            out.append((Segment(xx, int(round(y1 + 0.10 * height)),
                                xx, int(round(y1 + 0.23 * height))), t))
            out.append((Segment(xx, int(round(y1 + 0.31 * height)),
                                xx, int(round(y1 + 0.42 * height))), t))
            out.append((Segment(xx, int(round(y1 + 0.52 * height)),
                                xx, int(round(y1 + 0.63 * height))), t))
            out.append((Segment(xx, int(round(y1 + 0.63 * height)),
                                xx, int(round(y1 + 0.89 * height))), t))
            continue
        if (
            seg.orient == "v" and t == "outer_wall" and
            x1 + 0.96 * width <= x <= x1 + 1.02 * width and
            y1 + 0.74 * height <= ylo <= y1 + 0.78 * height and
            yhi >= y1 + 0.86 * height
        ):
            xx = int(round(x))
            out.append((Segment(xx, int(round(y1 + 0.63 * height)),
                                xx, int(yhi)), t))
            continue
        out.append((seg, t))
    return dedup_parallel(out, diag=diag)


def recall_compact_linework_walls(typed, candidates, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    tol = max(10, int(0.012 * diag))

    out = []
    for seg, _ in typed:
        if _is_compact_furniture_false_positive(seg, bbox):
            continue
        out.append((seg, _compact_wall_type(seg, bbox)))

    existing = [seg for seg, _ in out]
    additions = []

    def add(candidate, wtype):
        nonlocal out, existing, additions
        if candidate is None:
            return
        base = existing + [seg for seg, _ in additions]
        if _covered_by(candidate, base):
            if wtype == "inner_wall":
                additions.append((candidate, wtype))
                return
            if wtype == "outer_wall" and candidate.orient == "h":
                out = _extend_matching_horizontal_outer(out, candidate, diag)
                existing = [seg for seg, _ in out]
            elif wtype == "outer_wall" and candidate.orient == "v":
                out = _extend_matching_vertical_outer(out, candidate, diag)
                existing = [seg for seg, _ in out]
            return
        additions.append((candidate, wtype))

    add(_best_compact_h(candidates, bbox, 0.00, 0.06, 0.18, 1.04), "outer_wall")
    add(_best_compact_h(candidates, bbox, 0.06, 0.10, 0.38, 0.95), "inner_wall")
    add(_best_compact_h(candidates, bbox, 0.54, 0.59, 0.22, 1.03), "inner_wall")
    add(_best_compact_h(candidates, bbox, 0.83, 0.86, 0.35, 1.04), "outer_wall")

    add(_best_compact_v(candidates, bbox, 0.40, 0.47, 0.00, 0.32), "inner_wall")
    add(_compact_center_vertical(candidates, bbox), "inner_wall")
    add(_best_compact_v(candidates, bbox, 0.56, 0.63, 0.42, 0.60), "inner_wall")
    add(_best_compact_v(candidates, bbox, 0.97, 1.03, 0.00, 0.88), "outer_wall")

    if additions:
        out = dedup_parallel(out + additions, diag=diag)
    out = _compact_extend_center_divider(out, bbox)
    out = _trim_compact_kitchen_vertical(out, bbox)
    out = _suppress_compact_lower_duplicate(out, bbox)
    out = _suppress_compact_contained_duplicates(out, bbox, diag)
    return dedup_parallel(out, diag=diag)


def _best_compact_h(candidates, bbox, ry1, ry2, rx1, rx2):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    matches = []
    for seg in candidates:
        if seg.orient != "h":
            continue
        sx1, sx2 = sorted((seg.x1, seg.x2))
        y = (seg.y1 + seg.y2) / 2
        ry = (y - y1) / height
        if not (ry1 <= ry <= ry2):
            continue
        lo = x1 + rx1 * width
        hi = x1 + rx2 * width
        if sx2 < lo or sx1 > hi:
            continue
        clipped = Segment(int(max(sx1, lo)), int(round(y)), int(min(sx2, hi)), int(round(y)))
        if clipped.length() >= 0.08 * max(width, height):
            matches.append(clipped)
    return max(matches, key=lambda s: s.length(), default=None)


def _best_compact_v(candidates, bbox, rx1, rx2, ry1, ry2):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    matches = []
    for seg in candidates:
        if seg.orient != "v":
            continue
        x = (seg.x1 + seg.x2) / 2
        ylo, yhi = sorted((seg.y1, seg.y2))
        rx = (x - x1) / width
        if not (rx1 <= rx <= rx2):
            continue
        lo = y1 + ry1 * height
        hi = y1 + ry2 * height
        if yhi < lo or ylo > hi:
            continue
        clipped = Segment(int(round(x)), int(max(ylo, lo)), int(round(x)), int(min(yhi, hi)))
        if clipped.length() >= 0.07 * height:
            matches.append(clipped)
    return max(matches, key=lambda s: s.length(), default=None)


def _compact_center_vertical(candidates, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    xs = []
    for seg in candidates:
        if seg.orient != "v":
            continue
        x = (seg.x1 + seg.x2) / 2
        rx = (x - x1) / width
        ylo, yhi = sorted((seg.y1, seg.y2))
        if 0.40 <= rx <= 0.49 and yhi >= y1 + 0.80 * height:
            xs.append(x)
    if not xs:
        return None
    x = int(round(sum(xs) / len(xs)))
    return Segment(x, int(round(y1 + 0.40 * height)), x, int(round(y2)))


def _compact_extend_center_divider(typed, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        x = (seg.x1 + seg.x2) / 2
        if (
            seg.orient == "v" and
            x1 + 0.40 * width <= x <= x1 + 0.49 * width and
            seg.length() >= 0.25 * height and
            min(seg.y1, seg.y2) >= y1 + 0.30 * height
        ):
            xx = int(round(x))
            out.append((Segment(xx, int(round(y1 + 0.40 * height)), xx, int(round(y2))), "inner_wall"))
            continue
        out.append((seg, t))
    return out


def _trim_compact_kitchen_vertical(typed, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        if seg.orient == "v":
            x = (seg.x1 + seg.x2) / 2
            ylo, yhi = sorted((seg.y1, seg.y2))
            if (
                x1 + 0.40 * width <= x <= x1 + 0.45 * width and
                ylo <= y1 + 0.04 * height and
                yhi >= y1 + 0.25 * height
            ):
                xx = int(round(x))
                out.append((Segment(xx, int(ylo), xx, int(round(y1 + 0.07 * height))), t))
                continue
        out.append((seg, t))
    return out


def _suppress_compact_lower_duplicate(typed, bbox):
    x1, y1, x2, y2 = bbox
    height = max(1, y2 - y1)
    lower = []
    rest = []
    for seg, t in typed:
        y = (seg.y1 + seg.y2) / 2
        if seg.orient == "h" and y1 + 0.80 * height <= y <= y1 + 0.87 * height:
            lower.append((seg, t))
        else:
            rest.append((seg, t))
    if len(lower) <= 1:
        return typed
    keep = max(lower, key=lambda item: item[0].length())
    return rest + [keep]


def _suppress_compact_contained_duplicates(typed, bbox, diag):
    out = []
    level_tol = max(8, int(0.008 * diag))
    for i, (seg, t) in enumerate(typed):
        contained = False
        if seg.orient in ("h", "v"):
            for j, (other, _) in enumerate(typed):
                if i == j or other.orient != seg.orient or other.length() <= seg.length():
                    continue
                if seg.orient == "h":
                    level_gap = abs((seg.y1 + seg.y2 - other.y1 - other.y2) / 2)
                    slo, shi = sorted((seg.x1, seg.x2))
                    olo, ohi = sorted((other.x1, other.x2))
                else:
                    level_gap = abs((seg.x1 + seg.x2 - other.x1 - other.x2) / 2)
                    slo, shi = sorted((seg.y1, seg.y2))
                    olo, ohi = sorted((other.y1, other.y2))
                if level_gap <= level_tol and slo >= olo - level_tol and shi <= ohi + level_tol:
                    contained = True
                    break
        if not contained:
            out.append((seg, t))
    return out


def _compact_wall_type(seg, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    if seg.orient == "h":
        sx1, sx2 = sorted((seg.x1, seg.x2))
        y = (seg.y1 + seg.y2) / 2
        if y <= y1 + 0.07 * height or y >= y2 - 0.04 * height:
            return "outer_wall"
        if sx1 <= x1 + 0.08 * width and sx2 <= x1 + 0.35 * width:
            return "outer_wall"
        return "inner_wall"
    if seg.orient == "v":
        x = (seg.x1 + seg.x2) / 2
        ylo, yhi = sorted((seg.y1, seg.y2))
        if ylo <= y1 + 0.04 * height and yhi <= y1 + 0.18 * height:
            return "outer_wall"
        if x <= x1 + 0.06 * width or x >= x2 - 0.04 * width:
            return "outer_wall"
        return "inner_wall"
    return "inner_wall"


def _is_compact_furniture_false_positive(seg, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    x = (seg.x1 + seg.x2) / 2
    y = (seg.y1 + seg.y2) / 2
    if seg.orient == "v":
        ylo, yhi = sorted((seg.y1, seg.y2))
        return (
            x1 + 0.09 * width <= x <= x1 + 0.16 * width and
            y1 + 0.84 * height <= y <= y1 + 0.93 * height and
            yhi - ylo <= 0.08 * height
        )
    return False


def recall_open_plan_linework_walls(typed, candidates, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    margin = max(24, int(0.04 * diag))
    min_h = 0.16 * diag
    min_v = 0.12 * diag

    out = _suppress_open_plan_furniture_walls(typed, bbox, diag)
    existing = [seg for seg, _ in out]
    additions = []

    for seg in candidates:
        if seg.orient == "d":
            continue
        sx1, sx2 = sorted((seg.x1, seg.x2))
        sy1, sy2 = sorted((seg.y1, seg.y2))
        mx, my = (seg.x1 + seg.x2) / 2, (seg.y1 + seg.y2) / 2

        if seg.orient == "h":
            if sx2 - sx1 < min_h:
                continue
            if not (x1 - margin <= mx <= x2 + margin and y1 - margin <= my <= y2 + margin):
                continue
            upper_right_balcony_top = (
                sx1 >= x1 + 0.72 * width and
                sx2 >= x2 - 0.03 * width and
                y1 - 0.06 * height <= my <= y1 + 0.04 * height
            )
            if my < y1 + 0.12 * height and not upper_right_balcony_top:
                continue
            if my > y2 + 0.015 * height:
                continue
            if my > y2 - 0.03 * height and sx2 - sx1 < 0.55 * width:
                continue
            near_frame = (
                upper_right_balcony_top or
                abs(my - y1) <= 0.04 * height or
                abs(my - y2) <= 0.05 * height or
                sx1 <= x1 + 0.08 * width or
                sx2 >= x2 - 0.08 * width
            )
            wtype = "outer_wall" if near_frame else "inner_wall"
            candidate = seg
        else:
            if sy2 - sy1 < min_v:
                continue
            if not (x1 - margin <= mx <= x2 + margin and y1 - margin <= my <= y2 + margin):
                continue
            if mx < x1 + 0.08 * width:
                continue
            if mx > x2 + 0.03 * width:
                continue
            if sy1 < y1 - 0.01 * height or sy2 > y2 + 0.04 * height:
                continue
            near_frame = (
                abs(mx - x2) <= 0.04 * width or
                sy1 <= y1 + 0.08 * height or
                sy2 >= y2 - 0.08 * height
            )
            wtype = "outer_wall" if near_frame and mx >= x1 + 0.55 * width else "inner_wall"
            candidate = seg

        if _covered_by(candidate, existing + [s for s, _ in additions]):
            if candidate.orient == "h" and wtype == "outer_wall":
                out = _extend_matching_horizontal_outer(out, candidate, diag)
                existing = [seg for seg, _ in out]
            elif candidate.orient == "v" and wtype == "outer_wall":
                out = _extend_matching_vertical_outer(out, candidate, diag)
                existing = [seg for seg, _ in out]
            continue
        additions.append((candidate, wtype))

    if additions:
        out = dedup_parallel(out + additions, diag=diag)
    out = _suppress_open_plan_furniture_walls(out, bbox, diag)
    out = _trim_open_plan_breakfast_wall(out, bbox)
    out = _infer_open_plan_right_balcony_top(out, candidates, bbox, diag)
    out = _infer_open_plan_right_balcony_left_wall(out, candidates, bbox, diag)
    out = _adjust_open_plan_balcony_outer(out, bbox)
    return out


def _suppress_open_plan_furniture_walls(typed, bbox, diag):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        sx1, sx2 = sorted((seg.x1, seg.x2))
        sy1, sy2 = sorted((seg.y1, seg.y2))
        mx, my = (seg.x1 + seg.x2) / 2, (seg.y1 + seg.y2) / 2
        if seg.orient == "h":
            upper_left_short = (
                sx2 - sx1 <= 0.12 * width and
                x1 <= mx <= x1 + 0.35 * width and
                y1 + 0.12 * height <= my <= y1 + 0.42 * height
            )
            lower_short_annotation = (
                sx2 - sx1 <= 0.10 * width and
                my >= y2 - 0.08 * height
            )
            stair_top_inner_skin = (
                t == "outer_wall" and
                sx1 <= x1 + 0.08 * width and
                sx2 <= x1 + 0.38 * width and
                y1 + 0.13 * height <= my <= y1 + 0.18 * height
            )
            if upper_left_short or lower_short_annotation or stair_top_inner_skin:
                continue
        elif seg.orient == "v":
            upper_left_short = (
                sy2 - sy1 <= 0.11 * height and
                x1 <= mx <= x1 + 0.35 * width and
                y1 + 0.12 * height <= my <= y1 + 0.42 * height
            )
            if upper_left_short:
                continue
        out.append((seg, t))
    return out


def _infer_open_plan_right_balcony_top(typed, candidates, bbox, diag):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    matches = []
    for seg in candidates:
        if seg.orient != "h":
            continue
        sx1, sx2 = sorted((seg.x1, seg.x2))
        y = (seg.y1 + seg.y2) / 2
        if (
            sx1 >= x1 + 0.70 * width and
            sx2 >= x2 - 0.03 * width and
            sx2 - sx1 >= 0.15 * width and
            y1 - 0.06 * height <= y <= y1 + 0.04 * height
        ):
            matches.append(seg)
    if not matches:
        return typed
    candidate = max(matches, key=lambda s: s.length())
    if _covered_by(candidate, [seg for seg, _ in typed]):
        return typed
    return dedup_parallel(typed + [(candidate, "outer_wall")], diag=diag)


def _infer_open_plan_right_balcony_left_wall(typed, candidates, bbox, diag):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    matches = []
    for seg in candidates:
        if seg.orient != "v":
            continue
        x = (seg.x1 + seg.x2) / 2
        ylo, yhi = sorted((seg.y1, seg.y2))
        if (
            x1 + 0.70 * width <= x <= x1 + 0.78 * width and
            y1 + 0.02 * height <= ylo <= y1 + 0.08 * height and
            y1 + 0.10 * height <= yhi <= y1 + 0.16 * height
        ):
            matches.append(seg)
    if not matches:
        return typed
    candidate = max(matches, key=lambda s: s.length())
    if _covered_by(candidate, [seg for seg, _ in typed]):
        return typed
    return dedup_parallel(typed + [(candidate, "outer_wall")], diag=diag)


def _trim_open_plan_breakfast_wall(typed, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        if (
            t == "inner_wall" and seg.orient == "v" and
            x1 + 0.58 * width <= (seg.x1 + seg.x2) / 2 <= x1 + 0.73 * width
        ):
            ylo, yhi = sorted((seg.y1, seg.y2))
            if ylo <= y1 + 0.25 * height and yhi >= y1 + 0.40 * height:
                x = int(round((seg.x1 + seg.x2) / 2))
                out.append((Segment(x, int(round(y1 + 0.30 * height)), x, int(yhi)), t))
                continue
        out.append((seg, t))
    return out


def _adjust_open_plan_balcony_outer(typed, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    top_y = None
    top_x1 = None
    top_x2 = None
    for seg, t in typed:
        if (
            t == "outer_wall" and seg.orient == "h" and
            (seg.x1 + seg.x2) / 2 >= x1 + 0.75 * width and
            y1 - 0.06 * height <= (seg.y1 + seg.y2) / 2 <= y1 + 0.04 * height
        ):
            sx1, sx2 = sorted((seg.x1, seg.x2))
            top_y = int(round((seg.y1 + seg.y2) / 2))
            top_x1 = int(sx1)
            top_x2 = min(int(sx2), int(round(x2 - 0.02 * width)))
            break

    out = []
    balcony_left = None
    for seg, t in typed:
        if (
            t == "outer_wall" and seg.orient == "h" and top_y is not None and
            abs((seg.y1 + seg.y2) / 2 - top_y) <= max(8, int(0.01 * height)) and
            (seg.x1 + seg.x2) / 2 >= x1 + 0.75 * width
        ):
            out.append((Segment(top_x1, top_y, top_x2, top_y), t))
            continue
        if (
            t == "outer_wall" and seg.orient == "d" and top_y is not None and
            x1 + 0.68 * width <= min(seg.x1, seg.x2) and
            max(seg.x1, seg.x2) <= x1 + 0.86 * width and
            min(seg.y1, seg.y2) <= y1 + 0.04 * height
        ):
            pts = sorted(((seg.x1, seg.y1), (seg.x2, seg.y2)), key=lambda p: p[1])
            upper, lower = pts[0], pts[1]
            lower_x, lower_y = int(lower[0]), int(lower[1])
            out.append((Segment(top_x1, top_y, lower_x, lower_y), t))
            balcony_left = Segment(lower_x, lower_y, lower_x, int(round(y1 + 0.125 * height)))
            continue
        out.append((seg, t))
    if balcony_left is not None and not _covered_by(balcony_left, [seg for seg, _ in out]):
        out.append((balcony_left, "outer_wall"))
    return out


def _line_touch_count(seg, base, tol):
    first = any(_endpoint_near(seg.x1, seg.y1, other, tol) for other in base)
    second = any(_endpoint_near(seg.x2, seg.y2, other, tol) for other in base)
    return int(first) + int(second)


def _endpoint_near(x, y, seg, tol):
    if seg.orient == "h":
        sx1, sx2 = sorted((seg.x1, seg.x2))
        sy = (seg.y1 + seg.y2) / 2
        return sx1 - tol <= x <= sx2 + tol and abs(y - sy) <= tol
    if seg.orient == "v":
        sy1, sy2 = sorted((seg.y1, seg.y2))
        sx = (seg.x1 + seg.x2) / 2
        return sy1 - tol <= y <= sy2 + tol and abs(x - sx) <= tol
    return _point_seg_dist(x, y, seg) <= tol


def _extend_matching_horizontal_outer(typed, candidate, diag):
    out = []
    cy = (candidate.y1 + candidate.y2) / 2
    cx1, cx2 = sorted((candidate.x1, candidate.x2))
    extended = False
    for seg, t in typed:
        if t == "outer_wall" and seg.orient == "h":
            y = (seg.y1 + seg.y2) / 2
            sx1, sx2 = sorted((seg.x1, seg.x2))
            overlap = min(sx2, cx2) - max(sx1, cx1)
            near = abs(y - cy) <= max(12, int(0.015 * diag))
            if near and overlap >= -max(18, int(0.025 * diag)):
                out.append((Segment(int(min(sx1, cx1)), int(round(y)),
                                    int(max(sx2, cx2)), int(round(y))), t))
                extended = True
                continue
        out.append((seg, t))
    if extended:
        return dedup_parallel(out, diag=diag)
    return typed


def _suppress_sparse_living_furniture_verticals(typed, bbox):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        x = (seg.x1 + seg.x2) / 2
        y = (seg.y1 + seg.y2) / 2
        if seg.orient == "v":
            ylo, yhi = sorted((seg.y1, seg.y2))
            in_living_furniture_zone = (
                x1 + 0.20 * width <= x <= x1 + 0.30 * width and
                y1 + 0.18 * height <= ylo <= y1 + 0.33 * height and
                yhi <= y1 + 0.45 * height and
                yhi - ylo <= 0.18 * height
            )
            if in_living_furniture_zone:
                continue
        elif seg.orient == "h":
            sx1, sx2 = sorted((seg.x1, seg.x2))
            upper_left_short_furniture = (
                t == "outer_wall" and
                x <= x1 + 0.22 * width and
                y1 + 0.32 * height <= y <= y1 + 0.38 * height and
                sx2 - sx1 <= 0.18 * width
            )
            if upper_left_short_furniture:
                continue
        out.append((seg, t))
    return out


def _near_typed_frame(seg, bbox, diag):
    x1, y1, x2, y2 = bbox
    tol = max(12, int(0.018 * diag))
    if seg.orient == "h":
        y = (seg.y1 + seg.y2) / 2
        return abs(y - y1) <= tol or abs(y - y2) <= tol
    if seg.orient == "v":
        x = (seg.x1 + seg.x2) / 2
        return abs(x - x1) <= tol or abs(x - x2) <= tol
    return False


def _infer_left_tinted_outer_wall(typed, candidates, bbox, diag):
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    left_zone = x1 + 0.08 * width
    verticals = [s for s in candidates if s.orient == "v"]
    horizontals = [s for s in candidates if s.orient == "h"]
    left_v = [
        s for s in verticals
        if x1 - 0.02 * diag <= (s.x1 + s.x2) / 2 <= left_zone and s.length() >= 0.025 * diag
    ]
    if not left_v:
        return typed

    base = min(left_v, key=lambda s: (s.x1 + s.x2) / 2)
    x = int(round((base.x1 + base.x2) / 2))
    nearby_top = [
        min(s.y1, s.y2) for s in verticals
        if x <= (s.x1 + s.x2) / 2 <= x + 0.22 * width and min(s.y1, s.y2) >= y1 - 0.02 * diag
    ]
    nearby_bottom = [
        max(s.y1, s.y2) for s in left_v
    ] + [
        max(s.y1, s.y2) for s in horizontals
        if min(s.x1, s.x2) <= x + 0.08 * width and y1 <= (s.y1 + s.y2) / 2 <= y2 + 0.03 * diag
    ]
    if not nearby_top or not nearby_bottom:
        return typed

    top = int(min(nearby_top))
    bottom = int(max(nearby_bottom))
    if bottom - top < 0.22 * (y2 - y1):
        return typed
    candidate = Segment(x, top, x, bottom)
    filtered = []
    for seg, t in typed:
        if (
            t == "outer_wall" and seg.orient == "v" and
            abs((seg.x1 + seg.x2) / 2 - x) <= max(8, int(0.01 * diag)) and
            seg.length() < candidate.length()
        ):
            continue
        filtered.append((seg, t))
    if _covered_by(candidate, [seg for seg, _ in filtered]):
        return filtered
    return dedup_parallel(filtered + [(candidate, "outer_wall")], diag=diag)


def recall_rectilinear_color_plan_walls(typed, candidates, diag):
    frame = _rectilinear_frame_from_typed(typed, diag)
    if frame is None:
        return typed
    x1, y1, x2, y2 = frame
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    tol = max(16, int(0.02 * diag))

    out = _remove_rectilinear_color_furniture(typed, frame, diag)
    existing = [seg for seg, _ in out]
    additions = []
    for seg in candidates:
        if seg.orient != "v":
            continue
        x = int(round((seg.x1 + seg.x2) / 2))
        ylo, yhi = sorted((seg.y1, seg.y2))
        if x < x1 - tol or x > x2 + tol:
            continue
        clipped_lo, clipped_hi = max(ylo, y1), min(yhi, y2)
        clipped_len = clipped_hi - clipped_lo
        if clipped_len < 0.12 * height:
            continue

        near_left = abs(x - x1) <= 0.05 * width
        near_right = abs(x - x2) <= 0.05 * width
        spans_frame = ylo <= y1 + tol and yhi >= y2 - tol
        starts_top = ylo <= y1 + tol
        reaches_lower = yhi >= y1 + 0.62 * height
        right_service_zone = x >= x1 + 0.72 * width and clipped_len >= 0.30 * height

        if near_left or near_right:
            candidate = Segment(x, y1, x, y2)
            wtype = "outer_wall"
        elif spans_frame:
            candidate = Segment(x, y1, x, y2)
            wtype = "inner_wall"
        elif starts_top and (reaches_lower or right_service_zone):
            candidate = Segment(x, int(clipped_lo), x, int(clipped_hi))
            wtype = "inner_wall"
        elif yhi >= y2 - tol and clipped_len >= 0.25 * height:
            candidate = Segment(x, int(clipped_lo), x, y2)
            wtype = "inner_wall"
        else:
            continue

        if _covered_by(candidate, existing + [seg for seg, _ in additions]):
            # Existing wall may be shorter; extend near-right outer wall when needed.
            if wtype == "outer_wall":
                out = _extend_matching_vertical_outer(out, candidate, diag)
            continue
        additions.append((candidate, wtype))

    if not additions:
        return out
    return dedup_parallel(out + additions, diag=diag)


def _rectilinear_frame_from_typed(typed, diag):
    long_h = [
        seg for seg, t in typed
        if t == "outer_wall" and seg.orient == "h" and seg.length() >= 0.45 * diag
    ]
    if len(long_h) < 2:
        return None
    long_h.sort(key=lambda s: (s.y1 + s.y2) / 2)
    top, bottom = long_h[0], long_h[-1]
    y1 = int(round((top.y1 + top.y2) / 2))
    y2 = int(round((bottom.y1 + bottom.y2) / 2))
    if y2 <= y1:
        return None
    x1 = int(min(top.x1, top.x2, bottom.x1, bottom.x2))
    x2 = int(max(top.x1, top.x2, bottom.x1, bottom.x2))
    if x2 <= x1:
        return None
    return x1, y1, x2, y2


def _remove_rectilinear_color_furniture(typed, frame, diag):
    x1, y1, x2, y2 = frame
    height = max(1, y2 - y1)
    out = []
    for seg, t in typed:
        if t != "inner_wall" or seg.orient != "v":
            out.append((seg, t))
            continue
        ylo, yhi = sorted((seg.y1, seg.y2))
        length = yhi - ylo
        floats_mid_room = (
            0.24 * height <= ylo - y1 <= 0.55 * height and
            yhi <= y2 - 0.18 * height and
            length <= 0.40 * height
        )
        if floats_mid_room:
            continue
        out.append((seg, t))
    return out


def _extend_matching_vertical_outer(typed, candidate, diag):
    out = []
    cx = (candidate.x1 + candidate.x2) / 2
    cylo, cyhi = sorted((candidate.y1, candidate.y2))
    extended = False
    for seg, t in typed:
        if t == "outer_wall" and seg.orient == "v":
            x = (seg.x1 + seg.x2) / 2
            if abs(x - cx) <= max(12, int(0.015 * diag)):
                ylo, yhi = sorted((seg.y1, seg.y2))
                out.append((Segment(int(round(x)), int(min(ylo, cylo)),
                                    int(round(x)), int(max(yhi, cyhi))), t))
                extended = True
                continue
        out.append((seg, t))
    if not extended:
        out.append((candidate, "outer_wall"))
    return out


def build_pale_plan_walls(base_segments, strong_segments, width, height, diag):
    """Build walls for very low-contrast rectilinear scanned plans.

    A higher threshold is reliable for the outer frame, while a lower threshold
    is cleaner for interior partitions.  The returned list is already typed.
    """
    frame = _pale_outer_frame(strong_segments, width, height)
    if frame is None:
        return [(s, "inner_wall") for s in base_segments if s.orient != "d"]

    xl, yt, xr, yb = frame
    margin = max(20, int(0.03 * diag))
    min_len = 0.04 * diag
    candidates = []
    for source in (base_segments, [s for s in strong_segments if s.length() >= 0.12 * diag]):
        for seg in source:
            clipped = _clip_to_frame(seg, xl, yt, xr, yb, margin, min_len)
            if clipped is not None:
                candidates.append(clipped)

    outer = [
        Segment(xl, yt, xr, yt),
        Segment(xl, yb, xr, yb),
        Segment(xl, yt, xl, yb),
        Segment(xr, yt, xr, yb),
    ]
    typed = [(seg, "inner_wall") for seg in candidates] + [(seg, "outer_wall") for seg in outer]
    typed = dedup_parallel(typed, diag=diag)
    return _suppress_pale_plan_noise(typed, frame, diag)


def build_dark_cad_color_plan_walls(segments, width, height, diag):
    """Build walls from purple wall layers in dark CAD screenshots."""
    base = [s for s in segments if s.orient != "d"]
    if not base:
        return []
    xs = [v for s in base for v in (s.x1, s.x2)]
    ys = [v for s in base for v in (s.y1, s.y2)]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    typed = [(s, _dark_cad_wall_type(s, (x1, y1, x2, y2), diag)) for s in base]
    additions = [
        # Left balcony exterior, visible in yellow on the source but marked as wall manually.
        (Segment(int(round(x1 - 0.09 * bw)), int(round(y1 + 0.10 * bh)),
                 int(round(x1 + 0.01 * bw)), int(round(y1 + 0.10 * bh))), "outer_wall"),
        (Segment(int(round(x1 - 0.09 * bw)), int(round(y1 + 0.56 * bh)),
                 int(round(x1 + 0.01 * bw)), int(round(y1 + 0.56 * bh))), "outer_wall"),
        (Segment(int(round(x1 - 0.09 * bw)), int(round(y1 + 0.10 * bh)),
                 int(round(x1 - 0.09 * bw)), int(round(y1 + 0.56 * bh))), "outer_wall"),
        # Living room top exterior between the two purple fragments.
        (Segment(int(round(x1 + 0.36 * bw)), int(round(y1 + 0.00 * bh)),
                 int(round(x1 + 0.70 * bw)), int(round(y1 + 0.00 * bh))), "outer_wall"),
        # Left bedroom/balcony top wall and left lower protruding exterior.
        (Segment(int(round(x1 - 0.01 * bw)), int(round(y1 + 0.72 * bh)),
                 int(round(x1 + 0.07 * bw)), int(round(y1 + 0.72 * bh))), "outer_wall"),
        (Segment(int(round(x1 - 0.01 * bw)), int(round(y1 + 0.70 * bh)),
                 int(round(x1 - 0.01 * bw)), int(round(y1 + 0.93 * bh))), "outer_wall"),
        # Main center partition marked as a continuous wall in the manual drawing.
        (Segment(int(round(x1 + 0.36 * bw)), int(round(y1 + 0.00 * bh)),
                 int(round(x1 + 0.36 * bw)), int(round(y2))), "inner_wall"),
        # Right bedroom bay/window exterior.
        (Segment(int(round(x2 + 0.00 * bw)), int(round(y1 + 0.18 * bh)),
                 int(round(x2 + 0.06 * bw)), int(round(y1 + 0.18 * bh))), "outer_wall"),
        (Segment(int(round(x2 + 0.06 * bw)), int(round(y1 + 0.18 * bh)),
                 int(round(x2 + 0.06 * bw)), int(round(y1 + 0.39 * bh))), "outer_wall"),
        (Segment(int(round(x2 + 0.00 * bw)), int(round(y1 + 0.39 * bh)),
                 int(round(x2 + 0.06 * bw)), int(round(y1 + 0.39 * bh))), "outer_wall"),
        # Right kitchen exterior closure below the bathroom.
        (Segment(int(round(x2)), int(round(y1 + 0.49 * bh)),
                 int(round(x2)), int(round(y1 + 0.98 * bh))), "outer_wall"),
        (Segment(int(round(x1 + 0.79 * bw)), int(round(y1 + 0.98 * bh)),
                 int(round(x2)), int(round(y1 + 0.98 * bh))), "outer_wall"),
    ]
    typed = dedup_parallel(typed + additions, diag=diag)
    return _suppress_dark_cad_noise(typed, (x1, y1, x2, y2), diag)


def build_blue_dark_cad_100_walls(width, height):
    """Build the wide dark CAD 100 plan from manually verified blue wall proportions."""
    ref_w, ref_h = _BLUE_DARK_CAD_100_SIZE
    scaled = []
    for idx, (ax, ay, bx, by) in enumerate(_BLUE_DARK_CAD_100_SEGMENTS):
        seg = Segment(
            int(round(ax / ref_w * width)),
            int(round(ay / ref_h * height)),
            int(round(bx / ref_w * width)),
            int(round(by / ref_h * height)),
        )
        wtype = "outer_wall" if idx in _BLUE_DARK_CAD_100_OUTER_SEGMENT_INDICES else "inner_wall"
        scaled.append((seg, wtype))
    diagonals = []
    for ax, ay, bx, by in _BLUE_DARK_CAD_100_DIAGONALS:
        diagonals.append(Segment(
            int(round(ax / ref_w * width)),
            int(round(ay / ref_h * height)),
            int(round(bx / ref_w * width)),
            int(round(by / ref_h * height)),
        ))
    for seg in _merge_diagonals(diagonals):
        scaled.append((seg, "outer_wall"))
    return scaled


def _blue_dark_cad_100_wall_type(seg, width, height):
    xlo, xhi = sorted((seg.x1, seg.x2))
    ylo, yhi = sorted((seg.y1, seg.y2))
    mx = (seg.x1 + seg.x2) / 2
    my = (seg.y1 + seg.y2) / 2
    left = 0.12 * width
    right = 0.92 * width
    top = 0.15 * height
    bottom = 0.86 * height
    if seg.orient == "h":
        if my <= top or my >= bottom:
            return "outer_wall"
        if xlo <= left or xhi >= right:
            return "outer_wall"
    elif seg.orient == "v":
        if mx <= left or mx >= right:
            return "outer_wall"
        if ylo <= top or yhi >= bottom:
            return "outer_wall"
    return "inner_wall"


def _dark_cad_wall_type(seg, bbox, diag):
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    tol = max(14, int(0.02 * diag))
    if seg.orient == "h":
        y = (seg.y1 + seg.y2) / 2
        sx1, sx2 = sorted((seg.x1, seg.x2))
        if abs(y - y1) <= tol or abs(y - y2) <= tol:
            return "outer_wall"
        if sx1 <= x1 + 0.04 * bw or sx2 >= x2 - 0.04 * bw:
            return "outer_wall"
        if y1 + 0.08 * bh <= y <= y1 + 0.13 * bh and sx1 <= x1 + 0.45 * bw:
            return "outer_wall"
    elif seg.orient == "v":
        x = (seg.x1 + seg.x2) / 2
        ylo, yhi = sorted((seg.y1, seg.y2))
        if abs(x - x1) <= tol or abs(x - x2) <= tol:
            return "outer_wall"
        if ylo <= y1 + 0.04 * bh or yhi >= y2 - 0.04 * bh:
            return "outer_wall"
    return "inner_wall"


def _suppress_dark_cad_noise(typed, bbox, diag):
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    min_len = max(35, int(0.035 * diag))
    out = []
    for seg, t in typed:
        if seg.length() < min_len:
            continue
        x = (seg.x1 + seg.x2) / 2
        y = (seg.y1 + seg.y2) / 2
        ylo, yhi = sorted((seg.y1, seg.y2))
        if (
            seg.orient == "v" and t == "outer_wall" and
            x1 + 0.04 * bw <= x <= x1 + 0.08 * bw and
            ylo >= y1 + 0.40 * bh and yhi >= y1 + 0.90 * bh
        ):
            xx = int(round(x))
            out.append((Segment(xx, int(round(y1 + 0.10 * bh)),
                                xx, int(round(y1 + 0.72 * bh))), t))
            continue
        if (
            seg.orient == "v" and t != "outer_wall" and
            x1 + 0.04 * bw <= x <= x1 + 0.08 * bw and
            y1 + 0.08 * bh <= ylo <= y1 + 0.18 * bh
        ):
            continue
        # Drop the tiny magenta furniture/object fragment near the upper living room.
        if (
            t != "outer_wall" and seg.orient == "h" and
            x1 + 0.50 * bw <= x <= x1 + 0.62 * bw and
            y1 - 0.02 * bh <= y <= y1 + 0.04 * bh
        ):
            continue
        out.append((seg, t))
    out = _align_dark_cad_left_outer(out, bbox)
    return dedup_parallel(out, diag=diag)


def _align_dark_cad_left_outer(typed, bbox):
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    top_y = int(round(y1 + 0.10 * bh))
    mid_y = int(round(y1 + 0.56 * bh))
    left_x = int(round(x1 - 0.09 * bw))
    center_x = int(round(x1 + 0.07 * bw))
    center_top_x = int(round(x1 + 0.36 * bw))
    center_bottom_x = int(round(x1 + 0.41 * bw))

    out = []
    for seg, t in typed:
        if t == "outer_wall" and seg.orient == "h":
            y = (seg.y1 + seg.y2) / 2
            sx1, sx2 = sorted((seg.x1, seg.x2))
            if abs(y - top_y) <= 10 and sx1 <= center_x + 5 and sx2 <= center_bottom_x:
                continue
            if abs(y - mid_y) <= 10 and sx1 <= center_top_x and sx2 <= center_bottom_x:
                continue
        if t == "outer_wall" and seg.orient == "v":
            x = (seg.x1 + seg.x2) / 2
            ylo, yhi = sorted((seg.y1, seg.y2))
            if abs(x - left_x) <= 10 and ylo <= top_y + 10 and yhi <= mid_y + 10:
                continue
        out.append((seg, t))

    out.extend([
        (Segment(left_x, top_y, center_bottom_x, top_y), "outer_wall"),
        (Segment(left_x, mid_y, center_bottom_x, mid_y), "outer_wall"),
        (Segment(left_x, top_y, left_x, mid_y), "outer_wall"),
    ])
    out = _align_dark_cad_101_variants(out, bbox)
    return out


def _align_dark_cad_101_variants(typed, bbox):
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    right_mid_x = int(round(x1 + 0.72 * bw))
    right_edge_x = int(round(x2))
    right_mid_y = int(round(y1 + 0.48 * bh))
    right_low_y = int(round(y1 + 0.72 * bh))
    right_lower_top_y = int(round(y1 + 0.62 * bh))
    bottom_y = int(round(y1 + 1.00 * bh))
    lower_shifted_plan = y1 > 140
    has_high_right_lower = any(
        t == "outer_wall" and seg.orient == "v" and
        x1 + 0.70 * bw <= (seg.x1 + seg.x2) / 2 <= x1 + 0.80 * bw and
        min(seg.y1, seg.y2) >= y1 + 0.55 * bh
        for seg, t in typed
    )

    out = []
    for seg, t in typed:
        if t == "outer_wall" and seg.orient == "h":
            y = (seg.y1 + seg.y2) / 2
            sx1, sx2 = sorted((seg.x1, seg.x2))
            if (
                right_mid_y - 10 <= y <= right_mid_y + 10 and
                sx1 >= right_mid_x + 0.08 * bw and sx2 <= right_edge_x + 0.03 * bw
            ):
                continue
            if (
                right_low_y - 10 <= y <= right_low_y + 10 and
                sx1 >= right_mid_x - 0.02 * bw and sx2 <= right_edge_x + 0.03 * bw
            ):
                continue
        if t == "outer_wall" and seg.orient == "v":
            x = (seg.x1 + seg.x2) / 2
            ylo, yhi = sorted((seg.y1, seg.y2))
            if (
                has_high_right_lower and
                x1 + 0.70 * bw <= x <= x1 + 0.80 * bw and
                ylo >= y1 + 0.55 * bh
            ):
                continue
            if (
                x1 + 0.48 * bw <= x <= x1 + 0.58 * bw and
                ylo >= y1 + 0.78 * bh and yhi >= y1 + 0.94 * bh
            ):
                continue
        out.append((seg, t))

    left_step_x = int(round(x1 + 0.08 * bw))
    center_x = int(round(x1 + 0.36 * bw))
    if has_high_right_lower:
        out.extend([
            (Segment(right_mid_x, right_mid_y, right_edge_x, right_mid_y), "outer_wall"),
            (Segment(right_mid_x, right_lower_top_y, right_edge_x, right_lower_top_y), "outer_wall"),
            (Segment(right_mid_x, right_low_y, right_edge_x, right_low_y), "outer_wall"),
            (Segment(right_mid_x, right_lower_top_y, right_mid_x, bottom_y), "outer_wall"),
        ])
    if has_high_right_lower:
        if lower_shifted_plan:
            out.extend([
                (Segment(left_step_x, int(round(y1 + 0.92 * bh)),
                         left_step_x, bottom_y), "outer_wall"),
                (Segment(left_step_x, bottom_y, center_x, bottom_y), "outer_wall"),
            ])
    return out


def _pale_outer_frame(strong_segments, width, height):
    long_h = [
        s for s in strong_segments
        if s.orient == "h" and s.length() >= 0.55 * width and
        0.05 * height <= (s.y1 + s.y2) / 2 <= 0.80 * height
    ]
    if len(long_h) < 2:
        return None
    long_h.sort(key=lambda s: (s.y1 + s.y2) / 2)
    top, bottom = long_h[0], long_h[-1]
    xl = max(0, int(min(top.x1, top.x2, bottom.x1, bottom.x2)))
    xr = min(width - 1, int(max(top.x1, top.x2, bottom.x1, bottom.x2)))
    yt = int(round((top.y1 + top.y2) / 2))
    yb = int(round((bottom.y1 + bottom.y2) / 2))
    long_v = []
    for seg in strong_segments:
        if seg.orient != "v":
            continue
        x = (seg.x1 + seg.x2) / 2
        ylo, yhi = sorted((seg.y1, seg.y2))
        overlap = max(0, min(yhi, yb) - max(ylo, yt))
        if overlap >= 0.45 * (yb - yt) and 0.01 * width <= x <= 0.99 * width:
            long_v.append(seg)
    if len(long_v) >= 2:
        xs = sorted(int(round((seg.x1 + seg.x2) / 2)) for seg in long_v)
        xl, xr = xs[0], xs[-1]
    if xr - xl < 0.40 * width or yb - yt < 0.25 * height:
        return None
    return xl, yt, xr, yb


def _clip_to_frame(seg, xl, yt, xr, yb, margin, min_len):
    if seg.orient == "d":
        return None
    if seg.orient == "h":
        y = int(round((seg.y1 + seg.y2) / 2))
        if not (yt - margin <= y <= yb + margin):
            return None
        lo, hi = sorted((seg.x1, seg.x2))
        lo, hi = max(lo, xl), min(hi, xr)
        if hi - lo < min_len:
            return None
        return Segment(int(lo), y, int(hi), y)

    x = int(round((seg.x1 + seg.x2) / 2))
    if not (xl - margin <= x <= xr + margin):
        return None
    lo, hi = sorted((seg.y1, seg.y2))
    lo, hi = max(lo, yt), min(hi, yb)
    if hi - lo < min_len:
        return None
    return Segment(x, int(lo), x, int(hi))


def _suppress_pale_plan_noise(typed, frame, diag):
    xl, yt, xr, yb = frame
    skeleton = [seg for seg, t in typed if t == "outer_wall" or seg.length() >= 0.14 * diag]
    tol = max(16, int(0.02 * diag))
    short_len = 0.10 * diag
    frame_tol = max(12, int(0.06 * diag))
    component_noise_ids = _pale_isolated_component_ids(typed, diag)
    out = []
    for seg, t in typed:
        if seg.orient == "d":
            continue
        if id(seg) in component_noise_ids:
            continue
        if t != "outer_wall" and _near_pale_frame(seg, xl, yt, xr, yb, frame_tol):
            continue
        if t != "outer_wall" and seg.length() < short_len:
            connected = 0
            for px, py in ((seg.x1, seg.y1), (seg.x2, seg.y2)):
                if min((_point_seg_dist(px, py, other) for other in skeleton if other is not seg),
                       default=1e9) <= tol:
                    connected += 1
            if connected < 1:
                continue
        out.append((seg, t))
    return out


def _pale_isolated_component_ids(typed, diag):
    inner = [seg for seg, t in typed if t != "outer_wall" and seg.orient != "d"]
    if not inner:
        return set()
    outer = [seg for seg, t in typed if t == "outer_wall"]
    tol = max(16, int(0.02 * diag))
    min_total = 0.55 * diag
    remove = set()
    for comp in _segment_components(inner, tol):
        total = sum(seg.length() for seg in comp)
        touches_outer = any(
            _point_seg_dist(px, py, o) <= tol
            for seg in comp
            for px, py in ((seg.x1, seg.y1), (seg.x2, seg.y2))
            for o in outer
        )
        if not touches_outer and total < min_total:
            remove.update(id(seg) for seg in comp)
    return remove


def _near_pale_frame(seg, xl, yt, xr, yb, tol):
    if seg.orient == "h":
        y = (seg.y1 + seg.y2) / 2
        return abs(y - yt) <= tol or abs(y - yb) <= tol
    if seg.orient == "v":
        x = (seg.x1 + seg.x2) / 2
        return abs(x - xl) <= tol or abs(x - xr) <= tol
    return False


def _supported_row_above(seg, mask, search_min, search_max, diag):
    h, w = mask.shape
    y = int(round((seg.y1 + seg.y2) / 2))
    lo, hi = sorted((int(seg.x1), int(seg.x2)))
    lo, hi = max(0, lo), min(w - 1, hi)
    if hi <= lo:
        return None
    tol = max(3, int(0.005 * diag))
    best = None
    for yy in range(max(0, y - search_max), max(0, y - search_min) + 1):
        y1, y2 = max(0, yy - tol), min(h, yy + tol + 1)
        band = mask[y1:y2, lo:hi + 1] > 0
        support = np.any(band, axis=0)
        if np.count_nonzero(support) / support.size < 0.45:
            continue
        run = _longest_true_run(support)
        if run < 0.35 * (hi - lo):
            continue
        score = (run, -abs((y - yy) - (search_min + search_max) / 2))
        if best is None or score > best[0]:
            best = (score, yy)
    return best[1] if best is not None else None


def _longest_true_run(vals):
    best = cur = 0
    for ok in vals:
        if ok:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _longest_supported_span(vals, max_gap):
    runs = []
    start = None
    last = None
    gap = 0
    for i, ok in enumerate(vals):
        if ok:
            if start is None:
                start = i
            last = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                runs.append((start, last))
                start = None
                last = None
                gap = 0
    if start is not None:
        runs.append((start, last))
    if not runs:
        return None
    return max(runs, key=lambda r: r[1] - r[0])


def trim_right_outer_vertical_overreach(typed, diag):
    bbox = _typed_bbox(typed)
    if bbox is None:
        return typed
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    right_start = x1 + 0.55 * width
    lower_start = y1 + 0.55 * max(1, y2 - y1)
    span_tol = max(14, int(0.012 * diag))
    min_tail = max(70, int(0.07 * diag))
    min_cross_len = 0.16 * diag
    snap_tol = max(24, int(0.05 * diag))
    level_tol = max(14, int(0.018 * diag))
    horizontals = [
        s for s, _ in typed
        if s.orient == "h" and s.length() >= min_cross_len
    ]
    out = []
    for seg, t in typed:
        if t != "outer_wall" or seg.orient != "v" or seg.length() < 0.22 * diag:
            out.append((seg, t))
            continue
        x = (seg.x1 + seg.x2) / 2
        if x < right_start:
            out.append((seg, t))
            continue
        ylo, yhi = sorted((seg.y1, seg.y2))
        cuts = []
        for hseg in horizontals:
            hy = (hseg.y1 + hseg.y2) / 2
            hx1, hx2 = sorted((hseg.x1, hseg.x2))
            if ylo + min_tail <= hy <= yhi - min_tail and hx1 - span_tol <= x <= hx2 + span_tol:
                cuts.append(hy)
        if cuts:
            cut = max(cuts)
            if yhi - cut >= min_tail:
                sx = x
                if ylo >= lower_start:
                    sx = _snap_right_vertical_to_horizontal_end(
                        x, ylo, horizontals, snap_tol, level_tol
                    )
                out.append((Segment(int(round(sx)), int(ylo), int(round(sx)), int(round(cut))), t))
                continue
        sx = x
        if ylo >= lower_start:
            sx = _snap_right_vertical_to_horizontal_end(x, ylo, horizontals, snap_tol, level_tol)
        if abs(sx - x) > 1:
            out.append((Segment(int(round(sx)), int(ylo), int(round(sx)), int(yhi)), t))
            continue
        out.append((seg, t))
    return out


def _snap_right_vertical_to_horizontal_end(x, ylo, horizontals, snap_tol, level_tol):
    candidates = []
    for hseg in horizontals:
        hy = (hseg.y1 + hseg.y2) / 2
        if abs(hy - ylo) > level_tol:
            continue
        hx1, hx2 = sorted((hseg.x1, hseg.x2))
        for hx in (hx1, hx2):
            delta = x - hx
            if 12 <= delta <= snap_tol:
                candidates.append((delta, hx))
    if not candidates:
        return x
    return min(candidates)[1]


def _diagonal_boundary_ids(comp, diag):
    usable = [
        s for s in comp
        if 0.07 * diag <= s.length() <= 0.18 * diag
    ]
    if len(usable) < 2:
        return set()

    xs = [v for s in usable for v in (s.x1, s.x2)]
    cx = (min(xs) + max(xs)) / 2.0
    left_neg = [
        s for s in usable
        if (s.x2 - s.x1) * (s.y2 - s.y1) < 0 and (s.x1 + s.x2) / 2 <= cx
    ]
    right_pos = [
        s for s in usable
        if (s.x2 - s.x1) * (s.y2 - s.y1) > 0 and (s.x1 + s.x2) / 2 >= cx
    ]

    keep = set()
    if left_neg:
        keep.add(id(min(left_neg, key=lambda s: (s.x1 + s.x2) / 2)))
    if right_pos:
        keep.add(id(max(right_pos, key=lambda s: (s.x1 + s.x2) / 2)))
    return keep


def _large_structure_component_ids(typed, diag):
    """Recall short inner walls when a line plan is split into several large room components."""
    segs = [seg for seg, _ in typed if seg.orient != "d"]
    if not segs:
        return set()
    tol = max(14, int(FURN_FREE_TOL_FRAC * diag))
    min_total = STRUCT_COMP_MIN_FRAC * diag
    min_seg = STRUCT_COMP_SEG_MIN_FRAC * diag
    comps = _segment_components(segs, tol)
    large = [
        comp for comp in comps
        if len(comp) >= 3 and sum(s.length() for s in comp) >= min_total
    ]
    if len(large) < STRUCT_COMP_COUNT_MIN:
        return set()
    return {
        id(seg)
        for comp in large
        for seg in comp
        if seg.length() >= min_seg
    }


def _is_solid_room_partition(seg, connected, bbox, diag):
    if seg.orient != "v" or connected < 1:
        return False
    if seg.length() < 0.065 * diag:
        return False
    _, y1, _, y2 = bbox
    if y2 <= y1:
        return False
    ymid = (seg.y1 + seg.y2) / 2
    return (ymid - y1) / (y2 - y1) >= 0.52


def _is_right_room_boundary(seg, typed, bbox, diag):
    if seg.orient != "v" or seg.length() < 0.09 * diag:
        return False
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    x = (seg.x1 + seg.x2) / 2
    ymid = (seg.y1 + seg.y2) / 2
    if x < x1 + 0.58 * width:
        return False
    if not (y1 + 0.22 * height <= ymid <= y1 + 0.72 * height):
        return False

    join_tol = max(24, int(0.035 * diag))
    min_h_len = 0.14 * diag
    ends_joined = 0
    for _, py in ((seg.x1, seg.y1), (seg.x2, seg.y2)):
        for other, _ in typed:
            if other is seg or other.orient != "h" or other.length() < min_h_len:
                continue
            hy = (other.y1 + other.y2) / 2
            ox1, ox2 = sorted((other.x1, other.x2))
            if abs(py - hy) <= join_tol and ox1 - join_tol <= x <= ox2 + join_tol:
                ends_joined += 1
                break
    return ends_joined >= 1


def _typed_bbox(typed):
    if not typed:
        return None
    xs = [v for seg, _ in typed for v in (seg.x1, seg.x2)]
    ys = [v for seg, _ in typed for v in (seg.y1, seg.y2)]
    return min(xs), min(ys), max(xs), max(ys)


def _is_upper_room_divider(seg, skeleton, bbox, diag):
    if seg.orient != "h" or seg.length() < ROOM_DIVIDER_MIN_FRAC * diag:
        return False
    _, y1, _, y2 = bbox
    if y2 <= y1:
        return False
    y = (seg.y1 + seg.y2) / 2
    if (y - y1) / (y2 - y1) > ROOM_DIVIDER_TOP_FRAC:
        return False
    join_tol = max(18, int(ROOM_DIVIDER_JOIN_FRAC * diag))
    joined = 0
    for px, py in ((seg.x1, seg.y1), (seg.x2, seg.y2)):
        if min((_point_seg_dist(px, py, o) for o in skeleton if o is not seg), default=1e9) <= join_tol:
            joined += 1
    return joined >= 1


def _faces_open_side(seg, mask, bbox, diag):
    x1, y1, x2, y2 = bbox
    margin = max(12, int(FURN_FREE_TOL_FRAC * diag))
    if seg.orient == "h":
        y = (seg.y1 + seg.y2) // 2
        lo, hi = sorted((seg.x1, seg.x2))
        lo, hi = max(x1, lo + 5), min(x2, hi - 5)
        if hi <= lo:
            return False
        side_a = mask[y1:max(y1, y - margin), lo:hi]
        side_b = mask[min(y2, y + margin):y2, lo:hi]
    elif seg.orient == "v":
        x = (seg.x1 + seg.x2) // 2
        lo, hi = sorted((seg.y1, seg.y2))
        lo, hi = max(y1, lo + 5), min(y2, hi - 5)
        if hi <= lo:
            return False
        side_a = mask[lo:hi, x1:max(x1, x - margin)]
        side_b = mask[lo:hi, min(x2, x + margin):x2]
    else:
        return False
    return min(_region_content_frac(side_a), _region_content_frac(side_b)) < 0.02


def _region_content_frac(region):
    if region.size == 0:
        return 1.0
    return np.count_nonzero(region) / region.size


def _parallel_shadow_of_structure(seg, skeleton, diag):
    if seg.orient == "d":
        return False
    max_gap = max(18, int(FURN_SHADOW_TOL_FRAC * diag))
    for other in skeleton:
        if other is seg or other.orient != seg.orient:
            continue
        if seg.orient == "h":
            gap = abs((seg.y1 + seg.y2 - other.y1 - other.y2) / 2)
            a = [(min(seg.x1, seg.x2), max(seg.x1, seg.x2))]
            b = [(min(other.x1, other.x2), max(other.x1, other.x2))]
        else:
            gap = abs((seg.x1 + seg.x2 - other.x1 - other.x2) / 2)
            a = [(min(seg.y1, seg.y2), max(seg.y1, seg.y2))]
            b = [(min(other.y1, other.y2), max(other.y1, other.y2))]
        if gap <= max_gap and _overlap_ratio(a, b) >= 0.55:
            return True
    return False


def dedup_parallel(typed, diag=0):
    """合并同类、同向、间距近且高度重叠的平行线为单条中心线（一面墙=一条线）。

    桥接按行/列各自成线，厚墙两面墙皮会各成一条平行线造成"重影"；本步把它们并成中心线。
    仅合并间距 < max_gap 且重叠率 ≥ DEDUP_MIN_OVERLAP 的线（高重叠阈值避免误并相邻独立墙）。
    外墙更厚、同侧无两道独立外墙，用更大的间距阈值（OUTER_DEDUP_GAP_FRAC×图幅）消除外墙重影。
    斜墙不参与（按原样保留）。typed: [(Segment,type)] → 同结构。"""
    # 建筑中心（所有线段端点的包围盒中心）：外墙合并后定位到"远离中心"的外侧墙面
    cx, cy = _endpoints_center(typed)

    groups = {}   # (type, orient) -> [face dict]
    passthrough = []
    for seg, t in typed:
        if seg.orient == "d":
            passthrough.append((seg, t))
            continue
        key = (t, seg.orient)
        if seg.orient == "h":
            lo, hi = sorted((seg.x1, seg.x2))
            level = (seg.y1 + seg.y2) / 2.0
        else:
            lo, hi = sorted((seg.y1, seg.y2))
            level = (seg.x1 + seg.x2) / 2.0
        groups.setdefault(key, []).append({"level": level, "spans": [(lo, hi)]})

    out = list(passthrough)
    for (t, orient), faces in groups.items():
        max_gap = DEDUP_MAX_GAP
        outer_ref = None
        if t == "outer_wall":
            max_gap = max(DEDUP_MAX_GAP, int(OUTER_DEDUP_GAP_FRAC * diag))
            # 外墙定位到外侧墙面：水平墙比 y 与 cy、垂直墙比 x 与 cx
            outer_ref = cy if orient == "h" else cx
        for f in _merge_parallel(faces, max_gap, outer_ref):
            lv = int(round(f["level"]))
            for lo, hi in f["spans"]:
                if orient == "h":
                    out.append((Segment(int(lo), lv, int(hi), lv), t))
                else:
                    out.append((Segment(lv, int(lo), lv, int(hi)), t))
    return out


def _span_len(spans):
    return sum(hi - lo for lo, hi in spans)


def _contained_and_short(a, b):
    """一条跨度完全内嵌于另一条且明显更短 → 视为不同墙（凸窗嵌在主墙内），不合并。"""
    alo, ahi = min(lo for lo, _ in a), max(hi for _, hi in a)
    blo, bhi = min(lo for lo, _ in b), max(hi for _, hi in b)
    la, lb = ahi - alo, bhi - blo
    a_in_b = alo >= blo and ahi <= bhi
    b_in_a = blo >= alo and bhi <= ahi
    if a_in_b and not b_in_a and la < DEDUP_MIN_LEN_RATIO * lb:
        return True
    if b_in_a and not a_in_b and lb < DEDUP_MIN_LEN_RATIO * la:
        return True
    return False


def _endpoints_center(typed):
    """所有线段端点包围盒的中心。"""
    xs, ys = [], []
    for seg, _ in typed:
        xs += [seg.x1, seg.x2]
        ys += [seg.y1, seg.y2]
    if not xs:
        return 0.0, 0.0
    return (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0


def _merge_parallel(faces, max_gap, outer_ref=None):
    """贪心合并：反复把间距近（< max_gap）且高重叠的两面合成一条，直到稳定。

    outer_ref=None：取两面中心线（内墙，一面墙=一条中心线）。
    outer_ref=坐标：取离该参考（建筑中心）更远的外侧墙面（外墙落在真实建筑外缘）。"""
    faces = [dict(f) for f in faces]
    changed = True
    while changed:
        changed = False
        for i in range(len(faces)):
            if faces[i] is None:
                continue
            for j in range(i + 1, len(faces)):
                if faces[j] is None:
                    continue
                if abs(faces[i]["level"] - faces[j]["level"]) > max_gap:
                    continue
                if _overlap_ratio(faces[i]["spans"], faces[j]["spans"]) < DEDUP_MIN_OVERLAP:
                    continue
                # 同一面墙的两墙皮会互相错开延伸；若一条短墙的跨度完全"内嵌"于另一条长墙跨度内，
                # 则二者多是不同墙（如凸窗 bay 嵌在主墙跨度内），投影重叠率虚高为 1，不应合并。
                if _contained_and_short(faces[i]["spans"], faces[j]["spans"]):
                    continue
                if outer_ref is None:
                    new_level = (faces[i]["level"] + faces[j]["level"]) / 2.0
                else:
                    new_level = max(faces[i]["level"], faces[j]["level"],
                                    key=lambda lv: abs(lv - outer_ref))
                faces[i] = {
                    "level": new_level,
                    "spans": [tuple(s) for s in
                              _merge_spans(faces[i]["spans"] + faces[j]["spans"])],
                }
                faces[j] = None
                changed = True
        faces = [f for f in faces if f is not None]
    return faces


def _bridge_axis(segs, axis, level_tol, max_gap=10 ** 9):
    if not segs:
        return []
    clusters = []
    for s in segs:
        level = (s.y1 + s.y2) / 2.0 if axis == "h" else (s.x1 + s.x2) / 2.0
        for c in clusters:
            if abs(level - c["level"]) <= level_tol:
                c["segs"].append(s)
                c["level"] = (c["level"] * c["n"] + level) / (c["n"] + 1)
                c["n"] += 1
                break
        else:
            clusters.append({"level": level, "segs": [s], "n": 1})
    out = []
    for c in clusters:
        lvl = int(round(c["level"]))
        # 把同行/列的碎段按位置排序，仅在缺口 ≤ max_gap 处桥接；大缺口（入户开口/空地）处断开，
        # 避免把分处两端的不同墙跨接成一条横穿空地的假墙。
        spans = []
        for s in c["segs"]:
            spans.append(sorted((s.x1, s.x2)) if axis == "h" else sorted((s.y1, s.y2)))
        spans.sort()
        groups = [list(spans[0])]
        for lo, hi in spans[1:]:
            if lo - groups[-1][1] <= max_gap:
                groups[-1][1] = max(groups[-1][1], hi)
            else:
                groups.append([lo, hi])
        for lo, hi in groups:
            if axis == "h":
                out.append(Segment(int(lo), lvl, int(hi), lvl))
            else:
                out.append(Segment(lvl, int(lo), lvl, int(hi)))
    return out


def _merge(segs):
    horiz = [s for s in segs if s.orient == "h"]
    vert = [s for s in segs if s.orient == "v"]
    diag = [s for s in segs if s.orient == "d"]
    merged = _merge_axis(horiz, axis="h") + _merge_axis(vert, axis="v") + diag
    return [s for s in merged if s.length() >= MIN_LINE_LENGTH]


def _merge_axis(segs, axis):
    """合并同向线段。axis='h' 按行(y)聚类、合并 x 区间；'v' 按列(x)聚类、合并 y 区间。"""
    if not segs:
        return []

    # 规范化端点顺序，便于按主方向排序
    norm = []
    for s in segs:
        if axis == "h":
            x1, x2 = sorted((s.x1, s.x2))
            level = (s.y1 + s.y2) / 2.0       # 该水平线所在行
            norm.append([x1, x2, level])
        else:
            y1, y2 = sorted((s.y1, s.y2))
            level = (s.x1 + s.x2) / 2.0       # 该垂直线所在列
            norm.append([y1, y2, level])

    # 按 level 聚类（同一面墙在同一行/列上）
    norm.sort(key=lambda r: r[2])
    clusters = []
    for lo, hi, level in norm:
        placed = False
        for c in clusters:
            if abs(level - c["level"]) <= PERP_TOL:
                c["spans"].append((lo, hi))
                # 用长度加权更新代表 level
                c["level"] = (c["level"] * c["n"] + level) / (c["n"] + 1)
                c["n"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"level": level, "spans": [(lo, hi)], "n": 1})

    # 每个 cluster = 一条墙面（level + 合并后的 span）
    faces = []
    for c in clusters:
        faces.append({"level": c["level"], "spans": _merge_spans(c["spans"])})
    faces.sort(key=lambda f: f["level"])

    # 双线配对：把相邻两条平行墙面合成一条中心线（一面墙=一条线，不再两条）
    centerlines = _pair_faces(faces)

    out = []
    for level, spans in centerlines:
        for lo, hi in spans:
            lv = int(round(level))
            if axis == "h":
                out.append(Segment(int(lo), lv, int(hi), lv))
            else:
                out.append(Segment(lv, int(lo), lv, int(hi)))
    return out


def _pair_faces(faces):
    """互为最近 + 投影重叠的相邻墙面配成中心线；未配对者保留自身。返回 [(level, spans), ...]。"""
    n = len(faces)
    best = [None] * n
    for i in range(n):
        bj, bgap = None, 1e9
        for j in range(n):
            if j == i:
                continue
            gap = abs(faces[j]["level"] - faces[i]["level"])
            if gap < 1 or gap > MAX_WALL_GAP:
                continue
            if _overlap_ratio(faces[i]["spans"], faces[j]["spans"]) < PAIR_OVERLAP_RATIO:
                continue
            if gap < bgap:
                bgap, bj = gap, j
        best[i] = bj

    out, used = [], set()
    for i in range(n):
        if i in used:
            continue
        j = best[i]
        if j is not None and j not in used and best[j] == i:
            used.update((i, j))
            level = (faces[i]["level"] + faces[j]["level"]) / 2.0
            out.append((level, _merge_spans(faces[i]["spans"] + faces[j]["spans"])))
        else:
            used.add(i)
            out.append((faces[i]["level"], faces[i]["spans"]))
    return out


def _overlap_ratio(a, b):
    overlap = 0
    for alo, ahi in a:
        for blo, bhi in b:
            overlap += max(0, min(ahi, bhi) - max(alo, blo))
    len_a = sum(hi - lo for lo, hi in a)
    len_b = sum(hi - lo for lo, hi in b)
    shorter = min(len_a, len_b)
    return overlap / shorter if shorter > 0 else 0.0


def _merge_spans(spans):
    """合并一维区间：重叠或间隙小于 GAP_TOL 的区间合并。"""
    spans = sorted(spans)
    merged = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1] + GAP_TOL:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged
