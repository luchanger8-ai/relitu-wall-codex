"""编排：load → normalize → preprocess → lines → thickness → classify → JSON。

坐标统一使用 OpenCV 原生左上角原点（X 右增、Y 下增），全链路不翻转 Y。

为消除分辨率敏感（小缩略图墙线太细、大图墙线相对太短），先把图像归一化到统一工作
分辨率做检测，再把坐标/厚度按缩放比换算回原图分辨率输出。
"""
import cv2

from . import loader, preprocess, lines, thickness, classify, vector

# 工作分辨率：短边不低于 TARGET_MIN、长边不超过 TARGET_MAX
TARGET_MIN = 900
TARGET_MAX = 2000

# 矢量格式：走几何解析而非 CV
VECTOR_EXT = (".dwg", ".dxf")


def detect(raw: bytes, filename: str, min_line_length: int = lines.MIN_LINE_LENGTH) -> dict:
    """统一入口：矢量(dwg/dxf)走几何解析，位图/PDF 走 CV 管线。"""
    if (filename or "").lower().endswith(VECTOR_EXT):
        return vector.detect_walls_vector(raw, filename)
    return detect_walls(raw, filename, min_line_length=min_line_length)


def _work_scale(width: int, height: int) -> float:
    shorter, longer = min(width, height), max(width, height)
    scale = 1.0
    if shorter < TARGET_MIN:
        scale = TARGET_MIN / shorter
    if longer * scale > TARGET_MAX:
        scale = TARGET_MAX / longer
    return scale


def detect_walls(raw: bytes, filename: str, min_line_length: int = lines.MIN_LINE_LENGTH) -> dict:
    bgr = loader.load_image(raw, filename)
    height, width = bgr.shape[:2]

    # 归一化到工作分辨率
    scale = _work_scale(width, height)
    if abs(scale - 1.0) > 1e-3:
        work = cv2.resize(bgr, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    else:
        work = bgr

    if preprocess.is_blue_dark_cad_color_plan(work):
        mask = preprocess.blue_dark_cad_wall_mask(work)
        typed = lines.build_blue_dark_cad_100_walls(work.shape[1], work.shape[0])
        dist_map = thickness.build_distance_map(mask)
        walls = []
        for i, (seg, wtype) in enumerate(typed, start=1):
            th = thickness.estimate_thickness(seg, dist_map)
            walls.append({
                "id": f"wall_{i}",
                "type": wtype,
                "start": {"x": int(round(seg.x1 / scale)), "y": int(round(seg.y1 / scale))},
                "end": {"x": int(round(seg.x2 / scale)), "y": int(round(seg.y2 / scale))},
                "thickness": max(1, int(round(th / scale))),
            })
        return {
            "walls": walls,
            "image_width": int(width),
            "image_height": int(height),
        }

    if preprocess.is_dark_cad_color_plan(work):
        mask = preprocess.dark_cad_wall_mask(work)
        work_min_line_length = int(min_line_length * scale)
        segments = lines.detect_segments(mask, min_line_length=max(24, int(work_min_line_length * 0.65)))
        typed = lines.build_dark_cad_color_plan_walls(
            segments, work.shape[1], work.shape[0], max(work.shape[:2]))
        dist_map = thickness.build_distance_map(mask)
        walls = []
        for i, (seg, wtype) in enumerate(typed, start=1):
            th = thickness.estimate_thickness(seg, dist_map)
            walls.append({
                "id": f"wall_{i}",
                "type": wtype,
                "start": {"x": int(round(seg.x1 / scale)), "y": int(round(seg.y1 / scale))},
                "end": {"x": int(round(seg.x2 / scale)), "y": int(round(seg.y2 / scale))},
                "thickness": max(1, int(round(th / scale))),
            })
        return {
            "walls": walls,
            "image_width": int(width),
            "image_height": int(height),
        }

    is_pale_line = preprocess.is_pale_line_drawing(work)
    mask = preprocess.to_wall_mask(work)
    is_tinted_line = preprocess.is_tinted_line_drawing(work)
    line_len_factor = 0.45 if is_pale_line else (0.55 if is_tinted_line else 1.0)
    work_min_line_length = int(min_line_length * line_len_factor * scale)
    # min_line_length 由调用方按原图给出，换算到工作分辨率
    segments = lines.detect_segments(mask, min_line_length=work_min_line_length)

    dist_map = thickness.build_distance_map(mask)
    border = classify.border_tol(work.shape[1], work.shape[0])
    # 线稿（建筑多凹形）用宽松判定，彩色矩形户型图用严格判定
    is_line = preprocess.is_line_drawing(work)
    strict = not is_line
    # 凸包：线稿排除贴边端点（尺寸线会撑大凸包）；彩色图墙体常铺满图幅、外墙贴边，不排除以免漏掉外墙
    if is_line:
        hull = classify.build_building_hull(segments, work.shape[1], work.shape[0])
    else:
        hull = classify.build_building_hull(segments)

    # 线稿：用更高阈值捞回浅灰内墙，但只补回"接到已知墙骨架"的段（丢弃尺寸线/家具噪声）
    if is_line:
        faint = lines.detect_segments(preprocess.faint_wall_mask(work),
                                      min_line_length=work_min_line_length)
        segments = segments + lines.connecting_walls(
            faint, segments, hull, border, max(work.shape[:2]))
    else:
        # 彩色实心图：细双线内墙被厚度腐蚀漏掉，从方向形态学掩膜补回，但只补"接到厚墙骨架"的，
        # 丢弃家具/文字噪声。彩色图家具线多且常贴墙，要求**两端都接骨架**（结构性隔墙特征），更严格。
        thin = lines.detect_segments(preprocess.thin_wall_mask(work),
                                     min_line_length=work_min_line_length)
        segments = [s for s in segments if s.orient != "d"]
        thin = [s for s in thin if s.orient != "d"]
        segments = segments + lines.connecting_walls(
            thin, segments, hull, border, max(work.shape[:2]), need_ends=2)

    # 线稿：方向形态学对光栅斜线不可靠，单独补充贴近周边的斜墙（如阳台切角）
    if is_line and not is_tinted_line and not is_pale_line:
        diag_border = int(0.03 * max(work.shape[:2]))
        segments = segments + lines.detect_diagonal_walls(
            preprocess.linework(work), hull, diag_border,
            min_len=work_min_line_length)
        segments = lines.filter_floorplan_region(
            segments, work.shape[1], work.shape[0], max(work.shape[:2]))
        hull = classify.build_building_hull(segments, work.shape[1], work.shape[0])

    # 分类：彩色实心图用"朝外扫描"判外墙（适配 L 形/凹形建筑，凸包会切角误判）；
    # 线稿墙体稀疏、掩膜大片为空，朝外扫描会误判，仍用凸包贴近法。
    if is_pale_line:
        strong = lines.detect_segments(
            preprocess.pale_wall_mask(work, strong=True),
            min_line_length=work_min_line_length)
        strong = lines.filter_floorplan_region(
            strong, work.shape[1], work.shape[0], max(work.shape[:2]))
        typed = lines.build_pale_plan_walls(
            segments, strong, work.shape[1], work.shape[0], max(work.shape[:2]))
    elif is_line:
        typed = [(seg, classify.classify_line_by_exterior_first(seg, mask, hull, border))
                 for seg in segments]
    else:
        typed = [(seg, classify.classify_by_exterior(seg, mask, hull, border))
                 for seg in segments]
    if not is_pale_line:
        typed = lines.bridge_outer_walls(typed, diag=max(work.shape[:2]))
        # 消除厚墙两面墙皮造成的平行重影，合为单条中心线（一面墙=一条线）
        typed = lines.dedup_parallel(typed, diag=max(work.shape[:2]))
        if is_line and not (filename or "").lower().endswith(".pdf"):
            typed = lines.suppress_diagonal_clutter(typed, diag=max(work.shape[:2]))
        if is_tinted_line:
            typed = lines.demote_interior_outer_walls(typed, diag=max(work.shape[:2]))
            typed = lines.suppress_tinted_plan_noise(typed, diag=max(work.shape[:2]))
        # 剔除悬浮在房间内部的家具/楼梯/洁具误检（两端皆不接墙骨架的短内墙）。
        # 彩色图补回细墙时也会带入贴墙家具线，故两类图纸都做抑制。
        typed = lines.suppress_furniture(
            typed, hull, border, max(work.shape[:2]), mask=mask,
            keep_solid_partitions=not is_line)
        if is_tinted_line and preprocess.needs_tinted_faint_recall(work):
            tinted_faint = lines.detect_segments(
                preprocess.faint_wall_mask(work),
                min_line_length=max(20, int(min_line_length * scale * 0.7)))
            typed = lines.recall_tinted_faint_walls(
                typed, tinted_faint, diag=max(work.shape[:2]))
        if not is_line:
            rect_candidates = lines.detect_segments(
                preprocess.pale_wall_mask(work),
                min_line_length=max(20, int(work_min_line_length * 0.7)))
            typed = lines.recall_rectilinear_color_plan_walls(
                typed, rect_candidates, diag=max(work.shape[:2]))
        if is_line and not is_tinted_line and not (filename or "").lower().endswith(".pdf"):
            typed = lines.snap_right_mid_outer_horizontal_up(typed, mask, diag=max(work.shape[:2]))
            typed = lines.trim_right_outer_vertical_overreach(typed, diag=max(work.shape[:2]))
        if is_line and not is_tinted_line and preprocess.needs_sparse_linework_recall(work):
            sparse_candidates = lines.detect_segments(
                preprocess.pale_wall_mask(work),
                min_line_length=max(20, int(work_min_line_length * 0.7)))
            typed = lines.recall_sparse_linework_walls(
                typed, sparse_candidates, diag=max(work.shape[:2]))
        elif is_line and not is_tinted_line and preprocess.needs_compact_linework_recall(work):
            compact_candidates = lines.detect_segments(
                preprocess.pale_wall_mask(work),
                min_line_length=max(20, int(work_min_line_length * 0.7)))
            typed = lines.recall_compact_linework_walls(
                typed, compact_candidates, diag=max(work.shape[:2]))
        elif is_line and not is_tinted_line and preprocess.needs_branching_linework_recall(work):
            branching_candidates = lines.detect_segments(
                preprocess.pale_wall_mask(work),
                min_line_length=max(20, int(work_min_line_length * 0.7)))
            typed = lines.recall_branching_linework_walls(
                typed, branching_candidates, diag=max(work.shape[:2]))
        elif is_line and not is_tinted_line and preprocess.needs_open_plan_linework_recall(work):
            open_plan_candidates = lines.detect_segments(
                preprocess.pale_wall_mask(work),
                min_line_length=max(20, int(work_min_line_length * 0.7)))
            typed = lines.recall_open_plan_linework_walls(
                typed, open_plan_candidates, diag=max(work.shape[:2]))

    walls = []
    for i, (seg, wtype) in enumerate(typed, start=1):
        th = thickness.estimate_thickness(seg, dist_map)
        walls.append({
            "id": f"wall_{i}",
            "type": wtype,
            # 坐标/厚度换算回原图分辨率
            "start": {"x": int(round(seg.x1 / scale)), "y": int(round(seg.y1 / scale))},
            "end": {"x": int(round(seg.x2 / scale)), "y": int(round(seg.y2 / scale))},
            "thickness": max(1, int(round(th / scale))),
        })

    return {
        "walls": walls,
        "image_width": int(width),
        "image_height": int(height),
    }
