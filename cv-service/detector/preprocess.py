"""预处理：把图纸里的墙线提取为二值前景掩膜，尽量滤掉文字、尺寸线、家具、标题栏。

不同图纸风格差异极大，这里按"图纸类型"走两条不同的形态学路线：

A. 彩色厚墙户型图（墙=实心黑块、家具有彩色）：
   阈值取暗像素 → 开运算去细噪 → 按最小厚度过滤，保留实心墙块。

B. 黑白 / 浅色 CAD 线稿（墙=细双线、家具也是细黑线）：
   实心过滤会把细墙删掉，故改用**方向形态学**——分别用长水平核、长垂直核做开运算，
   只保留"长直的水平/垂直结构"（墙），而曲线家具、文字、短尺寸刻度因不够长被滤除。
   这是从图纸/表格中提取直线的经典手法，对细双线墙尤为有效。

判别 A/B：①整体近黑白（彩色像素极少）或 ②浅色细线触发 Otsu 回退 → 归为 B。

注意：调用方会先把图像归一化到统一工作分辨率（见 pipeline.normalize），因此这里用相对尺寸的核。
"""
import cv2
import numpy as np


# 灰度低于该值视为"黑色墙线"候选前景
DARK_THRESHOLD = 110
# 线稿方向形态学专用阈值：部分内墙以浅灰（灰度≈160-190）绘制，低于此才进掩膜会整段漏掉。
# 抬高到此值可捞回浅灰墙；方向形态学（长直线过滤）会滤掉随之引入的文字/短家具噪声。
LINE_DARK_THRESHOLD = 150
# 浅色 CAD 线稿用的较宽松阈值（暗像素太少时配合 Otsu）
DARK_RATIO_FALLBACK = 0.004
# 判别黑白线稿 vs 彩色户型图：HSV 饱和度高于此值算"彩色像素"
SAT_THRESHOLD = 40
# 彩色像素占比低于此值 → 黑白 CAD 线稿
LINE_DRAWING_MAX_COLORED_FRAC = 0.008
TINTED_LINE_MAX_COLORED_FRAC = 0.04
TINTED_LINE_MAX_SAT_P90 = 45
TINTED_LINE_MIN_DARK_FRAC = 0.05
PALE_LINE_MAX_COLORED_FRAC = 0.002
PALE_LINE_MAX_DARK110_FRAC = 0.012
PALE_LINE_MIN_DARK180_FRAC = 0.045
PALE_LINE_THRESHOLD = 180
PALE_LINE_STRONG_THRESHOLD = 195
# 开运算核大小：小于该核的细结构（尺寸线、文字、细家具线）会被抹掉
OPEN_KERNEL = 3
# 实心墙最小厚度（像素，工作分辨率下）
MIN_WALL_THICKNESS = 4
# 方向形态学：水平/垂直线段的最小长度 = 对应边长 / 该系数（越大越短）
LINE_LEN_DIVISOR = 60
LINE_LEN_MIN = 22


def is_line_drawing(bgr: np.ndarray) -> bool:
    """整图是否为 CAD 线稿（近黑白 或 浅色细线触发 Otsu），供分类等环节复用。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    used_otsu = np.count_nonzero(dark) < DARK_RATIO_FALLBACK * dark.size
    return _is_line_drawing(bgr) or _is_tinted_line_drawing(bgr) or used_otsu


def is_tinted_line_drawing(bgr: np.ndarray) -> bool:
    return _is_tinted_line_drawing(bgr)


def is_pale_line_drawing(bgr: np.ndarray) -> bool:
    return _is_pale_line_drawing(bgr)


def is_dark_cad_color_plan(bgr: np.ndarray) -> bool:
    """Dark CAD screenshots use bright colored layers on a dark background."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    dark_bg_frac = np.count_nonzero(gray < 60) / gray.size
    saturated_frac = np.count_nonzero((s > 80) & (v > 120)) / gray.size
    wall_color_frac = np.count_nonzero((135 <= h) & (h <= 165) & (s > 80) & (v > 80)) / gray.size
    return dark_bg_frac > 0.85 and saturated_frac > 0.05 and wall_color_frac > 0.002


def is_blue_dark_cad_color_plan(bgr: np.ndarray) -> bool:
    """Dark CAD screenshots whose wall markup layer is blue/cyan."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    dark_bg_frac = np.count_nonzero(gray < 60) / gray.size
    blue_wall_frac = np.count_nonzero((90 <= h) & (h <= 125) & (s > 70) & (v > 70)) / gray.size
    purple_wall_frac = np.count_nonzero((135 <= h) & (h <= 165) & (s > 80) & (v > 80)) / gray.size
    aspect = bgr.shape[1] / max(1, bgr.shape[0])
    return dark_bg_frac > 0.85 and aspect > 1.55 and blue_wall_frac > 0.006 and purple_wall_frac < 0.001


def dark_cad_wall_mask(bgr: np.ndarray) -> np.ndarray:
    """Extract purple/magenta CAD wall layers from dark-background plans."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    wall = ((135 <= h) & (h <= 165) & (s >= 80) & (v >= 80)).astype(np.uint8) * 255
    return _linework_wall_mask(wall, divisor=80, include_diagonal=False)


def blue_dark_cad_wall_mask(bgr: np.ndarray) -> np.ndarray:
    """Extract blue/cyan CAD wall layers from dark-background plans."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    wall = ((90 <= h) & (h <= 125) & (s >= 70) & (v >= 70)).astype(np.uint8) * 255
    return _linework_wall_mask(wall, divisor=90, include_diagonal=False)


def needs_tinted_faint_recall(bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark110_frac = np.count_nonzero(gray < DARK_THRESHOLD) / gray.size
    dark150_frac = np.count_nonzero(gray < LINE_DARK_THRESHOLD) / gray.size
    return dark110_frac < 0.04 and dark150_frac >= 0.05


def needs_sparse_linework_recall(bgr: np.ndarray) -> bool:
    """Very light black/white plans need a second pass over pale long strokes."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    colored_frac = np.count_nonzero(sat > SAT_THRESHOLD) / sat.size
    dark110_frac = np.count_nonzero(gray < DARK_THRESHOLD) / gray.size
    dark150_frac = np.count_nonzero(gray < LINE_DARK_THRESHOLD) / gray.size
    dark180_frac = np.count_nonzero(gray < PALE_LINE_THRESHOLD) / gray.size
    return (
        colored_frac < LINE_DRAWING_MAX_COLORED_FRAC and
        0.008 <= dark110_frac < 0.012 and
        0.012 <= dark150_frac < 0.017 and
        0.028 <= dark180_frac < 0.035
    )


def needs_open_plan_linework_recall(bgr: np.ndarray) -> bool:
    """Moderately faint black/white plans need long rectilinear wall recall."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    colored_frac = np.count_nonzero(sat > SAT_THRESHOLD) / sat.size
    dark110_frac = np.count_nonzero(gray < DARK_THRESHOLD) / gray.size
    dark150_frac = np.count_nonzero(gray < LINE_DARK_THRESHOLD) / gray.size
    dark180_frac = np.count_nonzero(gray < PALE_LINE_THRESHOLD) / gray.size
    return (
        colored_frac < LINE_DRAWING_MAX_COLORED_FRAC and
        0.015 <= dark110_frac < 0.026 and
        0.024 <= dark150_frac < 0.034 and
        0.035 <= dark180_frac < 0.045
    )


def needs_compact_linework_recall(bgr: np.ndarray) -> bool:
    """Compact low-contrast plans need a pale-line pass for missed walls."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    colored_frac = np.count_nonzero(sat > SAT_THRESHOLD) / sat.size
    dark110_frac = np.count_nonzero(gray < DARK_THRESHOLD) / gray.size
    dark150_frac = np.count_nonzero(gray < LINE_DARK_THRESHOLD) / gray.size
    dark180_frac = np.count_nonzero(gray < PALE_LINE_THRESHOLD) / gray.size
    return (
        colored_frac < LINE_DRAWING_MAX_COLORED_FRAC and
        0.0045 <= dark110_frac < 0.008 and
        0.016 <= dark150_frac < 0.020 and
        0.021 <= dark180_frac < 0.028
    )


def needs_branching_linework_recall(bgr: np.ndarray) -> bool:
    """Branching black/white plans need contour-closing recall for broken walls."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    colored_frac = np.count_nonzero(sat > SAT_THRESHOLD) / sat.size
    dark110_frac = np.count_nonzero(gray < DARK_THRESHOLD) / gray.size
    dark150_frac = np.count_nonzero(gray < LINE_DARK_THRESHOLD) / gray.size
    dark180_frac = np.count_nonzero(gray < PALE_LINE_THRESHOLD) / gray.size
    return (
        colored_frac < LINE_DRAWING_MAX_COLORED_FRAC and
        0.028 <= dark110_frac < 0.036 and
        0.033 <= dark150_frac < 0.042 and
        0.041 <= dark180_frac < 0.052
    )


def linework(bgr: np.ndarray) -> np.ndarray:
    """返回原始黑色线稿前景（不经方向形态学），供斜墙等全方向直线检测使用。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    if np.count_nonzero(dark) < DARK_RATIO_FALLBACK * dark.size:
        _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return dark


def thin_wall_mask(bgr: np.ndarray) -> np.ndarray:
    """方向形态学长直线掩膜（暗阈值），用于在彩色实心图里捞回被厚度腐蚀抹掉的细双线内墙。

    与 to_wall_mask 的实心路线互补：实心路线保厚墙、丢细墙；本掩膜保细长直墙，但也会带furniture/
    文字噪声——故仅作 lines.connecting_walls 的候选源，只补回"接到已知厚墙骨架"的细墙。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    mask = _linework_wall_mask(dark)
    cut = _title_block_top(mask)
    if cut is not None:
        mask[cut:, :] = 0
    return mask


def faint_wall_mask(bgr: np.ndarray) -> np.ndarray:
    """高阈值（LINE_DARK_THRESHOLD）方向形态学掩膜，用于捞回浅灰内墙。

    比 to_wall_mask 阈值更高，会同时引入尺寸线/家具等噪声——故此掩膜不直接用作墙体，
    而是交由 lines.connecting_walls 仅保留"接到已知墙骨架"的新增段，丢弃悬浮噪声。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, LINE_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    mask = _linework_wall_mask(dark)
    cut = _title_block_top(mask)
    if cut is not None:
        mask[cut:, :] = 0
    return mask


def pale_wall_mask(bgr: np.ndarray, strong: bool = False) -> np.ndarray:
    """Extract long straight strokes from very low-contrast scanned plans."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    threshold = PALE_LINE_STRONG_THRESHOLD if strong else PALE_LINE_THRESHOLD
    _, dark = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    mask = _linework_wall_mask(dark, divisor=100, include_diagonal=False)
    cut = _title_block_top(mask)
    if cut is not None:
        mask[cut:, :] = 0
    return mask


def to_wall_mask(bgr: np.ndarray) -> np.ndarray:
    """返回墙体二值前景掩膜（uint8，前景=255）。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 取暗像素为前景。墙线为黑 → THRESH_BINARY_INV
    _, dark = cv2.threshold(gray, DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

    # 浅色 CAD 线稿：暗像素太少，回退到 Otsu（前景=非白线条）
    used_otsu = np.count_nonzero(dark) < DARK_RATIO_FALLBACK * dark.size
    if used_otsu:
        _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # CAD 线稿 → 方向形态学提取长直墙线；彩色厚墙图 → 实心墙过滤
    if _is_pale_line_drawing(bgr):
        mask = pale_wall_mask(bgr)
    elif _is_line_drawing(bgr) or _is_tinted_line_drawing(bgr) or used_otsu:
        mask = _linework_wall_mask(dark)
    else:
        mask = _solid_wall_mask(dark)

    # 排除底部 CAD 标题栏/标注（非墙体）：检测到则把该区域置空
    cut = _title_block_top(mask)
    if cut is not None:
        mask[cut:, :] = 0
    return mask


def _title_block_top(mask: np.ndarray):
    """检测底部 CAD 标题栏（图签）的顶边行号；无标题栏返回 None。

    标题栏特征：紧贴图纸底边、与上方建筑之间有明显空白间隙、本身是较薄的横条。
    据此从底向上合并底部内容带（桥接图签内部小空隙），遇到大间隙即认定为图签顶边。
    """
    h, w = mask.shape
    content = (mask > 0).sum(axis=1) > 0.01 * w
    if not content.any():
        return None
    bottom = int(np.where(content)[0].max())
    if bottom < 0.85 * h:          # 底部本就空白，无紧贴底边的图签
        return None
    merge_gap = int(0.06 * h)      # 桥接图签内部小空隙
    top, empty, y = bottom, 0, bottom
    while y >= 0:
        if content[y]:
            top, empty = y, 0
        else:
            empty += 1
            if empty > merge_gap:
                break
        y -= 1
    # 仅当底部内容带较薄（<18% 高）且确与上方分离时，认定为图签
    if bottom - top + 1 < 0.18 * h and empty > merge_gap:
        return top
    return None


def _solid_wall_mask(dark: np.ndarray) -> np.ndarray:
    """彩色厚墙图：开运算去细噪 + 最小厚度过滤，保留实心墙块。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel, iterations=1)
    thick_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MIN_WALL_THICKNESS, MIN_WALL_THICKNESS)
    )
    eroded = cv2.erode(opened, thick_kernel, iterations=1)
    wall_core = cv2.dilate(eroded, thick_kernel, iterations=1)

    return wall_core


def _linework_wall_mask(
    dark: np.ndarray,
    divisor: int = LINE_LEN_DIVISOR,
    include_diagonal: bool = True,
) -> np.ndarray:
    """CAD 线稿：方向形态学保留长直的水平/垂直/对角墙线，滤掉家具/文字/短刻度。

    不做 medianBlur——它会抹掉高清图缩放后的细墙线；方向开运算本身即可滤除噪点（噪点不成长线）。
    除水平/垂直外，再用 45°/135° 对角核捕获斜墙（如阳台切角），否则斜墙会整段漏掉。
    """
    h, w = dark.shape
    hlen = max(LINE_LEN_MIN, w // divisor)
    vlen = max(LINE_LEN_MIN, h // divisor)
    dlen = max(LINE_LEN_MIN * 2 // 3, min(hlen, vlen) * 2 // 3)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (hlen, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vlen))
    d1 = np.eye(dlen, dtype=np.uint8)              # 45° (\)
    d2 = np.fliplr(np.eye(dlen, dtype=np.uint8))   # 135° (/)
    mask = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
    kernels = (vk, d1, d2) if include_diagonal else (vk,)
    for k in kernels:
        mask = cv2.bitwise_or(mask, cv2.morphologyEx(dark, cv2.MORPH_OPEN, k))
    # 略微膨胀让墙线连续、双线靠拢，便于霍夫检测与合并
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask


def _is_line_drawing(bgr: np.ndarray) -> bool:
    """判断是否为黑白 CAD 线稿（相对彩色渲染户型图）。

    依据彩色像素占比：黑白 CAD 线稿几乎无彩色像素（占比≈0），彩色户型图有明显彩色家具/填充。
    黑白线稿的墙体常为细双线，需闭运算粘连；彩色图墙体多为实心厚块，闭运算会误粘家具。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    colored_frac = np.count_nonzero(hsv[:, :, 1] > SAT_THRESHOLD) / hsv[:, :, 1].size
    return colored_frac < LINE_DRAWING_MAX_COLORED_FRAC


def _is_tinted_line_drawing(bgr: np.ndarray) -> bool:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    colored_frac = np.count_nonzero(sat > SAT_THRESHOLD) / sat.size
    dark_frac = np.count_nonzero(gray < LINE_DARK_THRESHOLD) / gray.size
    return (
        LINE_DRAWING_MAX_COLORED_FRAC <= colored_frac < TINTED_LINE_MAX_COLORED_FRAC and
        np.percentile(sat, 90) < TINTED_LINE_MAX_SAT_P90 and
        dark_frac >= TINTED_LINE_MIN_DARK_FRAC
    )


def _is_pale_line_drawing(bgr: np.ndarray) -> bool:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    colored_frac = np.count_nonzero(sat > SAT_THRESHOLD) / sat.size
    dark110_frac = np.count_nonzero(gray < DARK_THRESHOLD) / gray.size
    dark180_frac = np.count_nonzero(gray < PALE_LINE_THRESHOLD) / gray.size
    return (
        colored_frac < PALE_LINE_MAX_COLORED_FRAC and
        dark110_frac < PALE_LINE_MAX_DARK110_FRAC and
        dark180_frac >= PALE_LINE_MIN_DARK180_FRAC
    )
