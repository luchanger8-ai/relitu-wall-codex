"""输入解码：位图直接读，PDF 用 PyMuPDF 栅格化为图。统一返回 BGR numpy 图。"""
import numpy as np
import cv2
import fitz  # PyMuPDF


PDF_RENDER_DPI = 200


def load_image(raw: bytes, filename: str) -> np.ndarray:
    """把上传的原始字节解码为 OpenCV BGR 图。

    支持 png/jpg/jpeg/bmp（位图）与 pdf（取第 1 页栅格化）。
    """
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        return _load_pdf_first_page(raw)
    return _load_bitmap(raw)


def _load_bitmap(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图片，请确认文件为有效的 png/jpg/bmp")
    return img


def _load_pdf_first_page(raw: bytes) -> np.ndarray:
    doc = fitz.open(stream=raw, filetype="pdf")
    if doc.page_count == 0:
        raise ValueError("PDF 没有任何页面")
    page = doc.load_page(0)
    zoom = PDF_RENDER_DPI / 72.0  # PDF 默认 72 DPI
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    # PyMuPDF 输出 RGB，转 BGR 供 OpenCV 使用
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
