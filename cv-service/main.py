"""FastAPI 入口：墙体识别微服务。

接口：
- GET  /health        存活探针
- POST /detect        上传图纸文件，返回墙体识别 JSON
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from detector import pipeline
from detector.lines import MIN_LINE_LENGTH

app = FastAPI(title="Wall Detection Service", version="1.0.0")

# 允许前端在本地直接联调（如用 live-server 起前端时跨域）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".pdf", ".dwg", ".dxf")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    min_line_length: int = Form(MIN_LINE_LENGTH),
):
    name = (file.filename or "").lower()
    if not name.endswith(ALLOWED_EXT):
        raise HTTPException(status_code=400, detail=f"不支持的文件类型，仅支持 {ALLOWED_EXT}")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="文件为空")

    try:
        result = pipeline.detect(raw, file.filename, min_line_length=min_line_length)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # noqa: BLE001 兜底，返回可读错误
        raise HTTPException(status_code=500, detail=f"识别失败: {e}")

    return result
