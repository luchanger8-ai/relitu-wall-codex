import sys

sys.path.insert(0, r"C:\ai-workspace\codex\relitu-wall-codex\cv-service\.python-deps-runtime")

from uvicorn.main import run

run("main:app", host="127.0.0.1", port=9999)
