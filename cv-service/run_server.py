import sys

sys.path.insert(0, r"C:\ai-workspace\codex\relitu-wall-codex\cv-service\.python-deps")

import uvicorn

uvicorn.run("main:app", host="127.0.0.1", port=9999)
