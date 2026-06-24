@echo off
cd /d C:\ai-workspace\codex\relitu-wall-codex\cv-service
echo Starting cv-service at %date% %time% > C:\ai-workspace\codex\relitu-wall-codex\cv-service\start-cv-visible.log
C:\Users\18653\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe C:\ai-workspace\codex\relitu-wall-codex\cv-service\serve_9999.py >> C:\ai-workspace\codex\relitu-wall-codex\cv-service\start-cv-visible.log 2>&1
