$env:PYTHONPATH = "C:\ai-workspace\codex\relitu-wall-codex\cv-service\.python-deps"
Set-Location "C:\ai-workspace\codex\relitu-wall-codex\cv-service"
& "C:\Users\18653\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -c "import uvicorn; uvicorn.run('main:app', host='127.0.0.1', port=9999)" *>> "C:\ai-workspace\codex\relitu-wall-codex\cv-service\cv-service-9999.log"
