@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo === Starting Aether-Qwen3.5-9B-v1 (4GB-Class IQ3_M, 80.4 tok/s, 4.20 GiB VRAM) ===
uv run mini-llm-app --backend aether-qwen35 --quant iq3m --host 0.0.0.0 --port 7860 --open
pause
