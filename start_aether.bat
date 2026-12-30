@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo === Starting Aether-Qwen3.5-9B-v1 + Frontier v2 Opus Engine (67.7 tok/s, 5.29 GiB VRAM) ===
uv run mini-llm-app --backend aether-qwen35 --host 0.0.0.0 --port 7860 --open
pause
