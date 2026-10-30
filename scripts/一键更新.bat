@echo off
rem 一键增量更新（双击可用；正式调度用 weekly_update.ps1）
cd /d "%~dp0.."
set HF_ENDPOINT=https://hf-mirror.com
.venv\Scripts\python.exe -X utf8 -m knowledge_engine update
.venv\Scripts\python.exe -X utf8 -m knowledge_engine export-json
pause
