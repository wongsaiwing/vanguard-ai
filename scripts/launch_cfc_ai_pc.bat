@echo off
chcp 65001 >nul
title Impauldio AI - Dedicated PC Online Host (Cardfight Connect)
echo ====================================================================
echo   Impauldio AI Dedicated-PC Online Opponent (Cardfight Connect)
echo   在 AI 專用電腦 / 虛擬機上執行，您在自己電腦或手機開 CFC 進房對戰！
echo ====================================================================
echo.

cd /d "%~dp0.."

set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe

set CKPT=
if exist "best_model_fast.pt" set CKPT=best_model_fast.pt
if "%CKPT%"=="" if exist "best_model.pt" set CKPT=best_model.pt

if not "%CKPT%"=="" (
    echo [OK] 載入極速訓練模型：%CKPT%（批次 120ms ISMCTS）
    "%PY%" -m vanguard_ai.cfconnect.autonomous_host --checkpoint "%CKPT%" --mcts-sims 8 --mcts-dets 4 --budget-ms 120
) else (
    echo [INFO] 未找到 best_model_fast.pt，以內建 Impauldio ProHeuristic 啟動獨立對戰主機！
    "%PY%" -m vanguard_ai.cfconnect.autonomous_host
)

pause
