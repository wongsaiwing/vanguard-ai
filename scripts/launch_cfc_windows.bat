@echo off
chcp 65001 >nul
title Impauldio AI - Cardfight Connect Sidecar
echo ============================================================
echo   Cardfight!! Vanguard - Impauldio AI (Cardfight Connect)
echo ============================================================
echo.

cd /d "%~dp0.."

set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe

set CKPT=
if exist "best_model_fast.pt" set CKPT=best_model_fast.pt
if "%CKPT%"=="" if exist "best_model.pt" set CKPT=best_model.pt

if not "%CKPT%"=="" (
    echo [OK] 偵測到訓練模型：%CKPT%（自動啟用極速推論 + 120ms 批次 ISMCTS）
    "%PY%" -m vanguard_ai.cfconnect.app --checkpoint "%CKPT%" --mcts-sims 8 --mcts-dets 4 --budget-ms 120
) else (
    echo [INFO] 尚未找到 best_model_fast.pt / best_model.pt，暫以內建 Impauldio ProHeuristic 啟動！
    echo        （將 Colab 匯出的 best_model_fast.pt 放入此資料夾即可自動載入神經網路 AI）
    "%PY%" -m vanguard_ai.cfconnect.app
)

pause
