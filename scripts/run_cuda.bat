@echo off
rem PerfectGomokuCPP - Windows CUDA launch script.
rem Edit TORCH_LIB below to point at the LibTorch / pip-torch lib directory.
setlocal
set ROOT=%~dp0..
cd /d "%ROOT%"

if "%TORCH_LIB%"=="" set TORCH_LIB=C:\libtorch\lib
set PATH=%TORCH_LIB%;%PATH%

set RESUME_FLAG=
if exist ckpt_gomoku\meta.txt set RESUME_FLAG=--resume ckpt_gomoku

if not exist ckpt_gomoku mkdir ckpt_gomoku
build\perfectgomoku_train.exe ^
    --backend cuda --torch-threads 1 ^
    --updates 400 --games 128 --sims 128 --mb 512 --steps 0 ^
    --out ckpt_gomoku %RESUME_FLAG% ^
    --eval-every 10 --eval-games 20 --eval-sims 64 ^
    --eval-opponents random,blocker,greedy ^
    --snapshot-every 20 %*
endlocal
