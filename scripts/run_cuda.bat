@echo off
rem AlphaGomokuCPP - Windows CUDA launch script.
rem Edit TORCH_LIB below to point at the LibTorch / pip-torch lib directory.
setlocal
set ROOT=%~dp0..
cd /d "%ROOT%"

if "%TORCH_LIB%"=="" set TORCH_LIB=C:\libtorch\lib
set PATH=%TORCH_LIB%;%PATH%

set RESUME_FLAG=
if exist ckpt_gomoku\meta.txt set RESUME_FLAG=--resume ckpt_gomoku

if not exist ckpt_gomoku mkdir ckpt_gomoku
build\alphagomoku_train.exe ^
    --backend cuda --torch-threads 1 ^
    --updates 1000000 --games 128 --sims 128 --mb 512 --steps 0 ^
    --out ckpt_gomoku %RESUME_FLAG% ^
    --eval-every 50 --eval-games 20 --eval-sims 64 ^
    --eval-opponents random,blocker,greedy ^
    --pool-size 16 --archive-size 16 --pool-every 20 --historical-prob 0.20 ^
    --snapshot-every 20 %*
endlocal
