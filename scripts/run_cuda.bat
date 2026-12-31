@echo off
setlocal
cd /d "%~dp0\.."
if not exist ckpt_ppo mkdir ckpt_ppo
set RESUME_FLAG=
if exist ckpt_ppo\meta.txt set RESUME_FLAG=--resume ckpt_ppo

echo Launching PerfectGomokuCPP PPO + MCTS ExIt training on CUDA
start "" /B build\perfectgomoku_train.exe ^
    --backend cuda --threads 16 --torch-threads 1 ^
    --updates 1000000 ^
    --channels 64 --blocks 6 --value-hidden 128 ^
    --games 512 --epochs 2 --mb 2048 --lr 3e-4 ^
    --clip 0.2 --ent 0.01 --gamma 1.0 --lambda 0.95 --target-kl 0.03 ^
    --oracle-reward --oracle-coef 0.02 ^
    --mcts-games 48 --mcts-sims 128 --mcts-distill-mb 512 --mcts-distill-coef 1.0 ^
    --pool-size 16 --archive-size 16 --pool-every 20 ^
    --historical-prob 0.20 --rule-opponent-prob 0.15 --search-opp-prob 0.0 --random-open-plies 4 ^
    --out ckpt_ppo %RESUME_FLAG% ^
    --eval-every 50 --eval-games 100 ^
    --external-eval-every 0 ^
    --snapshot-every 50 --seed 1 %*
endlocal
