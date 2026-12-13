@echo off
REM v7 task 8, seed 5 on the PC (RTX 3090). Same arguments as the server seed-4 runs except seed and data path. Finished runs are skipped.
REM Run: conda activate mmimdb_pc, then v7_pc_t8_s5.bat
setlocal
cd /d %~dp0
set RAW=D:/MMN/mmimdb_data/mmimdb
set OUT=results/thesis_round/V7/T8_eta
set OUTB=results\thesis_round\V7\T8_eta
set LOGB=results\thesis_round\V7\logs
if not exist %OUTB% mkdir %OUTB%
if not exist %LOGB% mkdir %LOGB%
set COMMON=--mode real --feat_dir feats --raw_root %RAW% --backbone clip --unfreeze_last 3 --dim 256 --beta 0.3 --w_align 1.0 --temp 0.07 --moddrop_p 0.3 --cra_blocks 3 --lam_rec 1.0 --kd_w 1.0 --ib_bottleneck 128 --ib_beta 0.001 --lam_suff 1.0 --epochs 8 --lr 1e-05 --head_lr 0.001 --batch 64 --wd 0.0001 --workers 4 --early_stop --eval_every 4 --train_missing 0.3 --seed 5
echo v7 task 8 seed 5 on PC - start %date% %time%
python -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0),'tf',transformers.__version__)"
call :run zerofill 2.0 clip_zerofill_s5
call :run gamma 8.0 clip_gamma_g8.0_s5
call :run image_only 2.0 clip_image_only_s5
call :run text_only 2.0 clip_text_only_s5
echo ALL_DONE_PC %date% %time%
goto :eof

:run
if exist %OUTB%\%3.json if exist %OUTB%\%3_logits.npz (
  echo skip %3
  goto :eof
)
echo [%date% %time%] START %3
python -u train_v12.py %COMMON% --gamma %2 --method %1 --out %OUT%/%3.json --save_logits %OUT%/%3_logits.npz > %LOGB%\T8_%3_pc.log 2>&1
if errorlevel 1 (
  echo   RETRY %3
  python -u train_v12.py %COMMON% --gamma %2 --method %1 --out %OUT%/%3.json --save_logits %OUT%/%3_logits.npz >> %LOGB%\T8_%3_pc.log 2>&1
  if errorlevel 1 (echo   FAIL %3 - see %LOGB%\T8_%3_pc.log) else (echo   OK-retry %3)
) else (
  echo   OK %3
)
goto :eof
