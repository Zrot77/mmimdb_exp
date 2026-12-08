#!/bin/bash
# 추가 실험 v7 체인 — 4일 무인 실행. 세션과 무관하게 돌고, 다시 실행하면 끝난 run은 건너뛰고 이어서 함. 끝에 ALL_CHAIN_DONE.
#   cd ~/Yechan/mmimdb_exp && conda activate mmimdb
#   nohup bash v7_chain.sh > results/thesis_round/V7/chain.log 2>&1 &
# 규칙: thesis_round/ADDENDUM_v7_prereg.md. 체인은 GPU 하나만 씀(실행 때 CUDA_VISIBLE_DEVICES로 지정). 작업 5(다른 GPU)와는 작업 7까지 병행하고,
# 작업 6.3부터는 작업 5가 끝난 뒤 진행(사용자 결정 2026-12-08: 두 번째 GPU 사용 허용).
cd "$(dirname "$0")" || exit 1
EXP=$PWD; V7=results/thesis_round/V7; mkdir -p $V7/analysis $V7/logs
PY=$(which python)
STATE=$V7/chain_start_epoch; [ -f $STATE ] || date +%s > $STATE      # 재실행해도 예산 시계는 처음 시작 시각 기준
T0=$(cat $STATE); DEADLINE=$((T0 + 92 * 3600))
echo "v7 chain $(date '+%F %T') | host $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-미지정} | 사전 고정 문서 md5 $(md5sum thesis_round/ADDENDUM_v7_prereg.md | cut -d' ' -f1) | 저장 시각 $(stat -c '%y' thesis_round/ADDENDUM_v7_prereg.md | cut -d. -f1) | git $(git rev-parse --short HEAD) | python $PY"
log(){ echo "[$(date '+%m-%d %H:%M')] $*"; }
left_h(){ echo $(( (DEADLINE - $(date +%s)) / 3600 )); }
run2(){  # 이름, 명령… — 실패하면 한 번 더, 두 번 실패하면 로그 마지막 30줄을 남기고 넘어감
  local name=$1; shift; local lg=$V7/logs/$name.log
  log "START $name"
  "$@" > $lg 2>&1 && { log "OK $name"; return 0; }
  log "RETRY $name"
  "$@" >> $lg 2>&1 && { log "OK(재시도) $name"; return 0; }
  log "FAIL $name — 두 번 실패, 로그 마지막 30줄:"; tail -30 $lg | sed 's/^/    | /'; echo "$name" >> $V7/FAILED_RUNS.txt; return 1
}
done_run(){ [ -f "$1.json" ] && [ -f "$1_logits.npz" ]; }

# ---------------- 0. CPU 분석(작업 5와 병행): 작업 1·2·4(n=3), 작업 3 ----------------
log "=== 0. CPU 분석(n=3, PAD) ==="
run2 T124_A_n3 $PY v7_mmimdb_decomp.py --tag A_n3 --kd_seeds "siglip=1,2,3" --c1dir_siglip results/thesis_round/V3/C1_mmimdb
run2 T3_pad $PY v7_pad_decomp.py

# ---------------- 1. 작업 7: 두 인코더 고정(작업 5와 다른 GPU에서 먼저 진행 — 사용자 결정 2026-12-08) ----------------
log "=== 1. 작업 7 (남은 예산 $(left_h)시간) ==="
for bb in clip siglip; do for s in 1 2 3 4 5; do for m in zerofill gamma moddrop gamma_moddrop image_only text_only; do
  stem=$V7/T7_frozen_$bb/${bb}_${m}$([ $m = gamma ] || [ $m = gamma_moddrop ] && echo _g8.0)_s$s
  done_run $stem || run2 T7_${bb}_${m}_s$s $PY -u v2_mmimdb_e2.py $bb --methods $m --gamma 8.0 --seeds $s --outdir $V7/T7_frozen_$bb --extra "--frozen_img --img_cache $V7/T7_feats"
done; done; done
run2 T7_analysis $PY v7_more.py frozen

# ---------------- 2. 작업 5 종료 대기 → 빠진 seed 보충 → 합친 폴더로 n=5 분석 ----------------
log "=== 2. 작업 5(SigLIP KD seed 4·5) 종료 대기 ==="
T5LOG=$V7/T5_siglip_kd45/run.log     # 공유 파일 시스템의 로그로 판단(작업 5가 다른 노드에서 돌아도 동작)
while [ -f $T5LOG ] && ! grep -q "ALL DONE\|★" $T5LOG; do
  age=$(( $(date +%s) - $(stat -c %Y $T5LOG) ))
  [ $age -gt 10800 ] && { log "작업 5 로그가 3시간 동안 갱신되지 않음 → 멈춘 것으로 보고 진행(빠진 seed는 아래에서 보충)"; break; }
  sleep 300
done
log "작업 5 종료 확인: $(grep -c '종료코드 0' $T5LOG 2>/dev/null)개 run 성공 기록"
for s in 4 5; do
  done_run $V7/T5_siglip_kd45/siglip_kd_s$s || run2 T5_siglip_kd_s$s $PY -u v2_mmimdb_e2.py siglip --methods kd --seeds $s --outdir $V7/T5_siglip_kd45
done
M=$V7/C1_merged_siglip; mkdir -p $M
for s in 1 2 3 4 5; do for x in .json _logits.npz; do ln -sfn $EXP/results/thesis_round/V3/C1_mmimdb/siglip_mmin_s$s$x $M/siglip_mmin_s$s$x; done; done
for s in 1 2 3; do for x in .json _logits.npz; do ln -sfn $EXP/results/thesis_round/V3/C1_mmimdb/siglip_kd_s$s$x $M/siglip_kd_s$s$x; done; done
for s in 4 5; do for x in .json _logits.npz; do [ -f $V7/T5_siglip_kd45/siglip_kd_s$s$x ] && ln -sfn $EXP/$V7/T5_siglip_kd45/siglip_kd_s$s$x $M/siglip_kd_s$s$x; done; done
run2 T5_v5_siglip_n5 $PY v3_compare_mmimdb.py siglip --c1dir $M
run2 T124_A_n5 $PY v7_mmimdb_decomp.py --tag A_n5 --c1dir_siglip $M

# ---------------- 3. 작업 6.3: 설정 비교(CLIP seed 1) → 선택 → 필요 시 seed 2~5 → 설정 B 분석 ----------------
log "=== 3. 작업 6.3 (남은 예산 $(left_h)시간) ==="
for spec in "mmin lam_rec" "kd kd_w"; do set -- $spec; for v in 0.3 3.0; do
  done_run $V7/T6_cfg/clip_$1_$2${v}_s1 || run2 T6_$1_$2${v}_s1 $PY -u v2_mmimdb_e2.py clip --methods $1 --seeds 1 --set $2=$v --outdir $V7/T6_cfg
done; done
run2 T6_select $PY v7_more.py select
SEL_mmin=1.0; SEL_kd=1.0; [ -f $V7/T6_cfg/selection.env ] && source $V7/T6_cfg/selection.env
log "선택: MMIN lam_rec=$SEL_mmin, KD kd_w=$SEL_kd"
CH=0
for spec in "mmin lam_rec $SEL_mmin" "kd kd_w $SEL_kd"; do set -- $spec
  if [ "$3" != "1.0" ]; then CH=1; for s in 2 3 4 5; do
    done_run $V7/T6_cfg/clip_$1_$2$3_s$s || run2 T6B_$1_s$s $PY -u v2_mmimdb_e2.py clip --methods $1 --seeds $s --set $2=$3 --outdir $V7/T6_cfg
  done; fi
done
if [ $CH = 1 ]; then
  B=$V7/T6_mergedB; mkdir -p $B
  for spec in "mmin lam_rec $SEL_mmin" "kd kd_w $SEL_kd"; do set -- $spec; for s in 1 2 3 4 5; do for x in .json _logits.npz; do
    if [ "$3" = "1.0" ]; then src=$EXP/results/thesis_round/V3/C1_mmimdb/clip_$1_s$s$x; else src=$EXP/$V7/T6_cfg/clip_$1_$2$3_s$s$x; fi
    [ -f $src ] && ln -sfn $src $B/clip_$1_s$s$x
  done; done; done
  run2 T6_v5_clip_B $PY v3_compare_mmimdb.py clip --c1dir $B
  run2 T6_decomp_B $PY v7_mmimdb_decomp.py --tag B --c1dir_clip $B --c1dir_siglip $M
else
  log "설정 B = 설정 A(두 기법 모두 기존 값 선택) → 재학습 없음"
fi

# ---------------- 4. 작업 8: 학습 결손(CLIP) ----------------
log "=== 4. 작업 8 (남은 예산 $(left_h)시간) ==="
t8=$(date +%s)
for m in zerofill gamma image_only text_only; do
  stem=$V7/T8_eta/clip_${m}$([ $m = gamma ] && echo _g8.0)_s1
  done_run $stem || run2 T8_clip_${m}_s1 $PY -u v2_mmimdb_e2.py clip --methods $m --gamma 8.0 --seeds 1 --outdir $V7/T8_eta --extra "--train_missing 0.3"
done
per=$(( ($(date +%s) - t8) / 4 )); [ $per -lt 60 ] && per=3000          # 이미 있던 run만 건너뛴 경우는 50분/run으로 가정
SEEDS8="2 3 4 5"
if [ $((per * 20)) -gt $((24 * 3600)) ] || [ $((per * 16)) -gt $((DEADLINE - $(date +%s))) ]; then SEEDS8="2 3"; log "작업 8: run당 약 $((per/60))분 → seed 1~3으로 줄임"; else log "작업 8: run당 약 $((per/60))분 → seed 1~5"; fi
for s in $SEEDS8; do for m in zerofill gamma image_only text_only; do
  stem=$V7/T8_eta/clip_${m}$([ $m = gamma ] && echo _g8.0)_s$s
  done_run $stem || run2 T8_clip_${m}_s$s $PY -u v2_mmimdb_e2.py clip --methods $m --gamma 8.0 --seeds $s --outdir $V7/T8_eta --extra "--train_missing 0.3"
done; done
run2 T8_analysis $PY v7_more.py eta

# ---------------- 5. 작업 9: 결손 프롬프트(24시간 제한) ----------------
log "=== 5. 작업 9 (남은 예산 $(left_h)시간) ==="
if [ $(left_h) -ge 6 ]; then
  LIM=$(( $(left_h) < 24 ? $(left_h) : 24 ))
  log "작업 9 시간 제한 ${LIM}시간"
  timeout ${LIM}h bash v7_map/v7_map.sh $EXP > $V7/logs/T9_map.log 2>&1; rc=$?
  [ $rc = 124 ] && { log "작업 9: 시간 제한 도달로 중단"; echo "STOPPED(timeout ${LIM}h) $(date '+%F %T')" > $V7/T9_map/STATUS; }
  tail -40 $V7/logs/T9_map.log | sed 's/^/    | /'
  run2 T9_analysis $PY v7_map_decomp.py
else
  log "작업 9: 남은 예산 부족 → 하지 않음(줄이는 순서 2)"; mkdir -p $V7/T9_map; echo "SKIPPED(budget) $(date '+%F %T')" > $V7/T9_map/STATUS
fi

# ---------------- 6. (남으면) 설정 B를 SigLIP MMIN에만 ----------------
log "=== 6. 선택 작업 (남은 예산 $(left_h)시간) ==="
if [ "$SEL_mmin" != "1.0" ] && [ $(left_h) -ge 20 ]; then
  for s in 1 2 3 4 5; do
    done_run $V7/T6_cfg_siglip/siglip_mmin_lam_rec${SEL_mmin}_s$s || run2 T6S_mmin_s$s $PY -u v2_mmimdb_e2.py siglip --methods mmin --seeds $s --set lam_rec=$SEL_mmin --outdir $V7/T6_cfg_siglip
  done
  BS=$V7/C1_merged_siglip_B; mkdir -p $BS
  for s in 1 2 3 4 5; do for x in .json _logits.npz; do
    [ -f $V7/T6_cfg_siglip/siglip_mmin_lam_rec${SEL_mmin}_s$s$x ] && ln -sfn $EXP/$V7/T6_cfg_siglip/siglip_mmin_lam_rec${SEL_mmin}_s$s$x $BS/siglip_mmin_s$s$x
    [ -e $M/siglip_kd_s$s$x ] && ln -sfn $(readlink -f $M/siglip_kd_s$s$x) $BS/siglip_kd_s$s$x
  done; done
  run2 T6S_v5_siglip_B $PY v3_compare_mmimdb.py siglip --c1dir $BS
else
  log "선택 작업 하지 않음(MMIN 선택이 기존 값이거나 남은 예산 20시간 미만) — 줄이는 순서 1"
fi

# ---------------- 요약 ----------------
S=$V7/SUMMARY.txt
{ echo "v7 체인 요약 $(date '+%F %T')"; echo "실패한 run:"; cat $V7/FAILED_RUNS.txt 2>/dev/null || echo "  없음"
  for f in T124_A_n3 T3_pad T5_v5_siglip_n5 T124_A_n5 T7_analysis T6_select T6_v5_clip_B T6_decomp_B T8_analysis T9_analysis T6S_v5_siglip_B; do
    [ -f $V7/logs/$f.log ] && { echo; echo "################ $f ################"; cat $V7/logs/$f.log; }
  done; } > $S
log "요약 파일: $S ($(wc -l < $S)줄)"
echo ALL_CHAIN_DONE
