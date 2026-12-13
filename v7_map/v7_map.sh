#!/bin/bash
# v7 작업 9 — 결손 프롬프트(Lee et al., CVPR 2023) 공식 코드로 기준 모델·제안 모델 학습 → 로짓 저장. 체인이 timeout 24h로 감싸 실행.
#   bash v7_map/v7_map.sh <mmimdb_exp 절대경로>          (V7_MAP_PREP_ONLY=1이면 환경·데이터·가중치 준비까지만, GPU 사용 없음)
# 단계마다 실패하면 즉시 중단하고 이유·필요한 파일을 T9_map/STATUS에 적는다(우회하지 않음). 기존 mmimdb 환경은 건드리지 않음(별도 env map_v7).
EXP=$1; W=$HOME/Yechan/v7_map; OUT=$EXP/results/thesis_round/V7/T9_map; RAW=$HOME/Yechan/mmimdb_data/mmimdb
mkdir -p "$W" "$OUT"
stop(){ echo "★ 작업 9 중단: $*"; echo "STOPPED $(date '+%F %T'): $*" > "$OUT/STATUS"; exit 0; }
step(){ echo "[$(date '+%m-%d %H:%M')] 작업 9: $*"; }
step "시작"; echo "RUNNING $(date '+%F %T')" > "$OUT/STATUS"
[ -d "$RAW/dataset" ] || stop "원본 MM-IMDb 폴더 없음: $RAW/dataset"
[ -f "$RAW/split.json" ] || stop "split.json 없음: $RAW/split.json (원본 MM-IMDb 압축의 split.json 필요)"
step "저장소 받기"
cd "$W" || stop "작업 폴더 이동 실패"
[ -d missing_aware_prompts ] || git clone -q https://github.com/YiLunLee/missing_aware_prompts || stop "git clone 실패 — 필요: https://github.com/YiLunLee/missing_aware_prompts"
cd missing_aware_prompts || stop "저장소 폴더 없음"
git rev-parse HEAD > "$OUT/repo_commit.txt"
cp "$EXP/v7_map/v7_map_eval.py" "$EXP/v7_map/v7_map_base_run.py" . || stop "보조 스크립트 복사 실패"
mkdir -p datasets/missing_tables
step "환경 map_v7 (python 3.7, torch 1.10.0+cu113)"
source "$(conda info --base)/etc/profile.d/conda.sh" || stop "conda.sh를 찾지 못함"
if conda env list | grep -q "^map_v7 "; then              # 이전에 중간에 끊긴 환경이면 지우고 다시 만듦
  conda run -n map_v7 python -c "import sys; assert sys.version_info[:2] == (3, 7)" > /dev/null 2>&1 || { conda env remove -y -n map_v7 > "$OUT/env_remove.log" 2>&1; echo "불완전한 map_v7 환경 제거"; }
fi
conda env list | grep -q "^map_v7 " || conda create -y -n map_v7 python=3.7 > "$OUT/env_create.log" 2>&1 || stop "conda create 실패(env_create.log)"
conda activate map_v7 || stop "conda activate map_v7 실패"
python -c "import torch, torchvision; assert torch.__version__.startswith('1.10.0')" 2>/dev/null || pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html > "$OUT/pip_torch.log" 2>&1 || stop "torch 설치 실패(pip_torch.log) — 필요: torch==1.10.0+cu113, torchvision==0.11.1+cu113 (download.pytorch.org/whl/cu113)"
if ! python -c "import sacred, pytorch_lightning, timm, pyarrow, einops" 2>/dev/null; then
  # requirements.txt의 timm은 버전 고정 없는 github 최신본 → python 3.7과 맞지 않을 수 있어, 저장소 시기(2022~23)의 timm 0.4.12로 고정(임의 결정, 보고에 기록)
  grep -v "pytorch-image-models" requirements.txt > "$OUT/requirements_v7.txt"
  pip install -r "$OUT/requirements_v7.txt" > "$OUT/pip_req.log" 2>&1 || stop "requirements 설치 실패(pip_req.log) — 필요: requirements.txt의 패키지"
  pip install timm==0.4.12 >> "$OUT/pip_req.log" 2>&1 || stop "timm 설치 실패(pip_req.log) — 필요: timm==0.4.12"
fi
python -c "import torch,pytorch_lightning,timm,pyarrow;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'pl',pytorch_lightning.__version__,'pyarrow',pyarrow.__version__)" > "$OUT/env_check.txt" 2>&1 || stop "환경 점검 실패(env_check.txt)"
cat "$OUT/env_check.txt"
step "데이터 변환(arrow)"
mkdir -p "$W/data/mmimdb"
ln -sfn "$RAW/dataset" "$W/data/mmimdb/images"; ln -sfn "$RAW/dataset" "$W/data/mmimdb/labels"; ln -sfn "$RAW/split.json" "$W/data/mmimdb/split.json"
[ -f datasets/mmimdb/mmimdb_test.arrow ] || python make_arrow.py --dataset mmimdb --root "$W/data" > "$OUT/make_arrow.log" 2>&1 || stop "arrow 변환 실패(make_arrow.log)"
python -c "
import pyarrow as pa, glob
for f in sorted(glob.glob('datasets/mmimdb/*.arrow')):
    print(f, pa.ipc.open_file(pa.memory_map(f, 'r')).read_all().num_rows)
print('본문 분할: train 15552 / dev 2608 / test 7799')" > "$OUT/split_sizes.txt" 2>&1 || stop "분할 크기 확인 실패"
cat "$OUT/split_sizes.txt"
step "ViLT 사전학습 가중치"
CKPT0=vilt_200k_mlm_itm.ckpt
[ -s $CKPT0 ] || curl -sSL -o $CKPT0 https://github.com/dandelin/ViLT/releases/download/200k/vilt_200k_mlm_itm.ckpt || stop "가중치 다운로드 실패 — 필요: https://github.com/dandelin/ViLT/releases/download/200k/vilt_200k_mlm_itm.ckpt"
[ $(stat -c %s $CKPT0) -gt 100000000 ] || stop "가중치 파일 크기 이상($(stat -c %s $CKPT0) bytes)"
if [ "$V7_MAP_PREP_ONLY" = "1" ]; then echo "PREP_DONE $(date '+%F %T')" > "$OUT/STATUS"; step "준비 단계만 완료(학습은 체인에서)"; exit 0; fi
BS=${V7_MAP_BS:-32}   # GPU 한 번에 올리는 표본 수(저장소 README: BS_FITS_YOUR_GPU). 실효 배치 256은 기울기 누적으로 같게 유지됨
echo "per_gpu_batchsize=$BS" | tee -a "$OUT/ckpts.txt"
COMMON="data_root=./datasets/mmimdb num_gpus=1 num_nodes=1 per_gpu_batchsize=$BS task_finetune_mmimdb"
best(){ ls -t result/$1_seed0_from_*/version_*/checkpoints/epoch=*.ckpt 2>/dev/null | head -1; }
step "제안 모델(결손 인식 프롬프트, 저장소 기본값) 학습"
[ -n "$(best map_prompt)" ] || python run.py with $COMMON load_path=$PWD/$CKPT0 exp_name=map_prompt > "$OUT/train_prompt.log" 2>&1
CKP=$(best map_prompt); [ -n "$CKP" ] || stop "제안 모델 학습 실패(train_prompt.log 마지막 30줄은 체인 로그 참고)"
echo "prompt ckpt: $CKP" | tee -a "$OUT/ckpts.txt"
step "기준 모델(프롬프트 없는 ViLT = 저장소 vilt_module) 학습"
[ -n "$(best map_base)" ] || python v7_map_base_run.py with $COMMON load_path=$PWD/$CKPT0 exp_name=map_base > "$OUT/train_base.log" 2>&1
CKB=$(best map_base); echo "base ckpt: ${CKB:-없음}" | tee -a "$OUT/ckpts.txt"
step "로짓 저장(결손 없음 / 텍스트 전체 결손 / 영상 전체 결손; val·test 같은 조건)"
for spec in "full 0.0 both" "text 1.0 text" "image 1.0 image"; do
  set -- $spec
  V7_OUT=$OUT/prompt_$1.npz python v7_map_eval.py with $COMMON load_path=$CKP test_only=True test_ratio=$2 test_type=$3 >> "$OUT/eval.log" 2>&1 || echo "제안 모델 $1 평가 실패" | tee -a "$OUT/eval_fail.txt"
  if [ -n "$CKB" ]; then
    V7_BASELINE=1 V7_OUT=$OUT/base_$1.npz python v7_map_eval.py with $COMMON load_path=$CKB test_only=True test_ratio=$2 test_type=$3 >> "$OUT/eval.log" 2>&1 || echo "기준 모델 $1 평가 실패" | tee -a "$OUT/eval_fail.txt"
  fi
done
conda deactivate
echo "DONE $(date '+%F %T')" > "$OUT/STATUS"; step "끝"
