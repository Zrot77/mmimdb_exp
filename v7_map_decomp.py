"""v7 작업 9 분석 — 결손 프롬프트 제안 모델 − 기준 모델의 고정 기준값 이득 분해(ΔC = ΔK + ΔT). 학습 없음, CPU
  python v7_map_decomp.py          # 서버 ~/Yechan/mmimdb_exp
입력: results/thesis_round/V7/T9_map/{prompt,base}_{full,text,image}.npz (val_logits, val_y, test_logits, test_y)
seed 1개 → CI 없음(점 추정). 백본(ViLT)·학습 결손 설정(70%, both)이 본문과 달라 본문 표와 직접 비교 불가. R이 없어 참조 대비 C·K·T는 계산하지 않음.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmimdb_v2_analysis import f1_at05, f1_recal_exact, auprc

D = "results/thesis_round/V7/T9_map"


def load(tag, c):
    p = os.path.join(D, "%s_%s.npz" % (tag, c))
    return dict(np.load(p)) if os.path.exists(p) else None


def met(z):
    yv, yt = z["val_y"].astype(int), z["test_y"].astype(int)
    return {"f": f1_at05(yt, z["test_logits"]), "x": f1_recal_exact(yv, z["val_logits"], yt, z["test_logits"]), "a": auprc(yt, z["test_logits"])}


st = open(os.path.join(D, "STATUS")).read().strip() if os.path.exists(os.path.join(D, "STATUS")) else "STATUS 없음"
print("=" * 100); print("v7 작업 9 결손 프롬프트 분해 | 상태: %s" % st); print("=" * 100)
for f in ("repo_commit.txt", "env_check.txt", "split_sizes.txt", "ckpts.txt"):
    p = os.path.join(D, f)
    if os.path.exists(p):
        print("[%s]\n%s" % (f, open(p).read().strip()))
res = {"status": st, "cells": {}}
for c, lab in (("full", "결손 없음"), ("text", "텍스트 전체 결손"), ("image", "영상 전체 결손")):
    P, B = load("prompt", c), load("base", c)
    row = {}
    for tag, z in (("prompt", P), ("base", B)):
        if z is not None:
            row[tag] = met(z)
            print("  [%s] %-6s F1@0.5 %.4f | 재보정 %.4f | AUPRC %.4f | 재보정 이득 %+.4f" % (lab, tag, row[tag]["f"], row[tag]["x"], row[tag]["a"], row[tag]["x"] - row[tag]["f"]))
    if P is not None and B is not None:
        if not np.array_equal(P["test_y"], B["test_y"]):
            print("  ★ 두 모델의 test 라벨 순서가 다름 → 분해 생략"); continue
        dC, dK, dG = row["prompt"]["f"] - row["base"]["f"], row["prompt"]["x"] - row["base"]["x"], row["prompt"]["a"] - row["base"]["a"]
        row["decomp"] = {"dC": dC, "dK": dK, "dT": dC - dK, "dG": dG}
        print("  [%s] 제안 − 기준: ΔC %+.4f = ΔK %+.4f + ΔT %+.4f | ΔG %+.4f (seed 1개, CI 없음)" % (lab, dC, dK, dC - dK, dG))
    res["cells"][c] = row
os.makedirs("results/thesis_round/V7/analysis", exist_ok=True)
json.dump(res, open("results/thesis_round/V7/analysis/v7_map_decomp.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
print("=== ALL DONE (v7 작업 9 분석) ===")
