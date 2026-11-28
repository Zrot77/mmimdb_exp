"""지도교수 피드백 대응 — 보조 분류기 혼합 추론의 이득이 '섞기'에서 오는지 '보조 분류기 활용'에서 오는지 (학습·추론 없음, 저장된 결과만)
  python review_alpha1.py        # 서버 mmimdb_exp 폴더 (conda mmimdb), 집계 숫자만 출력
(1) MM-IMDb: mmimdb_v2_mai.py가 이미 계산해 둔 결과 파일(seed 1~5)에서
    M4 혼합 − 보조만(α=1), M1 혼합 − γ8 융합(α=0)을 꺼내 출력 (재보정 F1과 AUPRC, seed 짝지은 95% CI)
    결과 파일이 없으면 같은 스크립트의 analyze()로 다시 계산
(2) PAD-UFES-20: pad_v4_mai.py와 같은 로짓·같은 α 선택 규칙으로 폴드별 값을 다시 만들어
    혼합 − 보조만(α=1), 혼합 − γ8 융합, 보조만 − γ8 융합(macro-F1, macro AUROC, 폴드 짝지은 95% CI)
    → 앞의 두 값이 표 4.6(+0.021 / +0.009)과 4.7절(+0.017 / +0.010)과 같은지 대조
    meta 결손은 본문과 같은 투영 0 정의(meta_missing_proj0)로 계산 (pad_v4_mai.py의 기본값 meta_missing_input0은 참고로만 함께 출력)
    → 본문 표 4.6 meta 결손: 혼합 − 융합 macro-F1 +0.005 [−0.012, +0.021], AUROC +0.003 [+0.001, +0.005]
"""
import glob, json, os, sys
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
V2 = "results/thesis_round/V2"


def show(name, t):
    m, lo, hi = t
    v = "개선" if lo > 0 else ("악화" if hi < 0 else "구분 불가")
    return "%s %+.4f [%+.4f, %+.4f] %s" % (name, m, lo, hi, v)


def part_mmimdb():
    print("=" * 100); print("(1) MM-IMDb: 혼합 − 보조만(α=1) (seed 1~5)"); print("=" * 100)
    for bb in ("clip", "siglip"):
        p = os.path.join(V2, "mmimdb_v4_mai_%s_seeds12345.json" % bb)
        if os.path.exists(p):
            r = json.load(open(p, encoding="utf-8")); src = p
        else:
            print("  결과 파일 없음(%s) → mmimdb_v2_mai.analyze로 다시 계산" % p)
            os.environ["V2_SEEDS"] = "1,2,3,4,5"
            import mmimdb_v2_mai as M
            r = M.analyze(".", bb); src = "다시 계산"
        print("\n[%s] 출처: %s" % (bb, src))
        for reg, lab in (("text", "텍스트 결손(영상 남음)"), ("image", "영상 결손(텍스트 남음)")):
            c = r["cells"][reg]; cmp = c["cmp"]
            al = c["alpha"]["g8"]
            print("  %s | γ8 모델에서 고른 α: %s" % (lab, al))
            for key, short in (("M4 MAI − 보조만(α=1)", "혼합 − 보조만"), ("M1 MAI − γ8 융합(α=0)", "혼합 − 융합")):
                x, a = cmp[key]["x"], cmp[key]["a"]
                print("    %-12s %s | %s" % (short, show("재보정 F1", x), show("AUPRC", a)))


def part_pad():
    print("\n" + "=" * 100); print("(2) PAD-UFES-20: 혼합 − 보조만(α=1) (폴드 5개, 폴드마다 seed 0~2 평균)"); print("=" * 100)
    import pad_v4_mai as P
    cases = [P.CASES[0], ("meta", "meta_missing_proj0", "headi", None, None), ("meta(참고: 입력 0 정의)", "meta_missing_input0", "headi", None, None)]
    for cell, key, hk, _, _ in cases:
        V = {k: {"f": [], "a": []} for k in ("g8", "head", "mai")}; alphas = []
        for f in P.FOLDS:
            acc = {k: {"f": [], "a": []} for k in V}
            for s in P.SEEDS:
                d = dict(np.load(os.path.join(P.DUMPH, "g8_s%d_f%d.npz" % (s, f))))
                yt = d["test_y"]
                fv, hv, ft, ht = d["val_" + key], d["val_" + hk], d["test_" + key], d["test_" + hk]
                a = P.pick_alpha(d["val_y"], fv, hv); alphas.append(a)
                for k, z in (("g8", ft), ("head", ht), ("mai", a * ht + (1 - a) * ft)):
                    acc[k]["f"].append(P.f1(yt, z)); acc[k]["a"].append(P.auroc(yt, z))
            for k in V:
                for m in ("f", "a"):
                    V[k][m].append(float(np.mean(acc[k][m])))
        V = {k: {m: np.array(v) for m, v in d.items()} for k, d in V.items()}
        dist = {float(a): alphas.count(a) for a in sorted(set(alphas))}
        print("\n[%s 결손] 보조 = %s | 고른 α 분포(폴드×seed 15개): %s" % (cell, hk, dist))
        print("  평균  γ8 융합 F1 %.4f AUROC %.4f | 보조만 F1 %.4f AUROC %.4f | 혼합 F1 %.4f AUROC %.4f" % (
            V["g8"]["f"].mean(), V["g8"]["a"].mean(), V["head"]["f"].mean(), V["head"]["a"].mean(), V["mai"]["f"].mean(), V["mai"]["a"].mean()))
        for a, b, lab in (("mai", "head", "혼합 − 보조만"), ("mai", "g8", "혼합 − 융합"), ("head", "g8", "보조만 − 융합")):
            print("  %-12s %s | %s" % (lab, show("macro-F1", P.ci(V[a]["f"] - V[b]["f"])), show("AUROC", P.ci(V[a]["a"] - V[b]["a"]))))


if __name__ == "__main__":
    part_mmimdb()
    part_pad()
    print("\n=== ALL DONE (review_alpha1) ===")
