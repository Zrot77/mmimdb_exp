"""추가 분석 v8 — 작업 E: 최종 수치집의 표와 하나로 합친 긴 형식 CSV를 seed별 값에서 다시 만든다(표준 라이브러리만, 학습·로짓 없음)
  python v8_numbers.py <results_v8 폴더>     # → <폴더>/v8_long_all.csv, <폴더>/v8_numbers_tables.md
입력: v8_long_mmimdb_pad.csv(서버 v8_analysis.py E), esbl/esbl_v8_long.csv(PC esbl_v8.py report)
CI: 짝지은 95%(ddof=1, t: n=3 4.303, 4 3.182, 5 2.776). 격차(R − m)는 >0 / ~0 / <0, 이득(m − zf)은 개선 / 구분 불가 / 악화
"""
import csv, math, os, sys
from collections import defaultdict

TT = {3: 4.303, 4: 3.182, 5: 2.776}
D = sys.argv[1] if len(sys.argv) > 1 else "."
MET_MM = {"f": "F1@0.5", "x": "재보정 F1", "a": "AUPRC", "alpha": "alpha"}
MET_PAD = {"f": "argmax F1", "x": "재보정 F1", "a": "AUROC", "alpha": "alpha"}
NM = {"R": "참조 모델 R", "zf": "zf", "oa_bias": "출력 조정: 레이블별 편향", "oa_platt": "출력 조정: Platt", "oa_prior": "출력 조정: 사전확률 맞춤",
      "oa_em": "출력 조정: EM", "md": "ModDrop", "g8": "γ8 융합", "gm": "γ8+ModDrop", "mai": "혼합 추론", "head": "보조 분류기만",
      "gm_head": "γ8+ModDrop 보조만", "gm_mai": "γ8+ModDrop 혼합 추론", "mmin": "MMIN(재구성 기반 보완)", "kd": "KD",
      "zf-η": "zf-η", "γ8-η": "γ8-η 융합", "R-η": "R-η", "mean": "평균 대치", "mice": "MICE 대치", "aug": "결손 증강 학습"}

# ---------------------------------------------------------------- 읽기·합치기
rows = []
for r in csv.DictReader(open(os.path.join(D, "v8_long_mmimdb_pad.csv"), encoding="utf-8-sig")):
    pad = r["dataset"].startswith("PAD")
    r["metric"] = (MET_PAD if pad else MET_MM)[r["metric"]]
    r["seed"] = r["seed"].replace("fold", "") if pad else r["seed"]
    r["unit"] = "fold(seed 0~2 평균)" if pad else "seed"
    rows.append(r)
for r in csv.DictReader(open(os.path.join(D, "esbl", "esbl_v8_long.csv"), encoding="utf-8-sig")):
    r["unit"] = "seed"; rows.append(r)
with open(os.path.join(D, "v8_long_all.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); cols = ["dataset", "backbone", "setting", "condition", "method", "unit", "seed", "metric", "value"]
    w.writerow(cols); [w.writerow([r[c] for c in cols]) for r in rows]
V = defaultdict(dict)
for r in rows:
    V[(r["dataset"], r["backbone"], r["setting"], r["condition"], r["method"], r["metric"])][r["seed"]] = float(r["value"])


def get(ds, bb, st, cond, m, met):
    return V.get((ds, bb, st, cond, m, met), {})


def ci(d):
    n = len(d); m = sum(d) / n; sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)); h = TT[n] * sd / math.sqrt(n)
    return m, m - h, m + h


def v3(x):
    s = "%+.3f" % x
    return s.replace("0.", ".", 1)


def fg(c):   # 격차
    return "%s [%s, %s] %s" % (v3(c[0]), v3(c[1]), v3(c[2]), ">0" if c[1] > 0 else ("<0" if c[2] < 0 else "~0"))


def fd(c):   # 이득
    return "%s [%s, %s] %s" % (v3(c[0]), v3(c[1]), v3(c[2]), "개선" if c[1] > 0 else ("악화" if c[2] < 0 else "구분 불가"))


def paired(a, b):
    ks = sorted(set(a) & set(b)); return [a[k] - b[k] for k in ks]


def mean(d):
    return sum(d.values()) / len(d) if d else float("nan")


out = []
P = out.append


def block(ds, bb, st, cond, methods, mets, R="R", base="zf", src="", title=""):
    """평균, R 대비 격차(C·K·T·G), base 대비 이득(ΔC·ΔK·ΔT·ΔG)"""
    f, x, a = mets
    P("**%s**\n" % title)
    P("| 방법 | n | %s / %s / %s | C | K | T | G | ΔC | ΔK | ΔT | ΔG |" % (f, x, a))
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        F, X, A = (get(ds, bb, st, cond, m, k) for k in (f, x, a))
        if not F:
            continue
        n = len(F); means = "%.3f / %.3f / %.3f" % (mean(F), mean(X), mean(A))
        cells = []
        if m != R and get(ds, bb, st, cond, R, f):
            Rf, Rx, Ra = (get(ds, bb, st, cond, R, k) for k in (f, x, a))
            C = paired(Rf, F); K = paired(Rx, X); cells += [fg(ci(C)), fg(ci(K)), fg(ci([c - k for c, k in zip(C, K)])), fg(ci(paired(Ra, A)))]
        else:
            cells += ["", "", "", ""]
        if m not in (base, R):
            Bf, Bx, Ba = (get(ds, bb, st, cond, base, k) for k in (f, x, a))
            dC = paired(F, Bf); dK = paired(X, Bx)
            cells += [fd(ci(dC)), fd(ci(dK)), fd(ci([c - k for c, k in zip(dC, dK)])), fd(ci(paired(A, Ba)))]
        else:
            cells += ["", "", "", ""]
        P("| %s | %d | %s | %s |" % (NM.get(m, m), n, means, " | ".join(cells)))
    P("\n출처: %s\n" % src)


MM = ("F1@0.5", "재보정 F1", "AUPRC")
P("## E1-1 MM-IMDb 본문 설정 (설정 A, n=5)\n")
P("C·K·T·G = R − 방법(양수 = R보다 낮음), ΔC·ΔK·ΔT·ΔG = 방법 − zf. ΔT의 \"악화\"는 성능이 낮아졌다는 뜻이 아니라 그 몫이 음수라는 뜻이다. 출력 조정은 순위를 바꾸지 않으므로 재보정 F1·AUPRC·K·G·ΔK·ΔG가 zf와 같다.\n")
for bb in ("clip", "siglip"):
    for cond, lab in (("text", "텍스트 결손"), ("image", "영상 결손")):
        block("MM-IMDb", bb, "본문", cond, ("R", "zf", "oa_bias", "oa_platt", "oa_prior", "oa_em", "md", "g8", "gm", "mai", "head", "gm_head", "gm_mai", "mmin", "kd"),
              MM, src="`results_v8/v8_long_all.csv`(setting=본문) ← 서버 `v8_analysis.py E`(로짓: V2/E2·E9·E9H, V3/C1_mmimdb, V7/C1_merged_siglip)",
              title="%s, %s" % (bb.upper() if bb == "clip" else "SigLIP", lab))
    P("**%s, 결손 없는 조건의 비용 (− zf)**\n" % ("CLIP" if bb == "clip" else "SigLIP"))
    P("| 방법 | n | F1@0.5 / 재보정 F1 / AUPRC | − zf F1@0.5 | − zf 재보정 F1 | − zf AUPRC |")
    P("|---|---|---|---|---|---|")
    for m in ("zf", "md", "g8", "gm", "mmin", "kd"):
        F, X, A = (get("MM-IMDb", bb, "본문", "full", m, k) for k in MM)
        Z = [get("MM-IMDb", bb, "본문", "full", "zf", k) for k in MM]
        d = ["", "", ""] if m == "zf" else [fd(ci(paired(Y, z))) for Y, z in zip((F, X, A), Z)]
        P("| %s | %d | %.3f / %.3f / %.3f | %s |" % (NM[m], len(F), mean(F), mean(X), mean(A), " | ".join(d)))
    P("\n출처: 같은 CSV(condition=full). 혼합 추론의 결손 없는 조건 = γ8 융합\n")

P("## E1-2 MM-IMDb 두 인코더 고정 설정 (v7 작업 7, n=5)\n")
for bb in ("clip", "siglip"):
    for cond, lab in (("text", "텍스트 결손"), ("image", "영상 결손")):
        block("MM-IMDb", bb, "두 인코더 고정", cond, ("R", "zf", "md", "g8", "gm", "mai", "head"), MM,
              src="`v8_long_all.csv`(setting=두 인코더 고정) ← V7/T7_frozen_%s" % bb, title="%s, %s" % ("CLIP" if bb == "clip" else "SigLIP", lab))

P("## E1-3 MM-IMDb 학습 결손 설정 (v7 작업 8, CLIP, n=5, seed 5는 PC에서 학습)\n")
for cond, lab in (("text", "텍스트 결손"), ("image", "영상 결손")):
    # 본문 R 기준과 R-η 기준을 한 표에: 본문 zf·ModDrop·R을 같은 키로 합침
    for key, nm in (("zf", "zf"), ("md", "md"), ("R", "R")):
        for k in MM:
            V[("MM-IMDb", "clip", "학습 결손+", cond, "본문 " + nm, k)] = get("MM-IMDb", "clip", "본문", cond, key, k)
    for m in ("zf-η", "γ8-η", "R-η"):
        for k in MM:
            V[("MM-IMDb", "clip", "학습 결손+", cond, m, k)] = get("MM-IMDb", "clip", "학습 결손", cond, m, k)
    NM.update({"본문 zf": "본문 zf", "본문 md": "본문 ModDrop", "본문 R": "본문 R"})
    block("MM-IMDb", "clip", "학습 결손+", cond, ("본문 R", "본문 zf", "본문 md", "zf-η", "γ8-η"), MM, R="본문 R", base="본문 zf",
          src="`v8_long_all.csv`(setting=학습 결손·본문) ← V7/T8_eta", title="%s (본문 R 기준, Δ는 본문 zf 대비)" % lab)
    block("MM-IMDb", "clip", "학습 결손+", cond, ("R-η", "zf-η", "γ8-η"), MM, R="R-η", base="zf-η",
          src="같음", title="%s (R-η 기준, Δ는 zf-η 대비)" % lab)

PADM = ("argmax F1", "재보정 F1", "AUROC")
P("## E1-4 PAD-UFES-20 (폴드 5개, 폴드마다 seed 0~2 평균, R은 seed 0)\n")
P("재보정 F1 = 결손 조건마다 val macro-F1 최대 클래스별 편향(v7 작업 3). PAD의 K·T는 val 재보정 이득이 test에서 .07~.11 줄어드는 불안정성이 있다(v7 작업 3).\n")
for cond, lab in (("image", "영상 결손"), ("meta", "메타 결손(투영 0)")):
    block("PAD-UFES-20", "-", "본문", cond, ("R", "zf", "md", "g8", "mai", "head", "mmin", "kd"), PADM,
          src="`v8_long_all.csv`(dataset=PAD-UFES-20) ← V2/dump·dumpH, V3/C2_pad", title=lab)
F = {m: get("PAD-UFES-20", "-", "본문", "full", m, "argmax F1") for m in ("zf", "md", "g8")}
P("결손 없는 조건 argmax F1: zf %.3f, ModDrop %.3f, γ8 %.3f (n=%d)\n" % (mean(F["zf"]), mean(F["md"]), mean(F["g8"]), len(F["zf"])))

ES = ("J@0.5", "재보정 J", "AUROC")
P("## E1-5 ESBL (seed 5개, 학습 기간 85% 모델, 재보정 = 균형 가중 로지스틱)\n")
P("G는 85% 모델의 AUROC 격차다(최종본 표 4.7의 AUROC 격차·정보 손실은 학습 기간 전체 모델의 값으로 출처가 다르다).\n")
for bb, ms in (("XGBoost", ("R", "zf", "mean", "mice", "aug")), ("그룹별 MLP", ("R", "zf", "md", "mmin", "kd"))):
    for g in ("의료·감염 이력", "와상·신경계", "활력징후", "혈액검사"):
        if bb == "그룹별 MLP":
            NM["mmin"] = "재구성 기반 보완"
        block("ESBL", bb, "본문", g, ms, ES, src="`results_v8/esbl/esbl_v8_long.csv` ← esbl_v6_xgb.json·esbl_v6_mlp.json(PC)", title="%s, %s" % (bb, g))
    NM["mmin"] = "MMIN(재구성 기반 보완)"

open(os.path.join(D, "v8_numbers_tables.md"), "w", encoding="utf-8").write("\n".join(out))
print("행 %d개 → v8_long_all.csv / 표 %d줄 → v8_numbers_tables.md" % (len(rows), len(out)))
