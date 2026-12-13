# -*- coding: utf-8 -*-
"""v7 결과보고용 표 생성기. 집계 json만 읽는다(개별 예측·환자 자료 없음).
사용: python v7_report_tables.py <analysis 폴더> [작업 8 json 이름] > tables.md
"""
import json, os, sys

A = sys.argv[1] if len(sys.argv) > 1 else "results/thesis_round/V7/analysis"
J = lambda f: json.load(open(os.path.join(A, f), encoding="utf-8"))
NM = {"zf": "zf", "md": "ModDrop", "g8": "γ8 융합", "gm": "γ8+ModDrop", "mai": "혼합 추론", "mmin": "MMIN(재구성 기반 보완)",
      "kd": "KD", "head": "γ8 보조 분류기만", "R": "참조 R", "zfe": "zf-η", "g8e": "γ8-η 융합"}
BBN = {"clip": "CLIP", "siglip": "SigLIP"}
CN = {"text": "텍스트 결손", "image": "영상 결손", "meta": "메타 결손"}


def v(x, d=3):
    s = "%+.*f" % (d, x)
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def ci(c, verdict=True):
    if c is None:
        return "—"
    s = "%s [%s, %s]" % (v(c[0]), v(c[1]), v(c[2]))
    return s + (" " + c[3] if verdict and len(c) > 3 else "")


def gapv(c):  # R 대비 격차 C/K/T/G: 0과의 비교로 표기
    lo, hi = c[1], c[2]
    tag = ">0" if lo > 0 else ("<0" if hi < 0 else "~0")
    return "%s [%s, %s] %s" % (v(c[0]), v(c[1]), v(c[2]), tag)


def m3(d):
    return "%.3f / %.3f / %.3f" % (d["f"], d["x"], d["a"])


out = []
P = out.append

# ---------------- 작업 1·2·4 MM-IMDb ----------------
D5 = J("v7_mmimdb_decomp_A_n5.json")
D3 = J("v7_mmimdb_decomp_A_n3.json")
P("## [표] 작업 1 MM-IMDb — 고정 기준값 이득의 분해 (zf 대비, 설정 A, n=5)\n")
for bb in ("clip", "siglip"):
    for cell in ("text", "image"):
        T1 = D5["bb"][bb]["cells"][cell]["T1"]
        P("**%s, %s**\n" % (BBN[bb], CN[cell]))
        P("| 방법 | n | ΔC (F1@0.5 이득) | ΔK (재보정 F1 이득) | ΔT = ΔC − ΔK | ΔG (AUPRC 이득) | zf 재보정 − m@0.5 | ΔK/ΔC | 부호 뒤집힘 |")
        P("|---|---|---|---|---|---|---|---|---|")
        for m, r in T1.items():
            sr = "—" if r.get("share_rank") is None else "%.2f" % r["share_rank"]
            P("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (NM[m], r["n"], ci(r["dC"]), ci(r["dK"]), ci(r["dT"]), ci(r["dG"]),
                                                              ci(r["zf_recal_minus_m_fixed"]), sr, "예" if r["sign_flip"] else "아니오"))
        P("")

P("## [표] 작업 2 MM-IMDb — ΔK와 K_zf 비교 (E = ΔK − K_zf = F(m,ρ) − F(R,ρ), n=5)\n")
for met in ("F1", "AUPRC"):
    P("**지표: %s**\n" % ("재보정 F1" if met == "F1" else "AUPRC"))
    P("| 백본 | 결손 | 방법 | n | K_zf | Δ | E [95% CI] | 판정 |")
    P("|---|---|---|---|---|---|---|---|")
    for bb in ("clip", "siglip"):
        for cell in ("text", "image"):
            T2 = D5["bb"][bb]["cells"][cell]["T2"]
            for m, r in T2.items():
                q = r[met]
                P("| %s | %s | %s | %d | %s | %s | %s | %s |" % (BBN[bb], CN[cell], NM[m], r["n"], ci(q["K_zf"], False), ci(q["dK"], False),
                                                           ci(q["excess"], False), q["excess"][3]))
    P("")
P("판정 집계(재보정 F1 기준): %s\n" % D5["summary"]["T2_counts"])
P("K_zf 하한 > 0인데 ΔK가 개선이 아닌 칸: %s\n" % D5["summary"]["K_large_no_gain"])

P("## [표] 작업 4 SigLIP KD n=5 (R 대비 격차)\n")
P("| 결손 | n | m: F1@0.5 / 재보정 / AUPRC | C | K | T | G |")
P("|---|---|---|---|---|---|---|")
for cell in ("text", "image"):
    r = D5["bb"]["siglip"]["cells"][cell]["T4"]["kd"]
    P("| %s | %d | %s | %s | %s | %s | %s |" % (CN[cell], r["n"], m3(r["m_mean"]), gapv(r["C"]), gapv(r["K"]), gapv(r["T"]), gapv(r["G"])))
P("")
P("## [표] 작업 4 비교 — 설정 A, n=3 → n=5 판정이 바뀐 칸 (작업 1·2)\n")
P("| 백본 | 결손 | 방법 | 항목 | n=3 | n=5 |")
P("|---|---|---|---|---|---|")
nchg = 0
for bb in ("clip", "siglip"):
    for cell in ("text", "image"):
        a, b = D3["bb"][bb]["cells"][cell], D5["bb"][bb]["cells"][cell]
        for m in b["T1"]:
            for k in ("dC", "dK", "dT", "dG", "zf_recal_minus_m_fixed"):
                x, y = a["T1"][m][k], b["T1"][m][k]
                if x[3] != y[3]:
                    nchg += 1
                    P("| %s | %s | %s | 작업1 %s | %s (n=%d) | %s (n=%d) |" % (BBN[bb], CN[cell], NM[m], k, ci(x), a["T1"][m]["n"], ci(y), b["T1"][m]["n"]))
            for met in ("F1", "AUPRC"):
                x, y = a["T2"][m][met]["excess"], b["T2"][m][met]["excess"]
                if x[3] != y[3]:
                    nchg += 1
                    P("| %s | %s | %s | 작업2 E(%s) | %s (n=%d) | %s (n=%d) |" % (BBN[bb], CN[cell], NM[m], met, ci(x), a["T2"][m]["n"], ci(y), b["T2"][m]["n"]))
P("\n판정이 바뀐 칸 수: %d\n" % nchg)
P("SigLIP KD 평균값 n=3 → n=5 (작업 1 ΔC / ΔK):\n")
for cell in ("text", "image"):
    a, b = D3["bb"]["siglip"]["cells"][cell]["T1"]["kd"], D5["bb"]["siglip"]["cells"][cell]["T1"]["kd"]
    P("- %s: ΔC %s → %s, ΔK %s → %s" % (CN[cell], ci(a["dC"]), ci(b["dC"]), ci(a["dK"]), ci(b["dK"])))
P("")

# ---------------- 작업 3 + PAD 작업 1·2 ----------------
PD = J("v7_pad_decomp.json")["cells"]
NP = 5
P("## [표] 작업 3 PAD — R 대비 분해 (단위: 폴드 5개, 폴드마다 seed 0~2 평균, n=5)\n")
for cell in ("image", "meta"):
    c = PD[cell]
    P("**%s** (R의 argmax F1 / 재보정 F1 / AUROC = %.3f / %.3f / %.3f)\n" % (CN[cell], c["mean"]["R"]["f"], c["mean"]["R"]["x"], c["mean"]["R"]["a"]))
    P("| 방법 | n | argmax F1 / 재보정 F1 / AUROC | C | K | T | G(AUROC) |")
    P("|---|---|---|---|---|---|---|")
    for m, r in c["T3"].items():
        P("| %s | %d | %s | %s | %s | %s | %s |" % (NM[m], NP, m3(c["mean"][m]), gapv(r["C"]), gapv(r["K"]), gapv(r["T"]), gapv(r["G"])))
    P("")
    P("재보정의 불안정성 점검\n")
    P("| 모델 | n | 재보정 이득(test) | val 이득 − test 이득 | K·G 부호 평균 일치 | 폴드별 부호 일치 비율 |")
    P("|---|---|---|---|---|---|")
    for m, r in c["instab"].items():
        sa = r.get("sign_mean_agree")
        P("| %s | %d | %s | %s | %s | %s |" % (NM[m], NP, ci(r["recal_gain_test"]), ci(r["val_minus_test_gain"]),
                                              "—" if sa is None else ("예" if sa else "아니오"),
                                              "—" if r.get("sign_fold_agree_frac") is None else "%.0f%%" % (100 * r["sign_fold_agree_frac"])))
    P("")
    P("PAD 작업 1 (zf 대비)\n")
    P("| 방법 | n | ΔC | ΔK | ΔT | ΔG(AUROC) | zf 재보정 − m@argmax |")
    P("|---|---|---|---|---|---|---|")
    for m, r in c["T1"].items():
        P("| %s | %d | %s | %s | %s | %s | %s |" % (NM[m], NP, ci(r["dC"]), ci(r["dK"]), ci(r["dT"]), ci(r["dG"]), ci(r["zf_recal_minus_m_fixed"])))
    P("")
    P("PAD 작업 2\n")
    P("| 방법 | n | 지표 | K_zf | Δ | E | 판정 |")
    P("|---|---|---|---|---|---|---|")
    for m, r in c["T2"].items():
        for met in ("F1", "AUROC"):
            q = r[met]
            P("| %s | %d | %s | %s | %s | %s | %s |" % (NM[m], NP, met, ci(q["K_zf"], False), ci(q["dK"], False), ci(q["excess"], False), q["excess"][3]))
    P("")

# ---------------- 작업 7 ----------------
FR = J("v7_frozen.json")
P("## [표] 작업 7 두 인코더 고정 vs 본문(영상 미세조정) 설정\n")
for bb in ("clip", "siglip"):
    n = len(FR[bb]["seeds"])
    for cell in ("text", "image"):
        c = FR[bb]["cells"][cell]
        for st, stn in (("frozen", "두 인코더 고정"), ("main", "본문")):
            rows = c[st]["rows"]
            P("**%s, %s, %s 설정** (R: %s)\n" % (BBN[bb], CN[cell], stn, m3(rows["R"]["mean"])))
            P("| 모델 | n | F1@0.5 / 재보정 / AUPRC | C | K | T | G |")
            P("|---|---|---|---|---|---|---|")
            for m, r in rows.items():
                if m == "R":
                    continue
                P("| %s | %d | %s | %s | %s | %s | %s |" % (NM[m], n, m3(r["mean"]), gapv(r["C"]), gapv(r["K"]), gapv(r["T"]), gapv(r["G"])))
            P("")
            P("| 비교 | n | 재보정 F1 | AUPRC |")
            P("|---|---|---|---|")
            for k, q in c[st]["cmp"].items():
                P("| %s | %d | %s | %s |" % (k, n, ci(q["x"]), ci(q["a"])))
            P("")
        if "prediction_check" in c:
            p = c["prediction_check"]
            P("사전 고정 예측 판정: **%s** (경로 조건 %s / 모달 조건 %s)\n" % (p["verdict"], p["path"], p["modal"]))
        rf = c["R_finetune_contrib"]
        P("참조 R의 본문 − 고정: F1@0.5 %s, 재보정 %s, AUPRC %s\n" % (v(rf["f"]), v(rf["x"]), v(rf["a"])))

# ---------------- 작업 8 ----------------
ET = J(sys.argv[2] if len(sys.argv) > 2 else "v7_eta.json")  # 작업 8 json(기본 n=4 파일)
n = len(ET["seeds"])
P("## [표] 작업 8 학습 결손(CLIP, 30%%) — seed %s, n=%d\n" % (ET["seeds"], n))
for cell in ("text", "image"):
    c = ET["cells"][cell]
    for tb, tbn in (("Re", "R-η 기준"), ("Rm", "본문 R 기준")):
        rows = c["tables"][tb]
        P("**%s, %s** (R: %s)\n" % (CN[cell], tbn, m3(rows["R"]["mean"])))
        P("| 모델 | n | F1@0.5 / 재보정 / AUPRC | C | K | T | G |")
        P("|---|---|---|---|---|---|---|")
        for m, r in rows.items():
            if m == "R":
                continue
            nmx = {"zf": "본문 zf", "md": "본문 ModDrop"}.get(m, NM[m])
            P("| %s | %d | %s | %s | %s | %s | %s |" % (nmx, n, m3(r["mean"]), gapv(r["C"]), gapv(r["K"]), gapv(r["T"]), gapv(r["G"])))
        P("")
    P("**%s, 이득의 분해 (ΔC = ΔK + ΔT, 본문 R 기준)**\n" % CN[cell])
    P("| 비교 | n | ΔC | ΔK | ΔT | ΔG |")
    P("|---|---|---|---|---|---|")
    for k, r in c["decomp"].items():
        P("| %s | %d | %s | %s | %s | %s |" % (k, n, ci(r["dC"]), ci(r["dK"]), ci(r["dT"]), ci(r["dG"])))
    P("")
P("**결손 없는 조건 (본문 zf 대비)**\n")
P("| 모델 | n | F1@0.5 | 재보정 F1 | AUPRC |")
P("|---|---|---|---|---|")
for k, r in ET["full"].items():
    P("| %s − 본문 zf | %d | %s | %s | %s |" % (k, n, ci(r["f"]), ci(r["x"]), ci(r["a"])))
P("\n학습 결손 표본 수(seed 1): %s\n" % ET["counts_example"])
print("\n".join(out))
