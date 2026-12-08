"""추가 실험 v7 — 작업 1·2·4 (MM-IMDb, 학습 없음, CPU, 저장된 로짓)
  python v7_mmimdb_decomp.py --tag A_n5                                         # 서버 ~/Yechan/mmimdb_exp (conda mmimdb)
  python v7_mmimdb_decomp.py --tag A_n3 --kd_seeds siglip=1,2,3                   # SigLIP KD를 seed 1~3으로 제한(이전 분석)
  python v7_mmimdb_decomp.py --tag B --c1dir_clip results/thesis_round/V7/T6_mergedB  # 설정 B(검증 선택)의 CLIP MMIN·KD
  python v7_mmimdb_decomp.py --selftest
규칙: thesis_round/ADDENDUM_v7_prereg.md (작업 1·2·4). 분해·판정은 지시서 11절의 기준 구현(paired_ci, gain_decomposition, excess_over_K)을 그대로 씀.
입력: E2(R), E9(zf·MD, seed 4·5의 γ8·GM), E9H(γ8·GM), MMIN·KD 폴더(기본 V3/C1_mmimdb; SigLIP은 V7/C1_merged_siglip이 있으면 그것).
각 기법은 그 기법이 있는 seed로 zf·R과 짝짓는다(n을 표에 적음). 재보정 = mmimdb_v2_analysis.f1_recal_exact(기존 함수).
출력: results/thesis_round/V7/analysis/v7_mmimdb_decomp_<tag>.json, .png (있으면 시각을 붙인 새 이름)
"""
import os, sys, json, glob, hashlib, time
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmimdb_v2_analysis import f1_at05, f1_recal_exact, auprc, load_run
from mmimdb_v2_mai import pick_alpha

PREREG = "thesis_round/ADDENDUM_v7_prereg.md"
OUT = "results/thesis_round/V7/analysis"
CELLS = (("text", "textmissing", "headi", "R_image_only"), ("image", "imagemissing", "headt", "R_text_only"))
METHODS = ("md", "g8", "gm", "mai", "mmin", "kd")
NAME = {"md": "ModDrop", "g8": "γ8 융합", "gm": "γ8+ModDrop", "mai": "혼합 추론", "mmin": "MMIN", "kd": "KD"}
ALL = [1, 2, 3, 4, 5]


# ---------------- 지시서 11절 기준 구현(그대로) ----------------
def paired_ci(d, level=0.95):
    d = np.asarray(d, dtype=float); n = d.size; mean = d.mean()
    if n < 2:
        return mean, np.nan, np.nan, "n<2"
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    lo, hi = mean - half, mean + half
    verdict = "개선" if lo > 0 else ("악화" if hi < 0 else "구분 불가")
    return mean, lo, hi, verdict


def gain_decomposition(f_m_fixed, f_m_recal, f_zf_fixed, f_zf_recal):
    f_m_fixed, f_m_recal = np.asarray(f_m_fixed), np.asarray(f_m_recal)
    f_zf_fixed, f_zf_recal = np.asarray(f_zf_fixed), np.asarray(f_zf_recal)
    dC = f_m_fixed - f_zf_fixed
    dK = f_m_recal - f_zf_recal
    dT = dC - dK
    assert np.allclose(dC, dK + dT)
    recal_only = f_zf_recal - f_m_fixed
    out = {k: paired_ci(v) for k, v in {"dC": dC, "dK": dK, "dT": dT, "zf_recal_minus_m_fixed": recal_only}.items()}
    out["share_rank"] = (dK.mean() / dC.mean()) if out["dC"][3] != "구분 불가" else None
    return out


def excess_over_K(f_m_recal, f_zf_recal, f_R_recal):
    f_m_recal, f_zf_recal, f_R_recal = map(np.asarray, (f_m_recal, f_zf_recal, f_R_recal))
    K_zf = f_R_recal - f_zf_recal
    dK = f_m_recal - f_zf_recal
    mean, lo, hi, _ = paired_ci(dK - K_zf)
    verdict = "K 안" if hi <= 0 else ("K 초과" if lo > 0 else "K와 구분 불가")
    return {"K_zf": paired_ci(K_zf), "dK": paired_ci(dK), "excess": (mean, lo, hi, verdict)}


# ---------------- 불러오기 ----------------
def load_all(root, bb, c1dir, kd_seeds=None):
    v2 = os.path.join(root, "results/thesis_round/V2")
    core = {"R_image_only": ("E2_mmimdb", "image_only"), "R_text_only": ("E2_mmimdb", "text_only"),
            "zf": ("E9_mmimdb", "zerofill"), "md": ("E9_mmimdb", "moddrop"),
            "g8": ("E9H_mmimdb", "gamma_g8.0"), "gm": ("E9H_mmimdb", "gamma_moddrop_g8.0")}
    runs, seeds = {}, {}
    for k, (d, m) in core.items():
        for s in ALL:
            r = load_run(os.path.join(v2, d, "%s_%s_s%d" % (bb, m, s)))
            if r is None and d == "E9H_mmimdb":
                r2 = load_run(os.path.join(v2, "E9_mmimdb", "%s_%s_s%d" % (bb, m, s)))
                r = r2 if (r2 is not None and "test_headi" in r2[1]) else None
            if r is None:
                sys.exit("★ 없는 기존 run: %s/%s_%s_s%d → 중단" % (d, bb, m, s))
            runs[(k, s)] = r[1]
    for k in ("md", "g8", "gm", "mai"):
        seeds[k] = list(ALL)
    for k in ("mmin", "kd"):
        ss = []
        for s in ALL:
            if k == "kd" and kd_seeds and s not in kd_seeds:
                continue
            r = load_run(os.path.join(root, c1dir, "%s_%s_s%d" % (bb, k, s)))
            if r is not None:
                runs[(k, s)] = r[1]; ss.append(s)
        seeds[k] = ss
    yv, yt = runs[("zf", 1)]["val_y"], runs[("zf", 1)]["test_y"]
    for (k, s), z in runs.items():
        if not (np.array_equal(z["val_y"], yv) and np.array_equal(z["test_y"], yt)):
            sys.exit("★ K3 라벨 불일치 %s s%d → 중단" % (k, s))
    return runs, seeds, yv, yt


def metrics_cell(runs, seeds, yv, yt, nk, hk, rk):
    M = {}
    for s in ALL:
        for tag, key in (("R", rk), ("zf", "zf"), ("md", "md"), ("g8", "g8"), ("gm", "gm")):
            z = runs[(key, s)]
            M[(tag, s)] = {"f": f1_at05(yt, z["test_" + nk]), "x": f1_recal_exact(yv, z["val_" + nk], yt, z["test_" + nk]), "a": auprc(yt, z["test_" + nk])}
        g = runs[("g8", s)]; a, _ = pick_alpha(yv, g["val_" + nk], g["val_" + hk])
        zv, zt = a * g["val_" + hk] + (1 - a) * g["val_" + nk], a * g["test_" + hk] + (1 - a) * g["test_" + nk]
        M[("mai", s)] = {"f": f1_at05(yt, zt), "x": f1_recal_exact(yv, zv, yt, zt), "a": auprc(yt, zt), "alpha": a}
    for k in ("mmin", "kd"):
        for s in seeds[k]:
            z = runs[(k, s)]
            M[(k, s)] = {"f": f1_at05(yt, z["test_" + nk]), "x": f1_recal_exact(yv, z["val_" + nk], yt, z["test_" + nk]), "a": auprc(yt, z["test_" + nk])}
    return M


def fmt(t):
    m, lo, hi, v = t
    return "%+.4f [%+.4f,%+.4f] %s" % (m, lo, hi, v)


def fmt_gap(t):
    """격차·성분(R 대비)용: 판정어 대신 부호 >0 / <0 / ~0"""
    m, lo, hi, v = t
    return "%+.4f [%+.4f,%+.4f] %s" % (m, lo, hi, ">0" if lo > 0 else ("<0" if hi < 0 else "~0"))


def run(root, tag, c1dir_clip, c1dir_siglip, kd_seeds_map):
    pr = os.path.join(root, PREREG); md5 = hashlib.md5(open(pr, "rb").read()).hexdigest() if os.path.exists(pr) else "없음"
    print("=" * 118); print("v7 작업 1·2·4 [%s] | 사전 고정 문서 md5 %s | %s" % (tag, md5, time.strftime("%Y-%m-%d %H:%M:%S"))); print("=" * 118)
    res = {"tag": tag, "prereg_md5": md5, "bb": {}}
    pts = []
    for bb, c1 in (("clip", c1dir_clip), ("siglip", c1dir_siglip)):
        runs, seeds, yv, yt = load_all(root, bb, c1, kd_seeds_map.get(bb))
        print("\n#### [%s] MMIN·KD 폴더 %s | seed: MMIN %s, KD %s" % (bb, c1, seeds["mmin"], seeds["kd"]))
        v5 = sorted(glob.glob(os.path.join(root, "results/thesis_round/V3/v3_compare_mmimdb_%s_seeds12345*.json" % bb)))
        v5 = json.load(open(v5[0], encoding="utf-8")) if v5 else None
        res["bb"][bb] = {"seeds": seeds, "cells": {}}
        for reg, nk, hk, rk in CELLS:
            M = metrics_cell(runs, seeds, yv, yt, nk, hk, rk)
            V = lambda t, k, ss: np.array([M[(t, s)][k] for s in ss])
            cell = {"T1": {}, "T2": {}, "T4": {}, "checks": {}}
            # 점검: zf 평균(seed 1~5)이 v5와 같은지
            if v5 and reg in v5.get("cells", {}):
                ref = v5["cells"][reg]["mean"]["zf"]
                d = max(abs(V("zf", k, ALL).mean() - ref[k]) for k in ("f", "x", "a")); cell["checks"]["zf_vs_v5_maxdiff"] = d
                print("\n[%s %s 결손] zf 평균 v5 대조 최대 |차| %.2e %s" % (bb, reg, d, "통과" if d <= 5e-4 else "★경고(허용 0.0005 초과)"))
            else:
                print("\n[%s %s 결손] v5 json 없음 → zf 대조 생략" % (bb, reg))
            print("  [작업 1] 고정 기준값 이득의 분해 (zf 대비)  ΔC = ΔK + ΔT")
            for m in METHODS:
                ss = seeds[m]
                if len(ss) < 2:
                    print("    %-10s n=%d → 생략" % (NAME[m], len(ss))); continue
                gd = gain_decomposition(V(m, "f", ss), V(m, "x", ss), V("zf", "f", ss), V("zf", "x", ss))
                dG = paired_ci(V(m, "a", ss) - V("zf", "a", ss))
                for s_i in range(len(ss)):      # seed마다 항등식 점검
                    c_, k_ = V(m, "f", ss)[s_i] - V("zf", "f", ss)[s_i], V(m, "x", ss)[s_i] - V("zf", "x", ss)[s_i]
                    assert abs(c_ - (k_ + (c_ - k_))) < 1e-12
                flip = (gd["dC"][3] == "악화" and gd["dK"][3] == "개선") or (gd["dC"][3] == "개선" and gd["dK"][3] == "악화")
                cell["T1"][m] = {"n": len(ss), **{k: gd[k] for k in ("dC", "dK", "dT", "zf_recal_minus_m_fixed")}, "dG": dG,
                                 "share_rank": gd["share_rank"], "sign_flip": flip}
                print("    %-10s n=%d | ΔC %s | ΔK %s | ΔT %s | ΔG %s | zf재보정−m@0.5 %s | ΔK/ΔC %s%s" % (
                    NAME[m], len(ss), fmt(gd["dC"]), fmt(gd["dK"]), fmt(gd["dT"]), fmt(dG), fmt(gd["zf_recal_minus_m_fixed"]),
                    "—" if gd["share_rank"] is None else "%.2f" % gd["share_rank"], "  ★부호 뒤집힘" if flip else ""))
            print("  [작업 2] 재보정 후 이득과 zf의 순위 성분 K  (E = ΔK − K_zf = F(m,ρ) − F(R,ρ); AUPRC도 같은 계산)")
            for m in METHODS:
                ss = seeds[m]
                if len(ss) < 2:
                    continue
                ex = excess_over_K(V(m, "x", ss), V("zf", "x", ss), V("R", "x", ss))
                exa = excess_over_K(V(m, "a", ss), V("zf", "a", ss), V("R", "a", ss))
                cell["T2"][m] = {"n": len(ss), "F1": ex, "AUPRC": exa}
                pts.append({"bb": bb, "reg": reg, "m": m, "K": ex["K_zf"][0], "dK": ex["dK"][0], "G": exa["K_zf"][0], "dG": exa["dK"][0]})
                print("    %-10s n=%d | K_zf %s | ΔK %s | E %s → %s || AUPRC: G_zf %+.4f, ΔG %+.4f, E_G %s → %s" % (
                    NAME[m], len(ss), fmt_gap(ex["K_zf"]), fmt(ex["dK"]), "%+.4f [%+.4f,%+.4f]" % ex["excess"][:3], ex["excess"][3],
                    exa["K_zf"][0], exa["dK"][0], "%+.4f [%+.4f,%+.4f]" % exa["excess"][:3], exa["excess"][3]))
            print("  [작업 4] 참조 모델 R 대비 분해(각 기법과 같은 seed의 R로 짝지음)")
            for m in ("zf",) + METHODS:
                ss = ALL if m == "zf" else seeds[m]
                if len(ss) < 2:
                    continue
                C, K, G = V("R", "f", ss) - V(m, "f", ss), V("R", "x", ss) - V(m, "x", ss), V("R", "a", ss) - V(m, "a", ss)
                cell["T4"][m] = {"n": len(ss), "seeds": ss, "R_mean": {k: float(V("R", k, ss).mean()) for k in "fxa"},
                                 "m_mean": {k: float(V(m, k, ss).mean()) for k in "fxa"},
                                 "C": paired_ci(C), "K": paired_ci(K), "T": paired_ci(C - K), "G": paired_ci(G)}
                print("    %-10s n=%d seed %s | R %.4f/%.4f/%.4f | m %.4f/%.4f/%.4f | C %+.4f K %+.4f T %+.4f G %+.4f" % (
                    NAME.get(m, m), len(ss), ss, *[V("R", k, ss).mean() for k in "fxa"], *[V(m, k, ss).mean() for k in "fxa"],
                    C.mean(), K.mean(), (C - K).mean(), G.mean()))
            res["bb"][bb]["cells"][reg] = cell
    # 요약: 부호 뒤집힘(백본별), 작업 2 판정 개수, K 초과 목록, K 컸는데 ΔK 개선 아님
    print("\n" + "=" * 118); print("요약"); print("=" * 118)
    summ = {"sign_flip": {}, "T2_counts": {}, "K_exceed": [], "K_large_no_gain": []}
    for bb in res["bb"]:
        fl = [(reg, m) for reg, c in res["bb"][bb]["cells"].items() for m, t in c["T1"].items() if t["sign_flip"]]
        summ["sign_flip"][bb] = fl; print("[작업 1] 부호 뒤집힘 %s: %d칸 %s" % (bb, len(fl), fl))
    cnt = {"K 안": 0, "K와 구분 불가": 0, "K 초과": 0}
    for bb in res["bb"]:
        for reg, c in res["bb"][bb]["cells"].items():
            for m, t in c["T2"].items():
                v = t["F1"]["excess"][3]; cnt[v] = cnt.get(v, 0) + 1
                if v == "K 초과":
                    summ["K_exceed"].append((bb, reg, m))
                if t["F1"]["K_zf"][1] > 0 and t["F1"]["dK"][3] != "개선":
                    summ["K_large_no_gain"].append((bb, reg, m, t["F1"]["dK"][3]))
    summ["T2_counts"] = cnt
    print("[작업 2] 판정 개수(재보정 F1): %s" % cnt); print("  K 초과: %s" % summ["K_exceed"])
    print("  K_zf 하한 > 0인데 ΔK가 개선이 아님: %s" % summ["K_large_no_gain"])
    res["summary"] = summ; res["points"] = pts
    return res


def plot(pts, path):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        print("그림 생략(matplotlib 없음):", e); return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (kx, ky, lab) in zip(axes, (("K", "dK", "재보정 F1"), ("G", "dG", "AUPRC"))):
        for p in pts:
            mk = {"clip": "o", "siglip": "s"}[p["bb"]]; col = {"text": "tab:blue", "image": "tab:orange"}[p["reg"]]
            ax.scatter(p[kx], p[ky], marker=mk, c=col); ax.annotate(p["m"], (p[kx], p[ky]), fontsize=7)
        lim = max(0.01, max(max(abs(p[kx]), abs(p[ky])) for p in pts)) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8); ax.axhline(0, c="gray", lw=0.5); ax.axvline(0, c="gray", lw=0.5)
        ax.set_xlabel("zf component vs R (%s)" % ("K_zf" if kx == "K" else "G_zf")); ax.set_ylabel("gain over zf (%s)" % ky)
        ax.set_title(lab + " | o CLIP, s SigLIP | blue text-missing, orange image-missing", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); print("그림 저장:", path)


def selftest():
    import tempfile, shutil
    ok = []
    a = np.array([0.30, 0.31, 0.29, 0.32, 0.30]); b = a - 0.05
    g = gain_decomposition(a + 0.10, a + 0.02, b, b + 0.06)
    ok.append(np.isclose(g["dC"][0], 0.15) and np.isclose(g["dK"][0], 0.01) and g["share_rank"] is not None)
    e = excess_over_K(a + 0.02, a, a + 0.10); ok.append(e["excess"][3] == "K 안")
    e2 = excess_over_K(a + 0.20 + np.array([0, .001, -.001, .002, 0]), a, a + 0.10); ok.append(e2["excess"][3] == "K 초과")
    # 가짜 트리로 전체 경로
    r0 = np.random.RandomState(1); L, NV, NT = 23, 1500, 2500; pv = np.linspace(0.03, 0.4, L)
    root = tempfile.mkdtemp(prefix="v7d_")
    for d in ("V2/E2_mmimdb", "V2/E9_mmimdb", "V2/E9H_mmimdb", "V3/C1_mmimdb"):
        os.makedirs(os.path.join(root, "results/thesis_round", d))
    yv = (r0.rand(NV, L) < pv).astype(np.float32); yt = (r0.rand(NT, L) < pv).astype(np.float32)
    cal = lambda yy, mu, rng, sh=0.0: mu * (yy * mu + rng.randn(*yy.shape)) - mu ** 2 / 2 + np.log(pv / (1 - pv)) + sh
    def write(d, name, s, V, T, bb):
        arr = {"val_y": yv, "test_y": yt}
        for k in V:
            arr["val_" + k], arr["test_" + k] = V[k].astype(np.float32), T[k].astype(np.float32)
        stem = os.path.join(root, "results/thesis_round", d, "%s_%s_s%d" % (bb, name, s))
        np.savez_compressed(stem + "_logits.npz", **arr); json.dump({"config": {}, "eval": {}}, open(stem + ".json", "w"))
    for bb in ("clip", "siglip"):
        for s in ALL:
            rng = np.random.RandomState(50 + s)
            G = {nm: (cal(yv, mu, rng, sh), cal(yt, mu, rng, sh)) for nm, mu, sh in (("good", 2.0, 0), ("mid", 1.2, 0), ("bad", 1.2, -2.0))}
            P = lambda tm, im, i: {"full": G["good"][i], "textmissing": tm[i], "imagemissing": im[i]}
            write("V2/E2_mmimdb", "image_only", s, P(G["good"], G["mid"], 0), P(G["good"], G["mid"], 1), bb)
            write("V2/E2_mmimdb", "text_only", s, P(G["mid"], G["good"], 0), P(G["mid"], G["good"], 1), bb)
            write("V2/E9_mmimdb", "zerofill", s, P(G["bad"], G["mid"], 0), P(G["bad"], G["mid"], 1), bb)
            write("V2/E9_mmimdb", "moddrop", s, P(G["mid"], G["mid"], 0), P(G["mid"], G["mid"], 1), bb)
            for nm in ("gamma_g8.0", "gamma_moddrop_g8.0"):
                write("V2/E9H_mmimdb", nm, s, dict(P(G["mid"], G["mid"], 0), headi=G["good"][0], headt=G["mid"][0]),
                      dict(P(G["mid"], G["mid"], 1), headi=G["good"][1], headt=G["mid"][1]), bb)
            write("V3/C1_mmimdb", "mmin", s, P(G["bad"], G["mid"], 0), P(G["bad"], G["mid"], 1), bb)
            if bb == "clip" or s <= 3:
                write("V3/C1_mmimdb", "kd", s, P(G["mid"], G["mid"], 0), P(G["mid"], G["mid"], 1), bb)
    r = run(root, "selftest", "results/thesis_round/V3/C1_mmimdb", "results/thesis_round/V3/C1_mmimdb", {})
    shutil.rmtree(root, ignore_errors=True)
    t1 = r["bb"]["clip"]["cells"]["text"]["T1"]
    ok.append(abs(t1["mmin"]["dC"][0]) < 1e-12)                          # MMIN = zf
    ok.append(t1["md"]["dC"][3] == "개선" and t1["md"]["dT"][3] == "개선")  # 기준값만 고친 모델 → ΔT가 이득의 대부분
    ok.append(r["bb"]["siglip"]["seeds"]["kd"] == [1, 2, 3] and r["bb"]["siglip"]["cells"]["text"]["T4"]["kd"]["n"] == 3)
    print("\n자체 시험:", ok); print("자체 시험 판정:", "모두 통과" if all(ok) else "★실패")
    return all(ok)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    tag = opt("--tag", "A")
    merged = "results/thesis_round/V7/C1_merged_siglip"
    c1s = opt("--c1dir_siglip", merged if os.path.isdir(merged) else "results/thesis_round/V3/C1_mmimdb")
    c1c = opt("--c1dir_clip", "results/thesis_round/V3/C1_mmimdb")
    kdm = {}
    if "--kd_seeds" in sys.argv:
        for part in opt("--kd_seeds", "").split(";"):
            b, ss = part.split("="); kdm[b] = [int(x) for x in ss.split(",")]
    r = run(".", tag, c1c, c1s, kdm)
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, "v7_mmimdb_decomp_%s" % tag)
    if os.path.exists(base + ".json"):
        base += "_" + time.strftime("%Y%m%d_%H%M%S")
    json.dump(r, open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    plot(r["points"], base + ".png")
    print("결과 저장:", base + ".json"); print("=== ALL DONE (v7 작업 1·2·4 %s) ===" % tag)
