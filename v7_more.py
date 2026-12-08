"""추가 실험 v7 — 작업 6.3 설정 선택 / 작업 7 두 인코더 고정 분석 / 작업 8 학습 결손 분석 (학습 없음, CPU, 저장된 로짓)
  python v7_more.py select            # 작업 6.3: val 기준 설정 선택 → V7/T6_cfg/selection.json, selection.env
  python v7_more.py frozen            # 작업 7
  python v7_more.py eta               # 작업 8
  python v7_more.py --selftest
규칙: thesis_round/ADDENDUM_v7_prereg.md. 재보정·지표는 mmimdb_v2_analysis의 기존 함수, CI·판정은 v7_mmimdb_decomp.paired_ci.
"""
import os, sys, json, hashlib, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmimdb_v2_analysis import f1_at05, f1_recal_exact, auprc, load_run
from mmimdb_v2_mai import pick_alpha
from v7_mmimdb_decomp import paired_ci, gain_decomposition, fmt, fmt_gap

PREREG = "thesis_round/ADDENDUM_v7_prereg.md"
V2, V3, V7 = "results/thesis_round/V2", "results/thesis_round/V3", "results/thesis_round/V7"
OUT = V7 + "/analysis"
CELLS = (("text", "textmissing", "headi", "image_only"), ("image", "imagemissing", "headt", "text_only"))
CFG = {"mmin": ("lam_rec", ("0.3", "1.0", "3.0")), "kd": ("kd_w", ("0.3", "1.0", "3.0"))}
HEADS_GAP_PATH = 0.02   # 작업 7: 보조 − 융합 AUPRC '뚜렷이 양수'의 기준(사전 고정: 본문 텍스트 결손 0.007~0.008과 영상 결손 0.042 사이)


def md5():
    p = PREREG
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "없음"


def save(obj, name):
    os.makedirs(OUT, exist_ok=True); base = os.path.join(OUT, name)
    if os.path.exists(base + ".json"):
        base += "_" + time.strftime("%Y%m%d_%H%M%S")
    json.dump(obj, open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("결과 저장:", base + ".json")


# ---------------- 작업 6.3 ----------------
def val_score(z):
    yv = z["val_y"]
    return float(np.mean([auprc(yv, z["val_textmissing"]), auprc(yv, z["val_imagemissing"])]))


def select(root="."):
    print("=" * 100); print("v7 작업 6.3 설정 선택(CLIP, seed 1, val의 두 결손 조건 macro AUPRC 평균) | md5 %s | %s" % (md5(), time.strftime("%F %T"))); print("=" * 100)
    out, env = {}, []
    for m, (k, vals) in CFG.items():
        sc = {}
        for v in vals:
            stem = os.path.join(root, V3, "C1_mmimdb", "clip_%s_s1" % m) if v == "1.0" else os.path.join(root, V7, "T6_cfg", "clip_%s_%s%s_s1" % (m, k, v))
            r = load_run(stem)
            sc[v] = None if r is None else val_score(r[1])
        print("  %s %s: %s" % (m, k, {v: (None if s is None else round(s, 5)) for v, s in sc.items()}))
        if sc["1.0"] is None or any(s is None for s in sc.values()):
            chosen, why = "1.0", "없는 run이 있어 기존 설정 유지(보수적)"
        else:
            best = max(sc, key=lambda v: sc[v])
            chosen, why = (best, "val 최대") if sc[best] - sc["1.0"] > 1e-9 else ("1.0", "기존 설정이 최대이거나 차 ≤ 1e-9")
        print("    → 선택 %s=%s (%s)" % (k, chosen, why))
        out[m] = {"key": k, "scores": sc, "chosen": chosen, "why": why}; env.append("SEL_%s=%s" % (m, chosen))
    os.makedirs(os.path.join(root, V7, "T6_cfg"), exist_ok=True)
    json.dump(out, open(os.path.join(root, V7, "T6_cfg", "selection.json"), "w"), indent=2)
    open(os.path.join(root, V7, "T6_cfg", "selection.env"), "w").write("\n".join(env) + "\n")
    print("선택 저장: %s/T6_cfg/selection.env" % V7)
    return out


# ---------------- 공통 계산 ----------------
def cell_metrics(yv, yt, z, key):
    return {"f": f1_at05(yt, z["test_" + key]), "x": f1_recal_exact(yv, z["val_" + key], yt, z["test_" + key]), "a": auprc(yt, z["test_" + key])}


def table(M, seeds, tags, names, R="R"):
    V = lambda t, k: np.array([M[(t, s)][k] for s in seeds])
    rows = {}
    print("  %-22s %8s %8s %8s | %-26s %-26s %-26s %-26s" % ("모델", "F1@0.5", "재보정", "AUPRC", "C", "K", "T", "G"))
    for t in tags:
        mm = {k: float(V(t, k).mean()) for k in "fxa"}
        if t == R:
            print("  %-22s %8.4f %8.4f %8.4f |" % (names[t], mm["f"], mm["x"], mm["a"])); rows[t] = {"mean": mm}; continue
        C, K, G = V(R, "f") - V(t, "f"), V(R, "x") - V(t, "x"), V(R, "a") - V(t, "a")
        d = {"C": paired_ci(C), "K": paired_ci(K), "T": paired_ci(C - K), "G": paired_ci(G)}
        rows[t] = {"mean": mm, **d}
        print("  %-22s %8.4f %8.4f %8.4f | %-26s %-26s %-26s %-26s" % (names[t], mm["f"], mm["x"], mm["a"], fmt_gap(d["C"]), fmt_gap(d["K"]), fmt_gap(d["T"]), fmt_gap(d["G"])))
    return rows


def main_runs(root, bb, s):
    """본문 설정(영상 미세조정)의 로짓: R(E2), zf·MD(E9), γ8·GM(E9H, seed 4·5는 E9)"""
    g = {}
    for k, (d, m) in {"R_image_only": ("E2_mmimdb", "image_only"), "R_text_only": ("E2_mmimdb", "text_only"), "zf": ("E9_mmimdb", "zerofill"),
                      "md": ("E9_mmimdb", "moddrop"), "g8": ("E9H_mmimdb", "gamma_g8.0"), "gm": ("E9H_mmimdb", "gamma_moddrop_g8.0")}.items():
        r = load_run(os.path.join(root, V2, d, "%s_%s_s%d" % (bb, m, s)))
        if r is None and d == "E9H_mmimdb":
            r2 = load_run(os.path.join(root, V2, "E9_mmimdb", "%s_%s_s%d" % (bb, m, s)))
            r = r2 if (r2 is not None and "test_headi" in r2[1]) else None
        g[k] = None if r is None else r[1]
    return g


# ---------------- 작업 7 ----------------
def frozen(root="."):
    print("=" * 118); print("v7 작업 7 두 인코더 고정 | md5 %s | %s" % (md5(), time.strftime("%F %T"))); print("=" * 118)
    names = {"R": "참조 R", "zf": "zf", "md": "ModDrop", "g8": "γ8 융합", "gm": "γ8+ModDrop", "mai": "혼합 추론", "head": "γ8 보조 분류기만"}
    files = {"R_image_only": "image_only", "R_text_only": "text_only", "zf": "zerofill", "md": "moddrop", "g8": "gamma_g8.0", "gm": "gamma_moddrop_g8.0"}
    res = {}
    for bb in ("clip", "siglip"):
        d = os.path.join(root, V7, "T7_frozen_" + bb)
        seeds = [s for s in range(1, 6) if all(load_run(os.path.join(d, "%s_%s_s%d" % (bb, f, s))) is not None for f in files.values())]
        print("\n#### [%s] 고정 설정 완료 seed %s" % (bb, seeds))
        if len(seeds) < 2:
            print("  seed 2개 미만 → 생략"); continue
        FZ = {(k, s): load_run(os.path.join(d, "%s_%s_s%d" % (bb, f, s)))[1] for k, f in files.items() for s in seeds}
        MA = {s: main_runs(root, bb, s) for s in seeds}
        res[bb] = {"seeds": seeds, "cells": {}}
        for reg, nk, hk, rk in CELLS:
            out = {}
            for setting, src in (("frozen", lambda k, s: FZ[(k, s)]), ("main", lambda k, s: MA[s][k])):
                M = {}
                for s in seeds:
                    yv, yt = src("zf", s)["val_y"], src("zf", s)["test_y"]
                    for t, k in (("R", "R_" + rk), ("zf", "zf"), ("md", "md"), ("g8", "g8"), ("gm", "gm")):
                        M[(t, s)] = cell_metrics(yv, yt, src(k, s), nk)
                    g = src("g8", s)
                    M[("head", s)] = cell_metrics(yv, yt, g, hk)
                    a, _ = pick_alpha(yv, g["val_" + nk], g["val_" + hk])
                    zv, zt = a * g["val_" + hk] + (1 - a) * g["val_" + nk], a * g["test_" + hk] + (1 - a) * g["test_" + nk]
                    M[("mai", s)] = {"f": f1_at05(yt, zt), "x": f1_recal_exact(yv, zv, yt, zt), "a": auprc(yt, zt)}
                print("\n[%s %s 결손 | %s 설정] R = %s" % (bb, reg, "두 인코더 고정" if setting == "frozen" else "본문(영상 미세조정)", rk))
                rows = table(M, seeds, ("R", "zf", "md", "g8", "gm", "mai", "head"), names)
                V = lambda t, k: np.array([M[(t, s)][k] for s in seeds])
                cmp = {}
                for a_, b_, lab in (("md", "zf", "ModDrop − zf"), ("g8", "zf", "γ8 융합 − zf"), ("head", "g8", "보조 − 융합(γ8 모델)")):
                    cmp[lab] = {"x": paired_ci(V(a_, "x") - V(b_, "x")), "a": paired_ci(V(a_, "a") - V(b_, "a"))}
                    print("  %-22s 재보정 F1 %s | AUPRC %s" % (lab, fmt(cmp[lab]["x"]), fmt(cmp[lab]["a"])))
                out[setting] = {"rows": rows, "cmp": cmp}
            # 사전 고정 예측 대조: 텍스트 결손 셀(영상이 남음)
            if reg == "text":
                c = out["frozen"]["cmp"]
                path_ok = c["ModDrop − zf"]["x"][3] == "개선" and c["보조 − 융합(γ8 모델)"]["a"][1] > 0 and c["보조 − 융합(γ8 모델)"]["a"][0] >= HEADS_GAP_PATH
                modal_ok = c["γ8 융합 − zf"]["x"][3] == "개선" and c["ModDrop − zf"]["x"][3] == "구분 불가" and c["보조 − 융합(γ8 모델)"]["a"][0] < HEADS_GAP_PATH
                v = "경로 가설과 맞음" if (path_ok and not modal_ok) else ("모달 가설과 맞음" if (modal_ok and not path_ok) else "어느 가설도 지지하지 않음")
                out["prediction_check"] = {"path": path_ok, "modal": modal_ok, "verdict": v}
                print("  ▶ 사전 고정 예측(텍스트 결손, 고정 설정): %s (경로 조건 %s / 모달 조건 %s, 보조−융합 기준 %.2f)" % (v, path_ok, modal_ok, HEADS_GAP_PATH))
            rf, rm = out["frozen"]["rows"]["R"]["mean"], out["main"]["rows"]["R"]["mean"]
            out["R_finetune_contrib"] = {k: rm[k] - rf[k] for k in "fxa"}
            print("  참조 R(%s): 본문 − 고정 = F1@0.5 %+.4f, 재보정 %+.4f, AUPRC %+.4f%s" % (rk, *[rm[k] - rf[k] for k in "fxa"],
                  "  (텍스트 결손의 고정 R(영상만)은 고정 특징 위 선형 투영+선형 분류기 → 선형 참조 L과 같은 함수족)" if reg == "text" else ""))
            res[bb]["cells"][reg] = out
    save(res, "v7_frozen"); return res


# ---------------- 작업 8 ----------------
def eta(root="."):
    print("=" * 118); print("v7 작업 8 학습 결손(CLIP, 30%%) | md5 %s | %s" % (md5(), time.strftime("%F %T"))); print("=" * 118)
    d = os.path.join(root, V7, "T8_eta"); bb = "clip"
    files = {"Re_image_only": "image_only", "Re_text_only": "text_only", "zfe": "zerofill", "g8e": "gamma_g8.0"}
    seeds = [s for s in range(1, 6) if all(load_run(os.path.join(d, "%s_%s_s%d" % (bb, f, s))) is not None for f in files.values())]
    print("완료 seed %s" % seeds)
    if len(seeds) < 2:
        print("seed 2개 미만 → 생략"); return None
    E = {(k, s): load_run(os.path.join(d, "%s_%s_s%d" % (bb, f, s)))[1] for k, f in files.items() for s in seeds}
    MA = {s: main_runs(root, bb, s) for s in seeds}
    names = {"R": "참조 R", "zfe": "zf-η", "g8e": "γ8-η 융합", "zf": "본문 zf", "md": "본문 ModDrop"}
    res = {"seeds": seeds, "cells": {}}
    for reg, nk, hk, rk in CELLS:
        M = {}
        for s in seeds:
            yv, yt = MA[s]["zf"]["val_y"], MA[s]["zf"]["test_y"]
            M[("Re", s)] = cell_metrics(yv, yt, E[("Re_" + rk, s)], nk); M[("Rm", s)] = cell_metrics(yv, yt, MA[s]["R_" + rk], nk)
            for t in ("zfe", "g8e"):
                M[(t, s)] = cell_metrics(yv, yt, E[(t, s)], nk)
            for t in ("zf", "md"):
                M[(t, s)] = cell_metrics(yv, yt, MA[s][t], nk)
        out = {}
        for rkey, lab in (("Re", "R-η 기준"), ("Rm", "본문 R 기준")):
            print("\n[%s 결손 | %s] R = %s" % (reg, lab, rk))
            MM = dict(M); [MM.__setitem__(("R", s), M[(rkey, s)]) for s in seeds]
            out[rkey] = table(MM, seeds, ("R", "zfe", "g8e", "zf", "md"), names)
        V = lambda t, k: np.array([M[(t, s)][k] for s in seeds])
        print("  [이득의 분해] ΔC = ΔK + ΔT")
        dec = {}
        for a_, b_, lab in (("zfe", "zf", "zf-η − 본문 zf"), ("g8e", "zf", "γ8-η − 본문 zf"), ("md", "zf", "본문 ModDrop − 본문 zf"), ("zfe", "md", "zf-η − 본문 ModDrop")):
            gd = gain_decomposition(V(a_, "f"), V(a_, "x"), V(b_, "f"), V(b_, "x")); dG = paired_ci(V(a_, "a") - V(b_, "a"))
            dec[lab] = {**{k: gd[k] for k in ("dC", "dK", "dT")}, "dG": dG}
            print("    %-24s ΔC %s | ΔK %s | ΔT %s | ΔG %s" % (lab, fmt(gd["dC"]), fmt(gd["dK"]), fmt(gd["dT"]), fmt(dG)))
        res["cells"][reg] = {"tables": out, "decomp": dec}
    print("\n[결손 없는 조건] (zf 대비 재보정 F1·AUPRC)")
    full = {}
    for t, lab in (("zfe", "zf-η"), ("g8e", "γ8-η 융합")):
        F = lambda s, src: cell_metrics(MA[s]["zf"]["val_y"], MA[s]["zf"]["test_y"], src, "full")
        A = [F(s, E[(t, s)]) for s in seeds]; B = [F(s, MA[s]["zf"]) for s in seeds]
        full[lab] = {k: paired_ci(np.array([a[k] for a in A]) - np.array([b[k] for b in B])) for k in "fxa"}
        print("  %-10s − 본문 zf: F1@0.5 %s | 재보정 %s | AUPRC %s" % (lab, fmt(full[lab]["f"]), fmt(full[lab]["x"]), fmt(full[lab]["a"])))
    res["full"] = full
    cnt = json.load(open(os.path.join(d, "clip_zerofill_s%d.json" % seeds[0]), encoding="utf-8")).get("train_missing_counts")
    print("학습 결손 표본 수(seed %d): %s | 이 설정은 결손율 하나(30%%)와 백본 하나(CLIP)만 다룸" % (seeds[0], cnt))
    res["counts_example"] = cnt
    save(res, "v7_eta"); return res


# ---------------- 자체 시험 ----------------
def selftest():
    import tempfile, shutil
    ok = []; cwd = os.getcwd()
    r0 = np.random.RandomState(1); L, NV, NT = 23, 1200, 2000; pv = np.linspace(0.03, 0.4, L)
    root = tempfile.mkdtemp(prefix="v7m_")
    yv = (r0.rand(NV, L) < pv).astype(np.float32); yt = (r0.rand(NT, L) < pv).astype(np.float32)
    cal = lambda yy, mu, rng: mu * (yy * mu + rng.randn(*yy.shape)) - mu ** 2 / 2 + np.log(pv / (1 - pv))
    def write(dirp, name, V, T, extra=None):
        os.makedirs(dirp, exist_ok=True); arr = {"val_y": yv, "test_y": yt}
        for k in V:
            arr["val_" + k], arr["test_" + k] = V[k].astype(np.float32), T[k].astype(np.float32)
        np.savez_compressed(os.path.join(dirp, name + "_logits.npz"), **arr)
        json.dump(dict({"config": {}, "eval": {}}, **(extra or {})), open(os.path.join(dirp, name + ".json"), "w"))
    for s in range(1, 6):
        rng = np.random.RandomState(20 + s)
        G = {nm: (cal(yv, mu, rng), cal(yt, mu, rng)) for nm, mu in (("good", 2.0), ("mid", 1.2), ("low", 0.8))}
        P = lambda tm, im, i, h=None: dict({"full": G["good"][i], "textmissing": tm[i], "imagemissing": im[i]}, **({} if h is None else {"headi": h[0][i], "headt": h[1][i]}))
        for bb in ("clip", "siglip"):
            base = os.path.join(root, V2)
            write(base + "/E2_mmimdb", "%s_image_only_s%d" % (bb, s), P(G["good"], G["mid"], 0), P(G["good"], G["mid"], 1))
            write(base + "/E2_mmimdb", "%s_text_only_s%d" % (bb, s), P(G["mid"], G["good"], 0), P(G["mid"], G["good"], 1))
            write(base + "/E9_mmimdb", "%s_zerofill_s%d" % (bb, s), P(G["low"], G["mid"], 0), P(G["low"], G["mid"], 1))
            write(base + "/E9_mmimdb", "%s_moddrop_s%d" % (bb, s), P(G["mid"], G["mid"], 0), P(G["mid"], G["mid"], 1))
            for nm in ("gamma_g8.0", "gamma_moddrop_g8.0"):
                write(base + "/E9H_mmimdb", "%s_%s_s%d" % (bb, nm, s), P(G["mid"], G["mid"], 0, (G["good"], G["mid"])), P(G["mid"], G["mid"], 1, (G["good"], G["mid"])))
            fz = os.path.join(root, V7, "T7_frozen_" + bb)   # 고정 설정: 텍스트 결손에서 융합 < 보조 크게, ModDrop 개선(경로 가설 모양)
            write(fz, "%s_image_only_s%d" % (bb, s), P(G["mid"], G["mid"], 0), P(G["mid"], G["mid"], 1))
            write(fz, "%s_text_only_s%d" % (bb, s), P(G["mid"], G["good"], 0), P(G["mid"], G["good"], 1))
            write(fz, "%s_zerofill_s%d" % (bb, s), P(G["low"], G["mid"], 0), P(G["low"], G["mid"], 1))
            write(fz, "%s_moddrop_s%d" % (bb, s), P(G["mid"], G["mid"], 0), P(G["mid"], G["mid"], 1))
            for nm in ("gamma_g8.0", "gamma_moddrop_g8.0"):
                write(fz, "%s_%s_s%d" % (bb, nm, s), P(G["low"], G["mid"], 0, (G["good"], G["mid"])), P(G["low"], G["mid"], 1, (G["good"], G["mid"])))
        et = os.path.join(root, V7, "T8_eta")
        for nm, src in (("image_only", (G["good"], G["mid"])), ("text_only", (G["mid"], G["good"])), ("zerofill", (G["mid"], G["mid"])), ("gamma_g8.0", (G["mid"], G["mid"]))):
            write(et, "clip_%s_s%d" % (nm, s), P(src[0], src[1], 0), P(src[0], src[1], 1), {"train_missing_counts": {"n_train": 100}})
    for m, (k, vals) in CFG.items():
        r = np.random.RandomState(7)
        G1 = (cal(yv, 1.0, r), cal(yt, 1.0, r)); G3 = (cal(yv, 1.6, r), cal(yt, 1.6, r))
        write(os.path.join(root, V3, "C1_mmimdb"), "clip_%s_s1" % m, {"textmissing": G1[0], "imagemissing": G1[0]}, {"textmissing": G1[1], "imagemissing": G1[1]})
        write(os.path.join(root, V7, "T6_cfg"), "clip_%s_%s0.3_s1" % (m, k), {"textmissing": G1[0] * 0.5, "imagemissing": G1[0] * 0.5}, {"textmissing": G1[1], "imagemissing": G1[1]})
        if m == "kd":
            write(os.path.join(root, V7, "T6_cfg"), "clip_%s_%s3.0_s1" % (m, k), {"textmissing": G3[0], "imagemissing": G3[0]}, {"textmissing": G3[1], "imagemissing": G3[1]})
        else:
            write(os.path.join(root, V7, "T6_cfg"), "clip_%s_%s3.0_s1" % (m, k), {"textmissing": G1[0], "imagemissing": G1[0]}, {"textmissing": G1[1], "imagemissing": G1[1]})
    try:
        os.chdir(root)
        sel = select(".")
        ok += [sel["mmin"]["chosen"] == "1.0", sel["kd"]["chosen"] == "3.0"]
        fr = frozen(".")
        ok.append(fr["clip"]["cells"]["text"]["prediction_check"]["verdict"] == "경로 가설과 맞음")
        et = eta(".")
        ok.append(et is not None and len(et["seeds"]) == 5)
    finally:
        os.chdir(cwd); shutil.rmtree(root, ignore_errors=True)
    print("\n자체 시험:", ok); print("자체 시험 판정:", "모두 통과" if all(ok) else "★실패")
    return all(ok)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"select": select, "frozen": frozen, "eta": eta}[cmd]()
    print("=== ALL DONE (v7_more %s) ===" % cmd)
