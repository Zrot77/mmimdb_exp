"""추가 실험 v5 — 선행 기법 비교(MM-IMDb): 출력 조정 계열 + 학습 계열(ModDrop·γ8·GM·MAI·MMIN·KD)을 같은 분해(C = K + T)로 비교.
학습 없음, CPU, 저장된 로짓만 사용.
  python v3_compare_mmimdb.py clip | siglip       # 서버 ~/Yechan/mmimdb_exp (conda mmimdb). 기본 seed 1~5
  python v3_compare_mmimdb.py clip --c1dir results/thesis_round/V3/C1_mmimdb
  python v3_compare_mmimdb.py --selftest
규칙: thesis_round/ADDENDUM_v5_compare_prereg.md (2026-12-05, MMIN·KD 결과 열람 전).
입력: E2_mmimdb(R), E9_mmimdb(zf·MD, seed 4·5의 γ8·GM), E9H_mmimdb(γ8·GM), V3/C1_mmimdb(MMIN·KD, 없으면 해당 방법만 빼고 진행).
출력: results/thesis_round/V3/v3_compare_mmimdb_{bb}{SUF}.json (같은 이름이 있으면 시각을 붙여 새 파일로 저장 — 덮어쓰지 않음).
"""
import os, sys, json, hashlib, time
os.environ.setdefault("V2_SEEDS", "1,2,3,4,5")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmimdb_v2_analysis import f1_at05, f1_recal_exact, auprc, ci, verdict, load_run, originals, sig, SEEDS, T_N3, NDF, SUF
from mmimdb_v2_mai import pick_alpha

PREREG = "thesis_round/ADDENDUM_v5_compare_prereg.md"
C1DIR = "results/thesis_round/V3/C1_mmimdb"
OUTDIR = "results/thesis_round/V3"
CELLS = (("text", "textmissing", "headi", "R_image_only"), ("image", "imagemissing", "headt", "R_text_only"))
OA = ("oa_bias", "oa_platt", "oa_prior", "oa_em")
OA_NAME = {"oa_bias": "OA1 라벨별 편향", "oa_platt": "OA2 라벨별 Platt", "oa_prior": "OA3 사전확률 맞춤(test 무라벨)",
           "oa_em": "OA4 EM 사전확률 적응(test 무라벨)"}
TRAIN_ALL = ("md", "g8", "gm", "mai", "mmin", "kd")
NAME = {"R": "천장 R", "zf": "zf", "md": "ModDrop", "g8": "γ8 융합", "gm": "γ8+ModDrop", "mai": "MAI(γ8)", "mmin": "MMIN", "kd": "KD"}
NAME.update(OA_NAME)
SKIP_KEYS = {"out", "save_preds", "save_model", "seed", "method", "causal", "smoke", "save_logits"}
REPRO_TOL = 0.010


# ------------------------------------------------------------------ 출력 조정 계열(라벨별 단조 변환)
def _bisect(fn, lo=-30.0, hi=30.0, it=100):
    """증가함수 fn의 근. 구간 밖이면 끝값."""
    if fn(lo) >= 0:
        return lo
    if fn(hi) <= 0:
        return hi
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if fn(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _ok(y):
    return 0 < y.sum() < len(y)


def fit_bias(yv, lv):
    """OA1: 라벨별 b_j = argmin val BCE(l + b) ⇔ Σ(σ(l+b) − y) = 0."""
    b = np.zeros(yv.shape[1])
    for j in range(yv.shape[1]):
        y, l = yv[:, j].astype(np.float64), np.asarray(lv[:, j], np.float64)
        if _ok(y):
            b[j] = _bisect(lambda c: float(np.sum(sig(l + c) - y)))
    return b


def fit_platt(yv, lv, amin=1e-3):
    """OA2: 라벨별 (a_j > 0, b_j) = argmin val BCE(a·l + b). 뉴턴 + 되돌림 탐색."""
    L = yv.shape[1]; A, B = np.ones(L), np.zeros(L)
    for j in range(L):
        y, x = yv[:, j].astype(np.float64), np.asarray(lv[:, j], np.float64)
        if not _ok(y):
            continue
        nll = lambda a, b: float(np.sum(np.logaddexp(0.0, a * x + b) - y * (a * x + b)))
        a, b = 1.0, _bisect(lambda c: float(np.sum(sig(x + c) - y)))
        f = nll(a, b)
        for _ in range(200):
            p = sig(a * x + b); r = p - y; w = p * (1 - p)
            g = np.array([np.dot(r, x), r.sum()])
            H = np.array([[np.dot(w, x * x), np.dot(w, x)], [np.dot(w, x), w.sum()]]) + 1e-9 * np.eye(2)
            st = np.linalg.solve(H, g); t = 1.0
            while True:
                na, nb = max(a - t * st[0], amin), b - t * st[1]; nf = nll(na, nb)
                if nf <= f + 1e-12 or t < 1e-10:
                    break
                t *= 0.5
            if nf > f + 1e-12:
                break
            done = abs(f - nf) <= 1e-12 * max(1.0, abs(f))
            a, b, f = na, nb, nf
            if done:
                break
        A[j], B[j] = a, b
    return A, B


def fit_prior_match(pi, lt):
    """OA3: test 평균 σ(l + b_j) = π_j (val 양성 비율). test 라벨은 쓰지 않음."""
    b = np.zeros(len(pi))
    for j in range(len(pi)):
        if 0 < pi[j] < 1:
            l = np.asarray(lt[:, j], np.float64)
            b[j] = _bisect(lambda c: float(np.mean(sig(l + c))) - pi[j])
    return b


def fit_em(pi_s, lt, it=2000, tol=1e-8):
    """OA4: Saerens et al.(2002) EM 사전확률 적응(라벨별 이진). 반환 (로짓 이동량, 추정 test 사전확률)."""
    L = len(pi_s); shift, q_hat = np.zeros(L), np.array(pi_s, np.float64)
    for j in range(L):
        ps = float(pi_s[j])
        if not 0 < ps < 1:
            continue
        l = np.asarray(lt[:, j], np.float64); q = ps
        for _ in range(it):
            s = np.log(q / ps) - np.log((1 - q) / (1 - ps))
            qn = min(max(float(np.mean(sig(l + s))), 1e-6), 1 - 1e-6)
            if abs(qn - q) < tol:
                q = qn; break
            q = qn
        shift[j] = np.log(q / ps) - np.log((1 - q) / (1 - ps)); q_hat[j] = q
    return shift, q_hat


# ------------------------------------------------------------------ 불러오기
def load(root, bb, c1dir):
    v2 = os.path.join(root, "results/thesis_round/V2")
    core = {"R_image_only": ("E2_mmimdb", "image_only"), "R_text_only": ("E2_mmimdb", "text_only"),
            "zf": ("E9_mmimdb", "zerofill"), "md": ("E9_mmimdb", "moddrop"),
            "g8": ("E9H_mmimdb", "gamma_g8.0"), "gm": ("E9H_mmimdb", "gamma_moddrop_g8.0")}
    runs = {}
    for k, (d, m) in core.items():
        for s in SEEDS:
            r = load_run(os.path.join(v2, d, "%s_%s_s%d" % (bb, m, s)))
            if r is None and d == "E9H_mmimdb":   # seed 4·5의 γ8·GM은 E9_mmimdb에 보조 분류기 출력과 함께 있음(v4와 같음)
                r2 = load_run(os.path.join(v2, "E9_mmimdb", "%s_%s_s%d" % (bb, m, s)))
                r = r2 if (r2 is not None and "test_headi" in r2[1]) else None
            if r is None:
                sys.exit("★ 없는 기존 run: %s/%s_%s_s%d → 중단" % (d, bb, m, s))
            runs[(k, s)] = r
    present, absent = [], {}
    for k in ("mmin", "kd"):
        got = {s: load_run(os.path.join(root, c1dir, "%s_%s_s%d" % (bb, k, s))) for s in SEEDS}
        miss = [s for s in SEEDS if got[s] is None]
        if miss:
            absent[k] = miss; continue
        present.append(k)
        for s in SEEDS:
            runs[(k, s)] = got[s]
    yv, yt = runs[("zf", SEEDS[0])][1]["val_y"], runs[("zf", SEEDS[0])][1]["test_y"]
    for (k, s), (_, z) in runs.items():
        if not (np.array_equal(z["val_y"], yv) and np.array_equal(z["test_y"], yt)):
            sys.exit("★ K3 라벨 불일치 %s s%d → 중단" % (k, s))
    return runs, yv, yt, present, absent


def checks_new(root, bb, runs, present, yt):
    """K1(로짓↔json), K2(기존 결과 재현 차), K5(zf 설정과의 차이) — 새로 학습한 MMIN·KD에만."""
    out, warn = {}, []
    for k in present:
        for s in SEEDS:
            j, z = runs[(k, s)]; rec = {}
            for reg, nk in (("full", "full"), ("text", "textmissing"), ("image", "imagemissing")):
                v = j.get("eval", {}).get(reg, {}).get("macro")
                if v is None:
                    rec["K1_" + reg] = "json 값 없음"; continue
                d = abs(f1_at05(yt, z["test_" + nk]) - float(v)); rec["K1_" + reg] = d
                if d > 1e-6:
                    warn.append("K1 %s s%d %s |차| %.2e" % (k, s, reg, d))
            prev = originals(root, bb, k, s); rec["K2"] = []
            for f, ev in prev:
                dd = {reg: float(j["eval"][reg]["macro"]) - float(ev[reg]["macro"]) for reg in ("text", "image")
                      if reg in ev and reg in j.get("eval", {})}
                rec["K2"].append({"file": f, "diff": dd})
                if any(abs(x) > REPRO_TOL for x in dd.values()):
                    warn.append("K2 %s s%d 기존 %s와 차 %s" % (k, s, f, {a: round(b, 4) for a, b in dd.items()}))
            cz, ck = runs[("zf", s)][0].get("config", {}), j.get("config", {})
            diff = {x: (cz.get(x), ck.get(x)) for x in set(cz) | set(ck) if x not in SKIP_KEYS and cz.get(x) != ck.get(x)}
            rec["K5_config_diff_vs_zf"] = diff
            if diff:
                warn.append("K5 %s s%d zf와 다른 설정 %s" % (k, s, diff))
            out["%s_s%d" % (k, s)] = rec
    return out, warn


# ------------------------------------------------------------------ 분석
def std(yv, yt, lv, lt):
    return {"f": f1_at05(yt, lt), "x": f1_recal_exact(yv, lv, yt, lt), "a": auprc(yt, lt)}


def analyze(root, bb, c1dir=C1DIR):
    runs, yv, yt, present, absent = load(root, bb, c1dir)
    pr = os.path.join(root, PREREG)
    md5 = hashlib.md5(open(pr, "rb").read()).hexdigest() if os.path.exists(pr) else "없음"
    train = [m for m in TRAIN_ALL if m not in ("mmin", "kd") or m in present]
    print("=" * 110); print("MM-IMDb [%s] 선행 기법 비교 | seed %s, %s, t=%.3f | 사전 고정 문서 md5 %s" % (bb, SEEDS, NDF, T_N3, md5)); print("=" * 110)
    print("[K3] 라벨 동일성 통과(%d개 run)" % len(runs))
    print("[입력] 학습 계열 포함: %s" % ", ".join(NAME[m] for m in train))
    if absent:
        print("★ 없는 새 run(해당 방법 제외, 대체 안 함): %s" % "; ".join("%s seed %s" % (k, v) for k, v in absent.items()))
    chk, warn = checks_new(root, bb, runs, present, yt)
    print("[K1·K2·K5] " + ("경고 없음" if not warn else "경고 %d건:\n   - %s" % (len(warn), "\n   - ".join(warn))))
    pis = yv.mean(0).astype(np.float64)
    res = {"backbone": bb, "seeds": SEEDS, "prereg_md5": md5, "present": present, "absent": absent,
           "checks": chk, "warnings": warn, "cells": {}, "full": {}}
    k4 = []
    for reg, nk, hk, rk in CELLS:
        M, alphas, par = {}, [], {"bias_mean": [], "platt_a_mean": [], "prior_b_mean": [], "em_prior_absdiff_mean": []}
        for s in SEEDS:
            z = lambda key: runs[(key, s)][1]
            M[("R", s)] = std(yv, yt, z(rk)["val_" + nk], z(rk)["test_" + nk])
            zv, zt = z("zf")["val_" + nk], z("zf")["test_" + nk]
            M[("zf", s)] = std(yv, yt, zv, zt)
            b = fit_bias(yv, zv); A, B = fit_platt(yv, zv); pm = fit_prior_match(pis, zt); em, qh = fit_em(pis, zt)
            tr = {"oa_bias": lambda l: l + b, "oa_platt": lambda l: A * l + B, "oa_prior": lambda l: l + pm, "oa_em": lambda l: l + em}
            for t, fn in tr.items():
                M[(t, s)] = std(yv, yt, fn(np.asarray(zv, np.float64)), fn(np.asarray(zt, np.float64)))
                d = abs(M[(t, s)]["a"] - M[("zf", s)]["a"])
                if d > 1e-6:
                    k4.append("%s %s s%d |ΔAUPRC| %.2e" % (reg, t, s, d))
            par["bias_mean"].append(float(b.mean())); par["platt_a_mean"].append(float(A.mean()))
            par["prior_b_mean"].append(float(pm.mean())); par["em_prior_absdiff_mean"].append(float(np.abs(qh - pis).mean()))
            for m in train:
                if m == "mai":
                    g = z("g8"); a, _ = pick_alpha(yv, g["val_" + nk], g["val_" + hk]); alphas.append(a)
                    M[("mai", s)] = std(yv, yt, a * g["val_" + hk] + (1 - a) * g["val_" + nk], a * g["test_" + hk] + (1 - a) * g["test_" + nk])
                else:
                    M[(m, s)] = std(yv, yt, z(m)["val_" + nk], z(m)["test_" + nk])
        tags = ["R", "zf"] + list(OA) + train
        V = lambda t, m: np.array([M[(t, s)][m] for s in SEEDS])
        dec = lambda t: {"C": V("R", "f") - V(t, "f"), "K": V("R", "x") - V(t, "x"), "G": V("R", "a") - V(t, "a")}
        cell = {"mean": {}, "decomp_ci": {}, "cmp": {}, "oa_params": par, "mai_alpha": alphas}
        print("\n" + "-" * 110); print("[%s 결손] 천장 R = %s | MAI α: %s" % (reg, rk[2:], alphas)); print("-" * 110)
        print("  %-30s %8s %9s %8s | %8s %8s %8s %8s" % ("방법", "F1@0.5", "F1@재보정", "AUPRC", "C", "K", "T", "G(AUPRC)"))
        for t in tags:
            dd = dec(t); C, K, G = dd["C"].mean(), dd["K"].mean(), dd["G"].mean()
            cell["mean"][t] = {"f": V(t, "f").mean(), "x": V(t, "x").mean(), "a": V(t, "a").mean(), "C": C, "K": K, "T": C - K, "G": G}
            if t != "R":
                cell["decomp_ci"][t] = {"C": ci(dd["C"]), "K": ci(dd["K"]), "T": ci(dd["C"] - dd["K"]), "G": ci(dd["G"])}
            print("  %-30s %8.4f %9.4f %8.4f | %+8.4f %+8.4f %+8.4f %+8.4f" % (NAME[t], V(t, "f").mean(), V(t, "x").mean(), V(t, "a").mean(), C, K, C - K, G))
        print("  (C = R@0.5 − m@0.5, K = R@재보정 − m@재보정, T = C − K, G = AUPRC(R) − AUPRC(m); 양수 = R보다 낮음)")
        print("  출력 조정 파라미터(seed 평균): 편향 평균 %+.3f | Platt a 평균 %.3f | 사전맞춤 이동 평균 %+.3f | EM 추정 사전확률 − val 비율 |평균| %.4f" % (
            np.mean(par["bias_mean"]), np.mean(par["platt_a_mean"]), np.mean(par["prior_b_mean"]), np.mean(par["em_prior_absdiff_mean"])))
        D = lambda a, ma, b, mb: ci(V(a, ma) - V(b, mb))
        def show(name, x, key):
            cell["cmp"][name] = x
            print("  %-44s %+.4f [%+.4f,%+.4f] %s" % (name, *x, verdict(x[1], x[2])))
        print("\n  [P1] 출력 조정@0.5 − zf@0.5   /   [P2] 출력 조정@0.5 − zf+재보정(우리)")
        for t in OA:
            show("P1 %s − zf (F1@0.5)" % NAME[t], D(t, "f", "zf", "f"), "f")
            show("P2 %s − zf+재보정" % NAME[t], D(t, "f", "zf", "x"), "f")
        print("\n  [P3] 학습 계열 − zf")
        for m in train:
            for mk, lab in (("f", "F1@0.5"), ("x", "F1@재보정"), ("a", "AUPRC")):
                show("P3 %s − zf (%s)" % (NAME[m], lab), D(m, mk, "zf", mk), mk)
        print("\n  [P4] MAI − 학습 계열")
        for m in train:
            if m == "mai":
                continue
            for mk, lab in (("x", "F1@재보정"), ("a", "AUPRC")):
                show("P4 MAI − %s (%s)" % (NAME[m], lab), D("mai", mk, m, mk), mk)
        print("\n  [K 회복 비율] (m@재보정 − zf@재보정) / (R@재보정 − zf@재보정), seed 평균끼리의 비")
        den = (V("R", "x") - V("zf", "x")).mean(); cell["k_recovery_den"] = den; cell["k_recovery"] = {}
        for m in train:
            num = (V(m, "x") - V("zf", "x")).mean()
            if abs(den) < 0.01:
                cell["k_recovery"][m] = None; print("  %-14s 분모 %.4f < 0.01 → 비율 쓰지 않음 (분자 %+.4f)" % (NAME[m], den, num))
            else:
                cell["k_recovery"][m] = num / den; print("  %-14s %+.1f%%  (분자 %+.4f / 분모 %+.4f)" % (NAME[m], 100 * num / den, num, den))
        res["cells"][reg] = cell
    # full 조건 비용(P5, 사후 기술). MAI의 full = γ8 융합(정의상)
    print("\n" + "-" * 110); print("[full 조건] 학습 계열의 결손 없는 성능 (P5, 사후 비용 기술; MAI full = γ8 융합)"); print("-" * 110)
    MF = {}
    full_tags = ["zf"] + [m for m in train if m != "mai"]
    for s in SEEDS:
        for m in full_tags:
            z = runs[(m, s)][1]; MF[(m, s)] = std(yv, yt, z["val_full"], z["test_full"])
    VF = lambda t, m: np.array([MF[(t, s)][m] for s in SEEDS])
    for m in full_tags:
        res["full"][m] = {"mean": {k: VF(m, k).mean() for k in "fxa"}}
        line = "  %-14s F1@0.5 %.4f | F1@재보정 %.4f | AUPRC %.4f" % (NAME[m], VF(m, "f").mean(), VF(m, "x").mean(), VF(m, "a").mean())
        if m != "zf":
            cc = {k: ci(VF(m, k) - VF("zf", k)) for k in "fxa"}; res["full"][m]["cmp_vs_zf"] = cc
            line += " || −zf: " + " / ".join("%s %+.4f [%+.4f,%+.4f] %s" % (lab, *cc[k], verdict(cc[k][1], cc[k][2]))
                                              for k, lab in (("f", "@0.5"), ("x", "재보정"), ("a", "AUPRC")))
        print(line)
    res["K4"] = k4
    print("\n[K4] 출력 조정 후 AUPRC 불변: " + ("통과" if not k4 else "★경고 %d건 %s" % (len(k4), k4[:5])))
    return res


# ------------------------------------------------------------------ 자체 시험
def selftest():
    import tempfile, shutil
    ok = []
    rng = np.random.RandomState(0); L, N = 8, 6000; prev = np.linspace(0.05, 0.4, L)
    y = (rng.rand(N, L) < prev).astype(np.float32)
    cal = lambda yy, mu, r, pv: mu * (yy * mu + r.randn(*yy.shape)) - mu ** 2 / 2 + np.log(pv / (1 - pv))   # 보정된 로짓
    lc = cal(y, 1.5, rng, prev)
    b = fit_bias(y, lc - 2.0); ok.append(abs(b.mean() - 2.0) < 0.15)
    A, B = fit_platt(y, 0.5 * lc + 1.0); ok.append(abs(A.mean() - 2.0) < 0.2 and abs(B.mean() + 2.0) < 0.3)
    pm = fit_prior_match(prev, lc - 1.0); ok.append(np.max(np.abs(sig(lc - 1.0 + pm).mean(0) - prev)) < 1e-6)
    em, qh = fit_em(prev, lc); ok.append(np.max(np.abs(em)) < 0.15)
    print("[단위] 편향 복원 %.3f(기대 2) | Platt a %.3f b %+.3f(기대 2, −2) | 사전맞춤 최대오차 %.1e | EM 이동 최대 %.3f(기대 0)" % (
        b.mean(), A.mean(), B.mean(), np.max(np.abs(sig(lc - 1.0 + pm).mean(0) - prev)), np.max(np.abs(em))))
    # 전체 경로: 가짜 run 트리. zf text결손 로짓을 −2 이동(기준값 층만 망가짐), MMIN = zf 복사(음성 대조), KD = 좋은 신호(양성 대조)
    for case in ("no_new", "with_new"):
        r0 = np.random.RandomState(1); L, NV, NT = 23, 2600, 4000; pv = np.linspace(0.02, 0.45, L)
        root = tempfile.mkdtemp(prefix="v5_")
        for d in ("V2/E2_mmimdb", "V2/E9_mmimdb", "V2/E9H_mmimdb", "V3/C1_mmimdb"):
            os.makedirs(os.path.join(root, "results/thesis_round", d))
        yv = (r0.rand(NV, L) < pv).astype(np.float32); yt = (r0.rand(NT, L) < pv).astype(np.float32)
        def write(d, name, s, V, T):
            arr = {"val_y": yv, "test_y": yt}
            for k in V:
                arr["val_" + k], arr["test_" + k] = V[k].astype(np.float32), T[k].astype(np.float32)
            stem = os.path.join(root, "results/thesis_round", d, "siglip_%s_s%d" % (name, s))
            np.savez_compressed(stem + "_logits.npz", **arr); json.dump({"config": {"lr": 1e-3}, "eval": {}}, open(stem + ".json", "w"))
        for s in SEEDS:
            rng = np.random.RandomState(900 + s)
            G = {nm: (cal(yv, mu, rng, pv), cal(yt, mu, rng, pv)) for nm, mu in (("good", 2.0), ("mid", 1.0), ("low", 0.6))}
            shift = (G["low"][0] - 2.0, G["low"][1] - 2.0)
            P = lambda tm, im, i: {"full": G["good"][i], "textmissing": tm[i], "imagemissing": im[i]}
            write("V2/E2_mmimdb", "image_only", s, P(G["good"], G["mid"], 0), P(G["good"], G["mid"], 1))
            write("V2/E2_mmimdb", "text_only", s, P(G["mid"], G["good"], 0), P(G["mid"], G["good"], 1))
            write("V2/E9_mmimdb", "zerofill", s, P(shift, G["mid"], 0), P(shift, G["mid"], 1))
            write("V2/E9_mmimdb", "moddrop", s, P(G["mid"], G["mid"], 0), P(G["mid"], G["mid"], 1))
            for nm in ("gamma_g8.0", "gamma_moddrop_g8.0"):
                write("V2/E9H_mmimdb", nm, s, dict(P(shift, G["mid"], 0), headi=G["good"][0], headt=G["mid"][0]),
                      dict(P(shift, G["mid"], 1), headi=G["good"][1], headt=G["mid"][1]))
            if case == "with_new":
                write("V3/C1_mmimdb", "mmin", s, P(shift, G["mid"], 0), P(shift, G["mid"], 1))
                write("V3/C1_mmimdb", "kd", s, P(G["good"], G["mid"], 0), P(G["good"], G["mid"], 1))
        r = analyze(root, "siglip"); shutil.rmtree(root, ignore_errors=True)
        c = r["cells"]["text"]["cmp"]
        p1 = c["P1 OA1 라벨별 편향 − zf (F1@0.5)"]
        ok += [p1[1] > 0, not r["K4"]]
        if case == "no_new":
            ok.append(sorted(r["absent"]) == ["kd", "mmin"] and "P3 MMIN − zf (AUPRC)" not in c)
        else:
            neg, pos = c["P3 MMIN − zf (AUPRC)"], c["P3 KD − zf (AUPRC)"]
            ok += [abs(neg[0]) < 1e-12, pos[1] > 0, r["present"] == ["mmin", "kd"],
                   any(w.startswith("K1") for w in r["warnings"]) is False]
            print("[자체 시험 %s] OA1 P1 %+.4f, MMIN(=zf) ΔAUPRC %+.6f, KD(좋은 신호) ΔAUPRC %+.4f [%+.4f,%+.4f]" % (case, p1[0], neg[0], *pos))
    print("\n자체 시험:", ok); print("자체 시험 판정:", "모두 통과" if all(ok) else "★실패")
    return all(ok)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    BB = sys.argv[1]
    c1 = sys.argv[sys.argv.index("--c1dir") + 1] if "--c1dir" in sys.argv else C1DIR
    r = analyze(".", BB, c1)
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "v3_compare_mmimdb_%s%s.json" % (BB, SUF))
    if os.path.exists(out):   # 기존 결과는 덮지 않음
        out = out[:-5] + "_" + time.strftime("%Y%m%d_%H%M%S") + ".json"
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("\n결과 저장:", out)
    print("=== ALL DONE (MM-IMDb 선행 기법 비교 %s) ===" % BB)
