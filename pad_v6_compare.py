"""추가 실험 v6 — 선행 기법 비교(PAD-UFES-20): 출력 조정 계열 + 학습 계열(ModDrop·γ8·MAI·MMIN·KD). 학습 없음, CPU, 저장된 로짓.
  python pad_v6_compare.py             # 서버 ~/Yechan/mmimdb_exp (conda mmimdb)
  python pad_v6_compare.py --selftest
규칙: thesis_round/ADDENDUM_v6_compare_prereg.md (2026-12-07, PAD MMIN·KD 결과 열람 전).
입력: V2/dump/{zf,md}_s*_f*.npz, V2/dumpH/g8_s*_f*.npz(보조 분류기 포함), V2/dump/onlymeta_s0·onlyimage_s0(천장 R),
      V3/C2_pad/{mmin,kd}_s*_f*.json + _logits.npz (train_pad.py --save_logits)
비교 seed: MMIN·KD가 다섯 폴드 모두 있는 seed(0,1,2 중) → 모든 방법을 그 seed만으로 폴드마다 평균(짝 맞춤). R은 seed 0.
셀: image 결손(메타 남음, 키 image_missing, 보조 headm, R = onlymeta) / meta 결손(이미지 남음, 키 meta_missing_proj0 = 본문 정의, 보조 headi, R = onlyimage)
지표: macro-F1(argmax) · macro OvR AUROC. 폴드 5개 짝지은 95% CI(t=2.776, ddof=1).
출력: results/thesis_round/V3/pad_v6_compare.json (있으면 시각을 붙인 새 이름)
"""
import os, sys, json, hashlib, time
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pad_v4_mai import pick_alpha

DUMP, DUMPH, C2 = "results/thesis_round/V2/dump", "results/thesis_round/V2/dumpH", "results/thesis_round/V3/C2_pad"
PREREG = "thesis_round/ADDENDUM_v6_compare_prereg.md"
FOLDS, ALL_SEEDS, T5, K = range(5), (0, 1, 2), 2.776, 6
CELLS = (("image", "image_missing", "headm", "onlymeta_s0", "image_missing"),
         ("meta", "meta_missing_proj0", "headi", "onlyimage_s0", "meta_missing_proj0"))
OA = ("oa_bias", "oa_vec", "oa_prior", "oa_em", "oa_f1")
NAME = {"R": "천장 R", "zf": "zf", "oa_bias": "OA1 클래스별 편향(val NLL)", "oa_vec": "OA2 벡터 스케일링(val NLL)",
        "oa_prior": "OA3 사전확률 맞춤(test 무라벨)", "oa_em": "OA4 EM 사전확률 적응(test 무라벨)",
        "oa_f1": "OA5 val macro-F1 최대 편향(본문 4.4절)", "md": "ModDrop", "g8": "γ8 융합", "mai": "MAI(γ8)", "mmin": "MMIN", "kd": "KD"}
TRAIN = ("md", "g8", "mai", "mmin", "kd")
EXPECT = {"epochs": 8, "lr": 1e-5, "head_lr": 1e-3, "batch": 16, "wd": 1e-4, "limit": 0, "lam_rec": 1.0, "kd_w": 1.0, "cra_blocks": 3}
GRID = np.round(np.linspace(-6, 6, 121), 2)


def ci(d):
    d = np.asarray(d, float); m = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); return float(m), float(m - T5 * se), float(m + T5 * se)


def verdict(lo, hi): return "개선" if lo > 0 else ("악화" if hi < 0 else "구분 불가")


def softmax(z): z = np.asarray(z, np.float64); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def f1(y, logit):
    """macro-F1(argmax, labels 0~5, zero_division=0) — sklearn f1_score와 같은 값을 혼동행렬로 빠르게 계산(자체 시험에서 대조)."""
    y = np.asarray(y).astype(int); p = np.asarray(logit).argmax(1)
    tp = np.bincount(y[p == y], minlength=K).astype(float); np_ = np.bincount(p, minlength=K); ny = np.bincount(y, minlength=K)
    den = np_ + ny
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def f1_sk(y, logit): return float(f1_score(y, np.asarray(logit).argmax(1), average="macro", labels=list(range(K)), zero_division=0))


def auroc(y, logit):
    p = softmax(logit); cs = [c for c in range(p.shape[1]) if 0 < (y == c).sum() < len(y)]
    return float(np.mean([roc_auc_score((y == c).astype(int), p[:, c]) for c in cs]))


# ------------------------------------------------------------------ 출력 조정 계열(다중 클래스)
def fit_nll(lv, yv, vector):
    """OA1(vector=False): 클래스별 편향 b, OA2(vector=True): 클래스별 배율 w·편향 b. val 교차엔트로피 최소(pad_v2_analysis.recal_fit과 같음)."""
    from scipy.optimize import minimize
    lv = np.asarray(lv, np.float64)
    def f(th):
        w = th[:K] if vector else np.ones(K); b = th[K:] if vector else th
        z = lv * w + b; z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(yv)), yv] - np.log(np.exp(z).sum(1))).mean())
    x0 = np.concatenate([np.ones(K), np.zeros(K)]) if vector else np.zeros(K)
    th = minimize(f, x0, method="L-BFGS-B").x
    return (lambda l: np.asarray(l, np.float64) * th[:K] + th[K:]) if vector else (lambda l: np.asarray(l, np.float64) + th)


def fit_prior_match(pi, lt, it=5000, tol=1e-10):
    """OA3: test 평균 softmax(l + b) = π(val 클래스 비율)가 되는 b (test 라벨 사용 안 함). 고정점 반복 b += log(π / 평균)."""
    lt = np.asarray(lt, np.float64); b = np.zeros(K); pi = np.clip(pi, 1e-6, 1)
    for _ in range(it):
        m = softmax(lt + b).mean(0); step = np.log(pi / np.clip(m, 1e-12, 1)); b = b + step
        if np.abs(step).max() < tol:
            break
    return lambda l: np.asarray(l, np.float64) + b


def fit_em(pi_s, lt, it=5000, tol=1e-10):
    """OA4: Saerens et al.(2002) EM 사전확률 적응. 원천 사전확률 = val 클래스 비율. 반환 (변환, 추정 test 사전확률)."""
    lt = np.asarray(lt, np.float64); ps = np.clip(pi_s, 1e-6, 1); q = ps.copy()
    for _ in range(it):
        qn = np.clip(softmax(lt + np.log(q) - np.log(ps)).mean(0), 1e-8, 1)
        if np.abs(qn - q).max() < tol:
            q = qn; break
        q = qn
    sh = np.log(q) - np.log(ps)
    return (lambda l: np.asarray(l, np.float64) + sh), q


def fit_f1_bias(lv, yv, rounds=3):
    """OA5: 클래스별 편향을 val macro-F1 최대로 좌표 상승(격자 −6~+6, 0.1, 3회) — 본문 4.4절 예비 재보정(pad_recal_ub (c))과 같은 방식."""
    lv = np.asarray(lv, np.float64); b = np.zeros(K)
    for _ in range(rounds):
        for c in range(K):
            best, bv = -1.0, b[c]
            for g in GRID:
                b[c] = g; s = f1(yv, lv + b)
                if s > best + 1e-12:
                    best, bv = s, g
            b[c] = bv
    return lambda l: np.asarray(l, np.float64) + b


# ------------------------------------------------------------------ 불러오기·점검
def L(root, d, tag, f):
    p = os.path.join(root, d, "%s_f%d.npz" % (tag, f))
    return dict(np.load(p)) if os.path.exists(p) else None


def new_seeds(root):
    ok = []
    for s in ALL_SEEDS:
        if all(os.path.exists(os.path.join(root, C2, "%s_s%d_f%d_logits.npz" % (m, s, f))) and
               os.path.exists(os.path.join(root, C2, "%s_s%d_f%d.json" % (m, s, f))) for m in ("mmin", "kd") for f in FOLDS):
            ok.append(s)
    return ok


def checks(root, S):
    warn, rec = [], {}
    for m in ("mmin", "kd"):
        for s in S:
            for f in FOLDS:
                stem = os.path.join(root, C2, "%s_s%d_f%d" % (m, s, f)); j = json.load(open(stem + ".json", encoding="utf-8"))
                z = dict(np.load(stem + "_logits.npz")); r = {}
                for jk, zk in (("full", "full"), ("image_missing", "image_missing"), ("meta_missing", "meta_missing_proj0")):
                    d = abs(f1(z["test_y"], z["test_" + zk]) - float(j["eval"][jk]["f1_macro"])); r["K1_" + jk] = d
                    if d > 1e-6:
                        warn.append("K1 %s s%d f%d %s |차| %.2e" % (m, s, f, jk, d))
                c = j.get("config", {}); bad = {k: c.get(k) for k, v in EXPECT.items() if k in c and abs(float(c[k]) - v) > 1e-12}
                if c.get("method") != m or c.get("seed") != s or c.get("fold") != f:
                    bad["method/seed/fold"] = (c.get("method"), c.get("seed"), c.get("fold"))
                r["K5"] = bad
                if bad:
                    warn.append("K5 %s s%d f%d 설정이 기본값과 다름 %s" % (m, s, f, bad))
                rec["%s_s%d_f%d" % (m, s, f)] = r
    return rec, warn


# ------------------------------------------------------------------ 분석
def run(root):
    pr = os.path.join(root, PREREG); md5 = hashlib.md5(open(pr, "rb").read()).hexdigest() if os.path.exists(pr) else "없음"
    S = new_seeds(root)
    print("=" * 112); print("PAD-UFES-20 선행 기법 비교 | fold 5, 비교 seed %s, t=%.3f | 사전 고정 문서 md5 %s" % (S, T5, md5)); print("=" * 112)
    if not S:
        print("★ MMIN·KD가 다섯 폴드 모두 있는 seed가 없음 → 중단"); return None
    need = [(DUMP, "%s_s%d" % (m, s)) for m in ("zf", "md") for s in S] + [(DUMPH, "g8_s%d" % s) for s in S] + \
           [(DUMP, "onlymeta_s0"), (DUMP, "onlyimage_s0")]
    miss = ["%s/%s_f%d" % (d, t, f) for d, t in need for f in FOLDS if L(root, d, t, f) is None]
    if miss:
        print("★ 없는 기존 로짓: %s → 중단" % miss); return None
    rec, warn = checks(root, S)
    print("[K1·K5] " + ("경고 없음" if not warn else "경고 %d건:\n   - %s" % (len(warn), "\n   - ".join(warn))))
    res = {"prereg_md5": md5, "seeds": S, "checks": rec, "warnings": warn, "cells": {}, "full": {}}
    for cell, key, hk, rtag, rkey in CELLS:
        V = {k: {"f": [], "a": []} for k in ("R", "zf") + OA + TRAIN}; alphas, par = [], {"em_absdiff": [], "prior_b_absmean": []}
        for f in FOLDS:
            Rd = L(root, DUMP, rtag, f); yt = Rd["test_y"]
            V["R"]["f"].append(f1(yt, Rd["test_" + rkey])); V["R"]["a"].append(auroc(yt, Rd["test_" + rkey]))
            acc = {k: {"f": [], "a": []} for k in ("zf",) + OA + TRAIN}
            def put(k, z):
                acc[k]["f"].append(f1(yt, z)); acc[k]["a"].append(auroc(yt, z))
            for s in S:
                srcs = {"zf": L(root, DUMP, "zf_s%d" % s, f), "md": L(root, DUMP, "md_s%d" % s, f), "g8": L(root, DUMPH, "g8_s%d" % s, f),
                        "mmin": dict(np.load(os.path.join(root, C2, "mmin_s%d_f%d_logits.npz" % (s, f)))),
                        "kd": dict(np.load(os.path.join(root, C2, "kd_s%d_f%d_logits.npz" % (s, f))))}
                for nm, d in srcs.items():
                    if not np.array_equal(d["test_y"], yt):
                        sys.exit("★ K3 라벨 불일치 %s s%d f%d → 중단" % (nm, s, f))
                z = srcs["zf"]; yv, lv, lt = z["val_y"], z["val_" + key], z["test_" + key]
                put("zf", lt)
                pis = np.bincount(yv, minlength=K) / len(yv)
                put("oa_bias", fit_nll(lv, yv, False)(lt)); put("oa_vec", fit_nll(lv, yv, True)(lt))
                pm = fit_prior_match(pis, lt); put("oa_prior", pm(lt)); par["prior_b_absmean"].append(float(np.abs(pm(np.zeros((1, K)))).mean()))
                em, q = fit_em(pis, lt); put("oa_em", em(lt)); par["em_absdiff"].append(float(np.abs(q - pis).mean()))
                put("oa_f1", fit_f1_bias(lv, yv)(lt))
                for m in ("md", "g8", "mmin", "kd"):
                    put(m, srcs[m]["test_" + key])
                g = srcs["g8"]; a = pick_alpha(g["val_y"], g["val_" + key], g["val_" + hk]); alphas.append(a)
                put("mai", a * g["test_" + hk] + (1 - a) * g["test_" + key])
            for k in acc:
                for mm in ("f", "a"):
                    V[k][mm].append(float(np.mean(acc[k][mm])))
        V = {k: {mm: np.array(v) for mm, v in d.items()} for k, d in V.items()}
        print("\n" + "-" * 112); print("[%s 결손] (%s 경로가 남음) | R = %s | MAI α 분포 %s" % (
            cell, "메타" if cell == "image" else "이미지", rtag, {float(a): alphas.count(a) for a in sorted(set(alphas))})); print("-" * 112)
        print("  %-36s %9s %9s | %9s %9s" % ("방법", "macro-F1", "AUROC", "C(F1)", "G(AUROC)"))
        cell_r = {"mean": {}, "cmp": {}, "alphas": alphas, "oa_params": par}
        for k in ("R", "zf") + OA + TRAIN:
            C, G = (V["R"]["f"] - V[k]["f"]).mean(), (V["R"]["a"] - V[k]["a"]).mean()
            cell_r["mean"][k] = {"f": V[k]["f"].mean(), "a": V[k]["a"].mean(), "C": C, "G": G}
            print("  %-36s %9.4f %9.4f | %+9.4f %+9.4f" % (NAME[k], V[k]["f"].mean(), V[k]["a"].mean(), C, G))
        print("  (C = R − m의 macro-F1, G = R − m의 AUROC; 양수 = R보다 낮음) | EM 추정 사전확률 − val 비율 |평균| %.4f" % np.mean(par["em_absdiff"]))
        def show(name, a, b):
            x, y = ci(V[a]["f"] - V[b]["f"]), ci(V[a]["a"] - V[b]["a"]); cell_r["cmp"][name] = {"f1": x, "auroc": y}
            print("  %-40s F1 %+.4f [%+.4f,%+.4f] %-5s | AUROC %+.4f [%+.4f,%+.4f] %s" % (name, *x, verdict(x[1], x[2]), *y, verdict(y[1], y[2])))
        print("\n  [P1] 출력 조정 − zf");  [show("P1 %s − zf" % NAME[k], k, "zf") for k in OA]
        print("\n  [P3] 학습 계열 − zf");  [show("P3 %s − zf" % NAME[k], k, "zf") for k in TRAIN]
        print("\n  [P4] MAI − 비교 대상");  [show("P4 MAI − %s" % NAME[k], "mai", k) for k in ("zf", "md", "g8", "mmin", "kd", "oa_f1", "R")]
        res["cells"][cell] = cell_r
    print("\n" + "-" * 112); print("[full 조건] (P5, 사후 비용 기술; MAI full = γ8 융합)"); print("-" * 112)
    VF = {m: {"f": [], "a": []} for m in ("zf", "md", "g8", "mmin", "kd")}
    for f in FOLDS:
        acc = {m: {"f": [], "a": []} for m in VF}
        for s in S:
            for m, (d, t) in {"zf": (DUMP, "zf_s%d" % s), "md": (DUMP, "md_s%d" % s), "g8": (DUMPH, "g8_s%d" % s)}.items():
                z = L(root, d, t, f); acc[m]["f"].append(f1(z["test_y"], z["test_full"])); acc[m]["a"].append(auroc(z["test_y"], z["test_full"]))
            for m in ("mmin", "kd"):
                z = dict(np.load(os.path.join(root, C2, "%s_s%d_f%d_logits.npz" % (m, s, f))))
                acc[m]["f"].append(f1(z["test_y"], z["test_full"])); acc[m]["a"].append(auroc(z["test_y"], z["test_full"]))
        for m in VF:
            for mm in ("f", "a"):
                VF[m][mm].append(float(np.mean(acc[m][mm])))
    VF = {k: {mm: np.array(v) for mm, v in d.items()} for k, d in VF.items()}
    for m in VF:
        line = "  %-10s macro-F1 %.4f | AUROC %.4f" % (NAME[m], VF[m]["f"].mean(), VF[m]["a"].mean()); res["full"][m] = {"f": VF[m]["f"].mean(), "a": VF[m]["a"].mean()}
        if m != "zf":
            x, y = ci(VF[m]["f"] - VF["zf"]["f"]), ci(VF[m]["a"] - VF["zf"]["a"]); res["full"][m]["cmp_vs_zf"] = {"f1": x, "auroc": y}
            line += " || −zf: F1 %+.4f [%+.4f,%+.4f] %s / AUROC %+.4f [%+.4f,%+.4f] %s" % (*x, verdict(x[1], x[2]), *y, verdict(y[1], y[2]))
        print(line)
    return res


# ------------------------------------------------------------------ 자체 시험
def selftest():
    import tempfile, shutil
    ok = []
    r = np.random.RandomState(0); N = 4000; pv = np.array([.3, .35, .03, .12, .1, .1]); y = r.choice(K, N, p=pv)
    cal = np.log(pv) + 2.0 * np.eye(K)[y] + r.randn(N, K)
    shifted = cal + np.array([2.0, 0, -1.5, 0, 0, 0])
    rr = np.random.RandomState(5); dif = max(abs(f1(yy, zz) - f1_sk(yy, zz)) for yy, zz in
                                          ((rr.choice(K, 50, p=pv), rr.randn(50, K)) for _ in range(300)))
    ok.append(dif < 1e-12); print("[단위] 빠른 macro-F1 − sklearn 최대 |차| %.1e" % dif)
    oa1 = fit_nll(shifted, y, False)(shifted); ok.append(f1(y, oa1) > f1(y, shifted) + 0.01)
    pm = fit_prior_match(pv, shifted); ok.append(np.abs(softmax(pm(shifted)).mean(0) - pv).max() < 1e-6)
    em, q = fit_em(pv, shifted); fp = np.abs(softmax(em(shifted)).mean(0) - q).max(); ok.append(fp < 1e-6)   # EM 고정점: 평균 사후확률 = 추정 사전확률
    print("[단위] OA1 F1 %.3f → %.3f | 사전맞춤 최대오차 %.1e | EM 고정점 오차 %.1e" % (
        f1(y, shifted), f1(y, oa1), np.abs(softmax(pm(shifted)).mean(0) - pv).max(), fp))
    for case in ("seed0", "all"):
        root = tempfile.mkdtemp(prefix="padv6_")
        for d in (DUMP, DUMPH, C2):
            os.makedirs(os.path.join(root, d))
        r0 = np.random.RandomState(3)
        for f in FOLDS:
            yv = r0.choice(K, 300, p=pv); yt = r0.choice(K, 460, p=pv)
            def save(path, V, T):
                arr = {"val_y": yv, "test_y": yt}
                for k in V:
                    arr["val_" + k], arr["test_" + k] = V[k], T[k]
                np.savez_compressed(path, **arr)
            lg = lambda yy, mu, rng, sh=0.0: np.log(pv) + mu * np.eye(K)[yy] + rng.randn(len(yy), K) + sh * np.array([2.0, 0, -1.5, 0, 0, 0])
            for s in ALL_SEEDS:
                rng = np.random.RandomState(100 * f + s)
                weak = (lg(yv, 1.0, rng, 1.0), lg(yt, 1.0, rng, 1.0)); strong = (lg(yv, 2.5, rng), lg(yt, 2.5, rng))
                base = lambda w: {"image_missing": w, "meta_missing_proj0": w, "meta_missing_input0": w, "full": w}
                for m in ("zf", "md"):
                    save(os.path.join(root, DUMP, "%s_s%d_f%d.npz" % (m, s, f)), base(weak[0]), base(weak[1]))
                save(os.path.join(root, DUMPH, "g8_s%d_f%d.npz" % (s, f)), dict(base(weak[0]), headm=strong[0], headi=strong[0]),
                     dict(base(weak[1]), headm=strong[1], headi=strong[1]))
                if case == "all" or s == 0:
                    for m, src in (("mmin", weak), ("kd", strong)):
                        stem = os.path.join(root, C2, "%s_s%d_f%d" % (m, s, f))
                        save(stem + "_logits.npz", dict(base(src[0]), headi=src[0], headm=src[0]), dict(base(src[1]), headi=src[1], headm=src[1]))
                        ev = {k: {"f1_macro": f1(yt, src[1])} for k in ("full", "image_missing", "meta_missing")}
                        json.dump({"eval": ev, "config": {"method": m, "seed": s, "fold": f, "epochs": 8}}, open(stem + ".json", "w"))
            rng = np.random.RandomState(999 + f); st = (lg(yv, 2.5, rng), lg(yt, 2.5, rng))
            save(os.path.join(root, DUMP, "onlymeta_s0_f%d.npz" % f), {"image_missing": st[0]}, {"image_missing": st[1]})
            save(os.path.join(root, DUMP, "onlyimage_s0_f%d.npz" % f), {"meta_missing_proj0": st[0]}, {"meta_missing_proj0": st[1]})
        res = run(root); shutil.rmtree(root, ignore_errors=True)
        c = res["cells"]["image"]["cmp"]
        ok += [res["seeds"] == ([0] if case == "seed0" else [0, 1, 2]), abs(c["P3 MMIN − zf"]["f1"][0]) < 1e-12,
               c["P3 KD − zf"]["f1"][1] > 0, c["P1 OA1 클래스별 편향(val NLL) − zf"]["f1"][1] > 0, not res["warnings"]]
        print("[자체 시험 %s] seed %s | MMIN(=zf) ΔF1 %+.4f | KD(강한 신호) ΔF1 %+.4f | OA1 ΔF1 %+.4f" % (
            case, res["seeds"], c["P3 MMIN − zf"]["f1"][0], c["P3 KD − zf"]["f1"][0], c["P1 OA1 클래스별 편향(val NLL) − zf"]["f1"][0]))
    print("\n자체 시험:", ok); print("자체 시험 판정:", "모두 통과" if all(ok) else "★실패")
    return all(ok)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    r = run(".")
    if r is not None:
        out = "results/thesis_round/V3/pad_v6_compare.json"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            out = out[:-5] + "_" + time.strftime("%Y%m%d_%H%M%S") + ".json"
        json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float); print("\n결과 저장:", out)
    print("=== ALL DONE (PAD 선행 기법 비교) ===")
