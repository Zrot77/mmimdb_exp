"""추가 실험 v7 — 작업 3(PAD K·T 분해 시도) + 작업 1·2의 PAD 부분. 학습 없음, CPU, 저장된 로짓
  python v7_pad_decomp.py              # 서버 ~/Yechan/mmimdb_exp (conda mmimdb)
  python v7_pad_decomp.py --selftest
규칙: thesis_round/ADDENDUM_v7_prereg.md 작업 3. 재보정 ρ = pad_v6_compare.fit_f1_bias(본문 4.4절과 같은 좌표 상승, val) → test argmax.
R 로짓은 V2/dump/onlymeta_s0·onlyimage_s0에 이미 저장되어 있음(재학습 없음). 혼합 추론은 α(val AUROC) → 재보정 순서.
폴드마다 seed 0~2 평균 → 폴드 5개 짝지은 CI. "PAD를 종합표에 넣는다/넣지 않는다"는 결론을 내리지 않고 숫자만 출력.
출력: results/thesis_round/V7/analysis/v7_pad_decomp.json (있으면 시각을 붙인 새 이름)
"""
import os, sys, json, hashlib, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pad_v6_compare import f1, auroc, fit_f1_bias, DUMP, DUMPH, C2, CELLS, FOLDS, ALL_SEEDS
from pad_v4_mai import pick_alpha
from v7_mmimdb_decomp import paired_ci, gain_decomposition, excess_over_K, fmt, fmt_gap

PREREG = "thesis_round/ADDENDUM_v7_prereg.md"
OUT = "results/thesis_round/V7/analysis"
MS = ("zf", "md", "g8", "mai", "mmin", "kd")
NAME = {"R": "참조 R", "zf": "zf", "md": "ModDrop", "g8": "γ8 융합", "mai": "혼합 추론", "mmin": "MMIN", "kd": "KD"}


def L(root, d, tag, f):
    p = os.path.join(root, d, "%s_f%d.npz" % (tag, f))
    return dict(np.load(p)) if os.path.exists(p) else None


def score(yv, lv, yt, lt):
    """argmax F1, 재보정 F1, AUROC, val 재보정 이득"""
    b = fit_f1_bias(lv, yv)
    return {"f": f1(yt, lt), "x": f1(yt, b(lt)), "a": auroc(yt, lt), "gv": f1(yv, b(lv)) - f1(yv, lv)}


def run(root):
    pr = os.path.join(root, PREREG); md5 = hashlib.md5(open(pr, "rb").read()).hexdigest() if os.path.exists(pr) else "없음"
    print("=" * 118); print("v7 작업 3 — PAD K·T 분해 시도 | 사전 고정 문서 md5 %s | %s" % (md5, time.strftime("%Y-%m-%d %H:%M:%S"))); print("=" * 118)
    src = {"zf": (DUMP, "zf_s%d"), "md": (DUMP, "md_s%d"), "g8": (DUMPH, "g8_s%d")}
    miss = [(d, t % s, f) for d, t in src.values() for s in ALL_SEEDS for f in FOLDS if L(root, d, t % s, f) is None]
    miss += [("C2", "%s_s%d" % (m, s), f) for m in ("mmin", "kd") for s in ALL_SEEDS for f in FOLDS
             if not os.path.exists(os.path.join(root, C2, "%s_s%d_f%d_logits.npz" % (m, s, f)))]
    miss += [(DUMP, t, f) for t in ("onlymeta_s0", "onlyimage_s0") for f in FOLDS if L(root, DUMP, t, f) is None]
    if miss:
        print("★ 없는 로짓 %d개(예: %s) → 중단" % (len(miss), miss[:3])); return None
    res = {"prereg_md5": md5, "cells": {}}
    for cell, key, hk, rtag, rkey in CELLS:
        V = {k: {q: [] for q in ("f", "x", "a", "gv")} for k in ("R",) + MS}
        alphas = []
        for f in FOLDS:
            Rd = L(root, DUMP, rtag, f); r = score(Rd["val_y"], Rd["val_" + rkey], Rd["test_y"], Rd["test_" + rkey])
            for q in r:
                V["R"][q].append(r[q])
            yt = Rd["test_y"]; acc = {m: {q: [] for q in ("f", "x", "a", "gv")} for m in MS}
            for s in ALL_SEEDS:
                D = {m: L(root, d, t % s, f) for m, (d, t) in src.items()}
                for m in ("mmin", "kd"):
                    D[m] = dict(np.load(os.path.join(root, C2, "%s_s%d_f%d_logits.npz" % (m, s, f))))
                for m, z in D.items():
                    if not np.array_equal(z["test_y"], yt):
                        sys.exit("★ K3 라벨 불일치 %s s%d f%d" % (m, s, f))
                    sc = score(z["val_y"], z["val_" + key], yt, z["test_" + key])
                    for q in sc:
                        acc[m][q].append(sc[q])
                g = D["g8"]; a = pick_alpha(g["val_y"], g["val_" + key], g["val_" + hk]); alphas.append(a)
                sc = score(g["val_y"], a * g["val_" + hk] + (1 - a) * g["val_" + key], yt, a * g["test_" + hk] + (1 - a) * g["test_" + key])
                for q in sc:
                    acc["mai"][q].append(sc[q])
            for m in MS:
                for q in acc[m]:
                    V[m][q].append(float(np.mean(acc[m][q])))
        V = {k: {q: np.array(v) for q, v in d.items()} for k, d in V.items()}
        print("\n" + "-" * 118); print("[%s 결손] R = %s | 혼합 추론 α 분포 %s" % (cell, rtag, {float(a): alphas.count(a) for a in sorted(set(alphas))})); print("-" * 118)
        c = {"mean": {}, "T3": {}, "T1": {}, "T2": {}, "instab": {}}
        print("  %-10s %9s %9s %9s | %-28s %-28s %-28s %-28s" % ("방법", "argmax F1", "재보정 F1", "AUROC", "C", "K", "T", "G"))
        for m in ("R",) + MS:
            c["mean"][m] = {q: float(V[m][q].mean()) for q in ("f", "x", "a")}
            if m == "R":
                print("  %-10s %9.4f %9.4f %9.4f |" % (NAME[m], *[V[m][q].mean() for q in ("f", "x", "a")])); continue
            C, Kc, G = V["R"]["f"] - V[m]["f"], V["R"]["x"] - V[m]["x"], V["R"]["a"] - V[m]["a"]
            c["T3"][m] = {"C": paired_ci(C), "K": paired_ci(Kc), "T": paired_ci(C - Kc), "G": paired_ci(G)}
            print("  %-10s %9.4f %9.4f %9.4f | %-28s %-28s %-28s %-28s" % (NAME[m], *[V[m][q].mean() for q in ("f", "x", "a")],
                  fmt_gap(c["T3"][m]["C"]), fmt_gap(c["T3"][m]["K"]), fmt_gap(c["T3"][m]["T"]), fmt_gap(c["T3"][m]["G"])))
        print("  (C = R − m argmax F1, K = R − m 재보정 F1, T = C − K, G = R − m AUROC; >0 = R보다 낮음)")
        print("\n  [불안정성] 방법별 재보정 이득(test) / val 재보정 이득 − test 재보정 이득(과적합) / K·G 부호 / CI 폭")
        for m in ("R",) + MS:
            gt = V[m]["x"] - V[m]["f"]; ov = V[m]["gv"] - gt
            row = {"recal_gain_test": paired_ci(gt), "val_minus_test_gain": paired_ci(ov)}
            line = "  %-10s 재보정 이득 %s | val−test %s" % (NAME[m], fmt(row["recal_gain_test"]), fmt_gap(row["val_minus_test_gain"]))
            if m != "R":
                Kc, G, C = V["R"]["x"] - V[m]["x"], V["R"]["a"] - V[m]["a"], V["R"]["f"] - V[m]["f"]
                agree = float(np.mean(np.sign(Kc) == np.sign(G)))
                kci, cci = paired_ci(Kc), paired_ci(C)
                row.update(sign_mean_agree=bool(np.sign(Kc.mean()) == np.sign(G.mean())), sign_fold_agree_frac=agree,
                           K_ci_width=float(kci[2] - kci[1]), C_ci_width=float(cci[2] - cci[1]))
                line += " | K·G 부호 평균 %s, 폴드 일치 %.0f%% | CI 폭 K %.4f, C %.4f" % ("일치" if row["sign_mean_agree"] else "불일치", 100 * agree,
                                                                               row["K_ci_width"], row["C_ci_width"])
            c["instab"][m] = row; print(line)
        print("\n  [작업 1 PAD] 고정 기준값(argmax) 이득의 분해 (zf 대비, 폴드 5개)")
        for m in MS[1:]:
            gd = gain_decomposition(V[m]["f"], V[m]["x"], V["zf"]["f"], V["zf"]["x"]); dG = paired_ci(V[m]["a"] - V["zf"]["a"])
            flip = (gd["dC"][3] == "악화" and gd["dK"][3] == "개선") or (gd["dC"][3] == "개선" and gd["dK"][3] == "악화")
            c["T1"][m] = {**{k: gd[k] for k in ("dC", "dK", "dT", "zf_recal_minus_m_fixed")}, "dG": dG, "share_rank": gd["share_rank"], "sign_flip": flip}
            print("    %-10s ΔC %s | ΔK %s | ΔT %s | ΔG %s | zf재보정−m %s | ΔK/ΔC %s%s" % (NAME[m], fmt(gd["dC"]), fmt(gd["dK"]), fmt(gd["dT"]), fmt(dG),
                  fmt(gd["zf_recal_minus_m_fixed"]), "—" if gd["share_rank"] is None else "%.2f" % gd["share_rank"], "  ★부호 뒤집힘" if flip else ""))
        print("\n  [작업 2 PAD] E = F(m,ρ) − F(R,ρ)")
        for m in MS[1:]:
            ex = excess_over_K(V[m]["x"], V["zf"]["x"], V["R"]["x"]); exa = excess_over_K(V[m]["a"], V["zf"]["a"], V["R"]["a"])
            c["T2"][m] = {"F1": ex, "AUROC": exa}
            print("    %-10s K_zf %s | ΔK %s | E %+.4f [%+.4f,%+.4f] → %s || AUROC E %+.4f [%+.4f,%+.4f] → %s" % (
                NAME[m], fmt_gap(ex["K_zf"]), fmt(ex["dK"]), *ex["excess"], *exa["excess"]))
        c["alphas"] = alphas
        res["cells"][cell] = c
    return res


def selftest():
    import tempfile, shutil
    K = 6; pv = np.array([.3, .35, .03, .12, .1, .1]); ok = []
    root = tempfile.mkdtemp(prefix="v7p_")
    for d in (DUMP, DUMPH, C2):
        os.makedirs(os.path.join(root, d))
    r0 = np.random.RandomState(3)
    lg = lambda yy, mu, rng, sh=0.0: np.log(pv) + mu * np.eye(K)[yy] + rng.randn(len(yy), K) + sh * np.array([2.0, 0, -1.5, 0, 0, 0])
    for f in FOLDS:
        yv = r0.choice(K, 300, p=pv); yt = r0.choice(K, 460, p=pv)
        def save(path, Vd, Td):
            arr = {"val_y": yv, "test_y": yt}
            for k in Vd:
                arr["val_" + k], arr["test_" + k] = Vd[k], Td[k]
            np.savez_compressed(path, **arr)
        for s in ALL_SEEDS:
            rng = np.random.RandomState(100 * f + s)
            shifted = (lg(yv, 1.5, rng, 1.0), lg(yt, 1.5, rng, 1.0)); good = (lg(yv, 2.5, rng), lg(yt, 2.5, rng))
            base = lambda w: {"image_missing": w, "meta_missing_proj0": w, "full": w}
            save(os.path.join(root, DUMP, "zf_s%d_f%d.npz" % (s, f)), base(shifted[0]), base(shifted[1]))
            save(os.path.join(root, DUMP, "md_s%d_f%d.npz" % (s, f)), base(good[0]), base(good[1]))
            save(os.path.join(root, DUMPH, "g8_s%d_f%d.npz" % (s, f)), dict(base(shifted[0]), headm=good[0], headi=good[0]), dict(base(shifted[1]), headm=good[1], headi=good[1]))
            for m, src in (("mmin", shifted), ("kd", good)):
                save(os.path.join(root, C2, "%s_s%d_f%d_logits.npz" % (m, s, f)), base(src[0]), base(src[1]))
        rng = np.random.RandomState(999 + f); st = (lg(yv, 2.5, rng), lg(yt, 2.5, rng))
        save(os.path.join(root, DUMP, "onlymeta_s0_f%d.npz" % f), {"image_missing": st[0]}, {"image_missing": st[1]})
        save(os.path.join(root, DUMP, "onlyimage_s0_f%d.npz" % f), {"meta_missing_proj0": st[0]}, {"meta_missing_proj0": st[1]})
    r = run(root); shutil.rmtree(root, ignore_errors=True)
    c = r["cells"]["image"]
    ok.append(abs(c["T1"]["mmin"]["dC"][0]) < 1e-12)                       # MMIN = zf
    ok.append(c["T3"]["zf"]["T"][1] > 0)                                   # 기준값만 틀어진 zf → T > 0
    ok.append(c["instab"]["zf"]["recal_gain_test"][3] == "개선")            # 재보정이 zf를 회복
    print("\n자체 시험:", ok); print("자체 시험 판정:", "모두 통과" if all(ok) else "★실패")
    return all(ok)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    r = run(".")
    if r is not None:
        os.makedirs(OUT, exist_ok=True); out = os.path.join(OUT, "v7_pad_decomp.json")
        if os.path.exists(out):
            out = out[:-5] + "_" + time.strftime("%Y%m%d_%H%M%S") + ".json"
        json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print("\n결과 저장:", out)
    print("=== ALL DONE (v7 작업 3 PAD) ===")
