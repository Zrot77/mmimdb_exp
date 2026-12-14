"""추가 분석 v8 — 작업 B(새 분석), C(최종본 수치 재계산), E(seed별 긴 형식 CSV). 학습 없음, CPU, 저장된 로짓
  python v8_analysis.py check      # 입력 파일이 모두 있는지만 확인
  python v8_analysis.py B          # 작업 B1~B5 (thesis_round/ADDENDUM_v8_prereg.md)
  python v8_analysis.py C          # 최종본 표 4.2~4.6·본문 인용 수치 재계산(대조는 결과 보고에서)
  python v8_analysis.py E          # seed별 긴 형식 CSV
  python v8_analysis.py --selftest
서버 ~/Yechan/mmimdb_exp, conda mmimdb. 출력: results/thesis_round/V8/ (있으면 시각을 붙인 새 이름), 로그는 표준 출력
"""
import os, sys, json, csv, glob, hashlib, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmimdb_v2_analysis import f1_at05, f1_recal_exact, fit_thr_exact, auprc, load_run, L_RAW
from mmimdb_v2_mai import pick_alpha
from mmimdb_v2_robust import wf1, wap
from v7_mmimdb_decomp import paired_ci, load_all
import pad_v6_compare as P6
from pad_v4_mai import pick_alpha as pad_alpha

PREREG = "thesis_round/ADDENDUM_v8_prereg.md"
V2, V3, V7, V8 = "results/thesis_round/V2", "results/thesis_round/V3", "results/thesis_round/V7", "results/thesis_round/V8"
C1 = {"clip": V3 + "/C1_mmimdb", "siglip": V7 + "/C1_merged_siglip"}
CELLS = (("text", "textmissing", "headi", "R_image_only"), ("image", "imagemissing", "headt", "R_text_only"))
CN = {"text": "텍스트 결손", "image": "영상 결손", "full": "결손 없음", "meta": "메타 결손", "meta_in0": "메타 결손(입력 0, 참고)"}
SEEDS = [1, 2, 3, 4, 5]
FZF = {"R_image_only": "image_only", "R_text_only": "text_only", "zf": "zerofill", "md": "moddrop", "g8": "gamma_g8.0", "gm": "gamma_moddrop_g8.0"}
ETAF = {"Re_image_only": "image_only", "Re_text_only": "text_only", "zfe": "zerofill", "g8e": "gamma_g8.0"}
PAD_CELLS = (("image", "image_missing", "headm", "onlymeta_s0", "image_missing"),
             ("meta", "meta_missing_proj0", "headi", "onlyimage_s0", "meta_missing_proj0"),
             ("meta_in0", "meta_missing_input0", "headi", "onlyimage_s0", "meta_missing_proj0"))
BOOT_B, BOOT_SEED = 1000, 20261107


def md5():
    return hashlib.md5(open(PREREG, "rb").read()).hexdigest() if os.path.exists(PREREG) else "없음"


def head(title):
    print("=" * 112); print("%s | 사전 고정 문서 md5 %s | %s" % (title, md5(), time.strftime("%F %T"))); print("=" * 112)


def save(obj, name):
    os.makedirs(V8, exist_ok=True); base = os.path.join(V8, name)
    if os.path.exists(base + ".json"):
        base += "_" + time.strftime("%Y%m%d_%H%M%S")
    json.dump(obj, open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else (float(o) if isinstance(o, np.floating) else str(o)))
    print("결과 저장:", base + ".json"); return base + ".json"


def fm(t, gap=False):
    m, lo, hi, v = t
    tag = (">0" if lo > 0 else ("<0" if hi < 0 else "~0")) if gap else v
    return "%+.4f [%+.4f, %+.4f] %s" % (m, lo, hi, tag)


def met(yv, yt, z, key):
    return {"f": f1_at05(yt, z["test_" + key]), "x": f1_recal_exact(yv, z["val_" + key], yt, z["test_" + key]), "a": auprc(yt, z["test_" + key])}


def mix(yv, yt, g, nk, hk):
    a, _ = pick_alpha(yv, g["val_" + nk], g["val_" + hk])
    zv, zt = a * g["val_" + hk] + (1 - a) * g["val_" + nk], a * g["test_" + hk] + (1 - a) * g["test_" + nk]
    return {"f": f1_at05(yt, zt), "x": f1_recal_exact(yv, zv, yt, zt), "a": auprc(yt, zt)}, a, zv, zt


# ---------------------------------------------------------------- 불러오기
def load_main(bb):
    runs, seeds, yv, yt = load_all(".", bb, C1[bb])
    return runs, seeds, yv, yt


def load_frozen(bb):
    d = os.path.join(V7, "T7_frozen_" + bb); out = {}
    for k, f in FZF.items():
        for s in SEEDS:
            r = load_run(os.path.join(d, "%s_%s_s%d" % (bb, f, s)))
            if r is None:
                sys.exit("★ 없는 고정 설정 run %s_%s_s%d" % (bb, f, s))
            out[(k, s)] = r[1]
    return out


def load_eta():
    d = os.path.join(V7, "T8_eta"); out = {}
    for k, f in ETAF.items():
        for s in SEEDS:
            r = load_run(os.path.join(d, "clip_%s_s%d" % (f, s)))
            if r is None:
                sys.exit("★ 없는 학습 결손 run clip_%s_s%d" % (f, s))
            out[(k, s)] = r[1]
    return out


def Lp(d, tag, f):
    p = os.path.join(d, "%s_f%d.npz" % (tag, f))
    return dict(np.load(p)) if os.path.exists(p) else None


def pad_fold(f, key, hk, rtag, rkey, with_c2=True):
    """폴드 f: R(seed 0)과 seed 0~2의 zf·md·g8·head·mai(·mmin·kd) 지표(argmax F1 f, 재보정 F1 x, AUROC a)와 α"""
    Rd = Lp(P6.DUMP, rtag, f); yt = Rd["test_y"]
    def sc(yv, lv, lt):
        b = P6.fit_f1_bias(lv, yv); return {"f": P6.f1(yt, lt), "x": P6.f1(yt, b(lt)), "a": P6.auroc(yt, lt)}
    out = {"R": [sc(Rd["val_y"], Rd["val_" + rkey], Rd["test_" + rkey])]}
    alphas = []
    for s in P6.ALL_SEEDS:
        for m, d in (("zf", P6.DUMP), ("md", P6.DUMP)):
            z = Lp(d, "%s_s%d" % (m, s), f); assert np.array_equal(z["test_y"], yt)
            out.setdefault(m, []).append(sc(z["val_y"], z["val_" + key], z["test_" + key]))
        g = Lp(P6.DUMPH, "g8_s%d" % s, f); assert np.array_equal(g["test_y"], yt)
        out.setdefault("g8", []).append(sc(g["val_y"], g["val_" + key], g["test_" + key]))
        out.setdefault("head", []).append(sc(g["val_y"], g["val_" + hk], g["test_" + hk]))
        a = pad_alpha(g["val_y"], g["val_" + key], g["val_" + hk]); alphas.append((s, a))
        out.setdefault("mai", []).append(sc(g["val_y"], a * g["val_" + hk] + (1 - a) * g["val_" + key], a * g["test_" + hk] + (1 - a) * g["test_" + key]))
        if with_c2:
            for m in ("mmin", "kd"):
                p = os.path.join(P6.C2, "%s_s%d_f%d_logits.npz" % (m, s, f))
                z = dict(np.load(p)) if os.path.exists(p) else None
                if z is not None and ("val_" + key) in z:
                    out.setdefault(m, []).append(sc(z["val_y"], z["val_" + key], z["test_" + key]))
        fz = Lp(P6.DUMP, "zf_s%d" % s, f)
        if "test_full" in fz:
            out.setdefault("zf_full", []).append(sc(fz["val_y"], fz["val_full"], fz["test_full"]))
            for m, d, tg in (("md_full", P6.DUMP, "md_s%d"), ("g8_full", P6.DUMPH, "g8_s%d")):
                z = Lp(d, tg % s, f)
                if z is not None and "test_full" in z:
                    out.setdefault(m, []).append(sc(z["val_y"], z["val_full"], z["test_full"]))
    return out, alphas


def pad_all(cells=PAD_CELLS, with_c2=True):
    """{cell: {m: {q: array(fold)}}}, α 목록. 폴드마다 seed 평균(R은 seed 0)"""
    res, al = {}, {}
    for cell, key, hk, rtag, rkey in cells:
        V, A = {}, []
        for f in P6.FOLDS:
            o, a = pad_fold(f, key, hk, rtag, rkey, with_c2 and cell != "meta_in0")
            A += [(s, f, x) for s, x in a]
            for m, lst in o.items():
                for q in "fxa":
                    V.setdefault(m, {}).setdefault(q, []).append(float(np.mean([d[q] for d in lst])))
        res[cell] = {m: {q: np.array(v) for q, v in d.items()} for m, d in V.items()}; al[cell] = A
    return res, al


# ---------------------------------------------------------------- check
def check():
    head("v8 입력 확인"); miss = []
    for bb in ("clip", "siglip"):
        try:
            runs, seeds, _, _ = load_main(bb); print("  [%s 본문] run %d개, MMIN seed %s, KD seed %s" % (bb, len(runs), seeds["mmin"], seeds["kd"]))
            if seeds["mmin"] != SEEDS or seeds["kd"] != SEEDS:
                miss.append("%s MMIN/KD seed 부족" % bb)
        except SystemExit as e:
            miss.append(str(e))
        for k, f in FZF.items():
            for s in SEEDS:
                if load_run(os.path.join(V7, "T7_frozen_" + bb, "%s_%s_s%d" % (bb, f, s))) is None:
                    miss.append("고정 %s_%s_s%d" % (bb, f, s))
    for k, f in ETAF.items():
        for s in SEEDS:
            if load_run(os.path.join(V7, "T8_eta", "clip_%s_s%d" % (f, s))) is None:
                miss.append("학습 결손 clip_%s_s%d" % (f, s))
    for f in P6.FOLDS:
        for tg in ["zf_s%d" % s for s in P6.ALL_SEEDS] + ["md_s%d" % s for s in P6.ALL_SEEDS] + ["onlymeta_s0", "onlyimage_s0"]:
            if Lp(P6.DUMP, tg, f) is None:
                miss.append("PAD dump %s_f%d" % (tg, f))
        for s in P6.ALL_SEEDS:
            if Lp(P6.DUMPH, "g8_s%d" % s, f) is None:
                miss.append("PAD dumpH g8_s%d_f%d" % (s, f))
    z = Lp(P6.DUMPH, "g8_s0", 0); print("  PAD dumpH 키:", sorted(k for k in z if k.startswith("test_")) if z else None)
    z = Lp(P6.DUMP, "zf_s0", 0); print("  PAD dump zf 키:", sorted(k for k in z if k.startswith("test_")) if z else None)
    p = os.path.join(P6.C2, "mmin_s0_f0_logits.npz"); print("  PAD C2 mmin 키:", sorted(k for k in np.load(p).files if k.startswith("test_")) if os.path.exists(p) else None)
    print("  견고성 json:", sorted(glob.glob(V2 + "/mmimdb_v2_robust_*.json")))
    print("\n없는 입력: %s" % ("없음" if not miss else miss[:20]))
    print("=== ALL DONE (v8 check) ===")


# ---------------------------------------------------------------- B
def boot_weights(N):
    rng = np.random.RandomState(BOOT_SEED)
    return np.stack([np.bincount(rng.randint(0, N, N), minlength=N) for _ in range(BOOT_B)]).astype(np.float32)


def preds(yv, z, nk):
    lt = np.asarray(z["test_" + nk], np.float64)
    return {"x": lt >= fit_thr_exact(yv, z["val_" + nk])[None, :],
            "f": (1.0 / (1.0 + np.exp(-np.asarray(z["test_" + nk], np.float32)))) > np.float32(0.5)}


def boot_cmp(name, A, Bm, ma, mb, yt, W, seeds, extra=None):
    """A·Bm: {seed: preds}. 통계량 = seed 평균(F(a,ma) − F(b,mb)). extra=(A2,B2,ma2,mb2)이면 (첫째 − 둘째) 차이(ΔT용)."""
    L = range(yt.shape[1]); one = np.ones((1, yt.shape[0]), np.float32)
    def st(w):
        v = [wf1(A[s][ma], yt, w, L) - wf1(Bm[s][mb], yt, w, L) for s in seeds]
        if extra:
            A2, B2, ma2, mb2 = extra
            v = [v[i] - (wf1(A2[s][ma2], yt, w, L) - wf1(B2[s][mb2], yt, w, L)) for i, s in enumerate(seeds)]
        return v
    dseed = np.array([x[0] for x in st(one)]); c = paired_ci(dseed)
    bt = np.mean(st(W), 0); lo, hi = np.percentile(bt, [2.5, 97.5])
    vb = "개선" if lo > 0 else ("악화" if hi < 0 else "구분 불가")
    return {"name": name, "seed": list(c), "boot": [float(bt.mean()), float(lo), float(hi), vb], "agree": c[3] == vb,
            "seed_width": float(c[2] - c[1]), "boot_width": float(hi - lo)}


def taskB():
    head("v8 작업 B — 경로 비대칭·R 설정 차이·고정 설정 기법 비교·혼합 추론 구성 요소·부트스트랩 확장")
    R = {"B1": {}, "B2": {}, "B3": {}, "B4": {"mmimdb": {}, "pad": {}}, "B5": {}, "checks": {}}
    v7 = json.load(open(V7 + "/analysis/v7_mmimdb_decomp_A_n5.json", encoding="utf-8"))
    MAIN, FROZ = {}, {}
    for bb in ("clip", "siglip"):
        runs, seeds, yv, yt = load_main(bb); FZ = load_frozen(bb)
        for (k, s), z in FZ.items():
            assert np.array_equal(z["test_y"], yt) and np.array_equal(z["val_y"], yv), "고정 설정 라벨 불일치"
        MAIN[bb], FROZ[bb] = (runs, seeds, yv, yt), FZ
        for reg, nk, hk, rk in CELLS:
            tag = "%s/%s" % (bb, reg)
            M = {}
            for st_, src in (("main", lambda k, s: runs[(k, s)]), ("frozen", lambda k, s: FZ[(k, s)])):
                for s in SEEDS:
                    for k in ("zf", "md", "g8", "gm"):
                        M[(st_, k, s)] = met(yv, yt, src(k, s), nk)
                    M[(st_, "head", s)] = met(yv, yt, src("g8", s), hk)
                    M[(st_, "mai", s)], a, _, _ = mix(yv, yt, src("g8", s), nk, hk); M[(st_, "alpha", s)] = a
                    M[(st_, "R", s)] = met(yv, yt, src(rk, s), nk)
                    M[(st_, "Rimg", s)] = met(yv, yt, src("R_image_only", s), "textmissing")
            V = lambda st_, k, q: np.array([M[(st_, k, s)][q] for s in SEEDS])
            # B1
            b1 = {}
            print("\n[B1 %s] D = [보조 − 융합](본문) − [보조 − 융합](고정)" % tag)
            for q, lab in (("a", "AUPRC"), ("x", "재보정 F1")):
                dm, df = V("main", "head", q) - V("main", "g8", q), V("frozen", "head", q) - V("frozen", "g8", q)
                b1[q] = {"main": paired_ci(dm), "frozen": paired_ci(df), "D": paired_ci(dm - df)}
                print("  %-8s 본문 %s | 고정 %s | D %s" % (lab, fm(b1[q]["main"]), fm(b1[q]["frozen"]), fm(b1[q]["D"])))
            R["B1"][tag] = b1
            # B2 (텍스트 결손 로짓의 R(영상만))
            if reg == "text":
                b2 = {"R_main_minus_frozen": {q: paired_ci(V("main", "Rimg", q) - V("frozen", "Rimg", q)) for q in "fxa"}}
                C_ = V("frozen", "R", "f") - V("main", "zf", "f"); K_ = V("frozen", "R", "x") - V("main", "zf", "x")
                b2["gap_vs_frozen_R"] = {"C": paired_ci(C_), "K": paired_ci(K_), "T": paired_ci(C_ - K_), "G": paired_ci(V("frozen", "R", "a") - V("main", "zf", "a"))}
                b2["gap_vs_main_R"] = {"K": paired_ci(V("main", "R", "x") - V("main", "zf", "x"))}
                b2["means"] = {st_: {q: float(V(st_, "Rimg", q).mean()) for q in "fxa"} for st_ in ("main", "frozen")}
                print("[B2 %s] R(영상만) 본문 − 고정: F1@0.5 %s | 재보정 %s | AUPRC %s" % (bb, *[fm(b2["R_main_minus_frozen"][q]) for q in "fxa"]))
                g = b2["gap_vs_frozen_R"]
                print("        본문 zf 대 고정 R: C %s | K %s | T %s | G %s (본문 R 기준 K %s)" % (
                    fm(g["C"], 1), fm(g["K"], 1), fm(g["T"], 1), fm(g["G"], 1), fm(b2["gap_vs_main_R"]["K"], 1)))
                R["B2"][bb] = b2
            # B3
            b3 = {}
            print("[B3 %s] 기법 − zf (재보정 F1 / AUPRC)" % tag)
            for m in ("md", "g8", "gm", "mai"):
                b3[m] = {st_: {q: paired_ci(V(st_, m, q) - V(st_, "zf", q)) for q in "xa"} for st_ in ("frozen", "main")}
                print("  %-4s 고정 %s / %s | 본문 %s / %s" % (m, fm(b3[m]["frozen"]["x"]), fm(b3[m]["frozen"]["a"]), fm(b3[m]["main"]["x"]), fm(b3[m]["main"]["a"])))
                ref = v7["bb"][bb]["cells"][reg]["T1"][m]
                d = max(abs(b3[m]["main"]["x"][0] - ref["dK"][0]), abs(b3[m]["main"]["a"][0] - ref["dG"][0]))
                R["checks"]["B3_vs_v7_%s_%s" % (tag, m)] = d
            R["B3"][tag] = b3
            # B4 MM-IMDb
            b4 = {"mai_minus_head": {q: paired_ci(V("main", "mai", q) - V("main", "head", q)) for q in "fxa"},
                  "head_minus_fused": {q: paired_ci(V("main", "head", q) - V("main", "g8", q)) for q in "fxa"},
                  "alpha": [M[("main", "alpha", s)] for s in SEEDS]}
            print("[B4 %s] 혼합 − 보조만: 재보정 %s | AUPRC %s || 보조만 − 융합: 재보정 %s | AUPRC %s | α %s" % (
                tag, fm(b4["mai_minus_head"]["x"]), fm(b4["mai_minus_head"]["a"]), fm(b4["head_minus_fused"]["x"]), fm(b4["head_minus_fused"]["a"]), b4["alpha"]))
            R["B4"]["mmimdb"][tag] = b4
    chk = max(R["checks"].values()); print("\n[점검] B3 본문 설정 값 vs v7 작업 1 최대 |차| %.2e → %s" % (chk, "통과" if chk <= 1e-9 else "★불일치"))
    # B4 PAD
    P, AL = pad_all(with_c2=False)
    for cell in ("image", "meta", "meta_in0"):
        V = P[cell]
        b = {"mai_minus_head": {q: paired_ci(V["mai"][q] - V["head"][q]) for q in "fa"},
             "head_minus_fused": {q: paired_ci(V["head"][q] - V["g8"][q]) for q in "fa"},
             "mai_minus_fused": {q: paired_ci(V["mai"][q] - V["g8"][q]) for q in "fa"},
             "alpha": AL[cell]}
        print("[B4 PAD %s] 혼합 − 보조만: F1 %s | AUROC %s || 보조만 − 융합: F1 %s | AUROC %s" % (
            CN[cell], fm(b["mai_minus_head"]["f"]), fm(b["mai_minus_head"]["a"]), fm(b["head_minus_fused"]["f"]), fm(b["head_minus_fused"]["a"])))
        print("        α(seed, 폴드, α): %s" % AL[cell])
        R["B4"]["pad"][cell] = b
    # B5
    print("\n[B5] 테스트 표본 부트스트랩(B=%d, 난수 %d, 기준값 val 고정)" % (BOOT_B, BOOT_SEED))
    rows = []
    for bb in ("clip", "siglip"):
        runs, seeds, yv, yt = MAIN[bb]; W = boot_weights(yt.shape[0]); yb = yt.astype(bool)
        for reg, nk, hk, rk in CELLS:
            PZ = {s: preds(yv, runs[("zf", s)], nk) for s in SEEDS}
            for m in ("md", "mmin", "kd"):
                PM = {s: preds(yv, runs[(m, s)], nk) for s in seeds[m]}
                for nm, ma, mb, A_, B_ in (("ΔC", "f", "f", PM, PZ), ("ΔK", "x", "x", PM, PZ), ("F(zf,ρ) − F(m,0.5)", "x", "f", PZ, PM)):
                    r = boot_cmp(nm, A_, B_, ma, mb, yb, W, seeds[m]); r.update(bb=bb, cond=reg, method=m); rows.append(r)
        if bb == "clip":
            E_ = load_eta()
            for reg, nk, hk, rk in CELLS:
                PZ = {s: preds(yv, runs[("zf", s)], nk) for s in SEEDS}; PE = {s: preds(yv, E_[("zfe", s)], nk) for s in SEEDS}
                for nm, ma, mb, ex in (("ΔC", "f", "f", None), ("ΔK", "x", "x", None), ("ΔT", "f", "f", (PE, PZ, "x", "x"))):
                    r = boot_cmp(nm, PE, PZ, ma, mb, yb, W, SEEDS, ex); r.update(bb="clip", cond=reg, method="zf-η − 본문 zf"); rows.append(r)
    for r in rows:
        print("  %-6s %-5s %-16s %-20s seed %s | boot %+.4f [%+.4f, %+.4f] %-5s %s" % (r["bb"], r["cond"], r["method"], r["name"], fm(r["seed"]), *r["boot"], "일치" if r["agree"] else "★다름"))
    dis = [r for r in rows if not r["agree"]]
    print("  판정이 다른 칸 %d / %d" % (len(dis), len(rows)))
    R["B5"] = {"rows": rows, "n": len(rows), "disagree": [(r["bb"], r["cond"], r["method"], r["name"], r["seed"][3], r["boot"][3]) for r in dis],
               "boot_narrower": sum(1 for r in rows if r["boot_width"] < r["seed_width"])}
    save(R, "v8_B"); print("=== ALL DONE (v8 B) ===")


# ---------------------------------------------------------------- C
def taskC():
    head("v8 작업 C — 최종본 수치 재계산(MM-IMDb·PAD)")
    out = {"mmimdb": {}, "pad": {}, "robust": {}}
    for bb in ("clip", "siglip"):
        runs, seeds, yv, yt = load_main(bb); o = {}
        vpos = yv.sum(0); o["min_val_pos"] = int(vpos.min())
        Ff = {s: met(yv, yt, runs[("zf", s)], "full") for s in SEEDS}
        for k in ("md", "g8", "gm", "mmin", "kd"):
            for s in seeds[k] if k in ("mmin", "kd") else SEEDS:
                Ff[(k, s)] = met(yv, yt, runs[(k, s)], "full")
        FV = lambda q: np.array([Ff[s][q] for s in SEEDS])
        o["full_zf"] = {q: float(FV(q).mean()) for q in "fxa"}
        o["full_minus_zf"] = {k: {q: paired_ci(np.array([Ff[(k, s)][q] for s in SEEDS]) - FV(q)) for q in "fxa"} for k in ("md", "g8", "gm", "mmin", "kd")}
        for reg, nk, hk, rk in CELLS:
            M = {}
            for s in SEEDS:
                for k, key in (("R", rk), ("zf", "zf"), ("md", "md"), ("g8", "g8"), ("gm", "gm"), ("mmin", "mmin"), ("kd", "kd")):
                    M[(k, s)] = met(yv, yt, runs[(key, s)], nk)
                M[("head", s)] = met(yv, yt, runs[("g8", s)], hk)
                M[("mai", s)], a, _, _ = mix(yv, yt, runs[("g8", s)], nk, hk); M[("alpha", s)] = a
                M[("gmhead", s)] = met(yv, yt, runs[("gm", s)], hk)
                M[("gmmai", s)], _, _, _ = mix(yv, yt, runs[("gm", s)], nk, hk)
            V = lambda k, q: np.array([M[(k, s)][q] for s in SEEDS])
            c = {"mean": {k: {q: float(V(k, q).mean()) for q in "fxa"} for k in ("R", "zf", "md", "g8", "gm", "mmin", "kd", "head", "mai", "gmhead", "gmmai")}}
            C_, K_ = V("R", "f") - V("zf", "f"), V("R", "x") - V("zf", "x")
            c["T42"] = {"C": paired_ci(C_), "L": L_RAW[bb][reg], "L_minus_zf": L_RAW[bb][reg] - float(V("zf", "f").mean())}
            dA = V("R", "a") - V("zf", "a")
            c["T43"] = {"C": paired_ci(C_), "T": paired_ci(C_ - K_), "K": paired_ci(K_), "dAUPRC": paired_ci(dA),
                        "zf_recal_gain": float((V("zf", "x") - V("zf", "f")).mean()),
                        "I": float((FV("x") - V("R", "x")).mean()),
                        "Tprime": float(((V("zf", "x") - V("zf", "f")) - (FV("x") - FV("f"))).mean()),
                        "D": float((FV("f") - V("zf", "f")).mean())}
            c["T44"] = {}
            for m in ("g8", "md", "gm", "mmin", "kd"):
                dk, dg = paired_ci(V(m, "x") - V("zf", "x")), paired_ci(V(m, "a") - V("zf", "a"))
                c["T44"][m] = {"dK": dk, "dG": dg, "recovery": float(dg[0] / dA.mean()), "dC": paired_ci(V(m, "f") - V("zf", "f"))}
            c["S47"] = {"head_minus_R_a": float((V("head", "a") - V("R", "a")).mean()), "head_minus_fused_a": paired_ci(V("head", "a") - V("g8", "a")),
                        "fused_minus_R_a": float((V("g8", "a") - V("R", "a")).mean()), "gm_head_minus_fused_a": float((V("gmhead", "a") - V("gm", "a")).mean())}
            c["T45"] = {"vs_g8": paired_ci(V("mai", "x") - V("g8", "x")), "vs_head": paired_ci(V("mai", "x") - V("head", "x")),
                        "vs_head_mean_x": float((V("mai", "x") - V("head", "x")).mean()),
                        "vs_md": paired_ci(V("mai", "x") - V("md", "x")), "vs_gm": paired_ci(V("mai", "x") - V("gm", "x")),
                        "vs_R": paired_ci(V("mai", "x") - V("R", "x")), "recal_drop": float((V("mai", "x") - V("mai", "f")).mean()),
                        "gm_rule_gain": paired_ci(V("gmmai", "x") - V("gm", "x")), "alpha": [M[("alpha", s)] for s in SEEDS]}
            o[reg] = c
            t3 = c["T43"]
            print("\n[%s %s] R %.4f/%.4f/%.4f zf %.4f/%.4f/%.4f | C %s | T %s | K %s | ΔAUPRC %s | 재보정 이득 %.4f | I %.4f | T′ %+.4f | D %.4f | L %.3f, L−zf %+.4f" % (
                bb, reg, *[c["mean"]["R"][q] for q in "fxa"], *[c["mean"]["zf"][q] for q in "fxa"], fm(t3["C"], 1), fm(t3["T"], 1), fm(t3["K"], 1),
                fm(t3["dAUPRC"], 1), t3["zf_recal_gain"], t3["I"], t3["Tprime"], t3["D"], c["T42"]["L"], c["T42"]["L_minus_zf"]))
            for m, t in c["T44"].items():
                print("  [4.4] %-4s 재보정 %s (AUPRC %s) / 회복 %.2f | @0.5 %s" % (m, fm(t["dK"]), fm(t["dG"]), t["recovery"], fm(t["dC"])))
            s7 = c["S47"]; print("  [4.7] 보조−R AUPRC %+.4f | 보조−융합 %s | 융합−R %+.4f | γ+MD 보조−융합 %+.4f" % (s7["head_minus_R_a"], fm(s7["head_minus_fused_a"]), s7["fused_minus_R_a"], s7["gm_head_minus_fused_a"]))
            t5 = c["T45"]
            print("  [4.5] −γ8 %s | −보조만 %s (평균 %+.5f) | −MD %s | −γ+MD %s | −R %s | 재보정 빼면 %.4f | γ+MD 적용 %s | α %s" % (
                fm(t5["vs_g8"]), fm(t5["vs_head"]), t5["vs_head_mean_x"], fm(t5["vs_md"]), fm(t5["vs_gm"]), fm(t5["vs_R"]), t5["recal_drop"], fm(t5["gm_rule_gain"]), t5["alpha"]))
        print("\n[%s 결손 없음] zf %.4f/%.4f/%.4f | 검증 양성 최소 %d" % (bb, *[o["full_zf"][q] for q in "fxa"], o["min_val_pos"]))
        for k, d in o["full_minus_zf"].items():
            print("  %-4s − zf: @0.5 %s | 재보정 %s | AUPRC %s" % (k, fm(d["f"]), fm(d["x"]), fm(d["a"])))
        out["mmimdb"][bb] = o
    # PAD
    P, AL = pad_all(with_c2=False)
    for cell in ("image", "meta", "meta_in0"):
        V = P[cell]; c = {"mean": {m: {q: float(v.mean()) for q, v in d.items()} for m, d in V.items()}}
        c["C"] = paired_ci(V["R"]["f"] - V["zf"]["f"]); c["G"] = paired_ci(V["R"]["a"] - V["zf"]["a"])
        if "zf_full" in V:
            c["I_f"] = float((V["zf_full"]["f"] - V["R"]["f"]).mean()); c["I_a"] = float((V["zf_full"]["a"] - V["R"]["a"]).mean())
            c["drop_f"] = float((V["zf_full"]["f"] - V["zf"]["f"]).mean())
        c["vs_zf"] = {m: {q: paired_ci(V[m][q] - V["zf"][q]) for q in "fa"} for m in ("md", "g8", "mai", "head")}
        c["T46"] = {nm: {q: paired_ci(V["mai"][q] - V[b][q]) for q in "fa"} for nm, b in (("vs_g8", "g8"), ("vs_head", "head"), ("vs_md", "md"), ("vs_R", "R"))}
        c["head_minus_fused"] = {q: paired_ci(V["head"][q] - V["g8"][q]) for q in "fa"}
        c["md_minus_g8"] = {q: paired_ci(V["md"][q] - V["g8"][q]) for q in "fa"}
        print("\n[PAD %s] R %.4f/%.4f zf %.4f/%.4f | C %s | AUROC R−zf %s | I(F1) %s | I(AUROC) %s | 저하 %s" % (
            CN[cell], c["mean"]["R"]["f"], c["mean"]["R"]["a"], c["mean"]["zf"]["f"], c["mean"]["zf"]["a"], fm(c["C"], 1), fm(c["G"], 1),
            "%.4f" % c["I_f"] if "I_f" in c else "-", "%.4f" % c["I_a"] if "I_a" in c else "-", "%.4f" % c["drop_f"] if "drop_f" in c else "-"))
        for m in ("md", "g8", "mai", "head"):
            print("  %-4s − zf: F1 %s | AUROC %s" % (m, fm(c["vs_zf"][m]["f"]), fm(c["vs_zf"][m]["a"])))
        print("  ModDrop − γ8: F1 %s | AUROC %s" % (fm(c["md_minus_g8"]["f"]), fm(c["md_minus_g8"]["a"])))
        for nm, d in c["T46"].items():
            print("  [4.6] 혼합 %s: F1 %s | AUROC %s" % (nm, fm(d["f"]), fm(d["a"])))
        print("  [4.7] 보조 − 융합: F1 %s | AUROC %s" % (fm(c["head_minus_fused"]["f"]), fm(c["head_minus_fused"]["a"])))
        if cell == "image":   # seed별 혼합 − γ8 (폴드 5개)
            c["seedwise_mai_minus_g8_f"] = {}
            for s in P6.ALL_SEEDS:
                d = []
                for f in P6.FOLDS:
                    g = Lp(P6.DUMPH, "g8_s%d" % s, f); yt = g["test_y"]
                    a = [x for (ss, ff, x) in AL[cell] if ss == s and ff == f][0]
                    zt = a * g["test_headm"] + (1 - a) * g["test_image_missing"]
                    d.append(P6.f1(yt, zt) - P6.f1(yt, g["test_image_missing"]))
                c["seedwise_mai_minus_g8_f"][s] = paired_ci(np.array(d))
                print("  seed %d 혼합 − γ8 F1 %s" % (s, fm(c["seedwise_mai_minus_g8_f"][s])))
        if "zf_full" in V:
            print("  결손 없음 F1: zf %.4f%s%s" % (V["zf_full"]["f"].mean(), " | γ8 %.4f" % V["g8_full"]["f"].mean() if "g8_full" in V else "",
                                                " | ModDrop %.4f" % V["md_full"]["f"].mean() if "md_full" in V else ""))
        c["alpha"] = AL[cell]; out["pad"][cell] = c
    # 4.10 견고성(기존 결과 json에서 다시 셈)
    for p in sorted(glob.glob(V2 + "/mmimdb_v2_robust_*seeds12345*.json")):
        d = json.load(open(p, encoding="utf-8")); n = narrow = agree_sig = sig = 0; r3 = {}
        for reg, cell in d["cells"].items():
            for k, v in cell.items():
                if isinstance(v, dict) and "boot" in v and "seed" in v:
                    n += 1; s_ = v["seed"]; b_ = v["boot"]
                    narrow += (b_[2] - b_[1]) < (s_[2] - s_[1])
                    vs = "개선" if s_[1] > 0 else ("악화" if s_[2] < 0 else "구분 불가"); vb = "개선" if b_[1] > 0 else ("악화" if b_[2] < 0 else "구분 불가")
                    if vs != "구분 불가":
                        sig += 1; agree_sig += vs == vb
            if "R3" in cell:
                full = cell["C1 zf+재보정 − zf"]["seed"][0]
                r3[reg] = {n_: cell["R3"][n_]["c1"] / full for n_ in ("300", "600", "1200")}
        out["robust"][os.path.basename(p)] = {"n": n, "boot_narrower": int(narrow), "sig": sig, "sig_agree": agree_sig, "R3_ratio": r3}
        print("\n[4.10] %s: 비교 %d개, 부트스트랩이 더 좁음 %d개, seed 판정 개선·악화 %d개 중 부트스트랩 같은 판정 %d개, R3 유지 비율 %s" % (
            os.path.basename(p), n, narrow, sig, agree_sig, {k: {a: round(b, 3) for a, b in v.items()} for k, v in r3.items()}))
    save(out, "v8_C"); print("=== ALL DONE (v8 C) ===")


# ---------------------------------------------------------------- E
def taskE():
    head("v8 작업 E — seed별 긴 형식 CSV(MM-IMDb·PAD)")
    from v3_compare_mmimdb import fit_bias, fit_platt, fit_prior_match, fit_em
    rows = []
    add = lambda bb, st, cond, m, s, d: rows.extend([["MM-IMDb", bb, st, cond, m, s, q, "%.6f" % d[q]] for q in ("f", "x", "a")])
    for bb in ("clip", "siglip"):
        runs, seeds, yv, yt = load_main(bb); FZ = load_frozen(bb); pis = yv.mean(0).astype(np.float64)
        for reg, nk, hk, rk in CELLS + (("full", "full", None, None),):
            for s in SEEDS:
                keys = (("zf", "zf"), ("md", "md"), ("g8", "g8"), ("gm", "gm"), ("mmin", "mmin"), ("kd", "kd"))
                if rk:
                    keys += (("R", rk),)
                for m, key in keys:
                    if (key, s) in runs:
                        add(bb, "본문", reg, m, s, met(yv, yt, runs[(key, s)], nk))
                if hk:
                    add(bb, "본문", reg, "head", s, met(yv, yt, runs[("g8", s)], hk))
                    d, a, _, _ = mix(yv, yt, runs[("g8", s)], nk, hk); add(bb, "본문", reg, "mai", s, d); rows.append(["MM-IMDb", bb, "본문", reg, "mai", s, "alpha", "%.1f" % a])
                    add(bb, "본문", reg, "gm_head", s, met(yv, yt, runs[("gm", s)], hk))
                    d, _, _, _ = mix(yv, yt, runs[("gm", s)], nk, hk); add(bb, "본문", reg, "gm_mai", s, d)
                    zv, zt = np.asarray(runs[("zf", s)]["val_" + nk], np.float64), np.asarray(runs[("zf", s)]["test_" + nk], np.float64)
                    b = fit_bias(yv, zv); A, Bp = fit_platt(yv, zv); pm = fit_prior_match(pis, zt); em, _ = fit_em(pis, zt)
                    for m, fn in (("oa_bias", lambda l: l + b), ("oa_platt", lambda l: A * l + Bp), ("oa_prior", lambda l: l + pm), ("oa_em", lambda l: l + em)):
                        add(bb, "본문", reg, m, s, {"f": f1_at05(yt, fn(zt)), "x": f1_recal_exact(yv, fn(zv), yt, fn(zt)), "a": auprc(yt, fn(zt))})
                    for m, key in (("R", rk), ("zf", "zf"), ("md", "md"), ("g8", "g8"), ("gm", "gm")):
                        add(bb, "두 인코더 고정", reg, m, s, met(yv, yt, FZ[(key, s)], nk))
                    add(bb, "두 인코더 고정", reg, "head", s, met(yv, yt, FZ[("g8", s)], hk))
                    d, a, _, _ = mix(yv, yt, FZ[("g8", s)], nk, hk); add(bb, "두 인코더 고정", reg, "mai", s, d)
                    rows.append(["MM-IMDb", bb, "두 인코더 고정", reg, "mai", s, "alpha", "%.1f" % a])
                else:
                    for m, key in (("zf", "zf"), ("md", "md"), ("g8", "g8"), ("gm", "gm")):
                        add(bb, "두 인코더 고정", reg, m, s, met(yv, yt, FZ[(key, s)], nk))
        print("  %s 완료(누적 %d행)" % (bb, len(rows)))
        if bb == "clip":
            E_ = load_eta()
            for reg, nk, hk, rk in CELLS + (("full", "full", None, None),):
                for s in SEEDS:
                    for m, key in (("zf-η", "zfe"), ("γ8-η", "g8e")) + ((("R-η", "Re_" + rk[2:]),) if rk else ()):
                        add("clip", "학습 결손", reg, m, s, met(yv, yt, E_[(key, s)], nk))
    P, AL = pad_all(cells=PAD_CELLS[:2], with_c2=True)
    for cell, V in P.items():
        for m, d in V.items():
            if m.endswith("_full") and cell != "image":   # 결손 없는 조건은 두 셀에 같은 값 → 한 번만
                continue
            cond, mm_ = ("full", m[:-5]) if m.endswith("_full") else (cell, m)
            for f in P6.FOLDS:
                for q in "fxa":
                    rows.append(["PAD-UFES-20", "-", "본문", cond, mm_, "fold%d" % f, q, "%.6f" % d[q][f]])
    os.makedirs(V8, exist_ok=True); fn = os.path.join(V8, "v8_long_mmimdb_pad.csv")
    if os.path.exists(fn):
        fn = fn[:-4] + "_" + time.strftime("%Y%m%d_%H%M%S") + ".csv"
    with open(fn, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["dataset", "backbone", "setting", "condition", "method", "seed", "metric", "value"]); w.writerows(rows)
    print("지표: f = F1@0.5(PAD는 argmax F1), x = 재보정 F1, a = AUPRC(PAD는 AUROC), alpha = 혼합 비율. PAD seed 칸은 폴드(seed 0~2 평균, R은 seed 0)")
    print("저장: %s (%d행)" % (fn, len(rows))); print("=== ALL DONE (v8 E) ===")


# ---------------------------------------------------------------- selftest
def selftest():
    ok = []
    rng = np.random.RandomState(0); N, L = 400, 5
    yt = rng.rand(N, L) < .3; s1 = rng.randn(N, L) + 1.5 * yt; s2 = rng.randn(N, L) + 1.0 * yt
    A = {1: {"f": s1 > 0.5, "x": s1 > 0.3}, 2: {"f": s1 > 0.6, "x": s1 > 0.2}}
    B = {1: {"f": s2 > 0.5, "x": s2 > 0.3}, 2: {"f": s2 > 0.6, "x": s2 > 0.2}}
    global BOOT_B
    BOOT_B = 200; W = boot_weights(N)
    r = boot_cmp("t", A, B, "f", "f", yt, W, [1, 2])
    from mmimdb_v2_analysis import macro_f1
    seed_vals = [macro_f1(yt, A[s]["f"]) - macro_f1(yt, B[s]["f"]) for s in (1, 2)]
    ok.append(abs(r["seed"][0] - np.mean(seed_vals)) < 1e-6)                      # 가중치 1이면 원래 F1
    ok.append(r["boot"][1] <= r["boot"][0] <= r["boot"][2])
    rC = boot_cmp("c", A, B, "f", "f", yt, W, [1, 2]); rK = boot_cmp("k", A, B, "x", "x", yt, W, [1, 2])
    rT = boot_cmp("t", A, B, "f", "f", yt, W, [1, 2], (A, B, "x", "x"))
    ok.append(abs(rT["seed"][0] - (rC["seed"][0] - rK["seed"][0])) < 1e-9)       # ΔT = ΔC − ΔK (seed)
    ok.append(abs(rT["boot"][0] - (rC["boot"][0] - rK["boot"][0])) < 1e-6)       # ΔT = ΔC − ΔK (부트스트랩 평균)
    W2 = boot_weights(N); ok.append(np.array_equal(W, W2))                          # 같은 난수 → 같은 행
    ok.append(fm((0.1, 0.05, 0.2, "개선")).endswith("개선") and fm((0.1, -0.05, 0.2, "x"), True).endswith("~0"))
    print("자체 시험:", ok); print("자체 시험 판정:", "모두 통과" if all(ok) else "★실패")
    return all(ok)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    {"check": check, "B": taskB, "C": taskC, "E": taskE}.get(a[0] if a else "", lambda: sys.exit("사용법: python v8_analysis.py check | B | C | E | --selftest"))()
