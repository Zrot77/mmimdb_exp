"""B1·B2·B3 — PAD-UFES-20 (이미지 + 임상메타) 결손 강건 학습.
이미지 = SigLIP so400m L0(마지막 3블록+head+post_ln FT), 메타 = 2층 MLP(h256,ReLU,do0.1)→256.
융합 = concat(이미지proj256, 메타256) → Linear(512,6) softmax, 손실 CE.
γ = 각 모달 표현에 6클래스 보조 head CE × γ. (결정: InfoNCE·align 제외 — 이미지-메타 정렬 근거 약함, 지시서 §B1 CE 명세 따름)
결손(zero-fill, MM-IMDb infer_logits와 동일하게 투영공간 0): full / image_missing(pi=0) / meta_missing(pm=0).
  보조기록(판정 미사용): meta_missing_input0 = meta_mlp(입력 0벡터) — B2 json의 meta_missing 정의(v1, 2026-10-14 변경 전).
suff probe = 다항 로지스틱 회귀(train fit, test macro-F1): image_raw(학습전 고정 이미지특징)·meta·학습후(pi,pm).
평가: macro-F1(주), balanced_acc, macro AUROC(ovr), 클래스별 F1. 반복=5 fold(fold당 seed 0 고정 = B2와 동일, --seed), fold 짝지음.
γ 선택용: val(최적 epoch 체크포인트)에서도 동일 결손평가를 res['val_eval']에 저장 (테스트로 선택 금지).
v2 E2(사전등록 ADDENDUM_v2): only_image=분류기 입력 (pi,0), only_meta=(0,pm)로 학습·조기종료(보조 head 없음).
  천장 R 값: only_meta → eval.image_missing, only_image → eval.meta_missing(투영 0). 기존 방법의 동작·난수 소비는 불변.
기록: elapsed_sec, gpu, torch/numpy 버전, git commit, checkpoint 경로(--save_model 시 학습가능 파라미터만 저장).
v6 선행 기법 비교(ADDENDUM_v6_compare_prereg.md): mmin·kd 추가. 기존 방법의 동작·난수 소비는 불변(새 모듈은 mmin일 때만 생성).
  mmin: CRA(train_v12와 같은 구조)로 결손 모달의 투영 표현을 남은 모달에서 재구성. 학습 때 표본마다 none/image결손/meta결손을
        고르게 뽑아 재구성으로 대체, 손실 = CE + lam_rec·MSE(재구성). 평가 때 결손 모달 = 재구성
        (meta_missing·meta_missing_input0 모두 재구성 값 — mmin에는 0 채움 정의가 없음).
  kd: 같은 seed로 zerofill 교사를 먼저 학습·고정 → 학생 손실 = CE(full) + kd_w·[KL(교사 full ‖ 학생 image결손) + KL(교사 full ‖ 학생 meta결손)]
      (결손 = 투영 0, MM-IMDb train_v12의 kd와 같은 구성, KL은 클래스 확률 분포).
  --save_logits: json 저장 뒤 val·test 로짓을 v2_pad_dump.py와 같은 키로 저장(+headi·headm) → 결과 json에는 영향 없음.

실행: python train_pad.py --data_dir $HOME/Yechan/mmimdb_data/data --fold 0 --method zerofill --out results/thesis_round/B2/pad_zerofill_f0.json
"""
import argparse, glob, json, os, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

from data_pad import build_meta, DIAGNOSES, LABEL, IMG
import pandas as pd

SIGLIP = "google/siglip-so400m-patch14-384"


class ResAE(nn.Module):
    """train_v12.ResAE와 같음 — 잔차 autoencoder 블록."""
    def __init__(self, d, h):
        super().__init__()
        self.enc = nn.Linear(d, h)
        self.dec = nn.Linear(h, d)

    def forward(self, x):
        return x + self.dec(F.relu(self.enc(x)))


class CRA(nn.Module):
    """train_v12.CRA와 같음 — Cascade Residual AutoEncoder(MMIN 핵심): 관측 모달 표현 → 없는 모달 표현."""
    def __init__(self, in_d, out_d, hidden=256, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(in_d, out_d)
        self.blocks = nn.ModuleList([ResAE(out_d, hidden) for _ in range(n_blocks)])

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return h


def img_index(data_dir):
    idx = {}
    for p in glob.glob(os.path.join(data_dir, "image", "imgs_part_*", "*.png")):
        idx[os.path.basename(p)] = p
    return idx


class PadDS(Dataset):
    def __init__(self, df, rows, meta, y, iindex, proc):
        self.df = df.iloc[rows].reset_index(drop=True)
        self.meta = meta[rows]; self.y = y[rows]; self.ii = iindex; self.proc = proc
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(self.ii[self.df[IMG][i]]).convert("RGB")
        px = self.proc(images=img)["pixel_values"][0]              # numpy (3,H,W), 프로세서 내부 텐서변환 우회
        px = torch.as_tensor(np.asarray(px, dtype=np.float32))
        return px, torch.as_tensor(self.meta[i], dtype=torch.float32), int(self.y[i])


class PadModel(nn.Module):
    def __init__(self, meta_dim, n_cls=6, unfreeze_last=3, dim=256, siglip_name=SIGLIP, mmin=False, cra_blocks=3):
        super().__init__()
        from transformers import AutoModel
        self.siglip = AutoModel.from_pretrained(siglip_name)
        for p in self.siglip.parameters(): p.requires_grad_(False)
        vm = self.siglip.vision_model
        for blk in vm.encoder.layers[-unfreeze_last:]:
            for p in blk.parameters(): p.requires_grad_(True)
        for nm in ("post_layernorm", "head"):
            m = getattr(vm, nm, None)
            if m is not None:
                for p in m.parameters(): p.requires_grad_(True)
        img_dim = self.siglip.config.vision_config.hidden_size
        self.pi = nn.Linear(img_dim, dim)
        self.meta_mlp = nn.Sequential(nn.Linear(meta_dim, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, dim))
        self.cls = nn.Linear(2 * dim, n_cls)
        self.head_i = nn.Linear(dim, n_cls)
        self.head_m = nn.Linear(dim, n_cls)
        if mmin:                                     # v6: mmin일 때만 생성(다른 방법의 초기화 난수 소비 불변)
            self.cra_m2i = CRA(dim, dim, dim, cra_blocks)   # 메타 → 이미지 표현 (image 결손 때)
            self.cra_i2m = CRA(dim, dim, dim, cra_blocks)   # 이미지 → 메타 표현 (meta 결손 때)

    def enc_img(self, px): return self.siglip.get_image_features(pixel_values=px)
    def proj(self, zi, meta): return self.pi(zi), self.meta_mlp(meta)
    def classify(self, a, b): return self.cls(torch.cat([a, b], 1))


@torch.no_grad()
def extract(model, loader, device, raw=False):
    model.eval(); zis, pis, pms, ys = [], [], [], []
    for px, meta, y in loader:
        zi = model.enc_img(px.to(device))
        pi, pm = model.proj(zi, meta.to(device).float())
        zis.append(zi.cpu()); pis.append(pi.cpu()); pms.append(pm.cpu()); ys.append(y)
    return torch.cat(zis), torch.cat(pis), torch.cat(pms), torch.cat(ys)


def suff(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=2000, C=1.0, multi_class="multinomial")
    clf.fit(Xtr.numpy(), ytr.numpy())
    return float(f1_score(yte.numpy(), clf.predict(Xte.numpy()), average="macro"))


def metrics(logits, y, n_cls=6):
    prob = torch.softmax(logits, 1).numpy(); pred = prob.argmax(1); yt = y.numpy()
    out = {"f1_macro": float(f1_score(yt, pred, average="macro")),
           "balanced_acc": float(balanced_accuracy_score(yt, pred))}
    try:
        out["auroc_macro"] = float(roc_auc_score(np.eye(n_cls)[yt], prob, average="macro", multi_class="ovr"))
    except Exception:
        out["auroc_macro"] = float("nan")
    out["f1_per_class"] = f1_score(yt, pred, average=None, labels=list(range(n_cls))).tolist()
    return out


def train_teacher(args, meta, tr, va, device):
    """v6 kd 교사: zerofill과 같은 학습(같은 optimizer·epoch·full val macro-F1 체크포인트 선택). 기존 방법은 이 함수를 쓰지 않음."""
    t = PadModel(meta.shape[1], len(DIAGNOSES), siglip_name=args.siglip_name).to(device)
    hm = [t.pi, t.meta_mlp, t.cls, t.head_i, t.head_m]
    hp = [p for m in hm for p in m.parameters()]; hid = set(id(p) for p in hp)
    bb = [p for p in t.parameters() if p.requires_grad and id(p) not in hid]
    opt = torch.optim.Adam([{"params": bb, "lr": args.lr}, {"params": hp, "lr": args.head_lr}], weight_decay=args.wd)
    best = {"val": -1, "state": None}
    for ep in range(args.epochs):
        t.train(); tot = 0
        for px, mt, yy in tr:
            px, mt, yy = px.to(device), mt.to(device).float(), yy.to(device)
            pi, pm = t.proj(t.enc_img(px), mt)
            loss = F.cross_entropy(t.classify(pi, pm), yy)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        t.eval(); L, Y = [], []
        with torch.no_grad():
            for px, mt, yy in va:
                pi, pm = t.proj(t.enc_img(px.to(device)), mt.to(device).float()); L.append(t.classify(pi, pm).cpu()); Y.append(yy)
        vf = metrics(torch.cat(L), torch.cat(Y))["f1_macro"]
        if vf > best["val"]:
            best.update(val=vf, state={k: v.detach().cpu().clone() for k, v in t.state_dict().items()})
        print("[teacher] fold%d ep%d loss%.3f val_f1 %.3f (best %.3f)" % (args.fold, ep + 1, tot / len(tr), vf, best["val"]), flush=True)
    t.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--splits", default="thesis_round/B0/splits.json")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--method", choices=["zerofill", "gamma", "moddrop", "gamma_moddrop", "only_image", "only_meta", "mmin", "kd"],
                    default="zerofill")
    ap.add_argument("--gamma", type=float, default=8.0)
    ap.add_argument("--moddrop_p", type=float, default=0.3)
    ap.add_argument("--siglip_name", default=SIGLIP)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="스모크: 각 split 앞 N개만")
    ap.add_argument("--out", default="results/thesis_round/B/pad.json")
    ap.add_argument("--seed", type=int, default=0, help="B2와 동일하게 0 (변경 금지: B2-B3 연결)")
    ap.add_argument("--save_model", default="", help="경로 지정 시 학습가능 파라미터(+head)만 저장")
    ap.add_argument("--cra_blocks", type=int, default=3, help="v6 mmin: CRA 잔차 블록 수(train_v12 기본값과 같음)")
    ap.add_argument("--lam_rec", type=float, default=1.0, help="v6 mmin: 재구성 손실 가중치(train_v12 기본값과 같음)")
    ap.add_argument("--kd_w", type=float, default=1.0, help="v6 kd: 증류 가중치(train_v12 기본값과 같음)")
    ap.add_argument("--save_logits", default="", help="v6: json 저장 뒤 val·test 로짓 npz 저장 경로")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t_start = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sp = json.load(open(args.splits)); fold = sp["folds"][args.fold]
    if args.limit:                                   # 스모크: 각 split 앞 N개
        for k in ("train", "val", "test"):
            fold[k] = fold[k][:args.limit]
    df = pd.read_csv(os.path.join(args.data_dir, "metadata.csv")).reset_index(drop=True)
    y = df[LABEL].map({d: i for i, d in enumerate(DIAGNOSES)}).values.astype(np.int64)
    meta, names = build_meta(df, np.array(fold["train"]))
    iindex = img_index(args.data_dir)
    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(args.siglip_name)

    def mk(rows, shuf): return DataLoader(PadDS(df, rows, meta, y, iindex, proc), batch_size=args.batch,
                                          shuffle=shuf, num_workers=args.workers)
    tr = mk(np.array(fold["train"]), True); va = mk(np.array(fold["val"]), False); te = mk(np.array(fold["test"]), False)

    model = PadModel(meta.shape[1], len(DIAGNOSES), siglip_name=args.siglip_name,
                     mmin=(args.method == "mmin"), cra_blocks=args.cra_blocks).to(device)

    # ---- raw suff (학습 전): image_raw(pretrained 고정 특징), meta ----
    zi_tr0, _, _, ytr = extract(model, mk(np.array(fold["train"]), False), device)
    zi_te0, _, _, yte = extract(model, te, device)
    suff_img_raw = suff(zi_tr0, ytr, zi_te0, yte)
    mtr = torch.tensor(meta[np.array(fold["train"])]); mte = torch.tensor(meta[np.array(fold["test"])])
    suff_meta = suff(mtr, ytr, mte, yte)

    # ---- 학습 ----
    teacher = None
    if args.method == "kd":                          # v6 kd: 같은 seed 흐름에서 zerofill 교사를 먼저 학습(full val macro-F1로 체크포인트)·고정
        teacher = train_teacher(args, meta, tr, va, device)
    head_mods = [model.pi, model.meta_mlp, model.cls, model.head_i, model.head_m]
    if args.method == "mmin":
        head_mods += [model.cra_m2i, model.cra_i2m]
    hp = [p for m in head_mods for p in m.parameters()]; hid = set(id(p) for p in hp)
    bb = [p for p in model.parameters() if p.requires_grad and id(p) not in hid]
    opt = torch.optim.Adam([{"params": bb, "lr": args.lr}, {"params": hp, "lr": args.head_lr}], weight_decay=args.wd)

    @torch.no_grad()
    def eval_full_val(loader):
        model.eval(); L, Y = [], []
        for px, mt, yy in loader:
            zi = model.enc_img(px.to(device)); pi, pm = model.proj(zi, mt.to(device).float())
            if args.method == "only_image": pm = torch.zeros_like(pm)     # v2 E2: 단일모달 천장 모델
            if args.method == "only_meta": pi = torch.zeros_like(pi)
            L.append(model.classify(pi, pm).cpu()); Y.append(yy)
        return metrics(torch.cat(L), torch.cat(Y))["f1_macro"]

    best = {"val": -1, "state": None}
    for ep in range(args.epochs):
        model.train(); tot = 0
        for px, mt, yy in tr:
            px, mt, yy = px.to(device), mt.to(device).float(), yy.to(device)
            zi = model.enc_img(px); pi, pm = model.proj(zi, mt)
            a, b = pi, pm
            if args.method == "only_image": b = torch.zeros_like(pm)        # v2 E2: 메타를 보지 않고 학습
            if args.method == "only_meta": a = torch.zeros_like(pi)         # v2 E2: 이미지를 보지 않고 학습
            if args.method in ("moddrop", "gamma_moddrop"):
                n = pi.size(0)
                di = (torch.rand(n, 1, device=device) < args.moddrop_p).float()
                dm = (torch.rand(n, 1, device=device) < args.moddrop_p).float()
                both = ((di + dm) > 1.5).float(); di, dm = di * (1 - both), dm * (1 - both)
                a, b = pi * (1 - di), pm * (1 - dm)
            if args.method == "mmin":                  # v6: 결손 패턴 학습 + 재구성 (train_v12 mmin과 같은 구성)
                pi_hat, pm_hat = model.cra_m2i(pm), model.cra_i2m(pi)
                rec = F.mse_loss(pi_hat, pi.detach()) + F.mse_loss(pm_hat, pm.detach())
                patt = torch.randint(0, 3, (pi.size(0), 1), device=device)    # 0 none / 1 image결손 / 2 meta결손
                ui, um = (patt == 1).float(), (patt == 2).float()
                a = pi * (1 - ui) + pi_hat * ui
                b = pm * (1 - um) + pm_hat * um
            loss = F.cross_entropy(model.classify(a, b), yy)
            if args.method == "mmin":
                loss = loss + args.lam_rec * rec
            if args.method == "kd":                    # v6: 교사 full 분포를 학생의 결손 입력(투영 0)에 증류
                with torch.no_grad():
                    pit, pmt = teacher.proj(teacher.enc_img(px), mt)
                    pt = F.softmax(teacher.classify(pit, pmt), 1)
                li = F.log_softmax(model.classify(torch.zeros_like(pi), pm), 1)
                lm = F.log_softmax(model.classify(pi, torch.zeros_like(pm)), 1)
                loss = loss + args.kd_w * (F.kl_div(li, pt, reduction="batchmean") + F.kl_div(lm, pt, reduction="batchmean"))
            if args.method in ("gamma", "gamma_moddrop"):
                loss = loss + args.gamma * (F.cross_entropy(model.head_i(pi), yy) + F.cross_entropy(model.head_m(pm), yy))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        vf = eval_full_val(va)
        if vf > best["val"]:
            best.update(val=vf, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print("fold%d ep%d loss%.3f val_f1 %.3f (best %.3f)" % (args.fold, ep + 1, tot / len(tr), vf, best["val"]))
    model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})

    # ---- 결손 평가: full / image_missing(pi=0) / meta_missing(pm=0) [+보조 meta_missing_input0] ----
    @torch.no_grad()
    def case_logits(pi_, pm_):
        pi_, pm_ = pi_.to(device), pm_.to(device)
        if args.method == "mmin":                    # v6: 결손 모달 = 남은 모달에서 재구성(0 채움 정의 없음)
            pm_hat = model.cra_i2m(pi_)
            return {"full": model.classify(pi_, pm_).cpu(),
                    "image_missing": model.classify(model.cra_m2i(pm_), pm_).cpu(),
                    "meta_missing": model.classify(pi_, pm_hat).cpu(),
                    "meta_missing_input0": model.classify(pi_, pm_hat).cpu()}
        pm_in0 = model.meta_mlp(torch.zeros(pi_.size(0), meta.shape[1], device=device))
        return {"full": model.classify(pi_, pm_).cpu(),
                "image_missing": model.classify(torch.zeros_like(pi_), pm_).cpu(),
                "meta_missing": model.classify(pi_, torch.zeros_like(pm_)).cpu(),
                "meta_missing_input0": model.classify(pi_, pm_in0).cpu()}

    def eval_cases(pi_, pm_, y_):
        return {k: metrics(v, y_) for k, v in case_logits(pi_, pm_).items()}

    _, pi_te, pm_te, yte2 = extract(model, te, device)
    ev = eval_cases(pi_te, pm_te, yte2)
    _, pi_va, pm_va, yva = extract(model, va, device)
    ev_val = eval_cases(pi_va, pm_va, yva)          # γ 선택 등 모든 선택은 이것으로만

    # ---- 학습후 suff ----
    pi_tr, pm_tr = extract(model, mk(np.array(fold["train"]), False), device)[1:3]
    suff_img_after = suff(pi_tr, ytr, pi_te, yte2)
    suff_meta_after = suff(pm_tr, ytr, pm_te, yte2)

    res = {"method": args.method, "fold": args.fold, "config": vars(args), "eval": ev,
           "suff": {"image_raw": suff_img_raw, "meta": suff_meta,
                    "image_after": suff_img_after, "meta_after": suff_meta_after},
           "val_best_f1": best["val"], "val_eval": ev_val, "classes": DIAGNOSES}
    ckpt = None
    if args.save_model:
        frozen = {n for n, p_ in model.named_parameters() if not p_.requires_grad}
        sd = {k: v for k, v in best["state"].items() if k not in frozen}
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        torch.save(sd, args.save_model); ckpt = args.save_model
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    res["run"] = {"elapsed_sec": round(time.time() - t_start, 1),
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  "torch": torch.__version__, "numpy": np.__version__, "git_commit": commit,
                  "checkpoint": ckpt, "seed": args.seed}
    json.dump(res, open(args.out, "w"), indent=2, default=float)
    print(">>> saved", args.out)
    if args.save_logits:                             # v6: json 저장 이후 → 위 결과에 영향 없음. 키는 v2_pad_dump.py와 같음(+headi·headm)
        arr = {}
        with torch.no_grad():
            for split, (pi_s, pm_s, y_s) in (("val", (pi_va, pm_va, yva)), ("test", (pi_te, pm_te, yte2))):
                lg = case_logits(pi_s, pm_s)
                arr[split + "_full"] = lg["full"].numpy()
                arr[split + "_image_missing"] = lg["image_missing"].numpy()
                arr[split + "_meta_missing_input0"] = lg["meta_missing_input0"].numpy()
                arr[split + "_meta_missing_proj0"] = lg["meta_missing"].numpy()
                arr[split + "_headi"] = model.head_i(pi_s.to(device)).cpu().numpy()
                arr[split + "_headm"] = model.head_m(pm_s.to(device)).cpu().numpy()
                arr[split + "_y"] = y_s.numpy()
        os.makedirs(os.path.dirname(args.save_logits) or ".", exist_ok=True)
        np.savez_compressed(args.save_logits, **arr)
        print(">>> logits saved", args.save_logits)
    print("  suff image_raw %.3f | meta %.3f || full %.3f img_miss %.3f meta_miss %.3f (input0 %.3f) | %.0fs" % (
        suff_img_raw, suff_meta, ev["full"]["f1_macro"], ev["image_missing"]["f1_macro"], ev["meta_missing"]["f1_macro"],
        ev["meta_missing_input0"]["f1_macro"], res["run"]["elapsed_sec"]))


if __name__ == "__main__":
    main()
