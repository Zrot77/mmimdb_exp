"""v12 — 6종 비교 라운드 (결손 강건 + 두 축 커버리지).
v11 고정 backbone(CLIP L0 이미지 타워 + 텍스트 고정 앵커 + proj(256) + fusion 분류기) 위에
각 방법의 '핵심 메커니즘만' 이식해 공정 비교한다. 주 지표 = 결손 강건 F1, 대표 = text결손 macro.

방법(--method):
  zerofill : 결손 처리 없음(=v11 baseline). 하한 참조.
  gamma    : (ours) 모달별 label head CE × γ, sufficiency 직접 강화. essence 늘리기.
  moddrop  : 학습 중 각 모달 표현을 확률 p로 zero → 결손 내성. 결손 처리(masking).
  mmin     : CRA(cascade residual AE)로 없는 모달 표현 재구성 + 결손패턴 학습. 결손 처리(imputation).
  kd       : full 교사(먼저 학습·freeze) → 결손 학생을 교사 logit에 증류. essence 늘리기(distill).
  ib       : DMIB — concat f → 마스크+병목 → f*, sufficiency KL[p(y|f)‖p(y|f*)] + 브랜치 supervision. nuisance 줄이기(IB).
  gamma_moddrop : (흡수 단서) γ + ModDrop 조합.

공통 프로토콜: 3-seed, zero-fill 결손 평가(full/image/text/both), f1 macro/micro/weighted,
  val full-micro 조기중단, 차등 lr(백본 1e-5 / head 1e-3), weight decay.

실행:
  python train_v12.py --mode synthetic --backbone stub --method mmin --smoke
  python train_v12.py --mode real --backbone clip --raw_root ~/Yechan/mmimdb_data/mmimdb \
      --feat_dir feats --method moddrop --moddrop_p 0.3 --epochs 8 --early_stop --wd 1e-4 --seed 1
v7(ADDENDUM_v7_prereg.md) 추가 옵션 — 지정하지 않으면 기존 동작·난수 소비와 결과가 그대로(합성 데이터에서 비트 단위 확인):
  --frozen_img --img_cache DIR : 영상 인코더 전체 고정. 사전학습 인코더의 영상 특징(eval)을 split별로 DIR에 한 번 저장해 쓴다
                                 (모델은 그 특징을 입력으로 받음 = 인코더 출력 그대로). 텍스트는 기존 고정 특징
  --train_missing r            : 학습 표본의 r(=0.3)에 고정 결손. RandomState(seed) 순열의 앞 r/2 텍스트 없음, 다음 r/2 영상 없음.
                                 zerofill/gamma: 빠진 모달 표현 0, 정렬 항은 두 모달이 다 있는 표본만, 보조 손실은 있는 모달에만.
                                 image_only/text_only: 그 모달이 있는 학습 표본만(Subset). val·test는 기존과 같음
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_ft import ImageTextFT, SyntheticFT
from train_ft import StubVision
from utils import info_nce, align_cos, f1_all, multilabel_probe, N_GENRE

torch.multiprocessing.set_sharing_strategy("file_system")   # DataLoader FD 고갈(Too many open files) 방지

CLIP_NAME = "openai/clip-vit-base-patch32"
SIGLIP_NAME = "google/siglip-so400m-patch14-384"


# ============================ CRA (MMIN 핵심) ============================
class ResAE(nn.Module):
    """residual autoencoder 블록 — 잔차로 표현을 정제(cascade의 한 단)."""
    def __init__(self, d, h):
        super().__init__()
        self.enc = nn.Linear(d, h)
        self.dec = nn.Linear(h, d)

    def forward(self, x):
        return x + self.dec(F.relu(self.enc(x)))


class CRA(nn.Module):
    """Cascade Residual AutoEncoder (Tran+ CVPR2017, MMIN 핵심).
    관측 모달 표현(in_d) → 없는 모달 표현(out_d)을 잔차 캐스케이드로 재구성."""
    def __init__(self, in_d, out_d, hidden=256, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(in_d, out_d)
        self.blocks = nn.ModuleList([ResAE(out_d, hidden) for _ in range(n_blocks)])

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return h


# ============================ 모델 ============================
class V12Model(nn.Module):
    def __init__(self, method="zerofill", backbone="clip", unfreeze_last=3, dim=256,
                 n_cls=N_GENRE, cra_blocks=3, ib_bottleneck=128, clip_name=CLIP_NAME,
                 siglip_name=SIGLIP_NAME, frozen=False):
        super().__init__()
        self.cached = frozen                             # v7: True면 encode_image 입력이 이미 저장된 영상 특징
        self.method = method
        self.backbone = backbone
        self.dim = dim
        # 주의: layers[-0:]는 리스트 전체 → unfreeze_last=0이면 '전부 동결'이 아니라 '전부 학습'이 됨. 의도와 반대이므로 금지
        assert unfreeze_last >= 1, "unfreeze_last는 1 이상이어야 함(0은 layers[-0:] = 전체 블록 학습이 되어 의도와 반대)"
        txt_dim = 512                                   # 텍스트 앵커 = CLIP 텍스트(512) 유지(강한 채로, 이미지만 교체)
        if backbone == "clip":
            from transformers import CLIPModel
            self.clip = CLIPModel.from_pretrained(clip_name)
            for p in self.clip.parameters():
                p.requires_grad_(False)
            if not frozen:                               # v7 frozen: 영상 인코더 전체 고정
                for blk in self.clip.vision_model.encoder.layers[-unfreeze_last:]:
                    for p in blk.parameters():
                        p.requires_grad_(True)
                for m in (self.clip.visual_projection, self.clip.vision_model.post_layernorm):
                    for p in m.parameters():
                        p.requires_grad_(True)
            img_dim = 512
        elif backbone == "siglip":
            from transformers import AutoModel                       # base/large/so400m/siglip2 일반 로드
            self.siglip = AutoModel.from_pretrained(siglip_name)
            for p in self.siglip.parameters():
                p.requires_grad_(False)
            vm = self.siglip.vision_model                # v11 L0 방식: 마지막 블록들 + 풀링헤드 + post_layernorm FT
            if not frozen:                               # v7 frozen: 영상 인코더 전체 고정
                for blk in vm.encoder.layers[-unfreeze_last:]:
                    for p in blk.parameters():
                        p.requires_grad_(True)
                for nm in ("post_layernorm", "head"):        # 있으면 풀링헤드·post_ln도 FT
                    m = getattr(vm, nm, None)
                    if m is not None:
                        for p in m.parameters():
                            p.requires_grad_(True)
            vc = self.siglip.config.vision_config
            img_dim = vc.hidden_size                                 # base 768 / large 1024 / so400m 1152
            print("  [siglip] {} | patch {} | img_res {} | hidden {}".format(
                siglip_name, getattr(vc, "patch_size", "?"), getattr(vc, "image_size", "?"), img_dim))
        else:
            self.vision = StubVision(512)
            if frozen:
                for p in self.vision.parameters():
                    p.requires_grad_(False)
            img_dim = 512
        self.img_dim, self.txt_dim = img_dim, txt_dim
        # 공통 proj + fusion 분류기 (+ 브랜치 head: gamma/ib용)
        self.pi = nn.Linear(img_dim, dim)
        self.pt = nn.Linear(txt_dim, dim)
        self.cls = nn.Linear(2 * dim, n_cls)
        self.head_i = nn.Linear(dim, n_cls)
        self.head_t = nn.Linear(dim, n_cls)
        # MMIN: 양방향 CRA (text→image, image→text)
        if method == "mmin":
            self.cra_t2i = CRA(dim, dim, dim, cra_blocks)
            self.cra_i2t = CRA(dim, dim, dim, cra_blocks)
        # IB(DMIB): 마스크 게이트 + 병목(mu/logvar) + 병목 분류기
        if method == "ib":
            self.ib_gate = nn.Parameter(torch.zeros(2 * dim))          # sigmoid → soft 마스크
            self.ib_mu = nn.Linear(2 * dim, ib_bottleneck)
            self.ib_logvar = nn.Linear(2 * dim, ib_bottleneck)
            self.cls_ib = nn.Linear(ib_bottleneck, n_cls)
        # B1: 이미지 특징을 텍스트 특징 공간으로 사상(교사=진짜 텍스트, cross-modal sufficiency transfer)
        if method in ("b1", "gamma_b1"):
            self.pi_b1 = nn.Linear(img_dim, txt_dim)

    def encode_image(self, px):
        if self.cached:                                  # v7 frozen: 입력이 저장된 영상 특징
            return px
        if self.backbone == "clip":
            return self.clip.get_image_features(pixel_values=px)
        if self.backbone == "siglip":
            return self.siglip.get_image_features(pixel_values=px)
        return self.vision(px)

    def proj(self, zi, zt):
        return self.pi(zi), self.pt(zt)

    def classify(self, a, b):
        return self.cls(torch.cat([a, b], dim=1))

    # ---- IB(DMIB) 경로 ----
    def ib_forward(self, a, b, sample=True):
        f = torch.cat([a, b], dim=1) * torch.sigmoid(self.ib_gate)
        mu, logvar = self.ib_mu(f), self.ib_logvar(f)
        fstar = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        comp = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        return self.cls_ib(fstar), comp


# ============================ 데이터 ============================
def make_loader(args, split, shuffle):
    if args.mode == "synthetic":
        ds = SyntheticFT(n={"train": 400, "dev": 200, "test": 200}[split],
                         seed={"train": 0, "dev": 1, "test": 2}[split])
    else:
        if args.backbone == "siglip":
            from transformers import AutoImageProcessor   # 이미지 전용(텍스트는 CLIP 앵커) → siglip2 tokenizer 이슈 회피
            proc = AutoImageProcessor.from_pretrained(args.siglip_name)
        else:
            from transformers import CLIPProcessor
            proc = CLIPProcessor.from_pretrained(CLIP_NAME)
        ds = ImageTextFT(args.feat_dir, args.raw_root, split, proc)
    if getattr(args, "limit", 0) and args.mode == "real":       # 스모크: 앞 N개만(SigLIP 경로 빠른 점검)
        from torch.utils.data import Subset
        ds = Subset(ds, list(range(min(args.limit, len(ds)))))
    if getattr(args, "frozen_img", False):                      # v7 작업 7: 저장된 영상 특징으로 대체
        ds = cached_image_ds(args, split, ds)
    if getattr(args, "train_missing", 0.0) and split == "train":  # v7 작업 8: 학습 표본 고정 결손
        ds = train_missing_ds(args, ds)
    return DataLoader(ds, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers)


@torch.no_grad()
def cached_image_ds(args, split, ds):
    """v7 작업 7: 사전학습 영상 인코더(전체 고정, eval)의 특징을 split별로 한 번 계산·저장하고 (zi, txt, y) 데이터셋으로 바꿈."""
    from torch.utils.data import TensorDataset
    assert args.img_cache, "--frozen_img에는 --img_cache 경로가 필요"
    tag = args.backbone + ("_" + os.path.basename(str(args.siglip_name)) if args.backbone == "siglip" else "")
    path = os.path.join(os.path.expanduser(args.img_cache), "%s_%s%s.pt" % (tag, split, "_lim%d" % args.limit if args.limit else ""))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        enc = V12Model("zerofill", args.backbone, args.unfreeze_last, args.dim, siglip_name=args.siglip_name, frozen=True).to(dev)
        enc.cached = False; enc.eval()
        Z, T, Y = [], [], []
        for px, txt, y in DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers):
            Z.append(enc.encode_image(px.to(dev)).float().cpu()); T.append(txt.float()); Y.append(y.float())
        del enc
        torch.save({"zi": torch.cat(Z), "txt": torch.cat(T), "y": torch.cat(Y)}, path + ".tmp")
        os.replace(path + ".tmp", path)
        print("  [v7 frozen] 영상 특징 저장", path)
    d = torch.load(path, map_location="cpu")
    assert len(d["zi"]) == len(ds), "저장된 특징 수가 데이터셋과 다름"
    print("  [v7 frozen] 영상 특징 사용", path, tuple(d["zi"].shape))
    return TensorDataset(d["zi"], d["txt"], d["y"])


class _MissDS(torch.utils.data.Dataset):
    def __init__(self, ds, miss):
        self.ds, self.miss = ds, miss

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        px, txt, y = self.ds[i][:3]
        return px, txt, y, self.miss[i]


def train_missing_ds(args, ds):
    """v7 작업 8: RandomState(seed) 순열의 앞 r/2 = 텍스트 없음, 다음 r/2 = 영상 없음(학습 내내 고정)."""
    from torch.utils.data import Subset
    n = len(ds); perm = np.random.RandomState(args.seed).permutation(n); k = int(round(n * args.train_missing / 2))
    txt_miss, img_miss = set(perm[:k].tolist()), set(perm[k:2 * k].tolist())
    args._miss_counts = {"n_train": n, "text_missing": len(txt_miss), "image_missing": len(img_miss)}
    if args.method == "image_only":
        keep = [i for i in range(n) if i not in img_miss]; args._miss_counts["used"] = len(keep); return Subset(ds, keep)
    if args.method == "text_only":
        keep = [i for i in range(n) if i not in txt_miss]; args._miss_counts["used"] = len(keep); return Subset(ds, keep)
    assert args.method in ("zerofill", "gamma"), "--train_missing은 zerofill/gamma/image_only/text_only만"
    miss = torch.zeros(n, 2)                          # [영상 없음, 텍스트 없음]
    miss[sorted(img_miss), 0] = 1.0; miss[sorted(txt_miss), 1] = 1.0
    args._miss_counts["used"] = n
    return _MissDS(ds, miss)


@torch.no_grad()
def extract_proj(model, loader, device):
    """clean proj 특징 (pi, pt) + 라벨 — 결손 평가·suff용 (개입 없이)."""
    model.eval()
    pis, pts, ys = [], [], []
    for batch in loader:
        px, txt, y = batch[0], batch[1], batch[2]
        zi = model.encode_image(px.to(device))
        pi, pt = model.proj(zi, txt.to(device))
        pis.append(pi.cpu()); pts.append(pt.cpu()); ys.append(y)
    return torch.cat(pis), torch.cat(pts), torch.cat(ys)


def bernoulli_kl(p, q, eps=1e-6):
    """다중라벨 Bernoulli KL[p‖q] (p=교사 확률 detach, q=학생 확률).
    라벨 평균(mean)으로 스케일을 BCE(요소평균)와 맞춤 — 안 그러면 KL이 23배 커져 KD/IB가 학습 지배."""
    p = p.clamp(eps, 1 - eps); q = q.clamp(eps, 1 - eps)
    return (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).mean()


# ============================ 방법별 추론(결손 평가) ============================
@torch.no_grad()
def infer_logits(model, pi, pt, regime, device):
    """regime = full/image/text/both. 방법에 맞게 결손 모달을 처리(zero 또는 impute 또는 IB)."""
    z0i, z0t = torch.zeros_like(pi), torch.zeros_like(pt)
    m = model.method
    if m == "mmin":
        if regime == "full":
            a, b = pi, pt
        elif regime == "image":                       # image 결손 → pt에서 pi 재구성
            a, b = model.cra_t2i(pt), pt
        elif regime == "text":                        # text 결손 → pi에서 pt 재구성
            a, b = pi, model.cra_i2t(pi)
        else:                                         # both 결손 → 입력 없음, zero
            a, b = z0i, z0t
        return model.classify(a, b)
    # 그 외 방법: 결손 모달 zero-fill
    a = pi if regime in ("full", "text") else z0i
    b = pt if regime in ("full", "image") else z0t
    if m == "ib":
        return model.ib_forward(a, b, sample=False)[0]
    return model.classify(a, b)


def eval_missing(model, loader, device):
    pi, pt, y = extract_proj(model, loader, device)
    pi, pt, y = pi.to(device), pt.to(device), y.to(device)
    return {r: f1_all(infer_logits(model, pi, pt, r, device), y)
            for r in ("full", "image", "text", "both")}


# ============================ 학습 ============================
def build_opt(model, args):
    head_mods = [model.pi, model.pt, model.cls, model.head_i, model.head_t]
    if model.method == "mmin":
        head_mods += [model.cra_t2i, model.cra_i2t]
    if model.method == "ib":
        head_mods += [model.ib_mu, model.ib_logvar, model.cls_ib]
    if model.method in ("b1", "gamma_b1"):
        head_mods += [model.pi_b1]
    head_params = [p for mmod in head_mods for p in mmod.parameters()]
    if model.method == "ib":
        head_params.append(model.ib_gate)
    hid = set(id(p) for p in head_params)
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in hid]
    return torch.optim.Adam([{"params": bb_params, "lr": args.lr},
                             {"params": head_params, "lr": args.head_lr}], weight_decay=args.wd)


def base_loss(model, pi, pt, y, args):
    """모든 방법 공통 스캐폴드: fusion BCE + InfoNCE 정렬 + align_cos (v11 baseline과 동일)."""
    lc = info_nce(pi, pt, args.temp)
    return (F.binary_cross_entropy_with_logits(model.classify(pi, pt), y)
            + args.w_align * lc + args.beta * align_cos(pi, pt))


def train_step(model, px, txt, y, args, teacher=None, miss=None):
    zi = model.encode_image(px)
    pi, pt = model.proj(zi, txt)
    m = model.method

    if miss is not None:                   # v7 작업 8: 학습 표본 고정 결손(zerofill-η / gamma-η)
        ki, kt = 1.0 - miss[:, 0:1], 1.0 - miss[:, 1:2]
        loss = F.binary_cross_entropy_with_logits(model.classify(pi * ki, pt * kt), y)
        both = (ki * kt).squeeze(1) > 0.5
        if int(both.sum()) >= 2:          # 정렬 항: 두 모달이 다 있는 표본만
            loss = loss + args.w_align * info_nce(pi[both], pt[both], args.temp) + args.beta * align_cos(pi[both], pt[both])
        if m == "gamma":                   # 보조 손실: 있는 모달에만
            hi, ht = ki.squeeze(1) > 0.5, kt.squeeze(1) > 0.5
            if bool(hi.any()):
                loss = loss + args.gamma * F.binary_cross_entropy_with_logits(model.head_i(pi[hi]), y[hi])
            if bool(ht.any()):
                loss = loss + args.gamma * F.binary_cross_entropy_with_logits(model.head_t(pt[ht]), y[ht])
        return loss

    if m in ("image_only", "text_only"):   # v2 E2(사전등록 ADDENDUM_v2): 단일모달 천장 모델, 다른 모달을 보지 않음 → BCE만
        a = pi if m == "image_only" else torch.zeros_like(pi)
        b = pt if m == "text_only" else torch.zeros_like(pt)
        return F.binary_cross_entropy_with_logits(model.classify(a, b), y)

    if m == "noise":                       # feature-noise(표현 교란): 정렬·분류 전 pi·pt에 가우시안(v9/v11 이식, 학습 시만)
        pi = pi + args.noise_sigma * torch.randn_like(pi)
        pt = pt + args.noise_sigma * torch.randn_like(pt)

    if m in ("zerofill", "gamma", "gamma_moddrop", "moddrop", "b1", "gamma_b1", "noise"):
        # moddrop: 분류 입력을 확률적으로 zero (정렬 항은 clean 유지)
        a, b = pi, pt
        if m in ("moddrop", "gamma_moddrop"):
            n = pi.size(0)
            di = (torch.rand(n, 1, device=pi.device) < args.moddrop_p).float()
            dt = (torch.rand(n, 1, device=pi.device) < args.moddrop_p).float()
            both = ((di + dt) > 1.5).float()           # 둘 다 drop 방지(한쪽은 살림)
            di, dt = di * (1 - both), dt * (1 - both)
            a, b = pi * (1 - di), pt * (1 - dt)
        lc = info_nce(pi, pt, args.temp)
        loss = (F.binary_cross_entropy_with_logits(model.classify(a, b), y)
                + args.w_align * lc + args.beta * align_cos(pi, pt))
        if m in ("gamma", "gamma_moddrop", "gamma_b1"):
            loss = loss + args.gamma * (F.binary_cross_entropy_with_logits(model.head_i(pi), y)
                                        + F.binary_cross_entropy_with_logits(model.head_t(pt), y))
        if m in ("b1", "gamma_b1"):     # B1: 이미지→텍스트 표현 정렬(텍스트=교사 detach, 학습 시에만)
            loss = loss + args.lam_b * (1 - F.cosine_similarity(model.pi_b1(zi), txt.detach(), dim=1)).mean()
        return loss

    if m == "mmin":
        # 결손패턴 학습: 샘플별 none/image/text (원 MMIN처럼 다양한 결손 패턴 노출)
        pi_hat, pt_hat = model.cra_t2i(pt), model.cra_i2t(pi)
        rec = (F.mse_loss(pi_hat, pi.detach()) + F.mse_loss(pt_hat, pt.detach()))
        patt = torch.randint(0, 3, (pi.size(0), 1), device=pi.device)   # 0 none / 1 image결손 / 2 text결손
        use_pi_hat = (patt == 1).float()                                # image 결손 → pi를 재구성으로 대체
        use_pt_hat = (patt == 2).float()                                # text 결손 → pt를 재구성으로 대체
        a = pi * (1 - use_pi_hat) + pi_hat * use_pi_hat
        b = pt * (1 - use_pt_hat) + pt_hat * use_pt_hat
        lc = info_nce(pi, pt, args.temp)
        return (F.binary_cross_entropy_with_logits(model.classify(a, b), y)
                + args.lam_rec * rec + args.w_align * lc + args.beta * align_cos(pi, pt))

    if m == "kd":
        # 학생: full 손실 + 결손 시뮬 입력을 교사 logit에 증류(교사 detach)
        loss = base_loss(model, pi, pt, y, args)
        with torch.no_grad():
            zi_t = teacher.encode_image(px)
            pit, ptt = teacher.proj(zi_t, txt)
            t_full = torch.sigmoid(teacher.classify(pit, ptt))         # 교사 full 확률
        z0i, z0t = torch.zeros_like(pi), torch.zeros_like(pt)
        s_img = torch.sigmoid(model.classify(z0i, pt))                 # 학생 image결손
        s_txt = torch.sigmoid(model.classify(pi, z0t))                 # 학생 text결손
        kd = bernoulli_kl(t_full.detach(), s_img) + bernoulli_kl(t_full.detach(), s_txt)
        return loss + args.kd_w * kd

    if m == "ib":
        logit_star, comp = model.ib_forward(pi, pt, sample=True)
        logit_full = model.classify(pi, pt)                            # 참조(충분) p(y|f)
        suff = bernoulli_kl(torch.sigmoid(logit_full).detach(), torch.sigmoid(logit_star))
        lc = info_nce(pi, pt, args.temp)
        return (F.binary_cross_entropy_with_logits(logit_star, y)
                + F.binary_cross_entropy_with_logits(logit_full, y)    # 참조 분류기 지도(빠지면 teacher 랜덤→붕괴)
                + args.ib_beta * comp + args.lam_suff * suff
                + args.gamma * (F.binary_cross_entropy_with_logits(model.head_i(pi), y)
                                + F.binary_cross_entropy_with_logits(model.head_t(pt), y))
                + args.w_align * lc + args.beta * align_cos(pi, pt))

    raise ValueError("unknown method " + m)


def run_training(args, method, tr, va, device, teacher=None, tag=""):
    model = V12Model(method, args.backbone, args.unfreeze_last, args.dim,
                     cra_blocks=args.cra_blocks, ib_bottleneck=args.ib_bottleneck,
                     siglip_name=args.siglip_name, frozen=getattr(args, "frozen_img", False)).to(device)
    opt = build_opt(model, args)
    nbb = sum(p.numel() for g in opt.param_groups[:1] for p in g["params"])
    print("=== v12 {} | method={} | backbone {} | dev={} ===".format(tag, method, args.backbone, device))
    best = {"val": -1.0, "state": None, "ep": args.epochs}
    for ep in range(args.epochs):
        model.train(); tot = 0.0
        for batch in tr:
            px, txt, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            miss = batch[3].to(device) if len(batch) > 3 else None      # v7 작업 8에서만 4번째 원소
            loss = train_step(model, px, txt, y, args, teacher=teacher, miss=miss)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach())
        print("  epoch {:>2d}  loss={:.4f}".format(ep + 1, tot / max(1, len(tr))))
        if args.early_stop and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            reg = {"image_only": "text", "text_only": "image"}.get(method, "full")   # v2: 단일모달은 해당 결손 케이스로 조기중단
            vs = eval_missing(model, va, device)[reg]["micro"]
            if vs > best["val"]:
                best.update(val=vs, ep=ep + 1,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            print("    [val] ep {} full_micro={:.3f} (best {:.3f}@{})".format(ep + 1, vs, best["val"], best["ep"]))
    if args.early_stop and best["state"] is not None:
        model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
        print("  => 조기중단 선택: epoch {}".format(best["ep"]))
    return model


# ============================ 재현 체크 ============================
@torch.no_grad()
def recon_check(model, loader, device):
    """MMIN 재현 체크: CRA가 결손 모달을 그럴듯하게 재구성하는가 (cos 유사도)."""
    pi, pt, _ = extract_proj(model, loader, device)
    pi, pt = pi.to(device), pt.to(device)
    ci = F.cosine_similarity(model.cra_t2i(pt), pi, dim=1).mean().item()
    ct = F.cosine_similarity(model.cra_i2t(pi), pt, dim=1).mean().item()
    return {"recon_cos_image": ci, "recon_cos_text": ct}


@torch.no_grad()
def ib_check(model, loader, device):
    """IB 재현 체크: 마스크가 실제로 차원을 억제하는가 + 병목 압축량."""
    pi, pt, _ = extract_proj(model, loader, device)
    pi, pt = pi.to(device), pt.to(device)
    _, comp = model.ib_forward(pi, pt, sample=False)
    gate = torch.sigmoid(model.ib_gate)
    return {"mask_mean": gate.mean().item(), "mask_active_frac": (gate > 0.5).float().mean().item(),
            "compress_kl": float(comp)}


def ib_causal(model, pi_tr, pt_tr, y_tr, pi_te, pt_te, y_te, device, seed):
    """IB 인과: 병목 f*가 라벨정보(suff)를 유지하며 총분산·유효차원(nuisance)을 얼마나 줄이나.
    가설 — SigLIP: suff_fstar≈suff_f(라벨 보존)인데 분산·유효차원 크게↓(nuisance 제거) / CLIP: suff_fstar<suff_f(뺄 게 적어 신호까지 손실).
    주의: 데코레이터 no_grad 금지 — 아래 multilabel_probe가 probe 학습에 grad 필요. 특징 추출만 no_grad."""
    with torch.no_grad():
        g = torch.sigmoid(model.ib_gate)

        def ff(pi, pt):
            f = torch.cat([pi.to(device), pt.to(device)], 1) * g
            return f.cpu(), model.ib_mu(f).cpu()

        f_tr, fs_tr = ff(pi_tr, pt_tr)
        f_te, fs_te = ff(pi_te, pt_te)

    def eff_rank(X):
        Xc = X - X.mean(0, keepdim=True)
        s = torch.linalg.svdvals(Xc)
        p = s / s.sum().clamp(min=1e-9)
        return float(torch.exp(-(p * (p + 1e-12).log()).sum()))

    sf = multilabel_probe(f_tr, y_tr, f_te, y_te, device=device, seed=seed)["f1_macro"]
    sfs = multilabel_probe(fs_tr, y_tr, fs_te, y_te, device=device, seed=seed)["f1_macro"]
    return {"suff_f": sf, "suff_fstar": sfs,
            "var_f": float(f_te.var(0).sum()), "var_fstar": float(fs_te.var(0).sum()),
            "effrank_f": eff_rank(f_te), "effrank_fstar": eff_rank(fs_te)}


def mmin_causal(model, pi_tr, pt_tr, y_tr, pi_te, pt_te, y_te, device, seed):
    """MMIN 인과: 이미지→텍스트 재구성(pt_hat)이 이미지(pi)를 넘는 라벨정보를 주나(중복성).
    가설 — suff_pt_hat≈suff_pi 및 suff_pi_plus_pthat≈suff_pi면 재구성은 중복(새 정보 없음) → mmin 약함 설명.
    주의: 데코레이터 no_grad 금지 — probe 학습에 grad 필요. 재구성만 no_grad."""
    with torch.no_grad():
        pth_tr = model.cra_i2t(pi_tr.to(device)).cpu()
        pth_te = model.cra_i2t(pi_te.to(device)).cpu()

    def s(a_tr, a_te):
        return multilabel_probe(a_tr, y_tr, a_te, y_te, device=device, seed=seed)["f1_macro"]

    return {"suff_pi": s(pi_tr, pi_te), "suff_pt": s(pt_tr, pt_te),
            "suff_pt_hat": s(pth_tr, pth_te),
            "suff_pi_plus_pthat": s(torch.cat([pi_tr, pth_tr], 1), torch.cat([pi_te, pth_te], 1))}


@torch.no_grad()
def usage_metrics(model, pi_te, pt_te, device):
    """사용 층위(H3) — fusion 분류기가 각 모달을 얼마나 쓰는가.
    가중치 norm(정적) + 활성 기여도 ||W_mod @ z||(동적). text결손 강건 = 이미지(약모달) 사용 비중↑.
    img_usage_share = 이미지 기여 / (이미지+텍스트 기여) — ModDrop이 올릴 것으로 예측(사용 재조정)."""
    W = model.cls.weight.detach()                       # (n_cls, 2*dim)
    d = model.dim
    Wi, Wt = W[:, :d], W[:, d:]
    pi, pt = pi_te.to(device), pt_te.to(device)
    img_contrib = (pi @ Wi.t()).norm(dim=1).mean().item()   # 결손 시 남은 이미지 기여 크기
    txt_contrib = (pt @ Wt.t()).norm(dim=1).mean().item()   # = text 자리 0으로 넣을 때 출력 변화량
    share = img_contrib / (img_contrib + txt_contrib + 1e-9)
    return {"img_w_norm": Wi.norm().item(), "txt_w_norm": Wt.norm().item(),
            "img_contrib": img_contrib, "txt_contrib": txt_contrib, "img_usage_share": share}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--feat_dir", default="feats")
    ap.add_argument("--raw_root", default=None)
    ap.add_argument("--backbone", choices=["clip", "siglip", "stub"], default="clip")
    ap.add_argument("--siglip_name", default=SIGLIP_NAME)
    ap.add_argument("--method", choices=["zerofill", "gamma", "moddrop", "mmin", "kd", "ib",
                                         "gamma_moddrop", "b1", "gamma_b1", "noise", "image_only", "text_only"],
                    default="zerofill")
    ap.add_argument("--unfreeze_last", type=int, default=3)
    ap.add_argument("--dim", type=int, default=256)
    # 공통 정렬 스캐폴드
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--w_align", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.07)
    # 방법별
    ap.add_argument("--gamma", type=float, default=2.0, help="gamma/ib 브랜치 supervision 가중치")
    ap.add_argument("--moddrop_p", type=float, default=0.3, help="ModDrop 모달 zero 확률")
    ap.add_argument("--lam_b", type=float, default=1.0, help="B1 cross-modal transfer 가중치")
    ap.add_argument("--noise_sigma", type=float, default=0.3, help="feature-noise σ(정렬 직전 pi·pt 가우시안)")
    ap.add_argument("--cra_blocks", type=int, default=3, help="MMIN CRA 잔차 블록 수")
    ap.add_argument("--lam_rec", type=float, default=1.0, help="MMIN 재구성 가중치")
    ap.add_argument("--kd_w", type=float, default=1.0, help="KD 증류 가중치")
    ap.add_argument("--ib_bottleneck", type=int, default=128, help="DMIB 병목 차원")
    ap.add_argument("--ib_beta", type=float, default=1e-3, help="DMIB 압축(KL) 가중치")
    ap.add_argument("--lam_suff", type=float, default=1.0, help="DMIB sufficiency KL 가중치")
    # 학습
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--early_stop", action="store_true")
    ap.add_argument("--eval_every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/v12.json")
    ap.add_argument("--save_preds", default=None, help="H2용 text결손 per-sample 이진예측+라벨 .pt 저장 경로")
    ap.add_argument("--save_model", default=None, help="학습된 모델 체크포인트 저장(TLP 등 후속용)")
    ap.add_argument("--causal", action="store_true", help="IB/MMIN 인과 probe(suff·분산·중복성) 추가 측정")
    ap.add_argument("--limit", type=int, default=0, help="real 스모크: 각 split 앞 N개만")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--frozen_img", action="store_true", help="v7 작업 7: 영상 인코더 전체 고정 + 저장된 특징 사용")
    ap.add_argument("--img_cache", default="", help="v7 작업 7: 영상 특징 저장 폴더")
    ap.add_argument("--train_missing", type=float, default=0.0, help="v7 작업 8: 학습 표본 고정 결손 비율(0이면 끔)")
    ap.add_argument("--save_logits", default=None,
                    help="v2 E9: val·test 로짓(full/text결손/image결손)+라벨 npz. 결과 json 저장 이후 실행 → 기존 결과 불변")
    args = ap.parse_args()
    global T_START
    import time as _t; T_START = _t.time()
    if args.smoke:
        args.epochs = 2
    if args.raw_root:                                  # ~ 확장(셸 따옴표 안에서 미확장 방지)
        args.raw_root = os.path.expanduser(args.raw_root)
    args.feat_dir = os.path.expanduser(args.feat_dir)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr = make_loader(args, "train", True)
    va = make_loader(args, "dev", False)
    te = make_loader(args, "test", False)

    teacher = None
    if args.method == "kd":                            # KD: full 교사 먼저 학습·freeze
        teacher = run_training(args, "zerofill", tr, va, device, tag="[teacher]")
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_ev = eval_missing(teacher, te, device)["full"]
        print("  [KD] 교사 full macro/micro = {:.3f}/{:.3f}".format(t_ev["macro"], t_ev["micro"]))

    model = run_training(args, args.method, tr, va, device, teacher=teacher, tag="[main]")
    if args.save_model:                                         # TLP 등 후속용 체크포인트
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        torch.save({"state": model.state_dict(), "config": vars(args)}, args.save_model)
        print(">>> model saved", args.save_model)

    ev = eval_missing(model, te, device)
    ev_val = eval_missing(model, va, device)                    # σ·모델 선택용 validation(테스트 미사용 규칙)
    pi_tr, pt_tr, y_tr = extract_proj(model, tr, device)
    pi_te, pt_te, y_te = extract_proj(model, te, device)
    si = multilabel_probe(pi_tr, y_tr, pi_te, y_te, device=device, seed=args.seed)["f1_macro"]
    stx = multilabel_probe(pt_tr, y_tr, pt_te, y_te, device=device, seed=args.seed)["f1_macro"]

    checks = {}
    if args.method == "mmin":
        checks = recon_check(model, te, device)
    elif args.method == "ib":
        checks = ib_check(model, te, device)
    usage = usage_metrics(model, pi_te, pt_te, device)          # H3 사용 층위
    if args.causal:                                             # 인과 probe(IB nuisance 제거 / MMIN 중복성)
        try:                                                    # 실패해도 학습 결과는 저장(비싼 SigLIP 런 보호)
            if args.method == "ib":
                checks.update(ib_causal(model, pi_tr, pt_tr, y_tr, pi_te, pt_te, y_te, device, args.seed))
            elif args.method == "mmin":
                checks.update(mmin_causal(model, pi_tr, pt_tr, y_tr, pi_te, pt_te, y_te, device, args.seed))
        except Exception as e:
            print("  [warn] causal probe 실패, 건너뜀:", repr(e))

    if args.save_preds:                                          # H2 per-sample text결손 예측
        lt = infer_logits(model, pi_te.to(device), pt_te.to(device), "text", device)
        torch.save({"pred_text": (torch.sigmoid(lt) > 0.5).int().cpu(), "y": y_te.int().cpu()}, args.save_preds)
        print(">>> preds saved", args.save_preds)

    print("\n--- 결손 성능 (F1 macro / micro / weighted) ---")
    for r in ("full", "image", "text", "both"):
        e = ev[r]
        print("  {:6s}: {:.3f} / {:.3f} / {:.3f}".format(r, e["macro"], e["micro"], e["weighted"]))
    print("--- suff --- z_image {:.3f}  z_text {:.3f}".format(si, stx))
    print("--- usage --- img_share {:.3f} (img_contrib {:.2f} / txt_contrib {:.2f})".format(
        usage["img_usage_share"], usage["img_contrib"], usage["txt_contrib"]))
    if checks:
        print("--- 재현 체크 ---", checks)

    if getattr(args, "_miss_counts", None):           # v7 작업 8 기록(config에는 넣지 않음)
        mc = args._miss_counts; del args._miss_counts
    else:
        mc = None
    res = {"method": args.method, "config": vars(args), "eval": ev, "val": ev_val,
           "suff": {"z_image": si, "z_text": stx}, "usage": usage, "checks": checks}
    if mc is not None:
        res["train_missing_counts"] = mc
    try:                                                         # v2: run 기록(지시서 규칙 5)
        import subprocess, time as _t
        res["run"] = {"elapsed_sec": round(_t.time() - T_START, 1),
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                      "git_commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()}
    except Exception:
        pass
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
    print(">>> saved", args.out)

    if args.save_logits:                                        # v2 E9: json 저장 이후에만 실행 → 위 결과에 영향 없음
        arr = {}
        with torch.no_grad():
            for split, ld in (("val", va), ("test", te)):
                pi_s, pt_s, y_s = extract_proj(model, ld, device)
                pi_s, pt_s = pi_s.to(device), pt_s.to(device)
                for reg, nm in (("full", "full"), ("text", "textmissing"), ("image", "imagemissing")):
                    arr["%s_%s" % (split, nm)] = infer_logits(model, pi_s, pt_s, reg, device).cpu().numpy()
                arr[split + "_headi"] = model.head_i(pi_s).cpu().numpy()   # 보조 분류기(이미지 단독 입력) — γ 계열에서만 학습됨
                arr[split + "_headt"] = model.head_t(pt_s).cpu().numpy()   # 보조 분류기(텍스트 단독 입력)
                arr[split + "_y"] = y_s.numpy()
        os.makedirs(os.path.dirname(args.save_logits) or ".", exist_ok=True)
        np.savez_compressed(args.save_logits, **arr)
        print(">>> logits saved", args.save_logits)


if __name__ == "__main__":
    main()
