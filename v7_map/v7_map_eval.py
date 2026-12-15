"""v7 작업 9: 학습된 체크포인트로 val·test 로짓을 저장(평가 코드에 로짓 저장만 추가한 것과 같음).
  V7_OUT=out.npz [V7_BASELINE=1] python v7_map_eval.py with data_root=... task_finetune_mmimdb load_path=CKPT test_only=True \
      test_ratio=1.0 test_type=text per_gpu_batchsize=32
test_ratio·test_type은 저장소 규칙대로 val과 test에 함께 적용된다(val로 재보정하기 위함)."""
import os, copy
import numpy as np
import torch
import torchmetrics  # transformers보다 먼저 import(v7_map_base_run.py와 같은 이유)
from vilt.config import ex
from vilt.datamodules.mmimdb_datamodule import MMIMDBDataModule
if os.environ.get("V7_BASELINE") == "1":
    from vilt.modules.vilt_module import ViLTransformerSS as Model
else:
    from vilt.modules.vilt_missing_aware_prompt_module import ViLTransformerSS as Model


def to_dev(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, dict):
        return {k: to_dev(v, dev) for k, v in x.items()}
    if isinstance(x, list):
        return [to_dev(v, dev) for v in x]
    if isinstance(x, tuple):
        return tuple(to_dev(v, dev) for v in x)
    return x


@ex.automain
def main(_config):
    _config = copy.deepcopy(_config)
    assert _config["test_only"] and _config["load_path"], "test_only=True와 load_path가 필요"
    dev = "cuda"
    model = Model(_config).to(dev).eval()
    model.current_tasks = ["mmimdb"]
    dm = MMIMDBDataModule(_config); dm.setup("test")
    arr = {}
    with torch.no_grad():
        for split, loader in (("val", dm.val_dataloader()), ("test", dm.test_dataloader())):
            L, Y = [], []
            for batch in loader:
                batch = to_dev(batch, dev)
                infer = model.infer(batch, mask_text=False, mask_image=False)
                L.append(model.mmimdb_classifier(infer["cls_feats"]).float().cpu().numpy())
                Y.append(np.asarray(batch["label"], dtype=np.float32) if not torch.is_tensor(batch["label"]) else batch["label"].float().cpu().numpy())
            arr[split + "_logits"], arr[split + "_y"] = np.concatenate(L), np.concatenate(Y)
            print(split, arr[split + "_logits"].shape)
    np.savez_compressed(os.environ["V7_OUT"], **arr)
    print(">>> logits saved", os.environ["V7_OUT"])
