import os
import sys
import json
import time
import random

import numpy as np
import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import trainer as T
from trainer import Trainer
from _model_single_branch import (SingleBranch, NUM_BLOCKS_BASE,
                                  NUM_BLOCKS_WIDE)

CLEAN_ROOT = os.path.join(BASE, "pt_mixed_iap")
EPOCHS = 200
SEED = 2026

ARMS = {
    "single":   dict(kind="single", nb=NUM_BLOCKS_BASE,
                     tag="单分支（与基线 polar_branch 同宽）"),
    "single_w": dict(kind="single", nb=NUM_BLOCKS_WIDE,
                     tag="单分支·容量对齐档（+5.3% 参数）"),
    "dual":     dict(kind="dual", nb=None,
                     tag="双分支·同种子从零重训（种子对照）"),
}

DEFAULT_QUEUE = ["single", "dual"]

_OrigLPDFlash = T.LPDFlash
_OrigSingle = SingleBranch


def _make_patch(nb):
    def _factory(*args, **kwargs):
        kwargs.pop("in_chans_s0", None)
        kwargs["num_blocks"] = nb
        return _OrigSingle(*args, **kwargs)
    return _factory


class _Tee:

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8", buffering=1)

    def write(self, s):
        try:
            if sys.__stdout__ is not None:
                sys.__stdout__.write(s)
        except Exception:
            pass
        self.f.write(s)

    def flush(self):
        try:
            if sys.__stdout__ is not None:
                sys.__stdout__.flush()
        except Exception:
            pass
        self.f.flush()


class SingleTrainer(Trainer):

    def __init__(self, *args, ckpt, **kwargs):
        self._skip_pretrain = True
        super().__init__(*args, **kwargs)
        self.model_path = ckpt

    def load_pretrained(self, model_path):
        if getattr(self, "_skip_pretrain", False):
            print(f"[ABL3] 从零训练，跳过自动加载: {os.path.basename(model_path)}")
            return
        super().load_pretrained(model_path)


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(arm):
    cfg = ARMS[arm]
    ckpt = os.path.join(BASE, f"best_model_4ch_{arm}.pth"
                        if arm != "dual" else "best_model_4ch_dual_ctrl.pth")
    log = os.path.join(BASE, f"_ablate_single_{arm}.log")

    print("\n" + "=" * 78)
    print(f"[ABL3-{arm}] {cfg['tag']}   kind={cfg['kind']}  "
          f"num_blocks={cfg['nb']}  seed={SEED}  epochs={EPOCHS}")
    print(f"[ABL3-{arm}] 落点 {os.path.basename(ckpt)}   日志 {os.path.basename(log)}")
    print("=" * 78)

    if os.path.exists(ckpt):
        print(f"[ABL3-{arm}] [SKIP] 已存在 {os.path.basename(ckpt)}，删除后可重跑")
        return

    if cfg["kind"] == "single":
        T.LPDFlash = _make_patch(cfg["nb"])
    else:
        T.LPDFlash = _OrigLPDFlash
    try:
        tee = _Tee(log)
        old = sys.stdout
        sys.stdout = tee
        t0 = time.time()
        ok, err = True, None
        try:
            _seed_all(SEED)
            tr = SingleTrainer(
                CLEAN_ROOT, "",
                use_pt=True, channels="4ch",
                use_amp=False, iap_enabled=False,
                pretrained_path=None,
                freeze_branch=None,
                ckpt=ckpt,
            )
            n_tr = sum(p.numel() for p in tr.model.parameters())
            n_inf = sum(p.numel() for p in tr.model.slim().parameters())
            print(f"[ABL3-{arm}] 训练期参数量 {n_tr:,} ({n_tr/1e6:.4f} M)；"
                  f"融合后推理 {n_inf:,} ({n_inf/1e6:.4f} M)")
            tr.train(EPOCHS)
        except Exception as e:
            import traceback
            traceback.print_exc()
            ok, err = False, f"{type(e).__name__}: {e}"
        finally:
            sys.stdout = old
            tee.flush()
    finally:
        T.LPDFlash = _OrigLPDFlash

    dt = time.time() - t0
    print(f"[ABL3-{arm}] 完成={ok}  用时 {dt/60:.1f} min"
          + (f"  err={err}" if err else ""))
    p = os.path.join(BASE, "_ablate_single_summary.json")
    rec = dict(arm=arm, kind=cfg["kind"],
               num_blocks=(cfg["nb"] if cfg["nb"] else "baseline"),
               seed=SEED, epochs=EPOCHS, ckpt=os.path.basename(ckpt),
               seconds=dt, ok=ok, error=err)
    try:
        prev = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
    except Exception:
        prev = []
    prev = [r for r in prev if r.get("arm") != arm] + [rec]
    json.dump(prev, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("updated", p)


def main():
    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}"
          + (f"  {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    queue = sys.argv[1:] or DEFAULT_QUEUE
    bad = [a for a in queue if a not in ARMS]
    if bad:
        raise SystemExit(f"未知档位 {bad}；可选 {list(ARMS)}")
    print(f"[ABL3] 队列 {queue}（~29 h/档）")
    for a in queue:
        run(a)


if __name__ == "__main__":
    main()
