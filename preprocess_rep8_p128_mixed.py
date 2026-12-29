import os
import sys
import importlib.util
import shutil

import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

CROP = 128
STRIDE = 128
NEW_ROOT = "pt_mixed_iap_p128"
OLD_ROOT = "pt_mixed_iap"

_spec = importlib.util.spec_from_file_location(
    "_pp_mix", os.path.join(BASE, "preprocess_mixed_to_pt.py"))
PP = importlib.util.module_from_spec(_spec)
sys.modules["_pp_mix"] = PP
_spec.loader.exec_module(PP)

PP.CROP_SIZE = CROP
PP.STRIDE = STRIDE
PP.OUTPUT_ROOT = os.path.join(BASE, NEW_ROOT)

if __name__ == "__main__":
    out = PP.OUTPUT_ROOT
    print(f"重新预处理混合集: CROP_SIZE={PP.CROP_SIZE} STRIDE={PP.STRIDE}")
    print(f"  源 {PP.MIXED_ROOT}")
    print(f"  -> {out}")
    if os.path.isdir(out):
        print(f"[CLEAN] 清空旧目录 {out}")
        shutil.rmtree(out)
    PP.main()

    print("\n===== 校验 =====")
    ok = True
    for split in PP.SPLITS:
        nd = os.path.join(out, split)
        od = os.path.join(BASE, OLD_ROOT, split)
        n_new = len(os.listdir(nd)) if os.path.isdir(nd) else -1
        n_old = len(os.listdir(od)) if os.path.isdir(od) else -1
        flag = "OK" if n_new == n_old else "!! 数量不一致"
        if n_new != n_old:
            ok = False
        print(f"[{split}] 新 {n_new} 个样本 / 基线 {n_old} 个  {flag}")

    nd = os.path.join(out, "train")
    od = os.path.join(BASE, OLD_ROOT, "train")
    f = sorted(os.listdir(nd))[0]
    new = torch.load(os.path.join(nd, f), weights_only=True)
    old = torch.load(os.path.join(od, f), weights_only=True)
    print(f"[train] {f}: patch {tuple(new['clean'].shape)} (基线 {tuple(old['clean'].shape)}) "
          f"crop={new['crop_size']} stride={new['stride']} iap={new['iap']}")
    a = new["clean"][0, :, :CROP, :CROP].float()
    b = old["clean"][0, :, :CROP, :CROP].float()
    d = float((a - b).abs().max())
    print(f"       patch 对齐检查 max|Δ| = {d:.6f} ({'一致' if d == 0 else '不一致'})")
    if d != 0 or not ok:
        raise SystemExit("[FAIL] 预处理校验未通过，先别拿去训练")
    print("[OK] 混合集 p128 数据就绪")
