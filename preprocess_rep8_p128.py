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

_spec = importlib.util.spec_from_file_location(
    "_pp_sep", os.path.join(BASE, "preprocess_separate_to_pt.py"))
PP = importlib.util.module_from_spec(_spec)
sys.modules["_pp_sep"] = PP
_spec.loader.exec_module(PP)

PP.CROP_SIZE = CROP
PP.STRIDE = STRIDE
PP.DATASETS = [
    (os.path.join(BASE, "llcp_gray"), os.path.join(BASE, "pt_llcp_iap_p128"), ".png"),
    (os.path.join(BASE, "laser"), os.path.join(BASE, "pt_laser_iap_p128"), ".bmp"),
]

if __name__ == "__main__":
    print(f"重新预处理: CROP_SIZE={PP.CROP_SIZE} STRIDE={PP.STRIDE}")
    for _s, out, _e in PP.DATASETS:
        if os.path.isdir(out):
            print(f"[CLEAN] 清空旧目录 {out}")
            shutil.rmtree(out)
    PP.main()

    print("\n===== 校验 =====")
    for tag, new_root, old_root in (("LLCP", "pt_llcp_iap_p128", "pt_llcp_iap"),
                                    ("LASER", "pt_laser_iap_p128", "pt_laser_iap")):
        nd = os.path.join(BASE, new_root, "train")
        od = os.path.join(BASE, old_root, "train")
        f = sorted(os.listdir(nd))[0]
        new = torch.load(os.path.join(nd, f), weights_only=True)
        old = torch.load(os.path.join(od, f), weights_only=True)
        print(f"[{tag}] {f}: patch {tuple(new['clean'].shape)} "
              f"(基线 {tuple(old['clean'].shape)}) crop={new['crop_size']} "
              f"stride={new['stride']} iap={new['iap']}")
        a = new["clean"][0, :, :CROP, :CROP].float() / 255.0
        b = old["clean"][0, :, :CROP, :CROP].float() / 255.0
        d = float((a - b).abs().max())
        print(f"       patch 对齐检查 max|Δ| = {d:.6f} "
              f"({'一致' if d == 0 else '不一致'})")
        for split in ("train", "val", "test"):
            p = os.path.join(BASE, new_root, split)
            if os.path.isdir(p):
                print(f"       {split}: {len(os.listdir(p))} 个样本")
