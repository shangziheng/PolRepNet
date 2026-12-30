import os
import sys
import json
import time

import numpy as np
import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from test import (load_4ch_sample, apply_iap_4ch_batch,
                  compute_polarization_from_4ch, calculate_metrics)
from polrepnet import PolRepNet

DOMAINS = {
    "llcp": dict(tag="LLCP", n=30,
                 gt=os.path.join(BASE, "llcp_gray", "gt", "test"),
                 noisy=os.path.join(BASE, "llcp_gray", "noisy", "test")),
    "laser": dict(tag="LASER", n=20,
                  gt=os.path.join(BASE, "laser", "gt", "test"),
                  noisy=os.path.join(BASE, "laser", "noisy", "test")),
}

PAPER = {
    "llcp": {
        "noisy":  dict(s0_psnr=25.83, s0_ssim=0.696, dolp_psnr=12.60, dolp_ssim=0.134,
                       aop_psnr=13.96, aop_ssim=0.039),
        "domain": dict(s0_psnr=32.90, s0_ssim=0.943, dolp_psnr=31.82, dolp_ssim=0.815,
                       aop_psnr=19.73, aop_ssim=0.253),
        "mixed":  dict(s0_psnr=32.52, s0_ssim=0.939, dolp_psnr=31.62, dolp_ssim=0.805,
                       aop_psnr=19.51, aop_ssim=0.248),
    },
    "laser": {
        "noisy":  dict(s0_psnr=24.66, s0_ssim=0.660, dolp_psnr=19.03, dolp_ssim=0.258,
                       aop_psnr=15.32, aop_ssim=0.101),
        "domain": dict(s0_psnr=26.36, s0_ssim=0.878, dolp_psnr=24.42, dolp_ssim=0.609,
                       aop_psnr=23.59, aop_ssim=0.453),
        "mixed":  dict(s0_psnr=26.26, s0_ssim=0.878, dolp_psnr=24.09, dolp_ssim=0.600,
                       aop_psnr=23.53, aop_ssim=0.451),
    },
}

KEYS = ["s0_psnr", "s0_ssim", "dolp_psnr", "dolp_ssim", "aop_psnr", "aop_ssim"]


def build(base_ch, rep_scale, iap_enabled=False):
    return PolRepNet(base_ch=base_ch, rep_scale=rep_scale,
                    in_chans_s0=1, in_chans_polar=4,
                    use_4ch_input=True, use_12ch_input=False,
                    iap_enabled=iap_enabled)


def infer_polrepnet(m, x):
    b1, b2 = m(x)
    if b1.dim() == 4 and b1.shape[1] > 1:
        b1 = b1.mean(dim=1, keepdim=True)
    _, d, a = compute_polarization_from_4ch(b2)
    return b1, d, a


def pol_from_4ch(t):
    return t.mean(dim=1, keepdim=True), *compute_polarization_from_4ch(t)[1:]


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        BASE, "best_model_4ch_rep8_llcp.pth")
    dom = sys.argv[2] if len(sys.argv) > 2 else "llcp"
    rep_scale = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    iap_enabled = (sys.argv[4].lower() not in ("0", "false", "no")
                   if len(sys.argv) > 4 else False)
    want = os.environ.get("EVAL_DEVICE", "").strip().lower()
    if not os.path.exists(ckpt):
        raise SystemExit(f"找不到权重: {ckpt}")
    d = DOMAINS[dom]
    if want == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"ckpt   = {os.path.basename(ckpt)}  ({os.path.getsize(ckpt) / 1e6:.2f} MB)")
    print(f"域     = {d['tag']} (n={d['n']})   rep_scale={rep_scale}  device={device}  "
          f"模型内 IAP={'开(外部+内置=两遍，非论文口径)' if iap_enabled else '关(仅外部=一遍，与训练一致)'}")

    m = build(8, rep_scale, iap_enabled).to(device).eval()
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    if all(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    n_tr = sum(p.numel() for p in m.parameters())
    m = m.slim().to(device).eval()
    n_inf = sum(p.numel() for p in m.parameters())
    print(f"参数量 = {n_tr:,} ({n_tr/1e6:.3f} M) 训练态 -> {n_inf:,} "
          f"({n_inf/1e6:.4f} M) 融合后\n")

    items = sorted(f for f in os.listdir(d["gt"])
                   if os.path.isdir(os.path.join(d["gt"], f)))
    recs, t0 = [], time.time()
    with torch.no_grad():
        for it in items:
            noisy = load_4ch_sample(os.path.join(d["noisy"], it), 1024,
                                    center_crop=True).to(device)
            clean = load_4ch_sample(os.path.join(d["gt"], it), 1024,
                                    center_crop=True).to(device)
            noisy_iap, _ = apply_iap_4ch_batch(noisy)
            clean_iap, _ = apply_iap_4ch_batch(clean)
            p_s0, p_dl, p_ap = infer_polrepnet(m, noisy_iap)
            c_s0, c_dl, c_ap = pol_from_4ch(clean_iap)
            n_s0, n_dl, n_ap = pol_from_4ch(noisy_iap)
            recs.append(calculate_metrics(p_s0, p_dl, p_ap, c_s0, c_dl, c_ap,
                                          n_s0, n_dl, n_ap, lpips_model=None))
    agg = {k: float(np.mean([r[k] for r in recs])) for k in KEYS}
    print(f"评测完成：{len(items)} 张图，用时 {time.time()-t0:.1f}s\n")

    ref = PAPER[dom]
    is_mixed = "mixed" in stem.lower()
    ref_key = "mixed" if is_mixed else "domain"
    ref_name = ("PolRepNet-MIX + IAP (Table 2)" if is_mixed
                else "PolRepNet-2 (Table 1)")
    print(f"{'':34s} {'S0-PSNR':>8s} {'S0-SSIM':>8s} {'DoLP-PSNR':>10s} "
          f"{'DoLP-SSIM':>10s} {'AoP-PSNR':>9s} {'AoP-SSIM':>9s}")
    for tag, label, col in (("noisy", "noisy input (reference)", None),
                            (ref_key, f"paper {ref_name}", "\033[2m")):
        r = ref[tag]
        line = (f"{label:34s} {r['s0_psnr']:8.2f} {r['s0_ssim']:8.3f} "
                f"{r['dolp_psnr']:10.2f} {r['dolp_ssim']:10.3f} "
                f"{r['aop_psnr']:9.2f} {r['aop_ssim']:9.3f}")
        print(("\033[2m" + line + "\033[0m") if col else line)
    line = (f"{'rep_scale=8 (this run)':34s} {agg['s0_psnr']:8.2f} {agg['s0_ssim']:8.3f} "
            f"{agg['dolp_psnr']:10.2f} {agg['dolp_ssim']:10.3f} "
            f"{agg['aop_psnr']:9.2f} {agg['aop_ssim']:9.3f}")
    print("\033[1m" + line + "\033[0m")

    r = ref[ref_key]
    print(f"\n相对论文 {ref_name} 的差值（正=更好）：")
    for k in KEYS:
        print(f"  {k:10s} {agg[k] - r[k]:+7.3f}")

    tag = "_init_iap" if iap_enabled else ""
    out = os.path.join(BASE, f"_eval_rep{rep_scale}_{dom}__{stem}{tag}.json")
    json.dump({"ckpt": ckpt, "domain": dom, "rep_scale": rep_scale,
               "iap_enabled": iap_enabled,
               "n": len(items), "average_metrics": agg,
               "paper_ref_name": ref_name, "paper_ref": r},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote", out)

    legacy = os.path.join(BASE, f"_eval_rep{rep_scale}_{dom}{tag}.json")
    if (not is_mixed) and stem == f"best_model_4ch_rep{rep_scale}_{dom}":
        json.dump({"ckpt": ckpt, "domain": dom, "rep_scale": rep_scale,
                   "iap_enabled": iap_enabled,
                   "n": len(items), "average_metrics": agg,
                   "paper_ref_name": ref_name, "paper_ref": r},
                  open(legacy, "w", encoding="utf-8"), ensure_ascii=False,
                  indent=1)
        print("wrote", legacy, "（该域自训练，短名含义成立）")
    elif is_mixed:
        print(f"[i] 未写 {os.path.basename(legacy)}：权重 {stem!r} 是混合域模型，"
              f"短名保留给该域自训练的 PolRepNet-2 结果。")
    else:
        print(f"[!] 未写 {os.path.basename(legacy)}：权重名 {stem!r} 里没有域 "
              f"{dom!r}，说明这是**跨域**评测，写短名会把该域自训练的结果覆盖掉。")


if __name__ == "__main__":
    main()
