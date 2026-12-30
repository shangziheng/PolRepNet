import argparse
import os

import torch

from polrepnet import PolRepNet


def build_model(base_ch=8, rep_scale=8, iap_enabled=False):
    return PolRepNet(base_ch=base_ch, rep_scale=rep_scale,
                    in_chans_s0=1, in_chans_polar=4,
                    use_4ch_input=True, use_12ch_input=False,
                    iap_enabled=iap_enabled)


def apply_iap_4ch(x, C=0.95, safety_margin=0.8, k=2.0, eps=1e-8):
    s0 = x.mean(dim=1, keepdim=True)
    mean = s0.mean(dim=(2, 3), keepdim=True)
    std = s0.std(dim=(2, 3), keepdim=True)
    v = torch.clamp(mean + k * std, min=eps)
    gamma = (C * safety_margin) / v
    return torch.clamp(x * gamma, 0.0, 1.0), gamma


def polarization_from_4ch(x):
    s0 = x.mean(dim=1, keepdim=True)
    s1 = x[:, 0:1] - x[:, 2:3]
    s2 = x[:, 1:2] - x[:, 3:4]
    dolp = torch.sqrt(s1 ** 2 + s2 ** 2) / (s0 + 1e-8)
    aop = 0.5 * torch.atan2(s2, s1)
    return s0, dolp, aop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best_model_4ch_rep8_mixed.pth")
    ap.add_argument("--image", default=None,
                    help="path to a raw 4-direction stack saved as a .npy array of shape (4,H,W); "
                         "IAP (Eq. 4) is applied to it before restoration; "
                         "if omitted, a random input is used")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--base-ch", type=int, default=8)
    ap.add_argument("--rep-scale", type=int, default=8)
    args = ap.parse_args()

    model = build_model(args.base_ch, args.rep_scale).to(args.device).eval()
    if os.path.isfile(args.ckpt):
        state = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(state, strict=True)
        print(f"loaded {args.ckpt}")
    else:
        print(f"[warning] {args.ckpt} not found, running with random weights")

    if args.image:
        x = torch.from_numpy(__import__("numpy").load(args.image)).float()[None].to(args.device)
    else:
        x = torch.rand(1, 4, 128, 128, device=args.device)

    with torch.no_grad():
        x_iap, gamma = apply_iap_4ch(x)
        s0_out, dirs_out = model(x_iap)
        s0, dolp, aop = polarization_from_4ch(dirs_out)

    n_train = sum(p.numel() for p in model.parameters())
    print(f"IAP gain (Eq. 4)          : x{float(gamma.mean()):.4f}")
    print(f"training-time parameters : {n_train/1e6:.4f} M")
    print(f"restored S0               : {tuple(s0_out.shape)}")
    print(f"restored directions       : {tuple(dirs_out.shape)}")
    print(f"DoLP  mean/min/max        : {dolp.mean():.4f} / {dolp.min():.4f} / {dolp.max():.4f}")
    print(f"AoP   mean (deg)          : {torch.rad2deg(aop.mean()):.2f}")


if __name__ == "__main__":
    main()
