import os
import cv2
from tqdm import tqdm

BASE = os.path.dirname(os.path.abspath(__file__))

LLCP_GRAY = os.path.join(BASE, 'llcp_gray')
LASER = os.path.join(BASE, 'laser')
MIXED = os.path.join(BASE, 'mixed')

ANGLES = ['0', '45', '90', '135']
LLCP_TEST_IDS = sorted(f for f in os.listdir(os.path.join(LLCP_GRAY, 'gt', 'test'))
                       if os.path.isdir(os.path.join(LLCP_GRAY, 'gt', 'test', f)))
LLCP_VAL_IDS = LLCP_TEST_IDS[:30]
LLCP_TEST_IDS_SPLIT = LLCP_TEST_IDS[30:]


def copy_sample(src_sample, dst_sample):
    os.makedirs(dst_sample, exist_ok=True)
    for ang in ANGLES:
        src = None
        for ext in ('.png', '.bmp'):
            p = os.path.join(src_sample, f"{ang}{ext}")
            if os.path.exists(p):
                src = p
                break
        if src is None:
            raise FileNotFoundError(f"{ang} 图像缺失于 {src_sample}")
        img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取: {src}")
        cv2.imwrite(os.path.join(dst_sample, f"{ang}.bmp"), img)


def split_llcp_test():
    for sub in ['gt', 'noisy']:
        src_dir = os.path.join(LLCP_GRAY, sub, 'test')
        val_dir = os.path.join(LLCP_GRAY, sub, 'val')
        os.makedirs(val_dir, exist_ok=True)
        for sid in tqdm(LLCP_VAL_IDS, desc=f"拆分 llcp_{sub} test->val"):
            s = os.path.join(src_dir, sid)
            d = os.path.join(val_dir, sid)
            if os.path.isdir(s) and not os.path.isdir(d):
                os.replace(s, d)
        print(f"[OK] {sub}: val={len(os.listdir(val_dir))}, test={len(os.listdir(src_dir))}")


def merge_subset(sub, split, src_root, prefix):
    src_dir = os.path.join(src_root, sub, split)
    dst_dir = os.path.join(MIXED, sub, split)
    if not os.path.isdir(src_dir):
        print(f"[SKIP] 不存在: {src_dir}")
        return 0
    os.makedirs(dst_dir, exist_ok=True)
    samples = sorted(f for f in os.listdir(src_dir)
                     if os.path.isdir(os.path.join(src_dir, f)))
    for sid in tqdm(samples, desc=f"合并 {prefix} {split}->mixed/{split}"):
        copy_sample(os.path.join(src_dir, sid), os.path.join(dst_dir, f"{prefix}_{sid}"))
    return len(samples)


def build_mixed():
    for split in ['train', 'val', 'test']:
        n_las = merge_subset('gt', split, LASER, 'las')
        n_llc = merge_subset('gt', split, LLCP_GRAY, 'llc')
        n_las_n = merge_subset('noisy', split, LASER, 'las')
        n_llc_n = merge_subset('noisy', split, LLCP_GRAY, 'llc')
        print(f"[OK] mixed/{split}: gt=laser{n_las}+llcp{n_llc}={n_las+n_llc}, "
              f"noisy=laser{n_las_n}+llcp{n_llc_n}={n_las_n+n_llc_n}")


if __name__ == "__main__":
    print("===== A. 拆分 llcp_gray test -> val/test =====")
    split_llcp_test()
    print("\n===== B. 合并 mixed 数据集 =====")
    build_mixed()
    print("\n[DONE]")
