"""Average the final per-image metrics of a run.

    python summarize.py results/kodak_relu_propolar [--csv summary.csv]
"""

import argparse
import glob
import json
import os
import sys

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="Folder containing one sub-folder per image.")
    p.add_argument("--csv", default=None, help="Optional path to save the per-image table.")
    p.add_argument("--expected", type=int, default=24, help="Warn if fewer images are found.")
    args = p.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.root, "*", "final_metrics.json"))):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        rows.append({"image": os.path.basename(os.path.dirname(path)), "psnr": m["psnr"],
                     "ssim": m["ssim"], "lpips": m["lpips"]})
    if not rows:
        sys.exit(f"No final_metrics.json found under {args.root}")

    df = pd.DataFrame(rows)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.to_string(index=False))
    mean = df[["psnr", "ssim", "lpips"]].mean()
    print(f"\nMean over {len(df)} images: PSNR {mean.psnr:.4f} | SSIM {mean.ssim:.4f} | LPIPS {mean.lpips:.4f}")
    if len(df) != args.expected:
        print(f"WARNING: found {len(df)} images, expected {args.expected}.")
    if args.csv:
        df.loc[len(df)] = {"image": "mean", **mean.to_dict()}
        df.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
