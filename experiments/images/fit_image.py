"""Fit a single image with an INR (ReLU MLP or SIREN) using Adam or ProPolar.

Adapted from stable_rank_inrs (https://github.com/jqmcginnis/stable_rank_inrs, MIT License, see LICENSE).
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torch.optim.lr_scheduler import CosineAnnealingLR

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from propolar import ProPolar, RankWSD  # noqa: E402

from models import ReluMLP, SirenMLP  # noqa: E402


# --------------------------------------------------------------------------- utilities
def set_seed(seed):
    """Seed all RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_image(path):
    """RGB image in [0, 1], float32, shape (H, W, 3). No resizing."""
    img = Image.open(path).convert("RGB")
    img = np.array(img) / 255.0
    return torch.tensor(img, dtype=torch.float32)


def parse_list(param_str, num_layers):
    """'40' -> [40.0]*(num_layers-1); '40,30,30,30' -> per-layer list."""
    if "," in param_str:
        values = [float(x.strip()) for x in param_str.split(",")]
        if len(values) != (num_layers - 1):
            raise ValueError(f"Number of values ({len(values)}) must match num_layers-1 ({num_layers - 1}).")
        return values
    return [float(param_str)] * (num_layers - 1)


def parse_floats(param_str):
    return tuple(float(x.strip()) for x in param_str.split(","))


def get_coordinates(h, w):
    x = torch.linspace(-1, 1, w)
    y = torch.linspace(-1, 1, h)
    grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")
    return torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)


def psnr(img1, img2, max_val=1.0):
    """PSNR on the raw (unclipped) prediction."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(max_val / torch.sqrt(mse))


def compute_lpips(img1, img2, lpips_model, device):
    """LPIPS(alex) between two HxWx3 images in [0, 1]."""
    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1).float()
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2).float()
    img1 = (img1.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(device)
    img2 = (img2.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(device)
    with torch.no_grad():
        return lpips_model(img1, img2).item()


def save_image(image_array, save_path):
    image_array = np.clip(image_array, 0, 1)
    image_uint8 = (image_array * 255.0).round().astype(np.uint8)
    Image.fromarray(image_uint8).save(save_path)


# --------------------------------------------------------------------------- model / optimizer
def build_model(args, out_dim):
    if args.model == "relu_mlp":
        return ReluMLP(input_dim=2, hidden_dim=args.hidden_dim, output_dim=out_dim, num_layers=args.num_layers)
    if args.model == "siren_mlp":
        return SirenMLP(input_dim=2, hidden_dim=args.hidden_dim, output_dim=out_dim,
                        num_layers=args.num_layers, omega=args.siren_omega)
    raise ValueError(f"Unsupported model type: {args.model}")


def split_hidden_weights(model):
    """Hidden weight matrices -> ProPolar; first/last layer and biases -> auxiliary Adam."""
    num_mlp_layers = len(model.mlp)
    propolar_params, aux_params = [], []
    for name, param in model.named_parameters():
        is_target = False
        if "mlp" in name and "weight" in name and param.ndim >= 2:
            layer_idx = int(name.split(".")[1])
            is_target = 0 < layer_idx < num_mlp_layers - 1
        (propolar_params if is_target else aux_params).append(param)
    return propolar_params, aux_params


def build_optimizer(args, model):
    if args.optimizer == "adam":
        return optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.adam_weight_decay)

    if args.optimizer == "propolar":
        propolar_params, aux_params = split_hidden_weights(model)
        if not propolar_params:
            raise ValueError("No hidden weight matrices found for ProPolar.")
        rank_end = args.rank_start if args.rank_end is None else args.rank_end
        param_groups = [
            dict(
                params=propolar_params,
                use_propolar=True,
                lr=args.propolar_lr,
                weight_decay=args.propolar_weight_decay,
                momentum=args.momentum,
                nesterov=True,
                ns_steps=args.ns_steps,
                rank_start=args.rank_start,
                rank_end=rank_end,
                rank=args.rank_start,  # floor rank
                warmup_steps=args.rank_warmup_steps,
                oversample=args.oversample,
                auto_init_rank_start=args.auto_init_rank_start,
                init_probe_steps=args.init_probe_steps,
                init_energy=args.init_energy,
                init_round_multiple=args.init_round_multiple,
            ),
            dict(
                params=aux_params,
                use_propolar=False,
                lr=args.lr,
                betas=parse_floats(args.aux_betas),
                eps=args.aux_eps,
                weight_decay=args.aux_weight_decay,
            ),
        ]
        print(f"INFO: ProPolar params: {len(propolar_params)}, aux-Adam params: {len(aux_params)}; "
              f"rank {args.rank_start} -> {rank_end} over {args.rank_warmup_steps} steps.")
        return ProPolar(param_groups)

    raise ValueError(f"Unsupported optimizer type: {args.optimizer}")


def build_scheduler(args, optimizer):
    if args.scheduler == "cosine":
        print(f"Using CosineAnnealingLR(T_max={args.T_max}, eta_min={args.eta_min})")
        return CosineAnnealingLR(optimizer, T_max=args.T_max, eta_min=args.eta_min)
    if args.scheduler == "rank_wsd":
        sched = RankWSD(optimizer, total_iters=args.epochs, warmup_steps=args.wsd_warmup_steps,
                        decay_start_step=args.wsd_decay_start, min_lr_ratio=args.wsd_min_lr_ratio)
        print(sched.describe())
        return sched
    return None


# --------------------------------------------------------------------------- training
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Built before the model: it consumes CPU random numbers used by the initialization.
    lpips_model = lpips.LPIPS(net="alex").to(device)

    img = load_image(args.image)
    h, w, c = img.shape
    coords = get_coordinates(h, w)
    target = img.view(-1, c)
    train_coords = coords.to(device)
    train_target = target.to(device)

    model = build_model(args, c)
    print(f"Using model: {args.model} with {sum(p.numel() for p in model.parameters())} parameters.")
    model = model.to(device)

    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)

    target_img = img.numpy()
    log_records = []

    for epoch in range(args.epochs):
        model.train()
        if args.scheduler == "rank_wsd":
            scheduler.step(epoch)  # RankWSD sets the LR for this step before optimizer.step()

        optimizer.zero_grad()
        pred = model(train_coords)
        loss = F.mse_loss(pred, train_target)
        loss.backward()
        optimizer.step()

        if args.scheduler == "cosine":
            scheduler.step()

        if epoch % args.log_n_epochs == 0:
            model.eval()
            with torch.no_grad():
                pred_img = model(coords.to(device)).view(h, w, c).cpu().numpy()
                full_psnr_val = psnr(torch.tensor(pred_img), torch.tensor(target_img)).item()
                ssim_val = ssim(target_img, pred_img, channel_axis=-1, data_range=1.0)
                lpips_val = compute_lpips(target_img, pred_img, lpips_model, device)
                train_psnr_val = psnr(model(train_coords), train_target).item()

            print(f"Epoch {epoch:4d}: Loss={loss.item():.6f}, PSNR={full_psnr_val:.2f}, "
                  f"SSIM={ssim_val:.4f}, LPIPS={lpips_val:.4f}")
            rec = {
                "epoch": epoch,
                "loss": loss.item(),
                "full_psnr": full_psnr_val,
                "ssim": ssim_val,
                "lpips": lpips_val,
                "train_psnr": train_psnr_val,
            }
            for gi, g in enumerate(optimizer.param_groups):
                rec[f"lr_group{gi}"] = g["lr"]
                if g.get("use_propolar", False):
                    rec["propolar_rank"] = g["current_rank"]
                    rec["propolar_rank_start"] = g["rank_start"]
            log_records.append(rec)

    return model, img, lpips_model, log_records


def main():
    p = argparse.ArgumentParser(description="Fit an image with an INR using Adam or ProPolar.")

    # general
    p.add_argument("--image", type=str, required=True, help="Path to the input image.")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for this image.")
    p.add_argument("--epochs", type=int, default=5000, help="Number of full-batch training steps.")
    p.add_argument("--log_n_epochs", type=int, default=2000, help="Evaluate/log every N epochs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_save_weights", action="store_true", help="Do not save model_weights.pth.")

    # model
    p.add_argument("--model", choices=["relu_mlp", "siren_mlp"], default="relu_mlp")
    p.add_argument("--num_layers", type=int, default=5, help="Number of linear layers.")
    p.add_argument("--hidden_dim", type=int, default=300)
    p.add_argument("--siren_omega", type=str, default="40.0,40.0,40.0,40.0",
                   help="SIREN omega, single value or one per sinusoidal layer.")

    # optimizer
    p.add_argument("--optimizer", choices=["adam", "propolar"], default="adam")
    p.add_argument("--lr", type=float, default=1e-3, help="LR of Adam (adam) or of the auxiliary Adam (propolar).")
    p.add_argument("--adam_weight_decay", type=float, default=0.0)

    # ProPolar (hidden weight matrices)
    p.add_argument("--propolar_lr", type=float, default=1e-3)
    p.add_argument("--propolar_weight_decay", type=float, default=0.0)
    p.add_argument("--rank_start", type=int, default=200)
    p.add_argument("--rank_end", type=int, default=200)
    p.add_argument("--rank_warmup_steps", type=int, default=1,
                   help="Steps of cosine rank growth rank_start -> rank_end (<=1: fixed rank_end).")
    p.add_argument("--auto_init_rank_start", action="store_true",
                   help="Measure rank_start in [--rank_start, --rank_end] from the first search matrices; "
                        "without a usable measurement the rank is fixed at --rank_end.")
    p.add_argument("--init_probe_steps", type=int, default=8)
    p.add_argument("--init_energy", type=float, default=0.90)
    p.add_argument("--init_round_multiple", type=int, default=8)
    p.add_argument("--ns_steps", type=int, default=10, help="Newton-Schulz iterations.")
    p.add_argument("--momentum", type=float, default=0.95, help="Nesterov momentum.")
    p.add_argument("--oversample", type=int, default=4, help="Extra sketch columns of the randomized range finder.")
    # auxiliary Adam (first/last layer, biases)
    p.add_argument("--aux_betas", type=str, default="0.9,0.999")
    p.add_argument("--aux_eps", type=float, default=1e-10)
    p.add_argument("--aux_weight_decay", type=float, default=0.0)

    # scheduler
    p.add_argument("--scheduler", choices=["none", "cosine", "rank_wsd"], default="cosine")
    p.add_argument("--T_max", type=int, default=5000, help="CosineAnnealingLR T_max (in epochs).")
    p.add_argument("--eta_min", type=float, default=1e-6, help="CosineAnnealingLR eta_min.")
    p.add_argument("--wsd_warmup_steps", type=int, default=0)
    p.add_argument("--wsd_decay_start", type=int, default=None,
                   help="Step at which the linear decay starts (set to the rank-saturation step).")
    p.add_argument("--wsd_min_lr_ratio", type=float, default=0.1)

    args = p.parse_args()
    set_seed(args.seed)
    args.siren_omega = parse_list(args.siren_omega, args.num_layers)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Results will be saved to: {args.out_dir}")

    model, img, lpips_model, log_records = train(args)

    # final evaluation
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        h, w, c = img.shape
        final_pred = model(get_coordinates(h, w).to(device)).view(h, w, c).cpu()
        final_psnr = psnr(final_pred, img).item()
        final_ssim = float(ssim(img.numpy(), final_pred.numpy(), channel_axis=-1, data_range=1.0))
        final_lpips = compute_lpips(img.numpy(), final_pred.numpy(), lpips_model, device)

    print("\n--- Final Results ---")
    print(f"Final Full Image PSNR: {final_psnr:.2f}")
    print(f"Final Full Image SSIM: {final_ssim:.4f}")
    print(f"Final Full Image LPIPS: {final_lpips:.4f}")

    save_image(final_pred.numpy(), os.path.join(args.out_dir, "final_reconstruction.png"))
    if not args.no_save_weights:
        torch.save(model.state_dict(), os.path.join(args.out_dir, "model_weights.pth"))
    with open(os.path.join(args.out_dir, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"image": os.path.basename(args.image), "psnr": final_psnr, "ssim": final_ssim,
                   "lpips": final_lpips, "epochs": args.epochs}, f, indent=2)
    with open(os.path.join(args.out_dir, "Readme.txt"), "w", encoding="utf-8") as f:
        f.write("Final Evaluation Metrics\n========================\n")
        f.write(f"PSNR: {final_psnr:.6f}\nSSIM: {final_ssim:.6f}\nLPIPS: {final_lpips:.6f}\n")
    pd.DataFrame(log_records).to_csv(os.path.join(args.out_dir, "train_log.csv"), index=False)
    print(f"Training finished and results saved to {args.out_dir}.")


if __name__ == "__main__":
    main()
