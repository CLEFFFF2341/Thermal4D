from argparse import ArgumentParser
from pathlib import Path
import json

import lpips
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm

from utils.image_utils import psnr
from utils.loss_utils import ssim


def load_image_pair(render_path, gt_path, device):
    render = Image.open(render_path)
    gt = Image.open(gt_path)
    render = tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].to(device)
    gt = tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].to(device)
    return render, gt


def evaluate_modality(model_path, modality, device, lpips_vgg, lpips_alex):
    model_path = Path(model_path)
    test_dir = model_path / "test"
    subdir = f"test_{modality}"

    if not test_dir.exists():
        raise FileNotFoundError(f"Missing render directory: {test_dir}")

    full = {}
    per_view = {}

    for method_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        render_dir = method_dir / subdir / "renders"
        gt_dir = method_dir / subdir / "gt"
        if not render_dir.exists() or not gt_dir.exists():
            continue

        image_names = sorted(p.name for p in render_dir.iterdir() if p.is_file())
        if not image_names:
            continue

        ssims = []
        psnrs = []
        lpips_vggs = []
        lpips_alexs = []

        for name in tqdm(image_names, desc=f"{method_dir.name}/{modality}"):
            render, gt = load_image_pair(render_dir / name, gt_dir / name, device)
            with torch.no_grad():
                ssims.append(ssim(render, gt)[0].item())
                psnrs.append(psnr(render, gt).item())
                lpips_vggs.append(lpips_vgg(render, gt).mean().item())
                lpips_alexs.append(lpips_alex(render, gt).mean().item())

        full[method_dir.name] = {
            "SSIM": float(torch.tensor(ssims).mean()),
            "PSNR": float(torch.tensor(psnrs).mean()),
            "LPIPS_VGG": float(torch.tensor(lpips_vggs).mean()),
            "LPIPS_ALEX": float(torch.tensor(lpips_alexs).mean()),
        }
        per_view[method_dir.name] = {
            "SSIM": dict(zip(image_names, ssims)),
            "PSNR": dict(zip(image_names, psnrs)),
            "LPIPS_VGG": dict(zip(image_names, lpips_vggs)),
            "LPIPS_ALEX": dict(zip(image_names, lpips_alexs)),
        }

    with open(model_path / f"results_{modality}.json", "w") as f:
        json.dump(full, f, indent=2)
    with open(model_path / f"per_view_{modality}.json", "w") as f:
        json.dump(per_view, f, indent=2)

    return full


def evaluate(model_paths, modalities):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval()
    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()

    for model_path in model_paths:
        print(f"Scene: {model_path}")
        for modality in modalities:
            result = evaluate_modality(model_path, modality, device, lpips_vgg, lpips_alex)
            print(f"{modality}:")
            for method, metrics in result.items():
                print(
                    f"  {method}: "
                    f"SSIM={metrics['SSIM']:.7f}, "
                    f"PSNR={metrics['PSNR']:.7f}, "
                    f"LPIPS_VGG={metrics['LPIPS_VGG']:.7f}, "
                    f"LPIPS_ALEX={metrics['LPIPS_ALEX']:.7f}"
                )


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate DTG rendered RGB and thermal images.")
    parser.add_argument("--model_paths", "-m", required=True, nargs="+", type=str)
    parser.add_argument("--rgb", action="store_true", help="Evaluate RGB renders only.")
    parser.add_argument("--thermal", action="store_true", help="Evaluate thermal renders only.")
    args = parser.parse_args()

    selected = []
    if args.rgb:
        selected.append("rgb")
    if args.thermal:
        selected.append("thermal")
    if not selected:
        selected = ["rgb", "thermal"]

    evaluate(args.model_paths, selected)
