import argparse

import torchvision.transforms
from PIL import Image
from torchvision import transforms
import torch

from core import core_frame
from eyes import retina


def open_image(file: str, transform_seq: torchvision.transforms.transforms.Compose, device: str) -> torch.Tensor:
    img = Image.open(file)
    img_ten = transform_seq(img)  # torch tensor

    if img_ten.size(-1) % 2 != 0:
        img_ten = img_ten[:, :, :-1]
    if img_ten.size(-2) % 2 != 0:
        img_ten = img_ten[:, :-1, :]

    img_ten = retina.minmax(img_ten).to(device=device).unsqueeze(dim=0)  # Create batch dimensional
    return img_ten


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="images_for_test/Lenna.png", help="Enter a file, what will be process")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="This argument define that device will be using")
    ap.add_argument("--upper_retina_maximum_in_periphery", type=int, default=1024)
    ap.add_argument("--upper_retina_fovea", type=int, default=128)
    ap.add_argument("--down_retina_maximum_in_periphery", type=int, default=1024)
    ap.add_argument("--down_retina_fovea", type=int, default=128)
    ap.add_argument("--collision", type=float, default=0.9)
    ap.add_argument("--k", type=float, default=-0.5)
    args, _ = ap.parse_known_args()

    print("==== Preparing ====\n")
    print(f"Device: {args.device}")

    transform_seq = transforms.Compose([
        transforms.ToTensor(),
    ])

    img = open_image(args.file, transform_seq, args.device)

    print(f"Image opened. Its size is: {img.size()}")
    print(f"Count of pixels is: {img.numel()}")

    eye = retina.Retina(
        img_size=img.size(),
        upper_retina_maximum_in_periphery=args.upper_retina_maximum_in_periphery,
        upper_retina_fovea=args.upper_retina_fovea,
        down_retina_maximum_in_periphery=args.down_retina_maximum_in_periphery,
        down_retina_fovea=args.down_retina_fovea,
        collision=args.collision,
        k=args.k,
    ).to(device=args.device)

    # ganglion = core_frame.Neuromorphic_Oscillator_Network(
    #     volume=,
    #     device=args.device,
    #     dtype=torch.float32
    # )

    print(f"Instruments loaded.")
    print("\n==== Processing ====\n")

    img = eye(img)
    print(f"Image size after retina is: {img.size()}")
    print(f"Count of pixels is: {img.numel()}")


if __name__ == "__main__":
    main()