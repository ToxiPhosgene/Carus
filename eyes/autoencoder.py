import argparse
import math
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm
from matplotlib import pyplot as plt
from PIL import Image

from retina import Retina, reverse_transform  # <-- поменяйте путь при необходимости


class RetinaDecoder(nn.Module):
    """
    Свёрточный декодер с Upsample.

    Принимает латент произвольного пространственного размера (H, W) и
    апсемплит его до целевого (target_h, target_w) через серию
    Conv + Upsample + интерполяцию в конце.
    """

    def __init__(self, in_channels: int, out_channels: int = 3,
                 target_hw: tuple = (32, 32), base: int = 16):
        super().__init__()
        self.target_hw = target_hw

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base, base // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base // 2, out_channels, 3, padding=1),
            nn.Tanh(),  # Retina.forward возвращает tanh → диапазон (-1, 1)
        )

    def forward(self, x):
        while x.dim() != 4:
            x = x.unsqueeze(dim=0)
        y = self.net(x)
        if y.shape[-2:] != self.target_hw:
            y = F.interpolate(y, size=self.target_hw, mode="bilinear",
                              align_corners=False)
        return y


class RetinaEncoder(nn.Module):
    """Обёртка вокруг вашей Retina. Возвращает латент (B, C, H, W)."""

    def __init__(self, img_size: torch.Size,
                 upper_max: int = 16, down_max: int = 32,
                 upper_fovea: int = 128, down_fovea: int = 128,
                 collision: float = 0.5):
        super().__init__()
        self.retina = Retina(
            img_size=img_size,
            upper_retina_maximum_in_periphery=upper_max,
            upper_retina_fovea=upper_fovea,
            down_retina_maximum_in_periphery=down_max,
            down_retina_fovea=down_fovea,
            collision=collision,
        )

    def forward(self, x):
        return self.retina(x)


class RandomCNNEncoder(nn.Module):
    """
    Baseline: обычная CNN, сжимающая изображение до примерно того же
    пространственного размера, что и Retina. Обучаемая (участвует в
    обучении автоэнкодера).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 6,
                 out_hw: tuple = (16, 16)):
        super().__init__()
        self.out_hw = out_hw
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, padding=1),
        )

    def forward(self, x):
        y = self.body(x)
        while y.dim() != 4:
            y = y.unsqueeze(dim=0)
        if y.shape[-2:] != self.out_hw:
            y = F.interpolate(y, size=self.out_hw, mode="bilinear",
                              align_corners=False)
        return torch.tanh(y)


class AvgPoolEncoder(nn.Module):
    """
    «Идеальный» энкодер: downsampling усреднением + 1x1 свёртка до нужного
    числа каналов. Не теряет пространственную структуру агрессивно,
    служит нижней границей потерь.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 6,
                 out_hw: tuple = (16, 16)):
        super().__init__()
        self.out_hw = out_hw
        self.proj = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, self.out_hw)
        y = self.proj(y)
        return torch.tanh(y)


class _AugDS(torch.utils.data.Dataset):
    def __init__(self, tensor):
        self.tensor = tensor

    def __len__(self):
        return self.tensor.size(0)

    def __getitem__(self, i):
        x = self.tensor[i]
        return x

class _TensorDS(torch.utils.data.Dataset):
    def __init__(self, tensor):
        self.tensor = tensor
    def __len__(self):
        return self.tensor.size(0)
    def __getitem__(self, i):
        return self.tensor[i]      # [3,H,W] — без кортежа


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """PSNR в дБ для тензоров в диапазоне [-1, 1]."""
    mse = F.mse_loss(pred, target).item()
    return 10.0 * math.log10(4.0 / (mse + eps))  # диапазон [-1,1] → размах 2, 2^2 = 4


@torch.no_grad()
def ssim_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    """SSIM через skimage (усреднение по батчу)."""
    from skimage.metrics import structural_similarity as sk_ssim
    import numpy as np

    p = ((pred.clamp(-1, 1) + 1) / 2).cpu().numpy()
    t = ((target.clamp(-1, 1) + 1) / 2).cpu().numpy()
    scores = []
    for i in range(p.shape[0]):
        # (C,H,W) → (H,W,C)
        pi = np.transpose(p[i], (1, 2, 0))
        ti = np.transpose(t[i], (1, 2, 0))
        scores.append(sk_ssim(pi, ti, channel_axis=2, data_range=1.0))
    return float(np.mean(scores))


@torch.no_grad()
def lpips_batch(lpips_model, pred: torch.Tensor, target: torch.Tensor) -> float:
    """LPIPS (перцептивное сходство). Вход должен быть в [-1, 1]."""
    return lpips_model(pred, target).mean().item()


def build_loaders(dataset: str, batch_size: int, num_workers: int = 2,
                  root: str = "./data"):
    tfm = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),                       # [0,1]
        transforms.Normalize([0.5, 0.5, 0.5],        # → [-1,1]
                             [0.5, 0.5, 0.5]),
    ])
    if dataset == "cifar10":
        train_ds = datasets.CIFAR10(root, train=True, download=True, transform=tfm)
        val_ds = datasets.CIFAR10(root, train=False, download=True, transform=tfm)
    elif dataset == "mnist":
        tfm = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        train_ds = datasets.MNIST(root, train=True, download=True, transform=tfm)
        val_ds = datasets.MNIST(root, train=False, download=True, transform=tfm)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return train_loader, val_loader


@torch.no_grad()
def infer_latent_shape(encoder: nn.Module, sample: torch.Tensor):
    """Один прогон, чтобы узнать (C, H, W) латента."""
    encoder.eval()
    z = encoder(sample[:1])
    encoder.train()
    return z.shape[1], z.shape[2], z.shape[3]


def train_autoencoder(encoder: nn.Module, decoder: nn.Module,
                      train_loader: DataLoader, val_loader: DataLoader,
                      epochs: int, lr: float, device: str,
                      tag: str, out_dir: Path,
                      lpips_model=None,
                      use_amp: bool = True,
                      show_preview: bool = True):
    encoder.to(device)
    decoder.to(device)

    aug_transform = transforms.Compose([
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.RandomRotation(degrees=20),
        # transforms.RandomSolarize(threshold=0.5),
    ])
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.MSELoss()

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.startswith("cuda"))

    best_psnr = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        # ---------- train ----------
        encoder.train(); decoder.train()
        running, n = 0.0, 0
        pbar = tqdm(train_loader, desc=f"[{tag}] epoch {epoch}/{epochs}", ncols=100)
        for x in pbar:
            x = x.to(device, non_blocking=True)
            x = aug_transform(x)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                z = encoder(x)
                recon = decoder(z)
                loss = loss_fn(recon, x)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{running / n:.5f}")

            del x, z, recon, loss

        # ---------- validation ----------
        encoder.eval(); decoder.eval()
        psnrs, ssims, lps = [], [], []
        preview_saved = False

        with torch.inference_mode():
            for x in tqdm(val_loader, desc=f"[{tag}] val", ncols=100, leave=False):
                x = x.to(device, non_blocking=True)
                x = aug_transform(x)

                z = encoder(x)
                recon = decoder(z)

                psnrs.append(psnr(recon, x))
                ssims.append(ssim_batch(recon, x))
                if lpips_model is not None:
                    lps.append(lpips_batch(lpips_model, recon, x))

                if show_preview and not preview_saved:
                    idx = random.randint(0, recon.size(0) - 1)
                    img = reverse_transform(x[idx].detach().float().cpu().squeeze())
                    plt.imshow((img))
                    plt.show()
                    img = reverse_transform(z[idx].detach().float().cpu().squeeze())
                    plt.imshow(img)
                    plt.show()
                    img = reverse_transform(recon[idx].detach().float().cpu().squeeze())
                    plt.imshow(img)
                    plt.show()
                    preview_saved = True

                del x, z, recon

        m = {
            "epoch": epoch,
            "psnr": float(sum(psnrs) / max(len(psnrs), 1)),
            "ssim": float(sum(ssims) / max(len(ssims), 1)),
            "lpips": float(sum(lps) / len(lps)) if lps else float("nan"),
        }
        history.append(m)
        print(f"[{tag}] epoch {epoch}: PSNR={m['psnr']:.2f} dB | "
              f"SSIM={m['ssim']:.4f} | LPIPS={m['lpips']:.4f}")

        # if m["psnr"] > best_psnr:
        #     best_psnr = m["psnr"]
        #     torch.save({
        #         "encoder": encoder.state_dict(),
        #         "decoder": decoder.state_dict(),
        #         "metrics": m,
        #     }, out_dir / f"{tag}_best.pt")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return history


@torch.no_grad()
def dump_reconstructions(encoder, decoder, val_loader, device, out_dir: Path,
                         tag: str, n: int = 16):
    encoder.eval(); decoder.eval()
    x = next(iter(val_loader))
    x = x[:n].to(device)
    z = encoder(x)
    recon = decoder(z)
    grid = torch.cat([x.cpu(), recon.cpu()], dim=0)
    save_image((grid + 1) / 2, out_dir / f"{tag}_recon.png", nrow=n)


# ------------------------- data -------------------------

def build_dataset(dataset_path: str, hw=(1080 // 1, 1920 // 1)) -> torch.Tensor:
    files = [f for f in os.listdir(dataset_path) if ".jpg" in f]

    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(size=hw),
        transforms.CenterCrop(size=hw),
    ])

    imgs = []
    for file in tqdm(files, desc="Opening file"):
        img = Image.open(os.path.join(dataset_path, file))
        t = base_transform(img).unsqueeze(0)  # [1, C, H, W]

        # выравнивание по чётности (на случай, если Resize не дал ровно)
        if t.size(-1) % 2 != 0:
            t = t[:, :, :, :-1]
        if t.size(-2) % 2 != 0:
            t = t[:, :, :-1, :]

        # привести к 3 каналам
        while t.size(1) != 3:
            t = torch.cat(
                [t, torch.zeros(1, 1, t.size(-2), t.size(-1))], dim=1
            )

        imgs.append(t)

    return torch.cat(imgs, dim=0)  # [N, 3, H, W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--val_batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="./retina_ae_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use_lpips", action="store_true",
                    help="Считать LPIPS (требует pip install lpips)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args, _ = ap.parse_known_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    print("Using device: ", args.device)

    dataset_path = "dataset/"
    img_ten = build_dataset(dataset_path)

    print("Img size:", img_ten.shape)
    plt.imshow(reverse_transform(img_ten[random.randint(0, len(img_ten) - 1)].squeeze()))
    plt.show()

    train_ds = _AugDS(img_ten)
    val_ds = _TensorDS(img_ten)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.device.startswith("cuda")),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(args.device.startswith("cuda")),
        drop_last=False,
    )

    # ---- LPIPS (опционально) ----
    lpips_model = None
    if args.use_lpips:
        try:
            import lpips
            lpips_model = lpips.LPIPS(net="alex").to(args.device).eval()
        except ImportError:
            print("lpips не установлен — пропускаю LPIPS. "
                  "Установите: pip install lpips")

    sample_hw = img_ten.shape[-2:]
    retina_enc = RetinaEncoder(
        img_size=(3, *sample_hw),
        upper_max=32, down_max=128,
        upper_fovea=512, down_fovea=0,
        collision=0.9
    ).to(args.device)

    # ---- пробный батч, чтобы узнать форму латента Retina ----
    # infer_latent_shape без графа
    with torch.inference_mode():
        c_ret, h_ret, w_ret = infer_latent_shape(retina_enc, img_ten[:1].to(args.device))
    print(f"Retina latent shape: (C={c_ret}, H={h_ret}, W={w_ret})")

    # Baseline-энкодеры приводим к той же форме латента
    random_enc = RandomCNNEncoder(in_channels=3, out_channels=c_ret,
                                  out_hw=(h_ret, w_ret)).to(args.device)
    pool_enc = AvgPoolEncoder(in_channels=3, out_channels=c_ret,
                              out_hw=(h_ret, w_ret)).to(args.device)

    experiments = {
        "retina": retina_enc,
        "random_cnn": random_enc,
        "avg_pool": pool_enc,
    }

    all_histories = {}
    for tag, enc in experiments.items():
        print(f"\n========== {tag} ==========")
        # Декодер строим под форму латента
        dec = RetinaDecoder(
                in_channels=c_ret,
                out_channels=3,
                target_hw=sample_hw,
            ).to(args.device)
        hist = train_autoencoder(
            encoder=enc, decoder=dec,
            train_loader=train_loader, val_loader=val_loader,
            epochs=args.epochs, lr=args.lr, device=args.device,
            tag=tag, out_dir=out_dir,
            lpips_model=lpips_model,
            use_amp=not args.no_amp,
            show_preview=False,
        )
        all_histories[tag] = hist
        dump_reconstructions(enc, dec, val_loader, args.device, out_dir, tag)

    # ---- итоговая таблица ----
    print("\n================ ИТОГ ================")
    print(f"{'model':<12}{'PSNR(dB)':>10}{'SSIM':>10}{'LPIPS':>10}")
    for tag, hist in all_histories.items():
        best = max(hist, key=lambda m: m["psnr"])
        print(f"{tag:<12}{best['psnr']:>10.2f}{best['ssim']:>10.4f}"
              f"{best['lpips']:>10.4f}")
    print(f"\nРеконструкции и чекпоинты сохранены в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()