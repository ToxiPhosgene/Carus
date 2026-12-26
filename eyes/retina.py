from core.usefully_tools import minmax, z_scope

import argparse
from PIL import Image
from torchvision import transforms
from matplotlib import pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
import math
from tqdm import tqdm
import os

torch.manual_seed(111)

# Transformation to tensor and back
transform = transforms.Compose([
    transforms.ToTensor(),
])
reverse_transform = transforms.ToPILImage()


# ---------------------------------------------------------------------------
# Контейнер для буферов (аналог записи в dict)
# ---------------------------------------------------------------------------

class _BufferBundle(nn.Module):
    """Хранит kernel/mask как persistent=False буферы."""
    def __init__(self, kernel: torch.Tensor, mask: torch.Tensor):
        super().__init__()
        self.register_buffer("kernel", kernel, persistent=False)
        self.register_buffer("mask", mask, persistent=False)


# ---------------------------------------------------------------------------
# Retinas_Layer — всё в буферах, никаких Parameter
# ---------------------------------------------------------------------------

class Retinas_Layer(nn.Module):
    def __init__(self, img_size: torch.Size, fovea_size: int,
                 maximum_in_periphery: int, last_layer: bool,
                 collision: float, *, dtype=torch.float32, tqdm: bool = True) -> None:
        super().__init__()
        self.dtype = dtype
        self.maximum_in_periphery = maximum_in_periphery
        self.last_layer = last_layer
        self.tqdm = tqdm
        self.fovea_size = fovea_size

        self.register_buffer("center", find_center(img_size), persistent=False)

        # группы свёртки определяются по факту на forward по числу каналов входа,
        # но число входных каналов известно из last_layer (3 или 6) — оставим как атрибут
        self._in_channels = 6 if last_layer else 3
        self._groups = 6 if last_layer else 3

        # строим поля и регистрируем как буферы
        self.off_receptor_field, self.on_receptor_field = self.__build_receptor_fields(
            img_size, collision
        )

        # списки размеров (python-списки — ок, это не тензоры)
        self.sizes_off = list(self.off_receptor_field.keys())
        self.sizes_on = list(self.on_receptor_field.keys())

    # -- построение ---------------------------------------------------------

    def _conv_by_axis(self, length, img_size, x_or_y: str, collision) -> torch.Tensor:
        s = []
        if x_or_y.lower() == "x":
            axis, size = 0, img_size[-1]
        else:
            axis, size = 1, img_size[-2]

        pos = 0
        while pos < length:
            step = int(math.sqrt(self.s_function(pos, self.fovea_size,
                                                 self.maximum_in_periphery, size))) + 1
            s.append(step)
            adv = abs(round(step * 2 *(1 - collision)))
            pos += adv if adv != 0 else step

        convs = []
        for step in s:
            conv = torch.zeros(1, step)
            conv[:, step // 2 - (1 if step % 2 == 0 else 0)] = step
            convs.append(conv)
        return torch.concatenate(convs, dim=-1)

    def __build_receptor_fields(self, img_size, collision):
        center = self.center

        x_conv = self._conv_by_axis(length=int(center[-1]), img_size=img_size,
                                    x_or_y="x", collision=collision)
        y_conv = self._conv_by_axis(length=int(center[-2]), img_size=img_size,
                                    x_or_y="y", collision=collision)

        # сохраняем «сжатые» размеры для recovery (как в оригинале)
        self.register_buffer("x_conv_reduced",
                             (x_conv != 0).sum().detach().clone(),
                             persistent=False)
        self.register_buffer("y_conv_reduced",
                             (y_conv != 0).sum().detach().clone(),
                             persistent=False)

        receptor_field_sizes = y_conv.T @ x_conv

        receptor_field_sizes = receptor_field_sizes[:int(center[-2]), :int(center[-1])]
        receptor_placement = torch.zeros_like(receptor_field_sizes)

        # plt.figure(figsize=(16, 16))
        # plt.imshow((receptor_field_sizes != 0).float())
        # plt.show()

        indices = torch.nonzero(receptor_field_sizes, as_tuple=True)
        # minmax(1/x) — реализуем явно
        inv = 1.0 / receptor_field_sizes[indices]
        receptor_placement[indices] = (inv.min() + 1) * receptor_field_sizes[indices].max()
        receptor_placement = receptor_placement.sqrt().round()
        receptor_placement = torch.nan_to_num(receptor_placement, nan=1.0,
                                              posinf=1.0, neginf=-1.0)

        receptor_ids = receptor_placement.unique()
        receptor_ids = receptor_ids[torch.nonzero(receptor_ids, as_tuple=True)].tolist()

        # --- строим оба поля (off и on) --------------------------------
        fields = {}
        for on_center in (False, True):
            bundle = {}
            for size in receptor_ids:
                sigma = math.sqrt(size)
                kernel = dog_kernel(
                    input_channel=self._in_channels,
                    size=size,
                    sigma_c=sigma,
                    sigma_s=sigma * size,
                    last_layer=False,  # в оригинале вложенный вызов: last_layer=False
                    on_center=on_center,
                )

                mask = (receptor_placement == size).float()
                mask = torch.cat([torch.flip(mask, dims=[0]), mask], dim=0)
                mask = torch.cat([torch.flip(mask, dims=[1]), mask], dim=1)

                bundle[size] = (kernel, mask)

            # нормировка масок (sum * 100 / size^2)
            any_mask = next(iter(bundle.values()))[1]
            acc = torch.zeros_like(any_mask)
            for key in bundle:
                acc = acc + bundle[key][1] * 100.0 / (key ** 2)

            for key in bundle:
                kernel, mask = bundle[key]
                bundle[key] = (kernel, mask * acc)

            # регистрируем как ModuleList из _BufferBundle
            modules = nn.ModuleList()
            for key in receptor_ids:
                k, m = bundle[key]
                modules.append(_BufferBundle(k.clone(), m.clone()))
            fields[on_center] = modules

        # индексация: {size: ModuleList-индекс}
        self._id_to_idx = {int(s): i for i, s in enumerate(receptor_ids)}

        off = {int(s): fields[False][self._id_to_idx[int(s)]] for s in receptor_ids}
        on = {int(s): fields[True][self._id_to_idx[int(s)]] for s in receptor_ids}

        # превращаем dict -> ModuleList, а размеры в атрибут (уже есть)
        # НО forward ходит по парам ключей — сохраним соответствие порядку
        # (порядок receptor_ids один и тот же для off/on, поэтому zip корректен)
        self._order = [int(s) for s in receptor_ids]

        # регистрируем одним ModuleList, чтобы был доступ по индексу
        self._off_modules = nn.ModuleList([off[k] for k in self._order])
        self._on_modules = nn.ModuleList([on[k] for k in self._order])

        # словарь-обёртка для совместимости с forward
        off_dict = {k: self._off_modules[i] for i, k in enumerate(self._order)}
        on_dict = {k: self._on_modules[i] for i, k in enumerate(self._order)}
        return off_dict, on_dict

    def s_function(self, x, k, g, size):
        base = (abs(x) - k)
        base = base if base != 0 else 1
        return g / size * base * (base / abs(base) + 1)

    # -- forward ------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.size(-2), x.size(-1)

        groups = self._groups
        off_img_rf = torch.zeros_like(x)
        on_img_rf = torch.zeros_like(x)

        pairs = zip(self.sizes_off, self.sizes_on)
        for off_key, on_key in tqdm(pairs, disable=not self.tqdm):
            off_bundle = self.off_receptor_field[off_key]
            on_bundle = self.on_receptor_field[on_key]

            conv_out = conv_keep_size(x, off_bundle.kernel, groups=groups)
            off_mask = off_bundle.mask
            if off_mask.shape[-2:] != conv_out.shape[-2:]:
                off_mask = F.interpolate(off_mask[None, None],
                                         size=conv_out.shape[-2:],
                                         mode="nearest")[0, 0]
            off_img_rf = off_img_rf + conv_out * off_mask

            conv_out = conv_keep_size(x, on_bundle.kernel, groups=groups)
            on_mask = on_bundle.mask
            if on_mask.shape[-2:] != conv_out.shape[-2:]:
                on_mask = F.interpolate(on_mask[None, None],
                                        size=conv_out.shape[-2:],
                                        mode="nearest")[0, 0]
            on_img_rf = on_img_rf + conv_out * on_mask

        off_img_rf = remove_zero_rows_cols(off_img_rf)
        on_img_rf = remove_zero_rows_cols(on_img_rf)
        # return F.leaky_relu(torch.cat([off_img_rf, on_img_rf], dim=1))
        off_img_rf = F.leaky_relu(off_img_rf)
        on_img_rf = F.leaky_relu(on_img_rf)
        out = on_img_rf + off_img_rf
        out = out * (out.std() / out.median())
        return out


# ---------------------------------------------------------------------------
# Retina — тоже без параметров
# ---------------------------------------------------------------------------

class Retina(nn.Module):
    def __init__(self, img_size: torch.Size,
                 upper_retina_maximum_in_periphery: int,
                 upper_retina_fovea: int,
                 down_retina_maximum_in_periphery: int,
                 down_retina_fovea: int,
                 collision: float,
                 k: float = -0.5,
                 *, dtype=torch.float32) -> None:
        super().__init__()

        self.collision = collision
        self.down_retina_maximum_in_periphery = down_retina_maximum_in_periphery
        self.down_retina_fovea = down_retina_fovea
        self.k = k

        self.first_call = True

        self.upper_retina = Retinas_Layer(
            img_size=img_size,
            fovea_size=upper_retina_fovea,
            maximum_in_periphery=upper_retina_maximum_in_periphery,
            last_layer=False,
            collision=self.collision,
            tqdm=False,
        )
        self.down_retina = None  # строится при первом forward

    def photoreceptor(self, x):
        return torch.tanh((x - 0.5) / self.k)

    def _build_down_retina(self, img_size: torch.Size):
        self.down_retina = Retinas_Layer(
            img_size=img_size,
            fovea_size=self.down_retina_fovea,
            maximum_in_periphery=self.down_retina_maximum_in_periphery,
            last_layer=False,
            collision=self.collision,
            tqdm=False,
        )
        # переносим на тот же device/dtype, что и upper_retina
        self.down_retina.to(device=self.upper_retina.center.device,
                            dtype=self.upper_retina.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        while x.dim() < 4:
            x = x.unsqueeze(dim=0)
        x = x ** 2
        x = self.photoreceptor(x)
        x = normalization(x)

        x = self.upper_retina(x)
        x = normalization(x)

        if self.first_call:
            self._build_down_retina(x.size())
            self.first_call = False

        x = self.down_retina(x)
        x = normalization(x)
        return x


def normalization(x, epsilon_g:float=5.0, epsilon_h:float=1.0):
    """
    Данный блок стабилизирует хаотический аттрактор к циклическому
    :param epsilon_h:
    :param epsilon_g:
    :param x:
    :return:

    Возможно стоит заменить на обыкновенную сигмоиду? А то у нас половина входных сигналов в инференсе будет +100 у.е.
        Нет. Не стоит. Эксперименты подтвердили, что возведение экспоненты в степени >10 приводят к разносу сети.
        Лучше настроить на гладкий спуск текущую систему. В ней нет степеней, что безопасно для входа.
    """
    f = epsilon_g * torch.sin(3.14 / (2 * epsilon_g) * x)
    g = -x.abs() + epsilon_g
    h = (g / (g.abs() + epsilon_h) + 1) * 0.5

    x = h * f
    return x


def gaussian_kernel(size, sigma):
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    g = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return g / g.sum()


def dog_kernel(input_channel=3, size=9, sigma_c=1.0, sigma_s=3.0, last_layer: bool=False, on_center=True):
    dim_ = 0 if last_layer else 1
    kc = gaussian_kernel(size, sigma_c)
    ks = gaussian_kernel(size, sigma_s)
    k = kc - ks                           # center without periphery
    k = k - k.mean()
    k = torch.concatenate([k.unsqueeze(dim=0) for _ in range(input_channel)]).unsqueeze(dim=dim_)
    # k = torch.ones(size=(3, 1, int(size), int(size))) / size ** 2
    return -k if on_center else k


def symmetric_pad_for_conv(k):
    """Возвращает (pad_left, pad_right) такие, что при stride=1, dilation=1
    выход conv2d по данной оси равен входу. Работает для чётных и нечётных k."""
    left = (k - 1) // 2
    right = k - 1 - left          # для нечётного k: right == left; для чётного: right == left + 1
    return left, right


def conv_keep_size(x, weight, groups):
    """conv2d с сохранением H и W для произвольного размера ядра."""
    kh, kw = weight.shape[-2], weight.shape[-1]
    pl_h, pr_h = symmetric_pad_for_conv(kh)
    pl_w, pr_w = symmetric_pad_for_conv(kw)
    # F.pad порядок для последних 2 измерений: (left, right, top, bottom)
    x_padded = F.pad(x, (pl_w, pr_w, pl_h, pr_h))
    return F.conv2d(x_padded, weight, stride=1, padding=0, groups=groups)


def remove_zero_rows_cols(t: torch.Tensor):
    # t: [B, C, H, W]
    # строка H нулевая, если во всех B, C и W только нули
    row_mask = (t != 0).any(dim=(0, 1, 3))  # [H]
    col_mask = (t != 0).any(dim=(0, 1, 2))  # [W]

    return t[:, :, row_mask][:, :, :, col_mask]


def find_center(img_size: torch.Size) -> torch.Tensor:
    # img_size[-2] = H, img_size[-1] = W
    height = img_size[-2] // 2
    width  = img_size[-1] // 2
    return torch.tensor([height, width], dtype=torch.int)  # [H_half, W_half]
