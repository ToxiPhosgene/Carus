"""
Here we try to adapt a genetic algorythm for our neuromorphic network
"""
import torch
from torch import nn
import numpy as np
from itertools import product
import math
import argparse
import random
from sklearn.datasets import make_moons, make_blobs
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
from collections.abc import Sequence


class SimpleESN(nn.Module):
    """Echo State Network с состоянием, хранящимся в модуле.

    Внимание: forward() является stateful — модуль хранит `inter_x`
    между вызовами. Для нового эпизода/батча вызывайте reset_state().
    """

    def __init__(
        self,
        volume: int,
        parameters: Sequence[dict],
        device: str | torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.volume = int(volume)
        self.device = device
        self.dtype = dtype

        self.register_buffer(
            "weight",
            torch.zeros(self.volume, self.volume, device=self.device, dtype=self.dtype),
        )
        self.register_buffer(
            "inter_x",
            torch.zeros(1, self.volume, device=self.device, dtype=self.dtype),
        )

        std = self._standardize_distribution_2d(parameters)
        self._apply_distribution_2d(std, self.weight)  # in-place, без переприсваивания

        self.out_fn = nn.Softmax(dim=-1)

    # ---------- инициализация весов ----------

    def _standardize_distribution_2d(self, distributions: Sequence[dict]) -> list[dict]:
        out: list[dict] = []
        for d in distributions:
            sx = max(0, min(int(d["start_X"]), self.volume))
            ex = max(0, min(int(d["end_X"]), self.volume))
            sy = max(0, min(int(d["start_Y"]), self.volume))
            ey = max(0, min(int(d["end_Y"]), self.volume))
            if sx >= ex or sy >= ey:
                # пустой прямоугольник — пропускаем
                continue
            out.append(
                {
                    "start_X": sx,
                    "end_X": ex,
                    "start_Y": sy,
                    "end_Y": ey,
                    "start_value": float(d["start_value"]),
                    "end_value": float(d["end_value"]),
                }
            )
        return out

    def _apply_distribution_2d(self, distributions: Sequence[dict], value: torch.Tensor) -> None:
        for d in distributions:
            h = d["end_Y"] - d["start_Y"]
            w = d["end_X"] - d["start_X"]
            value[
                d["start_Y"]:d["end_Y"], d["start_X"]:d["end_X"]
            ] += torch.empty(h, w, dtype=value.dtype, device=value.device).uniform_(
                d["start_value"], d["end_value"]
            )

    # ---------- состояние ----------

    def reset_state(self) -> None:
        self.inter_x.zero_()

    # ---------- forward ----------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.inter_x = x + self.inter_x
        self.inter_x = self.inter_x @ self.weight
        self.inter_x = self.out_fn(self.inter_x)
        # inter_x не требует градиента (weight — буфер), clone защищает состояние
        return self.inter_x.clone()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--dtype", default="float32",
        help="Write here a dtype that you would like to test.",
        choices=["float16", "float32", "float64"]
    )

    args, _ = ap.parse_known_args()

    if args.dtype == "float16":
        args.dtype = torch.float16
    elif args.dtype == "float32":
        args.dtype = torch.float32
    elif args.dtype == "float64":
        args.dtype = torch.float64

    return args


def run_cycle(model):
    history = []
    x = torch.zeros(size=(1, model.volume), device=model.device, dtype=model.dtype)
    x[:, 0] = 1.0
    x = model(x)
    history.append(x.clone().detach())
    for step in range(2, 101):
        x = model(torch.zeros(size=(1, model.volume), device=model.device, dtype=model.dtype))
        history.append(x.clone().detach())

    history = torch.concatenate(tensors=history, dim=0).cpu().T
    # plt.imshow(history)
    # plt.show()


def check_genome_correctness(genomes: list, fix: bool = False, start_chromosome=1, chromosome_step=8) -> list:
    """

    """
    for genome in genomes:
        if genome == []:
            return []

        for i in range(start_chromosome, len(genome) - chromosome_step + 1, chromosome_step):
            genome[i+0] = max(0, genome[i+0])
            genome[i+1] = max(0, genome[i+1])
            genome[i+2] = max(0, genome[i+2])
            genome[i+3] = max(0, genome[i+3])
            genome[i+4] = max(0, genome[i+4])
            genome[i+5] = max(0, genome[i+5])

            if genome[i] > genome[i + 1]:  # координаты по X
                if fix:
                    genome[i], genome[i + 1] = genome[i + 1], genome[i]
                else:
                    return []
            if genome[i + 2] > genome[i + 3]:  # координаты по Y
                if fix:
                    genome[i + 2], genome[i + 3] = genome[i + 3], genome[i + 2]
                else:
                    return []

            if genome[i + 4] > genome[i + 5]:  # начало и конец диапазона распределения
                if fix:
                    genome[i + 4], genome[i + 5] = genome[i + 5], genome[i + 4]
                else:
                    return []
            if genome[i + 6] > genome[i + 7]:  # начало и конец диапазона мутаций
                if fix:
                    genome[i + 6], genome[i + 7] = genome[i + 7], genome[i + 6]
                else:
                    return []
    return genomes


def init_population_genomes(population, genome_transcription_type_dictionary,
                            start_chromosome=0, chromosome_step=6, max_volume=32):
    genomes = list()
    for _ in range(population):
        genomes.append(
            [random.randint(-max_volume, max_volume) for _ in range(start_chromosome + chromosome_step * len(genome_transcription_type_dictionary))]
        )

    genomes = check_genome_correctness(genomes, True, start_chromosome=start_chromosome, chromosome_step=chromosome_step)

    return genomes


def genomes_descriptor(genomes: list, volume: int, start_chromosome=1, chromosome_step=8) -> dict:
    params = []
    for genome in genomes:
        param = []
        for i in range(start_chromosome, len(genome) - chromosome_step + 1, chromosome_step):
            param.append(
                {
                    "start_X": min(volume, genome[0 + i]),
                    "end_X": min(volume, genome[1 + i]),
                    "start_Y": min(volume, genome[2 + i]),
                    "end_Y": min(volume, genome[3 + i]),
                    "start_value": genome[4 + i],
                    "end_value": genome[5 + i]
                }
            )
        params.append(param)
    return params


def get_crossingover(genome_1: list, genome_2: list, mutation_chance: float, min_genome_length=8) -> list:
    # Validate genome length before accessing index 3
    if len(genome_1) <= 1 or len(genome_2) <= 1:
        return [[], []]

    genome_1_left = genome_1[:genome_1[0]]
    genome_1_right = genome_1[genome_1[0]:]

    genome_2_left = genome_2[:genome_2[0]]
    genome_2_right = genome_2[genome_2[0]:]

    genome_1_left.extend(genome_2_right)
    genome_2_left.extend(genome_1_right)

    mutation_1 = torch.randint(
        low=genome_1_left[2],
        high=genome_1_left[1] + genome_1_left[2] + 1,
        size=(len(genome_1_left), )
    ) * (torch.rand(size=(len(genome_1_left), )) < mutation_chance)

    mutation_2 = torch.randint(
        low=genome_2_left[2],
        high=genome_2_left[1] + genome_2_left[2] + 1,
        size=(len(genome_2_left), )
    ) * (torch.rand(size=(len(genome_2_left), )) < mutation_chance)

    genome_1_left = torch.tensor(data=genome_1_left) + mutation_1
    genome_2_left = torch.tensor(data=genome_2_left) + mutation_2


    if len(genome_1_left) < min_genome_length or len(genome_2_left) < min_genome_length:  # Минимальная жизнеспособность
        return [[], []]

    return [genome_1_left.tolist(), genome_2_left.tolist()]


def main():
    genome_transcription_type_dictionary = [
        "distribution_weight_values",
    ]
    genome_transcription_type_dictionary = {item: i for i, item in enumerate(genome_transcription_type_dictionary)}

    args = get_args()
    # Get chromosome order like: [start_x, end_x, start_y, end_y, value, down_mutation_chance, up_mutation_chance]; start value in genomes is cross over ratio
    genomes = init_population_genomes(args.batch, genome_transcription_type_dictionary, start_chromosome=1,
                                      chromosome_step=8, max_volume=args.volume)
    for genome in genomes:
        genome[0] = random.randint(0, len(genome))
    params = genomes_descriptor(genomes, args.volume, start_chromosome=1, chromosome_step=8)

    print(genomes)
    for i in range(10):
        genomes = get_crossingover(genomes[0], genomes[1], mutation_chance=0.9)
        print(genomes)

    for param in params:
        print(param)
        model = SimpleESN(volume=args.volume, parameters=param, device=args.device, dtype=args.dtype)
        run_cycle(model)


if __name__ == "__main__":
    main()
