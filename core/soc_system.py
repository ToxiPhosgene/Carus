"""
Don't brainwash me. Torch.float16 IS NEEDED here.

08.03.2026. The type of data does not affect the quality, but it does affect the speed.
"""
import os

from core.core_frame import *
import time
import torch
import nolds
from scipy import stats
from tqdm import tqdm
from matplotlib import pyplot as plt


@torch.no_grad()
def main():
    iteration = 60 * 5
    volume = 512

    oscillator = Neuromorphic_Oscillator_Network(
        volume=volume,
        device="cuda",
        dtype=torch.float16,
        dt=0.01,
        distribution_epsilon_weight=[
            {
                "start_X": 0,
                "end_X": volume,
                "start_Y": 0,
                "end_Y": volume,
                "start_value": 0.02,
                "end_value": 0.02
            }
        ],
        distribution_epsilon_weight_range=[
            {
                "start_X": 0,
                "end_X": volume,
                "start_Y": 0,
                "end_Y": volume,
                "start_value": 0.05,
                "end_value": 0.05
            }
        ],
        distribution_amplitude_ltd=[
            {
                "start_X": 0,
                "end_X": volume,
                "start_Y": 0,
                "end_Y": volume,
                "start_value": 0.9,
                "end_value": 0.9
            }
        ],
        distribution_amplitude_ltp=[
            {
                "start_X": 0,
                "end_X": volume,
                "start_Y": 0,
                "end_Y": volume,
                "start_value": 0.9,
                "end_value": 0.9
            }
        ],

        distribution_apoptosis_threshold=[
            {
                "start_X": 0,
                "end_X": volume,
                "start_Y": 0,
                "end_Y": volume,
                "start_value": 1e-2,
                "end_value": 1e-2
            }
        ],
        decay_memory=100

    )
    iteration = int(iteration / oscillator.dt)

    oscillator.burn_transient(transient=iteration * 4)

    signal_from_all_network = []
    signal_from_10_neurons = []
    weights = []
    information_flow = []
    for i in tqdm(range(iteration)):
        if True:
            x = torch.zeros(size=(1, oscillator.volume),
                                dtype=oscillator.dtype, device=oscillator.device)
            noise = (torch.ones(size=(1, oscillator.volume),
                                dtype=oscillator.dtype, device=oscillator.device) * 20) * 0.1
            x[:, :noise.size(1)] += noise

            # x = torch.zeros(size=oscillator.alpha.size(), dtype=oscillator.alpha.dtype, device=oscillator.device)
        else:
            x = torch.zeros(size=oscillator.alpha.size(), dtype=oscillator.alpha.dtype, device=oscillator.device)

        x = oscillator(x)
        signal_from_all_network.append(
            x.mean().clone().detach().cpu()
        )
        signal_from_10_neurons.append(
            x[:, -10:].mean().clone().detach().cpu()
        )
        weights.append(
            oscillator.weight.clone().detach().cpu().unsqueeze(dim=0)
        )
        information_flow.append(
            oscillator.homeostasis_ratio.mean().clone().detach().cpu()
        )

    signal_from_all_network = torch.tensor(
        data=signal_from_all_network,
        dtype=torch.float32,
        device="cpu"
    )
    signal_from_10_neurons = torch.tensor(
        data=signal_from_10_neurons,
        dtype=torch.float32,
        device="cpu"
    )
    weights = torch.concatenate(
        weights, dim=0
    ).unsqueeze(dim=-1)
    information_flow = torch.tensor(
        data=information_flow,
        dtype=torch.float32,
        device="cpu"
    )
    print("\n" + "=" * 20 + "Для x" + "=" * 20)
    print("Для всей сети")
    print(signal_from_all_network)

    print("Для нескольких 10 нейронов")
    print(signal_from_10_neurons)


    print("\n" + "=" * 20 + "Для ВЕСОВ" + "=" * 20)
    print(weights.size())


    print("\n" + "=" * 20 + "Для INFORMATION_FLOW" + "=" * 20)
    print(information_flow)

    plt.plot(
        torch.arange(1, iteration * oscillator.dt + 1, oscillator.dt),
        signal_from_all_network
    )
    plt.plot(
        torch.arange(1, iteration * oscillator.dt + 1, oscillator.dt),
        signal_from_10_neurons
    )
    plt.grid()
    plt.legend(["signal_from_all_network", "signal_from_10_neurons"])
    plt.show()

    # plt.plot(
    #     torch.arange(1, iteration * oscillator.dt + 1, oscillator.dt),
    #     weights
    # )
    # plt.grid()
    # plt.title("weights")
    # plt.show()

    plt.plot(
        torch.arange(1, iteration * oscillator.dt + 1, oscillator.dt),
        information_flow
    )
    plt.grid()
    plt.title("information_flow")
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(17)
    main()
