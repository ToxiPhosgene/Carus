# Agent
"""
ToDo:
    - Carry out a refactoring;
"""
from settings import *
from core.core_frame import Neuromorphic_Oscillator_Network


class Descriptor:
    def __init__(self):
        self.distribution_epsilon_weight = []
        self.distribution_epsilon_weight_range = []
        self.distribution_decay_activity_dendrites = []
        self.distribution_amplitude_ltd = []
        self.distribution_amplitude_ltp = []
        self.distribution_apoptosis_threshold = []
        self.distribution_inhibitory_ratio = []
        self.distribution_neurogenesis_chance = []
        self.distribution_new_connection_strength = []
        self.distribution_alpha = []
        self.distribution_beta = []
        self.distribution_m0 = []
        self.distribution_m1 = []

    def genome_transcription(self, genome: list, genome_transcription_type_dictionary: dict):
        i = 4  # Номер текущего гена (i=0 - размер сети)

        length_genome = len(genome) - i

        # Decoding directly distribution
        for idx in range(i, length_genome + 1 - 7, 7):
            type_distribution = genome[idx]
            value_0 = genome[idx + 1]
            value_1 = genome[idx + 2]
            x_0 = genome[idx + 3]
            y_0 = genome[idx + 4]
            x_1 = genome[idx + 5]
            y_1 = genome[idx + 6]

            # print(x_0, x_1, y_0, y_1)

            # Пластичность
            if type_distribution == genome_transcription_type_dictionary["distribution_epsilon_weight"]:
                self.distribution_epsilon_weight.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_epsilon_weight_range"]:
                self.distribution_epsilon_weight_range.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_decay_activity_dendrites"]:
                self.distribution_decay_activity_dendrites.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_amplitude_ltd"]:
                self.distribution_amplitude_ltd.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_amplitude_ltp"]:
                self.distribution_amplitude_ltp.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )

            # Нейрогенез и апоптоз
            if type_distribution == genome_transcription_type_dictionary["distribution_apoptosis_threshold"]:
                self.distribution_apoptosis_threshold.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_inhibitory_ratio"]:
                self.distribution_inhibitory_ratio.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_neurogenesis_chance"]:
                self.distribution_neurogenesis_chance.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )
            if type_distribution == genome_transcription_type_dictionary["distribution_new_connection_strength"]:
                self.distribution_new_connection_strength.append(
                    {
                        "start_X": x_0,
                        "end_X": x_1,
                        "start_Y": y_0,
                        "end_Y": y_1,
                        "start_value": value_0,
                        "end_value": value_1
                    }
                )


class Soul(Neuromorphic_Oscillator_Network, Descriptor):
    def __init__(self, genome: list, genome_transcription_type_dictionary: dict, *args):
        super().__init__(volume=genome[0], *args)
        self.genome_transcription(
            genome=genome,
            genome_transcription_type_dictionary=genome_transcription_type_dictionary
        )


class Goner:
    def __init__(self, genome: list, health: float, damage: float, consume: float, start_energy:float, energy_per_attack:float, energy_per_get_genome:float,
                 energy_per_shift: float, start_coords: dict, genome_transcription_type_dictionary: dict, minimum_number_of_parameters: int, energy_per_step: int):
        self.genome = genome
        self.genome[0] += minimum_number_of_parameters
        self.soul = Soul(
            genome=self.genome,
            genome_transcription_type_dictionary=genome_transcription_type_dictionary
        )
        self.health = health
        self.damage = damage
        self.consume = consume
        self.energy = self.genome[0] * 3  # Maybe change this bullshit to normall calculate
        self.coords = start_coords

        self.energy_per_attack = energy_per_attack
        self.energy_per_get_genome = energy_per_get_genome
        self.energy_per_shift = len(self.genome)  # Maybe change this bullshit to normall calculate
        self.energy_per_step = self.genome[0] * 1.0  # Maybe change this bullshit to normall calculate
        # self.energy_per_step = len(self.genome)

    def __call__(self, x: torch.Tensor):
        x = torch.concatenate([
            x,
            torch.tensor([self.health], dtype=DTYPE),
            torch.tensor([self.energy], dtype=DTYPE)
        ])
        if self.genome[0] - x.size(-1) != 0:
            x = torch.concatenate([
                x,
                torch.zeros(size=(self.genome[0] - x.size(-1), ))
            ])
        x = x.unsqueeze(dim=0)
        x = self.soul(x)
        self.energy -= self.energy_per_step
        return x

    def register_damage(self, input_damage):
        if input_damage > self.health:
            self.health = 0
            return -1

        self.health -= input_damage
        return 0

    def attack(self):
        self.energy -= self.energy_per_attack
        return self.damage

    def get_genome(self):
        self.energy -= self.energy_per_get_genome
        return self.genome

    def shift(self, coord: dict):
        if coord["succesful"]:
            self.coords["x"] = coord["x"]
            self.coords["y"] = coord["y"]
            self.energy -= self.energy_per_shift
        return 0

    def consume(self, volume: float):
        self.energy += volume
        return 0

    def get_consume(self):
        return self.consume

    def stat(self):
        return {
            "health": self.health,
            "energy": self.energy,
            "damage": self.damage,
            "consume": self.consume,
            "coords": self.coords,
            "soul": self.soul,
            "genome": self.genome
        }

    def register_death_goner(self):
        energy = self.energy
        self.__del__()
        return energy

    def __del__(self):
        return 0


def check_genome_correctness(genome: list, dict_of_type_transcription: dict, fix: bool = False) -> list:
    '''
    0: n – число узлов в сети;
    1: m_0 - максимальное отклонение при мутации;
    2: m_1 - минимальное отклонение при мутации;
    3: m - отрезок для кроссинговера с конца;

    4: t_i – тип кластера;
    5: r_0_i – start number of distribution;
    6: r_1_i - end number of distribution;
    7:〖x_0〗_i – координаты по абсциссу начала кластера;
    8:〖y_0〗_i – координаты по ординате начала кластера;
    9:〖x_1〗_i – координаты по абсциссу конца кластера;
    10:〖y_1〗_i – координаты по ординате конца кластера.
    '''
    if not genome:
        return []

    if genome[0] == 0:  # n - чило узлов
        if fix:
            genome[0] = random.randint(1, 8)
        else:
            return []
    if genome[1] < genome[2]:
        if fix:
            genome[1], genome[2] = genome[2], genome[1]
        else:
            return []
    if genome[3] < 4:  # m - отрезок для кроссинговера с конца
        if fix:
            genome[3] = random.randint(4, len(genome))
        else:
            return []

    for i in range(4, len(genome) - 7, 7):
        if genome[i] not in list(dict_of_type_transcription.values()):
            if fix:
                genome[i] = random.randint(1, len(dict_of_type_transcription))
            else:
                return []
        if genome[i + 1] > genome[i + 2]:
            if fix:
                genome[i + 1], genome[i + 2] = genome[i + 2], genome[i + 1]
            else:
                return []

        if genome[i + 3] > genome[i + 5]:  # координаты по X
            if fix:
                genome[i + 3], genome[i + 5] = genome[i + 5], genome[i + 3]
            else:
                return []
        if genome[i + 4] > genome[i + 6]:  # координаты по Y
            if fix:
                genome[i + 4], genome[i + 6] = genome[i + 6], genome[i + 4]
            else:
                return []

    return genome