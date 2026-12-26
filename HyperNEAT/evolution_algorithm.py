from settings import *
from map_generator import *
from neural_networks import *

import torch
from matplotlib import pyplot as plt
import random
from tqdm import tqdm
import json


def check_genome_correctness(genome: list, genome_transcription_type_dictionary: dict, fix: bool = False) -> list:
    """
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
    """
    if genome == []:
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
        if genome[i] not in list(genome_transcription_type_dictionary.values()):
            if fix:
                genome[i] = random.randint(1, len(genome_transcription_type_dictionary) + 1)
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


def init_population_genomes(population, genome_transcription_type_dictionary=genome_transcription_type_dictionary,
                            start_chromosome=4, chromosome_step=7):
    genomes = list()
    for _ in range(population):
        genomes.append(
            [random.randint(0, len(genome_transcription_type_dictionary)) for _ in range(start_chromosome + chromosome_step * len(genome_transcription_type_dictionary))]
        )

    for i, pop in enumerate(genomes):
        genomes[i] = check_genome_correctness(pop, genome_transcription_type_dictionary, True)

    return genomes


def init_start_position():
    genomes = init_population_genomes(START_POPULATION)

    goners = {
        id: Goner(
            genome=genome,
            health=100,
            damage=1,
            consume=0.5,
            start_energy=5,
            energy_per_attack=1,
            energy_per_get_genome=ENERGY_PER_GET_GENOME,
            energy_per_shift=ENERGY_PER_SHIFT,
            energy_per_step=ENERGY_PER_STEP,
            start_coords={
                "id": id,
                "x": random.randint(0, MAP_SIZE-1),
                "y": random.randint(0, MAP_SIZE-1)
            },
            genome_transcription_type_dictionary=genome_transcription_type_dictionary,
            minimum_number_of_parameters=len(input_feature) + len(output_feature) + (2 * VIEW_WIDHT - 3) ** 2 * 3
        ) for id, genome in enumerate(genomes)
    }
    id = len(genomes)

    map = Map(
        map_legend=map_legend,
        map_size=MAP_SIZE,
        collapse_time=COLLAPSE_TIME,
        population_coords=[goners[item].stat()["coords"] for item in goners],
        chanse_generate_passage=CHANCE_GENERATE_PASSAGE,
        chanse_generate_safe_place=CHANCE_GENERATE_SAFE_PLACE,
        chanse_generate_nutrition=CHANCE_GENERATE_NUTRITION
    )
    map.collapse(chanse_reorganization_passage=CHANSE_OF_REORGANIZATION_PASSAGE)

    return goners, id, map


def get_crossingover(id_1: int, id_2: int, population: dict, mutation_chanse: float) -> list:
    # print(id_1, id_2)
    if id_1 == id_2:
        return [[], []]

    pop_1 = None
    pop_2 = None

    for id in population:
        item = population[id]
        if item.stat()["coords"]["id"] == id_1:
            pop_1 = item
        elif item.stat()["coords"]["id"] == id_2:
            pop_2 = item

    # Check if both individuals were found
    if pop_1 is None or pop_2 is None:
        return [[], []]

    genome_1 = pop_1.get_genome()
    genome_2 = pop_2.get_genome()

    # Validate genome length before accessing index 3
    if len(genome_1) <= 3 or len(genome_2) <= 3:
        return [[], []]

    genome_1_left = genome_1[:genome_1[3]]
    genome_1_right = genome_1[genome_1[3]:]

    genome_2_left = genome_2[:genome_2[3]]
    genome_2_right = genome_2[genome_2[3]:]

    genome_1_left.extend(genome_2_right)
    genome_2_left.extend(genome_1_right)

    if len(genome_1_left) < 4 or len(genome_2_left) < 4:
        return [[], []]

    # Validate that indices are valid
    if len(genome_1_left) <= 2 or len(genome_2_left) <= 2:
        return [[], []]

    if genome_1_left[2] > genome_1_left[1] + genome_1_left[2]:
        return [[], []]
    if genome_2_left[2] > genome_2_left[1] + genome_2_left[2]:
        return [[], []]

    # Make sure we have valid ranges for torch.randint
    if genome_1_left[1] + genome_1_left[2] < genome_1_left[2]:
        return [[], []]
    if genome_2_left[1] + genome_2_left[2] < genome_2_left[2]:
        return [[], []]

    mutation_1 = torch.randint(
        low=genome_1_left[2],
        high=genome_1_left[1] + genome_1_left[2] + 1,
        size=(len(genome_1_left), )
    ) * (torch.rand(size=(len(genome_1_left), )) < mutation_chanse)

    mutation_2 = torch.randint(
        low=genome_2_left[2],
        high=genome_2_left[1] + genome_2_left[2] + 1,
        size=(len(genome_2_left), )
    ) * (torch.rand(size=(len(genome_2_left), )) < mutation_chanse)

    genome_1_left = torch.tensor(data=genome_1_left) + mutation_1
    genome_2_left = torch.tensor(data=genome_2_left) + mutation_2

    return [genome_1_left.tolist(), genome_2_left.tolist()]

def get_reaction(map: Map, goner: Goner, output_feature: dict, revers_output_feature: dict):
    render_view = map.render_view_field(
        x=goner.stat()["coords"]["x"],
        y=goner.stat()["coords"]["y"],
        view_widht=VIEW_WIDHT
    )
    render_view = render_view.flatten()
    reaction = goner(render_view)

    reaction = reaction[:, -len(output_feature):]
    moving = torch.softmax(reaction[:, output_feature["move_north"]:output_feature["stand_still"] + 1],  dim=-1)
    moving = moving.argmax(dim=-1)
    moving = revers_output_feature[int(moving)][5:]
    target = reaction[:, output_feature["target"]]

    f_attack = reaction[:, output_feature["attack"]] > 0
    f_act = reaction[:, output_feature["act"]] > 0
    f_say = reaction[:, output_feature["say"]] > 0
    f_consume = reaction[:, output_feature["consume"]] > 0

    return moving, target, f_attack, f_act, f_say, f_consume


def check_act(f_act: bool, map: Map, goner: Goner, goners: dict, id: int, genome_transcription_type_dictionary: dict, input_feature: dict, output_feature: dict):
    new_goners = goners.copy()
    if f_act:
        id_2, ids = map.check_population_on_cell(
              x=goner.stat()["coords"]["x"],
              y=goner.stat()["coords"]["y"],
        )
        if goner.stat()["coords"]["id"] in ids:
            ids.remove(goner.stat()["coords"]["id"])
        if len(ids) > 1:
            id_2 = ids[random.randint(0, len(ids) - 1)]
        elif id_2 == 1:
            id_2 = ids

        if id_2 == []:
            return id, new_goners, map

        genomes = get_crossingover(
            id_1=goner.stat()["coords"]["id"],
            id_2=id_2,
            population=new_goners,
            mutation_chanse=MUTATION_CHANSE
        )
        genomes = [
            check_genome_correctness(genomes[0], genome_transcription_type_dictionary, True),
            check_genome_correctness(genomes[-1], genome_transcription_type_dictionary, True)
        ]

        if genomes == [[], []]:
            return id, new_goners, map

        for genome in genomes:
            if genome != []:
                new_goners[id] = Goner(
                    genome=genome,
                    health=100,
                    damage=1,
                    consume=0.5,
                    start_energy=ENERGY_PER_GET_GENOME * 2,
                    energy_per_attack=1,
                    energy_per_get_genome=ENERGY_PER_GET_GENOME,
                    energy_per_shift=ENERGY_PER_SHIFT,
                    energy_per_step=ENERGY_PER_STEP,
                    start_coords={
                        "id": id,
                        "x": goner.stat()["coords"]["x"],
                        "y": goner.stat()["coords"]["y"]
                    },
                    genome_transcription_type_dictionary=genome_transcription_type_dictionary,
                    minimum_number_of_parameters=len(input_feature) + len(output_feature) + (2 * VIEW_WIDHT - 3) ** 2 * 3
                )
                map.add_population(
                    {
                        "x": new_goners[id].stat()["coords"]["x"],
                        "y": new_goners[id].stat()["coords"]["y"],
                        "id": new_goners[id].stat()["coords"]["id"],
                    }
                )
                id += 1
    return id, new_goners, map


def delet_pop(map: Map, goner: Goner, goners: dict, id: int) -> dict:
    map.del_population(
        id=goner.stat()["coords"]["id"]
    )
    map.add_nutrition_on_map(
        x=goner.stat()["coords"]["x"],
        y=goner.stat()["coords"]["y"],
        value=goner.register_death_goner()
    )
    goners.pop(id)
    return goners


def check_energy(goners: dict, map: Map):
    goners_copy = goners.copy()
    deleted = 0
    for id in goners:
        goner = goners[id]
        if goner.stat()["energy"] <= 0:
            goners_copy = delet_pop(map, goner, goners_copy, id)
            deleted += 1
    return goners_copy, map


def save_agent(agent: Goner, id: int):
    """
    In this function will be realizing methods what save models. Models contain next parameters:
        - id;
        - model:
            - genome;
            - health;
            - damage;
            - consume;
            - energy;
            - coords;
            - energy_per_attack;
            - energy_per_get_genome;
            - energy_per_shift;
            - energy_per_step;
            - soul:     Here all are tensors, so... Save this with pytorch
                - weight;
                - epsilon_weight;
                - epsilon_weight_range;
                - decay_activity_dendrites;
                - amplitude_ltd;
                - amplitude_ltp;
                - ema_activity_dendrites;
                - apoptosis_threshold;
                - inhibitory_ratio;
                - neurogenesis_chance;
                - new_connection_strength;
                - x_inter_weight;
                - alpha;
                - beta;
                - m0;
                - m1;

    :param agent:
    :param id:
    :return:
    """
    agent_dir = ROOT_DIRECTORY_AGENTS + f"/agent_{id}"
    save_json_file = {
        "genome": agent.genome,
        "health": float(agent.health),
        "damage": float(agent.damage),
        "consume": float(agent.consume),
        "energy": float(agent.energy),
        "coords": agent.coords,
        "energy_per_attack": float(agent.energy_per_attack),
        "energy_per_get_genome": float(agent.energy_per_get_genome),
        "energy_per_shift": float(agent.energy_per_shift),
        "energy_per_step": float(agent.energy_per_step),

        "main_file_path": agent_dir + f"/agent.json",
        "support_tensor_files": {
            "weight": agent_dir + f"/weight.pt",
            "epsilon_weight": agent_dir + f"/epsilon_weight.pt",
            "epsilon_weight_range": agent_dir + f"/epsilon_weight_range.pt",
            "decay_activity_dendrites": agent_dir + f"/decay_activity_dendrites.pt",
            "amplitude_ltd": agent_dir + f"/amplitude_ltd.pt",
            "amplitude_ltp": agent_dir + f"/amplitude_ltp.pt",
            "ema_activity_dendrites": agent_dir + f"/ema_activity_dendrites.pt",
            "apoptosis_threshold": agent_dir + f"/apoptosis_threshold.pt",
            "inhibitory_ratio": agent_dir + f"/inhibitory_ratio.pt",
            "neurogenesis_chance": agent_dir + f"/neurogenesis_chance.pt",
            "new_connection_strength": agent_dir + f"/new_connection_strength.pt",
            "x_inter_weight": agent_dir + f"/x_inter_weight.pt",
            "alpha": agent_dir + f"/alpha.pt",
            "beta": agent_dir + f"/beta.pt",
            "m0": agent_dir + f"/m0.pt",
            "m1": agent_dir + f"/m1.pt",
        }
    }

    if not os.path.isdir(agent_dir):
        os.makedirs(agent_dir)

    with open(save_json_file["main_file_path"], 'w') as f:
        json.dump(save_json_file, fp=f, indent=4)

    torch.save(agent.soul.weight, f=save_json_file["support_tensor_files"]["weight"])
    torch.save(agent.soul.epsilon_weight, f=save_json_file["support_tensor_files"]["epsilon_weight"])
    torch.save(agent.soul.epsilon_weight_range, f=save_json_file["support_tensor_files"]["epsilon_weight_range"])
    torch.save(agent.soul.decay_activity_dendrites, f=save_json_file["support_tensor_files"]["decay_activity_dendrites"])
    torch.save(agent.soul.amplitude_ltd, f=save_json_file["support_tensor_files"]["amplitude_ltd"])
    torch.save(agent.soul.amplitude_ltp, f=save_json_file["support_tensor_files"]["amplitude_ltp"])
    torch.save(agent.soul.ema_activity_dendrites, f=save_json_file["support_tensor_files"]["ema_activity_dendrites"])
    torch.save(agent.soul.apoptosis_threshold, f=save_json_file["support_tensor_files"]["apoptosis_threshold"])
    torch.save(agent.soul.inhibitory_ratio, f=save_json_file["support_tensor_files"]["inhibitory_ratio"])
    torch.save(agent.soul.neurogenesis_chance, f=save_json_file["support_tensor_files"]["neurogenesis_chance"])
    torch.save(agent.soul.new_connection_strength, f=save_json_file["support_tensor_files"]["new_connection_strength"])
    torch.save(agent.soul.x_inter_weight, f=save_json_file["support_tensor_files"]["x_inter_weight"])
    torch.save(agent.soul.alpha, f=save_json_file["support_tensor_files"]["alpha"])
    torch.save(agent.soul.beta, f=save_json_file["support_tensor_files"]["beta"])
    torch.save(agent.soul.m0, f=save_json_file["support_tensor_files"]["m0"])
    torch.save(agent.soul.m1, f=save_json_file["support_tensor_files"]["m1"])


def evolution(goners: dict, map: Map, input_feature, output_feature, id, genome_transcription_type_dictionary, collapse_time=COLLAPSE_TIME):
    epoch = 1
    for age in tqdm(range(collapse_time), desc=f"Epoch: {epoch}"):
        new_goners = goners.copy()  # New dictionary for new goners

        for goner_id in goners:

            # Here will be being code for loading model's architecture

            goner = goners[goner_id]
            if goner.stat()["energy"] <= 0:
                continue

            moving, target, f_attack, f_act, f_say, f_consume = get_reaction(map, goner, output_feature, revers_output_feature)
            # print(f"moving: {moving}", f"target: {target}", f"f_attack: {f_attack}", f"f_act: {f_act}", f"f_say: {f_say}", f"f_consume: {f_consume}", "\n", sep="\n")
            goner.shift(
                map.shift(
                    x=goner.stat()["coords"]["x"],
                    y=goner.stat()["coords"]["y"],
                    direction=moving
                )
            )
            goner.exe_consume(
                volume=map.consume_nutrition_from_map(
                    x=goner.stat()["coords"]["x"],
                    y=goner.stat()["coords"]["y"],
                    value=goner.get_consume()
                )
            )
            id, new_goners, map = check_act(
                f_act=f_act,
                map=map,
                goner=goner,
                goners=new_goners,
                id=id,
                genome_transcription_type_dictionary=genome_transcription_type_dictionary,
                input_feature=input_feature,
                output_feature=output_feature
            )
        new_goners, map = check_energy(new_goners, map)
        for id in goners:
            save_agent(goners[id], id)
        goners = new_goners

        print(len(goners))
        if len(goners) == 0:
            print("All died")
            return None

    _, ids_for_delet = map.collapse(chanse_reorganization_passage=CHANSE_OF_REORGANIZATION_PASSAGE)
    for id_goner in ids_for_delet:
        if id_goner in goners.keys():
            goner = goners[id_goner]
            goners = delet_pop(map, goner, goners, id_goner)
    if len(goners) == 0:
        print("All died after collapse")
        return None
    epoch += 1
    return [goners[id].stat()["genome"] for id in goners]


if __name__ == "__main__":
    win_genome = None
    num_try = 0
    while win_genome is None:
        num_try += 1
        print("Try", num_try)

        goners, id, map = init_start_position()

        # Here will be being code for save model's architectures
        for id in goners:
            save_agent(goners[id], id)

        win_genome = evolution(
            goners=goners,
            map=map,
            input_feature=input_feature,
            output_feature=output_feature,
            id=id,
            genome_transcription_type_dictionary=genome_transcription_type_dictionary,
            collapse_time=COLLAPSE_TIME
        )