import torch
import os

DEVICE = "cpu"
dtype = torch.float32
ROOT_DIRECTORY_AGENTS = "agents"

# Settings for map
START_POPULATION = 16
genome_transcription_type_dictionary = [
    "distribution_epsilon_weight",
    "distribution_epsilon_weight_range",
    "distribution_decay_activity_dendrites",
    "distribution_amplitude_ltd",
    "distribution_amplitude_ltp",
    "distribution_apoptosis_threshold",
    "distribution_inhibitory_ratio",
    "distribution_neurogenesis_chance",
    "distribution_new_connection_strength",
    "distribution_alpha",
    "distribution_beta",
    "distribution_m0",
    "distribution_m1",
]
genome_transcription_type_dictionary = {item: i for i, item in enumerate(genome_transcription_type_dictionary)}

MAP_SIZE = 16
CHANCE_GENERATE_PASSAGE = 0.5
CHANCE_GENERATE_SAFE_PLACE = 0.1
CHANCE_GENERATE_NUTRITION = 0.01

NUMBER_OF_COLLAPSE = 32
COLLAPSE_TIME=100
CHANSE_OF_REORGANIZATION_PASSAGE = 0.1

VIEW_WIDHT = 5
ENERGY_PER_SHIFT = 0.5
ENERGY_PER_GET_GENOME = 1.5
ENERGY_PER_STEP = 1

map_legend = [
    "north",
    "east",
    "south",
    "west",
    "safe_place",
    "nutrition",
    "collaps_echo",
    "reference_point_1",
    "reference_point_2",
    "reference_point_3",
]
map_legend = {item: i for i, item in enumerate(map_legend)}

input_feature = [
    "intra_energy",
    "helth_point"
]
output_feature = [
    "move_north",
    "move_east",
    "move_south",
    "move_west",
    "stand_still",
    "target",
    "attack",
    "act",
    "say",
    "consume",
]
input_feature = {i: item for i, item in enumerate(input_feature)}
output_feature = {item: i for i, item in enumerate(output_feature)}
revers_output_feature = {i: item for i, item in enumerate(output_feature)}

MUTATION_CHANSE = 0.2

if not os.path.isdir(ROOT_DIRECTORY_AGENTS):
    os.makedirs(ROOT_DIRECTORY_AGENTS)