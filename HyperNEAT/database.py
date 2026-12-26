# Database

from settings import *
from neural_networks import *


dict_of_changes = {}
dummy = Goner(  # This agent is a dummy for downloadable models
          genome=[1, 1, 1, 1],
          health=HEALTH,
          damage=DAMAGE,
          consume=CONSUME,
          start_energy=ENERGY_PER_GET_GENOME * 2,
          energy_per_attack=ENERGY_PER_ATTACK,
          energy_per_get_genome=ENERGY_PER_GET_GENOME,
          energy_per_shift=ENERGY_PER_SHIFT,
          energy_per_step=ENERGY_PER_STEP,
          start_coords={
              "id": None,
              "x": None,
              "y": None
          },
          genome_transcription_type_dictionary=DICT_OF_TYPE_TRANSCRIPTION,
          minimum_number_of_parameters=len(INPUT_FEATURE) + len(OUTPUT_FEATURE) + (2 * VIEW_WIDHT - 3) ** 2 * 3
      )


def create_agent(id: int, genome: list, x: int, y: int) -> Goner:
    dict_of_changes[id] = {
        "type": "create_agent",
    }
    agent = Goner(  # This agent is a dummy for downloadable models
            genome=genome,
            health=HEALTH,
            damage=DAMAGE,
            consume=CONSUME,
            start_energy=ENERGY_PER_GET_GENOME * 2,
            energy_per_attack=ENERGY_PER_ATTACK,
            energy_per_get_genome=ENERGY_PER_GET_GENOME,
            energy_per_shift=ENERGY_PER_SHIFT,
            energy_per_step=ENERGY_PER_STEP,
            start_coords={
                "id": id,
                "x": x,
                "y": y
            },
            genome_transcription_type_dictionary=DICT_OF_TYPE_TRANSCRIPTION,
            minimum_number_of_parameters=len(INPUT_FEATURE) + len(OUTPUT_FEATURE) + (2 * VIEW_WIDHT - 3) ** 2 * 3
        )
    return agent


def delete_agent():
    pass


def next_id():
    pass


def load(fp: str, id: int):
    agent_dir = fp + f"/agent_{id}"

    with open(agent_dir + '/agent.json', 'r', encoding='utf-8') as f:
        load_json_file = json.load(f)

    dummy.genome = load_json_file["genome"]
    dummy.health = load_json_file["health"]
    dummy.damage = load_json_file["damage"]
    dummy.consume = load_json_file["consume"]
    dummy.energy = load_json_file["energy"]
    dummy.coords = load_json_file["coords"]
    dummy.energy_per_attack = load_json_file["energy_per_attack"]
    dummy.energy_per_get_genome = load_json_file["energy_per_get_genome"]
    dummy.energy_per_shift = load_json_file["energy_per_shift"]
    dummy.energy_per_step = load_json_file["energy_per_step"]

    for name in list(dummy.soul.__dict__.keys()):
        if (type(dummy.soul.__dict__[name]) == torch.Tensor) or (type(dummy.soul.__dict__[name]) == torch.dtype):
            try:
                setattr(dummy.soul, name, torch.load(f=load_json_file["stf"][name]))
            except:
                pass
        elif type(getattr(dummy.soul, name)) == torch._C.Generator:
            state = torch.load(f=load_json_file["stf"][name])
            dummy.soul.generator.set_state(state)

    return dummy


def save(fp: str, agent: Goner, id: int):
    """
    In this function will be realizing methods what save models. Models contain next parameters:

    :param agent:
    :param id:
    :return:
    """
    agent_dir = fp + f"/agent_{id}"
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
        "stf_file_path": agent_dir + f"/agent_stf.json",
        "stf": {f"{name}": agent_dir + f"/{name}.pt" for name in list(agent.soul.__dict__.keys())}
    }

    if not os.path.isdir(agent_dir):
        os.makedirs(agent_dir)

    with open(save_json_file["main_file_path"], 'w') as f:
        json.dump(save_json_file, fp=f, indent=4)

    stf_json = {}
    for name in list(agent.soul.__dict__.keys()):
        if (type(agent.soul.__dict__[name]) == torch.Tensor) or (type(agent.soul.__dict__[name]) == torch.dtype):
            torch.save(agent.soul.__dict__[name], f=save_json_file["stf"][name])
        elif type(getattr(agent.soul, name)) == torch._C.Generator:
            state = getattr(agent.soul, name).get_state()
            torch.save(state, f=save_json_file["stf"][name])
        else:
            stf_json[name] = agent.soul.__dict__[name]

    with open(save_json_file["stf_file_path"], 'w') as f:
        json.dump(stf_json, fp=f, indent=4)


def create_database(db_path: str) -> bool:
    if os.path.isdir(db_path):
        return True

    os.mkdir(db_path)
    return True


def clear_database(db_path: str) -> bool:
    if os.path.isdir(db_path):
        shutil.rmtree(db_path, ignore_errors=True)
        return True

    return False


def apply_changes():
    pass