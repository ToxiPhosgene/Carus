from settings import *

import torch
from typing import Literal
import math


class Map:
    """
    This class create a map for evolution algorithms
    """
    def __init__(
        self,
        map_legend: dict,  # Dictionary of layers that placed in cell
        map_size: int,  # Count of cells
        collapse_time: int,  # Time before changing passage on the map
        population_coords: list,  # Coords for some acts that requiring another agent
        chanse_generate_passage: float,  # Chance create the passage between two cells
        chanse_generate_safe_place: float,  # Chance create the shelter on cell
        chanse_generate_nutrition: float  # CHace create the nutrition point on cell
    ):
        self.map_legend = map_legend
        self.map = None  # Directly the map
        self.map_size = map_size
        self.collapse_time = collapse_time
        self.population_coords = population_coords

        self.__init_map(map_size, chanse_generate_passage, chanse_generate_safe_place, chanse_generate_nutrition)

    def __init_map(
        self,
        map_size: int,
        chanse_generate_passage: float,
        chanse_generate_safe_place: float,
        chanse_generate_nutrition: float
    ):
        """
        This method create functional map.

        Argument:
            map_size: int - Count of cells on one side
            chanse_generate_passage: float - Chance create passage between two cells
            chanse_generate_safe_place: float - Chance create shellter on cell
            chanse_generate_nutrition: float - Chance create nutrition point on cell

        Return:
            None
        """
        self.map = torch.rand(size=(len(map_legend), map_size, map_size), dtype=dtype, device=DEVICE)  # Create random distribution. We will change this distribution to create working functional map

        # Create passage (Create landscape)
        self.map[map_legend["north"]:map_legend["west"] + 1, :, :] = self.map[map_legend["north"]:map_legend["west"] + 1, :, :] <= chanse_generate_passage
        # Place safe place (shellter) on map
        self.map[map_legend["safe_place"], :, :] = self.map[map_legend["safe_place"], :, :] <= chanse_generate_safe_place
        # Place nutrition point on map
        self.map[map_legend["nutrition"], :, :] = self.map[map_legend["nutrition"], :, :] <= chanse_generate_nutrition

        self.map = self.map.to(dtype=dtype)

        # Coping nutrition map for using this future into collapse method
        self.food_map = self.map[map_legend["nutrition"], :, :] != 0
        self.map[map_legend["nutrition"], :, :] = 0.0  # Set to zero for nutrition on current map, because nutrtion have acumulation nature

        self.map[map_legend["collaps_echo"], :, :] = 0.0  # Set to zero points before collapse

        # Cut passage around map
        self.map[map_legend["north"], 0, :] = 0
        self.map[map_legend["east"], :, -1] = 0
        self.map[map_legend["south"], -1, :] = 0
        self.map[map_legend["west"], :, 0] = 0

    def collapse(
        self,
        chanse_reorganization_passage: float
    ):
        """
        This method destruction some passages on map and create somewhere new.

        Argument:
            chanse_reorganization_passage: int - Chance of switching the possibility of passage between two cells

        Return:
            map: torch.Tensor - reorganization map
        """
        ids = self.check_outside()

        random_reorganization = torch.rand(size=((5, *self.map.size()[1:])))  # Create distribution what will change the map
        random_reorganization_passage = (random_reorganization[0:4] < chanse_reorganization_passage).to(dtype=dtype)

        # Change the map
        self.map[self.map_legend['north']:self.map_legend['west'] + 1, :, :] = (self.map[self.map_legend['north']:self.map_legend['west'] + 1, :, :] - random_reorganization_passage).abs()
        # Cut passage around map
        self.map[self.map_legend["north"], 0, :] = 0
        self.map[self.map_legend["east"], :, -1] = 0
        self.map[self.map_legend["south"], -1, :] = 0
        self.map[self.map_legend["west"], :, 0] = 0

        self.map[self.map_legend['nutrition'], :, :] += self.food_map * random_reorganization[-1, :, :]  # Add new portion to nutrition on the map
        self.map[self.map_legend['nutrition'], :, :] = torch.tanh(self.map[self.map_legend['nutrition'], :, :])

        self.map[self.map_legend['collaps_echo'], :, :] = 0.0  # Reset counter before collapse
        return self.map, ids

    def add_population(self, coords: dict):
        self.population_coords.append(coords)
        return 0

    def del_population(self, id):
        for item in self.population_coords:
            if item["id"] == id:
                del item
                return 0
        return -1

    def shift(self, x: int, y: int, direction: Literal["north", "east", "south", "west"]) -> dict:
        succesful = False
        if direction == "north" and self.map[map_legend["north"], y, x] == 1:
            y -= 1
            succesful = True
        elif direction == "east" and self.map[map_legend["east"], y, x] == 1:
            x += 1
            succesful = True
        elif direction == "south" and self.map[map_legend["south"], y, x] == 1:
            y += 1
            succesful = True
        elif direction == "west" and self.map[map_legend["west"], y, x] == 1:
            x -= 1
            succesful = True

        return {"x": x, "y": y, "succesful": succesful}

    def consume_nutrition_from_map(self, x: int, y: int, value: float) -> float:
        if self.map[map_legend["nutrition"], y, x] >= value:
            give_nutrition = value
            self.map[map_legend["nutrition"], y, x] -= value
        elif self.map[map_legend["nutrition"], y, x] < value:
            give_nutrition = self.map[map_legend["nutrition"], y, x]
            self.map[map_legend["nutrition"], y, x] = 0.0

        return give_nutrition

    def check_population_on_cell(self, x: int, y: int):
        number_pop = 0
        id_pop = []
        for item in self.population_coords:
            if x == item["x"] and y == item["y"]:
                number_pop += 1
                id_pop.append(item["id"])
        return [number_pop, id_pop]

    def check_outside(self) -> list:
        ids = []
        shelter_coords = self.map[self.map_legend["safe_place"]]
        shelter_coords = torch.nonzero(shelter_coords).tolist()
        for item in self.population_coords:
            if [item["y"], item["x"]] in shelter_coords:
                ids.append(item["id"])
        return ids

    def add_nutrition_on_map(self, x, y, value) -> int:
        self.map[self.map_legend['nutrition'], y, x] = value
        return 0

    def render_view_field(self, x: int, y: int, view_widht=VIEW_WIDHT) -> torch.Tensor:
        __map = self.get_map()
        tmp_map = __map.detach()

        view_field = tmp_map[
            max(y * 3 + 3 - view_widht, 0) : y * 3 + view_widht,
            max(x * 3 + 3 - view_widht, 0): x * 3 + view_widht,
            :
        ]

        if (y * 3 + 3 - view_widht) < 0:
            view_field = torch.concatenate([
                torch.zeros(size=(max(-(y * 3 - view_widht + 3), 0), view_field.size(1), 3)),
                view_field,
            ], dim=0)

        if (x * 3 + 3 - view_widht) < 0:
            view_field = torch.concatenate([
                torch.zeros(size=(view_field.size(0), max(-(x * 3 - view_widht + 3), 0), 3)),
                view_field,
            ], dim=1)

        if (y * 3 + view_widht) > __map.size(0):
            view_field = torch.concatenate([
                view_field,
                torch.zeros(size=(max(y * 3 + view_widht - __map.size(0), 0), view_field.size()[1], 3)),
            ], dim=0)

        if (x * 3 + view_widht) > __map.size(1):
            view_field = torch.concatenate([
                view_field,
                torch.zeros(size=(view_field.size()[0], max(x * 3 + view_widht - __map.size(1), 0), 3)),
            ], dim=1)

        self.map[map_legend["collaps_echo"], :, :] += 1
        return view_field

    def get_map(self) -> torch.Tensor:
        map_visual = torch.zeros(size=(self.map_size * 3 + 1, self.map_size * 3 + 1, 3))

        for y, _ in enumerate(self.map[self.map_legend["north"]]):
            for x, _ in enumerate(self.map[self.map_legend["north"], y]):
                map_visual[y*3 + 1, x*3 + 1] = 0.5
                map_visual[y*3, x*3, 0] = self.map[self.map_legend["reference_point_1"], x, y] * 0.5
                map_visual[y*3, x*3 + 2, 0:3:2] = self.map[self.map_legend["reference_point_2"], x, y] * 0.5
                map_visual[y*3 + 2, x*3 + 2, 2] = self.map[self.map_legend["reference_point_3"], x, y] * 0.5

                if self.map[self.map_legend["north"], y, x] == 1:
                    map_visual[y*3, x*3 + 1] = 0.35
                if self.map[self.map_legend["east"], y, x] == 1:
                    map_visual[y*3 + 1, x*3 + 2] = 0.35
                if self.map[self.map_legend["south"], y, x] == 1:
                    map_visual[y*3 + 2, x*3 + 1] = 0.35
                if self.map[self.map_legend["west"], y, x] == 1:
                    map_visual[y*3 + 1, x*3] = 0.35
                if self.map[self.map_legend["safe_place"], y, x] == 1:
                    map_visual[y*3 + 1, x*3 + 1, 0] = 0.0
                    map_visual[y*3 + 1, x*3 + 1, 1] = 0.75
                    map_visual[y*3 + 1, x*3 + 1, 2] = 0.0
                if self.map[self.map_legend["nutrition"], y, x] != 0:
                    map_visual[y*3 + 1, x*3 + 1, 0] = 0.
                    map_visual[y*3 + 1, x*3 + 1, 1] = 1.0 * self.map[self.map_legend["nutrition"], y, x]
                    map_visual[y*3 + 1, x*3 + 1, 2] = 1.0 * self.map[self.map_legend["nutrition"], y, x]

                map_visual[y*3 + 2, x*3, :] = rgb(self.map[self.map_legend["collaps_echo"], y, x], self.collapse_time)

            for item in self.population_coords:
                map_visual[item["y"] * 3 + 1, item["x"] * 3 + 1, 0] += 1 / len(self.population_coords)
                map_visual[item["y"] * 3 + 1, item["x"] * 3 + 1, 1] += 1 / len(self.population_coords)

        map_visual = map_visual[0:-1, 0:-1, :]
        return map_visual

def f(x, T):
    return (math.sin(2 * x / T * torch.pi) + 1) / 2

def rgb(x, T):
    return torch.clamp(torch.tensor([
        f(x - T / 2, T),
        f(x + T / 4, T),
        f(x, T)
    ]), 0)


if __name__ == "__main__":
    print(rgb(2, 2))
