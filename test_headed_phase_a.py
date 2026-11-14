import os
import sys

sys.path.insert(0, "/home/jason/projects/alife")
os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame
import numpy as np

from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment, EnvironmentBlueprint
from core.curriculum import Curriculum
import runners.headed as headed

def test_headed_phase_a():
    bp = OrganismBlueprint("species_org_v10.json")
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp)

    headed.blueprint = bp
    headed.env = env

    dash_surface = pygame.Surface((1000, 1000))

    # Step 10 iterations of the environment and render isometric view
    for step in range(10):
        env.step(fast_mode=False)
        headed.draw_network_isometric(
            dash_surface,
            env.neuron_health,
            env.activations,
            env.weights,
            env,
            bp
        )

    print("✅ Successfully stepped and rendered 10 frames of headed.py in isometric mode!")

    # Verify toggling cards:
    for key, card in [("VIS_L", 1), ("VIS_R", 2), ("COG_DG", 3)]:
        headed.ISO_SHOW_CARD_VIS_L = False
        headed.ISO_SHOW_CARD_VIS_R = False
        headed.ISO_SHOW_CARD_COG_DG = False
        headed.draw_network_isometric(
            dash_surface,
            env.neuron_health,
            env.activations,
            env.weights,
            env,
            bp
        )

    print("✅ Successfully rendered ghost slot states!")

    # Verify 2D fallback toggle
    headed.SHOW_ISOMETRIC = False
    headed.draw_network(
        dash_surface,
        env.neuron_health,
        env.activations,
        env.weights,
        50, 190, 25, 25
    )
    headed.draw_gap_junctions(dash_surface, env, bp, 50, 190, 25, 25)
    headed.draw_telemetry_pods(dash_surface, env, bp, 50, 190, 25, 25)
    print("✅ Successfully rendered 2D fallback mode!")


if __name__ == "__main__":
    test_headed_phase_a()
