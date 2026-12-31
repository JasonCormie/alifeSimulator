import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
import numpy as np
import math
import argparse
import pickle
import time

from systems.state_manager import resolve_lineage_seed
from systems.simulator import WormEnvironment
from core.genetics import generate_dna
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.telemetry import TelemetryLogger
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_FOODS,
    MAX_BIRDS,
    EXT_OESTRUS_STAGE,
    EXT_OESTRUS_PHASE,
)
from systems.mmo_protocol import (
    OESTRUS_DIOESTRUS,
    OESTRUS_PROESTRUS,
    OESTRUS_OESTRUS,
    OESTRUS_METOESTRUS,
    OESTRUS_STAGE_NAMES,
    TWO_PI,
    compute_oestrous_stage,
)

CHAMPIONS_DIR = "champions"
DEBUG_FILE = "worm_debug_log.txt"
ENABLE_DEEP_LOGGING = False
# Toggle state for heatmap visualization:
# False = Full Brain Activation & Calcium Grid
# True  = Mini Stereoscopic Vision Retinotopic Calcium Map (2x 8x8 Grids)
SHOW_VISION_HEATMAP = False
SHOW_ISOMETRIC = True


def is_cx43_bridge_open(env, blueprint, d1, d2):
    """Returns True when the astrocytic Cx43 gap-junction bridge between d1 and d2 is conductive."""
    if env is None:
        return True
    if hasattr(env, 'stomach') and env.stomach[0] < (blueprint.max_stomach * 0.1):
        return False
    if hasattr(env, 'domain_calcium') and len(env.domain_calcium) > max(d1, d2):
        seiz_thresh = getattr(blueprint, 'seizure_threshold', 1.5)
        if env.domain_calcium[d1] > seiz_thresh or env.domain_calcium[d2] > seiz_thresh:
            return False
    if hasattr(env, 'cx43_state') and env.cx43_state is not None and env.cx43_state.shape[0] > max(d1, d2) and env.cx43_state.shape[1] >= 3:
        g1 = max(0.0, min(1.0, env.cx43_state[d1, 0] * (1.0 - 0.85 * env.cx43_state[d1, 1]) * (1.0 - 0.85 * env.cx43_state[d1, 2])))
        g2 = max(0.0, min(1.0, env.cx43_state[d2, 0] * (1.0 - 0.85 * env.cx43_state[d2, 1]) * (1.0 - 0.85 * env.cx43_state[d2, 2])))
        return bool(min(g1, g2) > 0.10)
    if hasattr(env, 'norepinephrine') and (env.norepinephrine[d1] > 0.5 or env.norepinephrine[d2] > 0.5):
        return False
    return True
ISO_ORBIT_ANGLE = 0
ISO_SHOW_CARD_VIS_L = True
ISO_SHOW_CARD_VIS_R = True
ISO_SHOW_CARD_COG_DG = True
ISO_SHOW_CARD_CB = True
ISO_SHOW_CARD_MIDLINE = True
ISO_SHOW_CARD_PFC_BG = True
ISO_GHOST_MOTHERBOARD = False
ISO_COLLAPSE_ALL = False
domain_colors = {}
lbl_font = None
font = None
screen = None
sim_surface = None
dash_surface = None
clock = None
args = None

# Chemical Telemetry Pod Configuration (DA, 5-HT, NE, ACh)
CHEM_COLORS = [(255, 50, 255), (255, 255, 50), (50, 255, 255), (50, 255, 50)]
CHEM_MAXES = [5.0, 5.0, 1.0, 1.0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuro-Glial Engine Visualizer")
    parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to visualize (0-6).")
    parser.add_argument('--species', type=str, default="species_org_v12.json", help="Path to species JSON blueprint.")
    parser.add_argument('--seed', type=int, default=None, help="Lineage seed for Tier 0 (default: inherit or random roll).")
    parser.add_argument('--three-panel', action='store_true', help="Start in Three-Panel Anatomical Display mode.")
    parser.add_argument('--shm-monitor', type=int, default=None, help="Organism ID to attach to as a zero-copy shared memory monitor.")
    args = parser.parse_args()
    TARGET_TIER = args.tier

    print("=========================================================")
    print("🔬 VISUALIZER BOOTED IN READ-ONLY FORENSIC DEBUG MODE")
    print("=========================================================")

    champion_file = os.path.join(CHAMPIONS_DIR, f"tier_{TARGET_TIER}_best.npz")
    state_file = os.path.join(CHAMPIONS_DIR, f"tier_{TARGET_TIER}_state.pkl")

    generation = 1
    if os.path.exists(state_file):
        with open(state_file, 'rb') as f:
            state_data = pickle.load(f)
            generation = state_data.get('generation', 0) if isinstance(state_data, dict) else state_data[0]

    LINEAGE_SEED = resolve_lineage_seed(TARGET_TIER, explicit_seed=args.seed, species_path=args.species)
    blueprint = OrganismBlueprint(json_path=args.species, seed=LINEAGE_SEED)
    curriculum = Curriculum(blueprint=blueprint, seed=LINEAGE_SEED, base_mutation_rate=0.1)

    try:
        active_tier = curriculum.get_tier(TARGET_TIER)
        phase_name = active_tier.name
        spawn_radius = active_tier.spawn_radius
        phase_color = (max(50, 255 - (TARGET_TIER * 40)), 200, min(255, 100 + (TARGET_TIER * 30))) 
        current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    except ValueError:
        phase_name = f"TIER {TARGET_TIER}: UNKNOWN"
        phase_color = (200, 200, 200)
        spawn_radius = None
        current_starting_yolk = 500.0

    if os.path.exists(champion_file):
        npz_data = np.load(champion_file)
        best_dna = npz_data['weights'] if 'weights' in npz_data else npz_data['dna']
        best_score = int(npz_data.get('time', 0))
    else:
        best_dna = generate_dna(blueprint, curriculum, TARGET_TIER, seed=LINEAGE_SEED)
        best_score = 0

    initial_dna = np.copy(best_dna)
    fast_mode = False

    env_blueprint = EnvironmentBlueprint(width=900.0, height=1000.0, num_foods=25, num_birds=active_tier.num_birds, max_life_frames=20000, bird_kill_distance=20)

    env = WormEnvironment(
        dna=initial_dna, 
        blueprint=blueprint,
        curriculum=curriculum,
        starting_yolk=current_starting_yolk,
        env_blueprint=env_blueprint, 
        curriculum_tier=TARGET_TIER
    )

    spawn_x = env.worm_x[0]
    spawn_y = getattr(env, 'worm_y', env_blueprint.height / 2)[0]
    max_distance_traveled = 0.0

    food_eaten_count = 0
    bird_attack_count = 0
    last_stomach = env.stomach[0]
    last_health = float(np.mean(env.neuron_health))

    # STREAMING_CHUNK:Defining dynamic astrocyte color palette... 
    raw_domains = blueprint.raw_json.get("astrocyte_domains", [])
    astrocyte_domains = list(raw_domains.values()) if isinstance(raw_domains, dict) else blueprint.astrocyte_domains
    num_domains = len(astrocyte_domains)

    for d in range(num_domains):
        domain_nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
        has_motor = any(node in blueprint.motor_nodes for node in domain_nodes)
        has_sensory = any(node in blueprint.sensory_and_cpg_nodes for node in domain_nodes)
        if has_motor:
            domain_colors[d] = (47, 47, 0)
        elif has_sensory:
            domain_colors[d] = (0, 47, 47)
        else:
            domain_colors[d] = (31, 31, 31)

    if ENABLE_DEEP_LOGGING:
        with open(DEBUG_FILE, "w") as f:
            f.write("=== WORM METABOLIC & SYNAPTIC DEBUG LOG ===\n")
            f.write(f"Tracking Generation {generation}...\n\n")

    # PyGame Setup
    pygame.init()
    screen = pygame.display.set_mode((int(env_blueprint.width * 2), int(env_blueprint.height)))
    sim_surface = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)))
    dash_surface = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)))
    pygame.display.set_caption("Neuro-Glial Worm: Complete Forensic Brain Architecture")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    lbl_font = pygame.font.SysFont(None, 20)



# STREAMING_CHUNK:Defining synapse drawing routines... 
def draw_directional_synapse(surface, color, start_pos, end_pos, thickness, offset_px=0.0):
    x1, y1 = float(start_pos[0]), float(start_pos[1])
    x2, y2 = float(end_pos[0]), float(end_pos[1])
    dx = x2 - x1
    dy = y2 - y1
    distance = math.hypot(dx, dy)
    if distance < 6.0:
        return
    if offset_px != 0.0:
        nx = -dy / distance
        ny = dx / distance
        x1 += nx * offset_px
        y1 += ny * offset_px
        x2 += nx * offset_px
        y2 += ny * offset_px
    angle = math.atan2(dy, dx)
    pullback = min(15.0, max(3.5, distance * 0.28))
    end_x = x2 - pullback * math.cos(angle)
    end_y = y2 - pullback * math.sin(angle)
    pygame.draw.line(surface, color, (int(x1), int(y1)), (int(end_x), int(end_y)), thickness)
    arrow_length = min(10.0, max(4.0, distance * 0.30))
    arrow_angle = math.pi / 6
    p1 = (end_x - arrow_length * math.cos(angle - arrow_angle), end_y - arrow_length * math.sin(angle - arrow_angle))
    p2 = (end_x - arrow_length * math.cos(angle + arrow_angle), end_y - arrow_length * math.sin(angle + arrow_angle))
    pygame.draw.polygon(surface, color, [(end_x, end_y), p1, p2])


def _get_synapse_color(blueprint, i, is_active, inter_card=False):
    """Returns sign- and class-aware synapse color (distinguishes inhibitory WM, Renshaw, and GM)."""
    is_wm = (blueprint.neuron_type[i] == 1)
    is_exc = (blueprint.node_signs[i] > 0)
    b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
    if inter_card:
        if is_exc:
            return (255, 215, 80) if is_active else (105, 92, 68)
        return (255, 85, 165) if is_active else (115, 40, 78)
    if b_type_i == 13:
        # Renshaw recurrent inhibitory interneuron (amber-orange)
        return (255, 145, 45) if is_active else (130, 65, 25)
    if is_wm:
        if is_exc:
            return (245, 250, 255) if is_active else (75, 85, 105)
        # Inhibitory white matter (V0d/dI6 CINs, GiA/GiV descending brakes, Purkinje)
        return (255, 75, 145) if is_active else (115, 35, 68)
    if is_exc:
        return (100, 255, 100) if is_active else (22, 82, 22)
    return (255, 95, 95) if is_active else (95, 28, 28)


def _get_renshaw_node_color(env, blueprint, i, activations):
    """Computes live Renshaw cell color reflecting 5-HT2A boost, LC-NE brake, and REM suppression."""
    d = int(blueprint.node_to_domain[i]) if hasattr(blueprint, 'node_to_domain') else (
        int(env.node_to_domain[i]) if (env is not None and hasattr(env, 'node_to_domain') and i < len(env.node_to_domain)) else -1
    )
    if env is not None and hasattr(env, 'vlpo_state') and len(env.vlpo_state) > 0 and env.vlpo_state[0] == 2:
        return (105, 80, 130)  # REM -85% suppressed
    if activations[i] > 0.5:
        return (255, 175, 40)  # Active Renshaw recurrent burst
    if env is not None and d >= 0:
        ne_d = float(env.norepinephrine[d]) if (hasattr(env, 'norepinephrine') and d < len(env.norepinephrine)) else 0.1
        ser_d = float(env.serotonin[d]) if (hasattr(env, 'serotonin') and d < len(env.serotonin)) else 0.2
        if ne_d > 0.65:
            return (135, 155, 175)  # LC/NE suppressed (sprint/escape disinhibition)
        if ser_d > 0.60:
            return (245, 185, 75)   # 5-HT2A enhanced stabilization
    return (225, 130, 45)  # Resting Renshaw interneuron

# STREAMING_CHUNK:Defining gap junction syncytium renderer... 
def draw_gap_junctions(surface, env, blueprint, margin_x, margin_y, spacing_x, spacing_y):
    if not hasattr(blueprint, 'syncytium_adjacency'):
        return

    pad = min(20, spacing_x // 3)
    grid_size = int(math.sqrt(blueprint.num_neurons))
    domain_rects = {}
    astrocyte_domains = blueprint.astrocyte_domains
    
    for d in range(blueprint.num_domains):
        nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
        if not nodes: 
            continue
        xs = [margin_x + (i // grid_size) * spacing_x for i in nodes]
        ys = [margin_y + (i % grid_size) * spacing_y for i in nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        w = (max_x - min_x) + (pad * 2)
        h = (max_y - min_y) + (pad * 2)
        domain_rects[d] = {"cx": cx, "cy": cy, "w": w, "h": h}

    adj_matrix = blueprint.syncytium_adjacency
    for d1 in range(blueprint.num_domains):
        for d2 in range(d1 + 1, blueprint.num_domains):
            if adj_matrix[d1, d2] == 1 and d1 in domain_rects and d2 in domain_rects:
                r1 = domain_rects[d1]
                r2 = domain_rects[d2]
                r1_left, r1_right = r1["cx"] - r1["w"]//2, r1["cx"] + r1["w"]//2
                r2_left, r2_right = r2["cx"] - r2["w"]//2, r2["cx"] + r2["w"]//2
                r1_top, r1_bot = r1["cy"] - r1["h"]//2, r1["cy"] + r1["h"]//2
                r2_top, r2_bot = r2["cy"] - r2["h"]//2, r2["cy"] + r2["h"]//2
                
                overlap_x_left = max(r1_left, r2_left)
                overlap_x_right = min(r1_right, r2_right)
                overlap_y_top = max(r1_top, r2_top)
                overlap_y_bot = min(r1_bot, r2_bot)
                
                if overlap_x_left <= overlap_x_right:
                    shared_x = (overlap_x_left + overlap_x_right) // 2
                    pts_2d = [(shared_x, r1["cy"]), (shared_x, r2["cy"])]
                elif overlap_y_top <= overlap_y_bot:
                    shared_y = (overlap_y_top + overlap_y_bot) // 2
                    pts_2d = [(r1["cx"], shared_y), (r2["cx"], shared_y)]
                else:
                    dx = abs(r1["cx"] - r2["cx"])
                    dy = abs(r1["cy"] - r2["cy"])
                    if dx > dy:
                        pts_2d = [(r1["cx"], r1["cy"]), (r2["cx"], r1["cy"]), (r2["cx"], r2["cy"])]
                    else:
                        pts_2d = [(r1["cx"], r1["cy"]), (r1["cx"], r2["cy"]), (r2["cx"], r2["cy"])]

                is_open = is_cx43_bridge_open(env, blueprint, d1, d2)
                
                if is_open:
                    if env.vlpo_state[0] > 0:
                        color = (100, 200, 255)
                        width = 15
                    else:
                        color = (150, 150, 160)
                        width = 10
                else:
                    color = (255, 50, 50)
                    width = 5
                    
                cap_r = max(width // 2, 2)
                if len(pts_2d) == 2:
                    pygame.draw.line(surface, color, pts_2d[0], pts_2d[1], width)
                    pygame.draw.circle(surface, color, pts_2d[0], cap_r)
                    pygame.draw.circle(surface, color, pts_2d[1], cap_r)
                else:
                    pygame.draw.lines(surface, color, False, pts_2d, width)
                    for p in pts_2d:
                        pygame.draw.circle(surface, color, p, cap_r)

# STREAMING_CHUNK:Defining chemical telemetry pod renderer... 
def draw_telemetry_pods(surface, env, blueprint, offset_x, offset_y, grid_spacing_x, grid_spacing_y):
    chem_colors = CHEM_COLORS
    chem_maxes = CHEM_MAXES
    grid_w = int(math.sqrt(blueprint.num_neurons))
    
    for d in range(blueprint.num_domains):
        start = blueprint.domain_offsets[d]
        end = blueprint.domain_offsets[d+1] if d + 1 < blueprint.num_domains else len(blueprint.flat_domains)
        domain_nodes = [blueprint.flat_domains[idx] for idx in range(start, end)]
        if not domain_nodes:
            continue
            
        cols = [n // grid_w for n in domain_nodes]
        rows = [n % grid_w for n in domain_nodes]
        avg_c = sum(cols) / len(cols)
        avg_r = sum(rows) / len(rows)
        
        bar_w = max(2, int(4 * (grid_spacing_x / 100)))
        max_h = max(6, int(12 * (grid_spacing_y / 65)))
        total_w = (4 * bar_w) + 3 
        
        pod_x = offset_x + (avg_c * grid_spacing_x) - (total_w / 2)
        pod_y = offset_y + (avg_r * grid_spacing_y) - (max_h / 2)
        
        levels = [env.dopamine[d], env.serotonin[d], env.norepinephrine[d], env.acetylcholine[d]]
        rect = pygame.Rect(pod_x - 2, pod_y - 2, total_w + 2, max_h + 2)
        pygame.draw.rect(surface, (0, 0, 0), rect, 1)
        for i, level in enumerate(levels):
            norm_lvl = level / chem_maxes[i]
            h = int(min(1.0, max(0.0, norm_lvl)) * max_h)
            if h > 0:
                b_rect = pygame.Rect(pod_x + (i * (bar_w + 1)), pod_y + (max_h - h), bar_w, h)
                pygame.draw.rect(surface, chem_colors[i], b_rect)

def draw_vision_heatmap(surface, activations, calcium, start_x, start_y):
    """
    Renders a mini stereoscopic vision calcium & activation map displaying the two
    8x8 retinotopic eyes side-by-side:
      - Left Eye:  64 nodes starting at index 0   (indices 0..63)
      - Right Eye: 64 nodes starting at index 256 (indices 256..319)
    Each node indicates instantaneous action potentials (inner fill) and intracellular
    calcium concentration (glowing cyan border).
    """
    global SHOW_VISION_HEATMAP

    cell_size = 10
    margin = 2
    grid_dim = 8
    eye_pixel_span = grid_dim * (cell_size + margin) - margin
    eye_gap = 18

    # Safe index bounds (gracefully handles both 1024-neuron and smaller species)
    left_start_idx = 0
    right_start_idx = 256 if len(activations) >= 320 else 0

    # Ensure font availability for HUD labels
    if pygame.font.get_init():
        hud_font = pygame.font.SysFont("monospace", 10, bold=True)
    else:
        hud_font = None

    total_w = (eye_pixel_span * 2) + eye_gap + 16
    total_h = eye_pixel_span + 36
    panel_rect = pygame.Rect(start_x - 8, start_y - 22, total_w, total_h)
    
    # Semi-transparent dark background card
    panel_surf = pygame.Surface((panel_rect.width, panel_rect.height), pygame.SRCALPHA)
    panel_surf.fill((14, 18, 26, 210))
    surface.blit(panel_surf, panel_rect.topleft)
    pygame.draw.rect(surface, (50, 65, 85), panel_rect, width=1, border_radius=4)

    # Header title
    if hud_font:
        title_surf = hud_font.render("STEREO RETINOTOPIC VISION [V]", True, (170, 215, 255))
        surface.blit(title_surf, (start_x - 2, start_y - 18))

        lbl_l = hud_font.render("L EYE (8x8)", True, (140, 230, 180))
        lbl_r = hud_font.render("R EYE (8x8)", True, (140, 230, 180))
        surface.blit(lbl_l, (start_x, start_y - 4))
        surface.blit(lbl_r, (start_x + eye_pixel_span + eye_gap, start_y - 4))

    eye_configs = [
        ("left", left_start_idx, start_x),
        ("right", right_start_idx, start_x + eye_pixel_span + eye_gap)
    ]

    grid_y_offset = start_y + 10

    for _, start_idx, origin_x in eye_configs:
        for row in range(grid_dim):
            for col in range(grid_dim):
                node_idx = start_idx + (row * grid_dim + col)
                
                # ---> REVERSED HORIZONTAL AXIS <---
                # Subtracting 'col' from (grid_dim - 1) flips the X-coordinate rendering
                visual_col = (grid_dim - 1) - col
                
                cell_x = origin_x + visual_col * (cell_size + margin)
                cell_y = grid_y_offset + row * (cell_size + margin)

                # 1. Action Potential Fill (Green Firing)
                if node_idx < len(activations) and activations[node_idx] > 0.5:
                    fill_color = (220, 255, 220)
                else:
                    fill_color = (18, 22, 28)
                pygame.draw.rect(surface, fill_color, (cell_x, cell_y, cell_size, cell_size))

                # 2. Calcium / Working Memory Concentration Border
                c_val = calcium[node_idx] if node_idx < len(calcium) else 0.0
                calc_intensity = min(1.0, max(0.0, c_val / 1.5))

                if calc_intensity > 0.05:
                    r = int(10 * calc_intensity)
                    g = int(220 * calc_intensity)
                    b = int(255 * calc_intensity)
                    border_color = (r, g, b)
                    pygame.draw.rect(surface, border_color, (cell_x, cell_y, cell_size, cell_size), width=max(1, cell_size // 4))
                else:
                    pygame.draw.rect(surface, (36, 44, 54), (cell_x, cell_y, cell_size, cell_size), width=1)

def draw_activation_heatmap(surface, activations, calcium, start_x, start_y):
    """
    Renders an activation & calcium heatmap.
    Toggles between:
      - Full Brain Neural Grid (sqrt(N) x sqrt(N))
      - Mini Stereoscopic Vision Retinotopic Map (2x 8x8 grids: Left & Right Eyes)
    """
    global SHOW_VISION_HEATMAP

    # Route to Stereoscopic Vision Map when toggled
    if SHOW_VISION_HEATMAP:
        draw_vision_heatmap(surface, activations, calcium, start_x, start_y)
        return

    node_size = max(8, min(16, 160 // int(math.sqrt(blueprint.num_neurons))))
    margin = max(1, node_size // 4)
    grid_width = int(math.sqrt(blueprint.num_neurons))

    # Optional mode label header
    if pygame.font.get_init():
        hud_font = pygame.font.SysFont("monospace", 10, bold=True)
        mode_surf = hud_font.render("FULL BRAIN Ca2+ [V]", True, (160, 185, 210))
        surface.blit(mode_surf, (start_x, start_y - 14))

    for i in range(len(activations)):
        col = i // grid_width
        row = i % grid_width
        
        x = start_x + col * (node_size + margin)
        y = start_y + row * (node_size + margin)
        
        # 1. THE FILL (Action Potentials)
        if activations[i] > 0.5:
            fill_color = (220, 255, 220) # Bright Firing Flash
        else:
            fill_color = (20, 20, 20)    # Silent
            
        pygame.draw.rect(surface, fill_color, (x, y, node_size, node_size))
        
        # 2. THE BORDER (Calcium / Working Memory)
        calc_intensity = min(1.0, calcium[i] / 1.5) 
        
        if calc_intensity > 0.05:
            r = 0
            g = int(calc_intensity * 255)
            b = int(calc_intensity * 255)
            border_color = (r, g, b)
            
            # Draw the glowing memory border
            pygame.draw.rect(surface, border_color, (x, y, node_size, node_size), width=max(1, node_size//8))
            
        # Draw a very faint default grid line if there is no calcium
        else:
            pygame.draw.rect(surface, (40, 40, 40), (x, y, node_size, node_size), width=1)

# STREAMING_CHUNK:Defining complete network diagram renderer... 
def draw_network(screen, neuron_health, activations, weights, margin_x, margin_y, spacing_x, spacing_y):
    grid_size = int(math.sqrt(blueprint.num_neurons))
    
    # 1. Astrocyte Domain Backdrops
    for d_idx, domain in enumerate(blueprint.astrocyte_domains):
        if not domain: 
            continue
        xs = [margin_x + (i // grid_size) * spacing_x for i in domain]
        ys = [margin_y + (i % grid_size) * spacing_y for i in domain]
        pad = min(20, spacing_x // 3)
        rect = pygame.Rect(min(xs) - pad, min(ys) - pad, max(xs) - min(xs) + pad * 2, max(ys) - min(ys) + pad * 2)
        
        gaba_level = env.ambient_gaba[d_idx]
        intensity = min(235, int((gaba_level / 2.0) * 235))
        domain_color = (20 + intensity // 2, 20, 20 + intensity)
        domain_col = domain_colors.get(d_idx, (31, 31, 31))
        pygame.draw.rect(screen, domain_col, rect, border_radius=12)
        pygame.draw.rect(screen, domain_color, rect, width=2, border_radius=12) 

    # 2. Synaptic Highways
    motor_set_2d = set(blueprint.motor_nodes)
    for i in range(blueprint.num_neurons): 
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        for j in range(blueprint.num_neurons): 
            weight = weights[i * blueprint.num_neurons + j]
            b_type_j = int(blueprint.node_biophysics_type[j]) if hasattr(blueprint, 'node_biophysics_type') else 0
            is_spinal_loop = (b_type_i == 13 or b_type_j == 13 or (blueprint.node_signs[i] < 0 and j in motor_set_2d))
            w_thresh = 0.12 if is_spinal_loop else 0.30
            if abs(weight) > w_thresh:
                c_i, r_i = i // grid_size, i % grid_size
                c_j, r_j = j // grid_size, j % grid_size
                x_i = margin_x + c_i * spacing_x
                y_i = margin_y + r_i * spacing_y
                x_j = margin_x + c_j * spacing_x
                y_j = margin_y + r_j * spacing_y
                
                thickness = max(1, min(8, int(abs(weight) * 3)))
                is_active = activations[i] > 0.5 
                color = _get_synapse_color(blueprint, i, is_active, inter_card=False)
                off_px = 3.0 if (b_type_i == 13 and j in motor_set_2d) else (-3.0 if (i in motor_set_2d and b_type_j == 13) else 0.0)
                draw_directional_synapse(screen, color, (x_i, y_i), (x_j, y_j), thickness, offset_px=off_px)      

    # 3. Neuron Nodes & Anatomical Badges
    idx_bla_set_2d = {n for n in (getattr(env.blueprint, 'idx_amygdala_bla', -1), getattr(env.blueprint, 'idx_amygdala_bla_r', -1)) if n >= 0}
    idx_cea_set_2d = {n for n in (getattr(env.blueprint, 'idx_amygdala_cea', -1), getattr(env.blueprint, 'idx_amygdala_cea_r', -1)) if n >= 0}
    idx_lhb_lat_set_2d = {n for n in (getattr(env.blueprint, 'idx_lhb_lateral', -1), getattr(env.blueprint, 'idx_lhb_lateral_r', -1)) if n >= 0}
    idx_lhb_med_set_2d = {n for n in (getattr(env.blueprint, 'idx_lhb_medial', -1), getattr(env.blueprint, 'idx_lhb_medial_r', -1)) if n >= 0}
    for i in range(blueprint.num_neurons):
        c, r = i // grid_size, i % grid_size
        x = margin_x + c * spacing_x
        y = margin_y + r * spacing_y
        intensity = max(0, min(255, int(neuron_health[i] * 255)))
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        
        if i in blueprint.sensory_and_cpg_nodes: 
            base_color = (100, 100, intensity)
        elif i in blueprint.motor_nodes: 
            base_color = (intensity, 128, 128)
        elif b_type_i == 13:
            base_color = _get_renshaw_node_color(env, blueprint, i, activations)
        else: 
            base_color = (150, intensity, 150)
            
        tactile_nodes = getattr(env.blueprint, 'tactile_sensor_nodes', np.array([getattr(env.blueprint, 'idx_touch_l', -1), getattr(env.blueprint, 'idx_touch_r', -1)]))
        if i in tactile_nodes and env.inputs[i] > 0.1: 
            base_color = (200, 200, 255) 
        elif hasattr(env.blueprint, 'idx_pain_l') and i in [env.blueprint.idx_pain_l, getattr(env.blueprint, 'idx_pain_r', -1), getattr(env.blueprint, 'idx_stomach_cramp', -1), getattr(env.blueprint, 'idx_pain_int', -1)] and env.inputs[i] > 0.1: 
            base_color = (255, 50, 50)   
        elif i in idx_bla_set_2d and env.activations[i] > env.physio_dna[10]: 
            base_color = (255, 100, 100) 
        elif i in idx_cea_set_2d and env.activations[i] > env.physio_dna[10]: 
            base_color = (255, 100, 100) 
        elif i in idx_lhb_lat_set_2d or i in idx_lhb_med_set_2d:
            h_t_idx = 4 if i in idx_lhb_lat_set_2d else 5
            h_t_val = float(env.lhb_state[h_t_idx]) if hasattr(env, 'lhb_state') and len(env.lhb_state) > h_t_idx else 0.0
            if activations[i] > 0.5 or env.inputs[i] > 0.25:
                base_color = (255, 65, 185)   # Anti-Reward Bursting (Crimson-Magenta)
            elif env.inputs[i] < -0.1 or h_t_val > 0.45:
                base_color = (135, 95, 255)   # Hyperpolarized / CaV3.1 T-Type Primed (Rebound Violet-Blue)
            else:
                base_color = (195, 115, 210)  # Resting LHb (Rose-Violet)

        node_rad = max(3, min(8, spacing_x // 6))
        pygame.draw.circle(screen, base_color, (x, y), node_rad)
        if activations[i] > 0.5 or env.inputs[i] > 0.5:
            pygame.draw.circle(screen, (255, 255, 255), (x, y), max(1, node_rad // 2))
        if hasattr(env, 'ecb_2ag') and env.ecb_2ag[i] > 0.15:
            pygame.draw.circle(screen, (255, 210, 50), (x, y), node_rad + 3, width=1)

        labels_dict = blueprint.get_node_labels()
        if i in labels_dict:
            lbl_text = labels_dict[i]
            color = (200, 200, 200) 
            if "smell_food" in lbl_text: color = (150, 255, 150)       
            elif "smell_bird" in lbl_text: color = (255, 100, 100)     
            elif "touch" in lbl_text: color = (200, 200, 255)      
            elif "pain" in lbl_text or "cramp" in lbl_text: color = (255, 50, 50)  
            elif "out" in lbl_text: color = (255, 255, 255)        
            elif "amyg" in lbl_text: color = (255, 120, 120)       
            elif "lhb" in lbl_text: color = (255, 140, 220)
            elif lbl_text in ["hunger", "sated", "cpg"]: color = (255, 200, 100) 

            y_offset = 20 if "out" in lbl_text else -30
            active_font = lbl_font if lbl_font is not None else get_cached_font(12)
            lbl_surface = active_font.render(lbl_text, True, color)
            screen.blit(lbl_surface, (x - lbl_surface.get_width() // 2, y + y_offset))

def draw_network_isometric(surface, neuron_health, activations, weights, env, blueprint):
    """
    Renders 2.5D Isometric Brain Architecture with:
    - 3D-on-2D projection of Motherboard and Vertical Daughterboards
    - Hotkey toggling of individual cards ([1] VIS_L, [2] VIS_R, [3] COG_DG, [0] Motherboard Only)
    - 90-degree Camera Orbit ([Q] and [E])
    - Real-time 16-pin Ghost Slot connector strips when cards are removed
    - Synaptic Highways, Neuron Spikes, Calcium halos, and Astrocyte Domain slabs
    """
    global ISO_ORBIT_ANGLE, ISO_SHOW_CARD_VIS_L, ISO_SHOW_CARD_VIS_R, ISO_SHOW_CARD_COG_DG, ISO_SHOW_CARD_CB, ISO_SHOW_CARD_MIDLINE, ISO_SHOW_CARD_PFC_BG, ISO_GHOST_MOTHERBOARD, ISO_COLLAPSE_ALL

    topo_2_5d = blueprint.raw_json.get("topology_2_5d", {}) if hasattr(blueprint, "raw_json") else {}
    mb_cfg = topo_2_5d.get("motherboard", {}) if topo_2_5d else {}
    mb_grid = mb_cfg.get("grid_size", [int(math.sqrt(blueprint.num_neurons)), int(math.sqrt(blueprint.num_neurons))])
    mb_w = int(mb_grid[0])
    mb_h = int(mb_grid[1])
    cx = (mb_w - 1) / 2.0
    cy = (mb_h - 1) / 2.0
    u_center = surface.get_width() // 2
    v_base = 535 if (ISO_COLLAPSE_ALL and mb_w <= 16) else 690

    if mb_w <= 16:
        if ISO_COLLAPSE_ALL:
            scale_xy = 30.0
            scale_z = 15.0
            node_rad = 7
        else:
            scale_xy = 18.5
            scale_z = 12.0
            node_rad = 4
    else:
        scale_xy = 11.0
        scale_z = 12.0
        node_rad = 3

    font_mono = get_cached_font(10, bold=True, mono=True)
    lbl_font_iso = get_cached_font(11 if ISO_COLLAPSE_ALL else 9, bold=False, mono=True)

    def project_iso_point(x, y, z, card=""):
        if card in ("CARD_COG_DG", "HIPPOCAMPUS", "COG_DG", "CARD_COGNITIVE"):
            y_eff = y * 2.8
        else:
            y_eff = y
        x_c = x - cx
        y_c = y_eff - cy
        if ISO_ORBIT_ANGLE == 90:
            rx, ry = -y_c, x_c
        elif ISO_ORBIT_ANGLE == 180:
            rx, ry = -x_c, -y_c
        elif ISO_ORBIT_ANGLE == 270:
            rx, ry = y_c, -x_c
        else:
            rx, ry = x_c, y_c

        cos30 = 0.8660254
        sin30 = 0.5
        # Visually separate ventral CARD_MIDLINE (z < 0), vertical cards, and elevated dorsal CARD_PFC_BG
        # while leaving logical physics node_coords_3d untouched.
        if card == "CARD_PFC_BG":
            z_vis = 14.5 + (z - 1.0)
        elif z < 0.0:
            z_vis = z * 3.2
        else:
            z_vis = z
        u = u_center + (rx - ry) * cos30 * scale_xy
        v = v_base + (rx + ry) * sin30 * scale_xy - z_vis * scale_z
        depth = (rx + ry) + (0.05 * z_vis if z < 0.0 else (0.08 * z_vis if card == "CARD_PFC_BG" else 0.005 * z_vis))
        return int(u), int(v), depth

    def is_node_visible(node_idx):
        if ISO_COLLAPSE_ALL:
            card = blueprint.get_node_card(node_idx)
            return card == "MOTHERBOARD"
        card = blueprint.get_node_card(node_idx)
        if card in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL"):
            return ISO_SHOW_CARD_VIS_L
        elif card in ("CARD_VIS_R", "VIS_R"):
            return ISO_SHOW_CARD_VIS_R
        elif card in ("CARD_COG_DG", "HIPPOCAMPUS", "COG_DG", "CARD_COGNITIVE"):
            return ISO_SHOW_CARD_COG_DG
        elif card in ("CARD_CB", "CB", "CEREBELLAR", "CARD_CEREBELLAR"):
            return ISO_SHOW_CARD_CB
        elif card in ("CARD_MIDLINE", "MIDLINE", "CARD_VENTRAL"):
            return ISO_SHOW_CARD_MIDLINE
        elif card == "CARD_PFC_BG":
            return ISO_SHOW_CARD_PFC_BG
        return True

    # 1. Floor Diamond & Grid (rendered semi-translucent when ventral CARD_MIDLINE is visible or [M] X-ray active)
    has_ventral_visible = (
        (not ISO_COLLAPSE_ALL)
        and ISO_SHOW_CARD_MIDLINE
        and any(str(ci.get("slot_bus", {}).get("edge", "")).upper() == "VENTRAL"
                for ci in topo_2_5d.get("daughterboards", {}).values())
    )
    corners = [(0, 0, 0), (mb_w - 1, 0, 0), (mb_w - 1, mb_h - 1, 0), (0, mb_h - 1, 0)]
    floor_pts = [project_iso_point(*pt)[:2] for pt in corners]
    if has_ventral_visible or ISO_GHOST_MOTHERBOARD:
        floor_alpha = 70 if ISO_GHOST_MOTHERBOARD else 145
        f_surf = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(f_surf, (16, 22, 30, floor_alpha), floor_pts)
        surface.blit(f_surf, (0, 0))
    else:
        pygame.draw.polygon(surface, (16, 22, 30), floor_pts)
    pygame.draw.polygon(surface, (40, 55, 75), floor_pts, width=2)

    step = 4 if mb_w <= 16 else 8
    for i in range(0, mb_w, step):
        p_start = project_iso_point(i, 0, 0)[:2]
        p_end = project_iso_point(i, mb_h - 1, 0)[:2]
        pygame.draw.line(surface, (25, 34, 46), p_start, p_end, 1)
    for j in range(0, mb_h, step):
        p_start = project_iso_point(0, j, 0)[:2]
        p_end = project_iso_point(mb_w - 1, j, 0)[:2]
        pygame.draw.line(surface, (25, 34, 46), p_start, p_end, 1)

    # 2. Astrocyte Domains Backdrops
    astrocyte_domains = blueprint.astrocyte_domains
    named_domains = blueprint.raw_json.get("astrocyte_domains", {}) if hasattr(blueprint, "raw_json") else {}
    dom_names = list(named_domains.keys()) if isinstance(named_domains, dict) else [f"DOM_{d}" for d in range(blueprint.num_domains)]

    domain_centers = {}
    domain_bounds_3d = {}
    domain_polygons = {}
    daughterboards = topo_2_5d.get("daughterboards", {})

    for d_idx, domain in enumerate(astrocyte_domains):
        if not domain:
            continue
        v_nodes = [n for n in domain if is_node_visible(n)]
        if not v_nodes:
            continue

        xs = [blueprint.node_coords_3d[n, 0] for n in v_nodes]
        ys = [blueprint.node_coords_3d[n, 1] for n in v_nodes]
        zs = [blueprint.node_coords_3d[n, 2] for n in v_nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        cx_d = float(np.mean(xs))
        cy_d = float(np.mean(ys))
        cz_d = float(np.mean(zs))
        domain_centers[d_idx] = (cx_d, cy_d, cz_d)
        domain_bounds_3d[d_idx] = {
            "min_x": float(np.min(xs)), "max_x": float(np.max(xs)),
            "min_y": float(np.min(ys)), "max_y": float(np.max(ys)),
            "min_z": float(np.min(zs)), "max_z": float(np.max(zs)),
            "cx": cx_d, "cy": cy_d, "cz": cz_d
        }

        card = blueprint.get_node_card(v_nodes[0])
        pad = 0.35
        card_cfg = daughterboards.get(card, {})
        slot_bus_cfg = card_cfg.get("slot_bus", {})
        card_edge = slot_bus_cfg.get("edge", "").upper()

        if card == "MOTHERBOARD":
            pts = [
                (min_x - pad, min_y - pad, 0.0),
                (max_x + pad, min_y - pad, 0.0),
                (max_x + pad, max_y + pad, 0.0),
                (min_x - pad, max_y + pad, 0.0)
            ]
        elif card_edge == "WEST" or card in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL"):
            pts = [
                (cx_d, min_y - pad, min_z - pad),
                (cx_d, max_y + pad, min_z - pad),
                (cx_d, max_y + pad, max_z + pad),
                (cx_d, min_y - pad, max_z + pad)
            ]
        elif card_edge == "EAST" or card in ("CARD_VIS_R", "VIS_R"):
            x_edge = cx_d if abs(max_x - min_x) < 1e-4 else float(mb_w - 1)
            pts = [
                (x_edge, min_y - pad, min_z - pad),
                (x_edge, max_y + pad, min_z - pad),
                (x_edge, max_y + pad, max_z + pad),
                (x_edge, min_y - pad, max_z + pad)
            ]
        elif card_edge == "NORTH" or card in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE"):
            pts = [
                (min_x - pad, cy_d, min_z - pad),
                (max_x + pad, cy_d, min_z - pad),
                (max_x + pad, cy_d, max_z + pad),
                (min_x - pad, cy_d, max_z + pad)
            ]
        elif card_edge == "SOUTH":
            y_edge = cy_d if abs(max_y - min_y) < 1e-4 else float(mb_h - 1)
            pts = [
                (min_x - pad, y_edge, min_z - pad),
                (max_x + pad, y_edge, min_z - pad),
                (max_x + pad, y_edge, max_z + pad),
                (min_x - pad, y_edge, max_z + pad)
            ]
        elif card_edge in ("VENTRAL", "DORSAL") or card in ("CARD_MIDLINE", "MIDLINE", "CARD_VENTRAL", "CARD_PFC_BG"):
            pts = [
                (min_x - pad, min_y - pad, cz_d),
                (max_x + pad, min_y - pad, cz_d),
                (max_x + pad, max_y + pad, cz_d),
                (min_x - pad, max_y + pad, cz_d)
            ]
        else:
            continue

        poly_2d = [project_iso_point(*pt, card=card)[:2] for pt in pts]
        domain_col = domain_colors.get(d_idx, (28, 34, 44))
        gaba_level = env.ambient_gaba[d_idx] if (env is not None and hasattr(env, 'ambient_gaba')) else 0.0
        intensity = min(235, int((gaba_level / 2.0) * 235))
        if intensity > 10:
            border_color = (20 + intensity // 2, 20, 20 + intensity)
            border_w = 2
        else:
            border_color = (max(domain_col[0] + 25, 45), max(domain_col[1] + 25, 55), max(domain_col[2] + 25, 70))
            border_w = 1

        dom_lbl = dom_names[d_idx] if d_idx < len(dom_names) else f"D{d_idx}"
        iso_depth = project_iso_point(cx_d, cy_d, cz_d, card=card)[2]
        domain_polygons[d_idx] = (poly_2d, domain_col, border_color, border_w, cx_d, cy_d, cz_d, dom_lbl, card, iso_depth)

    # 2. Astrocyte Syncytium Gap Junction Conduits (Rendered BEHIND domain backdrops)
    if hasattr(blueprint, 'syncytium_adjacency'):
        adj_matrix = blueprint.syncytium_adjacency
        for d1 in range(blueprint.num_domains):
            for d2 in range(d1 + 1, blueprint.num_domains):
                if adj_matrix[d1, d2] == 1 and d1 in domain_bounds_3d and d2 in domain_bounds_3d:
                    b1 = domain_bounds_3d[d1]
                    b2 = domain_bounds_3d[d2]
                    nodes1 = astrocyte_domains[d1] if d1 < len(astrocyte_domains) else []
                    nodes2 = astrocyte_domains[d2] if d2 < len(astrocyte_domains) else []
                    card1 = blueprint.get_node_card(nodes1[0]) if nodes1 else ""
                    card2 = blueprint.get_node_card(nodes2[0]) if nodes2 else ""

                    ov_x_min = max(b1["min_x"], b2["min_x"])
                    ov_x_max = min(b1["max_x"], b2["max_x"])
                    ov_y_min = max(b1["min_y"], b2["min_y"])
                    ov_y_max = min(b1["max_y"], b2["max_y"])
                    ov_z_min = max(b1["min_z"], b2["min_z"])
                    ov_z_max = min(b1["max_z"], b2["max_z"])

                    # 3D Manhattan orthogonal routing
                    if card1 == "MOTHERBOARD" and card2 == "MOTHERBOARD":
                        if ov_x_min <= ov_x_max:
                            shared_x = (ov_x_min + ov_x_max) / 2.0
                            pts_3d = [(shared_x, b1["cy"], 0.0, card1), (shared_x, b2["cy"], 0.0, card2)]
                        elif ov_y_min <= ov_y_max:
                            shared_y = (ov_y_min + ov_y_max) / 2.0
                            pts_3d = [(b1["cx"], shared_y, 0.0, card1), (b2["cx"], shared_y, 0.0, card2)]
                        else:
                            dx = abs(b1["cx"] - b2["cx"])
                            dy = abs(b1["cy"] - b2["cy"])
                            if dx > dy:
                                pts_3d = [(b1["cx"], b1["cy"], 0.0, card1), (b2["cx"], b1["cy"], 0.0, card1), (b2["cx"], b2["cy"], 0.0, card2)]
                            else:
                                pts_3d = [(b1["cx"], b1["cy"], 0.0, card1), (b1["cx"], b2["cy"], 0.0, card2), (b2["cx"], b2["cy"], 0.0, card2)]

                    elif card1 in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL", "CARD_VIS_R", "VIS_R") and card1 == card2:
                        x_const = b1["cx"]
                        if ov_y_min <= ov_y_max:
                            shared_y = (ov_y_min + ov_y_max) / 2.0
                            pts_3d = [(x_const, shared_y, b1["cz"], card1), (x_const, shared_y, b2["cz"], card2)]
                        elif ov_z_min <= ov_z_max:
                            shared_z = (ov_z_min + ov_z_max) / 2.0
                            pts_3d = [(x_const, b1["cy"], shared_z, card1), (x_const, b2["cy"], shared_z, card2)]
                        else:
                            pts_3d = [(x_const, b1["cy"], b1["cz"], card1), (x_const, b2["cy"], b1["cz"], card1), (x_const, b2["cy"], b2["cz"], card2)]

                    elif card1 in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE") and card1 == card2:
                        if abs(b1["cy"] - b2["cy"]) > 0.05:
                            shared_x = (ov_x_min + ov_x_max) / 2.0 if ov_x_min <= ov_x_max else (b1["cx"] + b2["cx"]) / 2.0
                            shared_z = (ov_z_min + ov_z_max) / 2.0 if ov_z_min <= ov_z_max else (b1["cz"] + b2["cz"]) / 2.0
                            if abs(b1["cx"] - b2["cx"]) <= 0.1 and abs(b1["cz"] - b2["cz"]) <= 0.6:
                                pts_3d = [(shared_x, b1["cy"], shared_z, card1), (shared_x, b2["cy"], shared_z, card2)]
                            else:
                                pts_3d = [
                                    (b1["cx"], b1["cy"], b1["cz"], card1),
                                    (shared_x, b1["cy"], shared_z, card1),
                                    (shared_x, b2["cy"], shared_z, card2),
                                    (b2["cx"], b2["cy"], b2["cz"], card2),
                                ]
                        else:
                            y_const = b1["cy"]
                            if ov_x_min <= ov_x_max:
                                shared_x = (ov_x_min + ov_x_max) / 2.0
                                pts_3d = [(shared_x, y_const, b1["cz"], card1), (shared_x, y_const, b2["cz"], card2)]
                            elif ov_z_min <= ov_z_max:
                                shared_z = (ov_z_min + ov_z_max) / 2.0
                                pts_3d = [(b1["cx"], y_const, shared_z, card1), (b2["cx"], y_const, shared_z, card2)]
                            else:
                                pts_3d = [(b1["cx"], y_const, b1["cz"], card1), (b2["cx"], y_const, b1["cz"], card1), (b2["cx"], y_const, b2["cz"], card2)]

                    else:
                        pts_3d = [
                            (b1["cx"], b1["cy"], b1["cz"], card1),
                            (b2["cx"], b1["cy"], b1["cz"], card1),
                            (b2["cx"], b2["cy"], b1["cz"], card2),
                            (b2["cx"], b2["cy"], b2["cz"], card2)
                        ]

                    pts_2d = [project_iso_point(px, py, pz, card=pc)[:2] for (px, py, pz, pc) in pts_3d]

                    is_open = is_cx43_bridge_open(env, blueprint, d1, d2)
                    is_compact_card = (
                        card1 in ("CARD_COG_DG", "CARD_CB", "CARD_PFC_BG")
                        or card2 in ("CARD_COG_DG", "CARD_CB", "CARD_PFC_BG")
                    )
                    is_sleep_gj = (env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] > 0)

                    if is_open:
                        if is_sleep_gj:
                            gj_col = (100, 200, 255)
                            gj_w = 6 if is_compact_card else 15
                        else:
                            gj_col = (130, 135, 155)
                            gj_w = 4 if is_compact_card else 10
                    else:
                        gj_col = (255, 50, 50)
                        gj_w = 3 if is_compact_card else 5

                    cap_r = max(gj_w // 2, 2)
                    if len(pts_2d) == 2:
                        pygame.draw.line(surface, gj_col, pts_2d[0], pts_2d[1], gj_w)
                        pygame.draw.circle(surface, gj_col, pts_2d[0], cap_r)
                        pygame.draw.circle(surface, gj_col, pts_2d[1], cap_r)
                    else:
                        pygame.draw.lines(surface, gj_col, False, pts_2d, gj_w)
                        for p in pts_2d:
                            pygame.draw.circle(surface, gj_col, p, cap_r)

    def _blit_alpha_poly(target_surf, color_rgba, poly_pts):
        if len(poly_pts) < 3:
            return
        sw, sh = target_surf.get_size()
        xs = [p[0] for p in poly_pts]
        ys = [p[1] for p in poly_pts]
        x0 = max(0, int(min(xs)) - 1)
        y0 = max(0, int(min(ys)) - 1)
        x1 = min(sw, int(max(xs)) + 2)
        y1 = min(sh, int(max(ys)) + 2)
        w_p, h_p = x1 - x0, y1 - y0
        if w_p <= 0 or h_p <= 0:
            return
        tmp = pygame.Surface((w_p, h_p), pygame.SRCALPHA)
        shifted = [(px - x0, py - y0) for px, py in poly_pts]
        pygame.draw.polygon(tmp, color_rgba, shifted)
        target_surf.blit(tmp, (x0, y0))

    # 3. Astrocyte Domains Backdrops (Rendered back-to-front over gap junction conduits)
    sorted_domains = sorted(domain_polygons.values(), key=lambda item: item[9])
    for poly_2d, domain_col, border_color, border_w, cx_d, cy_d, cz_d, dom_lbl, dom_card, _iso_depth in sorted_domains:
        if dom_card in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE"):
            _blit_alpha_poly(surface, (domain_col[0], domain_col[1], domain_col[2], 145), poly_2d)
        elif dom_card == "CARD_PFC_BG":
            _blit_alpha_poly(surface, (domain_col[0], domain_col[1], domain_col[2], 125), poly_2d)
        elif dom_card == "MOTHERBOARD" and (has_ventral_visible or ISO_GHOST_MOTHERBOARD):
            mb_alpha = 65 if ISO_GHOST_MOTHERBOARD else 155
            _blit_alpha_poly(surface, (domain_col[0], domain_col[1], domain_col[2], mb_alpha), poly_2d)
        else:
            pygame.draw.polygon(surface, domain_col, poly_2d)
        pygame.draw.polygon(surface, border_color, poly_2d, width=border_w)

        # Domain name tag badge on domain backdrop (Offset slightly above center)
        tag_s = lbl_font_iso.render(dom_lbl, True, (160, 200, 240))
        c_u, c_v = project_iso_point(cx_d, cy_d, cz_d, card=dom_card)[:2]
        tag_y = c_v - 13
        tag_bg = pygame.Rect(c_u - tag_s.get_width() // 2 - 3, tag_y - tag_s.get_height() // 2 - 2, tag_s.get_width() + 6, tag_s.get_height() + 4)
        pygame.draw.rect(surface, (14, 18, 25), tag_bg, border_radius=2)
        surface.blit(tag_s, (c_u - tag_s.get_width() // 2, tag_y - tag_s.get_height() // 2))

    # 4. Daughterboard Wireframes & Ghost Slots
    alpha_surf = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)
    for card_name, card_info in daughterboards.items():
        slot_bus = card_info.get("slot_bus", {})
        edge = slot_bus.get("edge", "").upper()
        card_size = card_info.get("card_size", [16, 16])
        c_h = card_size[1]
        is_active = False
        if card_name in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL"): is_active = ISO_SHOW_CARD_VIS_L and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_VIS_R", "VIS_R"): is_active = ISO_SHOW_CARD_VIS_R and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE"): is_active = ISO_SHOW_CARD_COG_DG and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_CB", "CB", "CEREBELLAR", "CARD_CEREBELLAR"): is_active = ISO_SHOW_CARD_CB and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_MIDLINE", "MIDLINE", "CARD_VENTRAL"): is_active = ISO_SHOW_CARD_MIDLINE and not ISO_COLLAPSE_ALL
        elif card_name == "CARD_PFC_BG": is_active = ISO_SHOW_CARD_PFC_BG and not ISO_COLLAPSE_ALL

        if edge == "DORSAL":
            corner_vias = [(0, 0), (mb_w - 1, 0), (mb_w - 1, 11), (0, 11)]
            for vx, vy in corner_vias:
                pin_pt = project_iso_point(vx, vy, 0)[:2]
                pin_col = (95, 225, 205) if is_active else (245, 195, 65)
                pygame.draw.rect(surface, pin_col, (pin_pt[0] - 2, pin_pt[1] - 2, 5, 5))
                if is_active:
                    v_top = project_iso_point(vx, vy, 1.0, card="CARD_PFC_BG")[:2]
                    pygame.draw.line(surface, (60, 150, 140), pin_pt, v_top, 1)
        else:
            pins = int(slot_bus.get("pins", 16))
            for p in range(pins):
                if edge == "WEST": pin_pt = project_iso_point(0, p, 0)[:2]
                elif edge == "EAST": pin_pt = project_iso_point(mb_w - 1, p, 0)[:2]
                elif edge == "NORTH": pin_pt = project_iso_point(p, 0, 0)[:2]
                elif edge == "VENTRAL": pin_pt = project_iso_point(7.5, p, 0)[:2]
                else: pin_pt = project_iso_point(p, mb_h - 1, 0)[:2]

                pin_col = (245, 195, 65) if not is_active else ((165, 125, 255) if edge == "VENTRAL" else (50, 200, 230))
                pygame.draw.rect(surface, pin_col, (pin_pt[0] - 2, pin_pt[1] - 2, 5, 5))
                if edge == "VENTRAL" and is_active and p % 3 == 0:
                    v_bot = project_iso_point(7.5, p, -1.0, card="CARD_MIDLINE")[:2]
                    pygame.draw.line(surface, (110, 85, 195), pin_pt, v_bot, 1)

        if is_active:
            if edge == "NORTH":
                dom_vals = list(card_info.get("domains", {}).values())
                y_offsets = sorted({float(dc.get("y_offset", 0.0)) for dc in dom_vals})
                c_h_eff = max(
                    float(c_h),
                    max((float(dc.get("z_base", 1.0)) + float(dc.get("rows", 1)) - 0.5) for dc in dom_vals) if dom_vals else float(c_h),
                )
                if len(y_offsets) > 1:
                    y_min, y_max = y_offsets[0], y_offsets[-1]
                    sorted_y = sorted(y_offsets, key=lambda yv: project_iso_point((pins - 1) / 2.0, yv, c_h_eff / 2.0, card=card_name)[2])
                    for yv in sorted_y:
                        blade_pts = [(0, yv, 0), (pins - 1, yv, 0), (pins - 1, yv, c_h_eff), (0, yv, c_h_eff)]
                        blade_poly = [project_iso_point(*pt, card=card_name)[:2] for pt in blade_pts]
                        _blit_alpha_poly(surface, (25, 45, 65, 45), blade_poly)
                        pygame.draw.polygon(surface, (65, 175, 215), blade_poly, width=1)
                        # Vertical midline hippocampal fissure guide line on each blade
                        mf_a = project_iso_point(7.5, yv, 0, card=card_name)[:2]
                        mf_b = project_iso_point(7.5, yv, c_h_eff, card=card_name)[:2]
                        pygame.draw.line(surface, (95, 130, 175), mf_a, mf_b, 1)
                    for cx_tie, cz_tie in ((0, 0), (pins - 1, 0), (pins - 1, c_h_eff), (0, c_h_eff)):
                        p_a = project_iso_point(cx_tie, y_min, cz_tie, card=card_name)[:2]
                        p_b = project_iso_point(cx_tie, y_max, cz_tie, card=card_name)[:2]
                        pygame.draw.line(surface, (55, 145, 185), p_a, p_b, 1)
                    lbl_pos = project_iso_point((pins - 1) / 2.0, (y_min + y_max) / 2.0, c_h_eff + 0.55, card=card_name)[:2]
                    txt_s = font_mono.render(f"[3] {card_name}", True, (90, 210, 245))
                    surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] - 14))
                    continue

            if edge in ("WEST", "EAST"):
                dom_cfgs = list(card_info.get("domains", {}).values())
                x_base = 0.0 if edge == "WEST" else float(mb_w - 1)
                x_offsets = sorted({x_base + float(dc.get("x_offset", 0.0)) for dc in dom_cfgs})
                if len(x_offsets) > 1:
                    y_min = min(float(dc.get("y_offset", 0.0)) for dc in dom_cfgs)
                    y_max = max(float(dc.get("y_offset", 0.0)) + float(dc.get("cols", pins)) - 1.0 for dc in dom_cfgs)
                    x_min, x_max = x_offsets[0], x_offsets[-1]
                    sorted_x = sorted(x_offsets, key=lambda xv: project_iso_point(xv, (y_min + y_max) / 2.0, c_h / 2.0, card=card_name)[2])
                    for xv in sorted_x:
                        blade_pts = [(xv, y_min, 0), (xv, y_max, 0), (xv, y_max, c_h), (xv, y_min, c_h)]
                        blade_poly = [project_iso_point(*pt, card=card_name)[:2] for pt in blade_pts]
                        _blit_alpha_poly(surface, (25, 45, 65, 45), blade_poly)
                        pygame.draw.polygon(surface, (65, 175, 215), blade_poly, width=1)
                    for cy_tie, cz_tie in ((y_min, 0), (y_max, 0), (y_max, c_h), (y_min, c_h)):
                        p_a = project_iso_point(x_min, cy_tie, cz_tie, card=card_name)[:2]
                        p_b = project_iso_point(x_max, cy_tie, cz_tie, card=card_name)[:2]
                        pygame.draw.line(surface, (55, 145, 185), p_a, p_b, 1)
                    lbl_pos = project_iso_point((x_min + x_max) / 2.0, (y_min + y_max) / 2.0, c_h + 0.5, card=card_name)[:2]
                    tag_num = "[1]" if edge == "WEST" else "[2]"
                    txt_s = font_mono.render(f"{tag_num} {card_name}", True, (90, 210, 245))
                    surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] - 14))
                    continue

            if edge == "WEST":
                b_pts = [(0, 0, 0), (0, pins - 1, 0), (0, pins - 1, c_h), (0, 0, c_h)]
                lbl_pos = project_iso_point(0, (pins - 1) / 2.0, c_h + 0.5, card=card_name)[:2]
                card_lbl = f"[1] {card_name}"
            elif edge == "EAST":
                b_pts = [(mb_w - 1, 0, 0), (mb_w - 1, pins - 1, 0), (mb_w - 1, pins - 1, c_h), (mb_w - 1, 0, c_h)]
                lbl_pos = project_iso_point(mb_w - 1, (pins - 1) / 2.0, c_h + 0.5, card=card_name)[:2]
                card_lbl = f"[2] {card_name}"
            elif edge == "NORTH":
                b_pts = [(0, 0, 0), (pins - 1, 0, 0), (pins - 1, 0, c_h), (0, 0, c_h)]
                lbl_pos = project_iso_point((pins - 1) / 2.0, 0, c_h + 0.5, card=card_name)[:2]
                card_lbl = f"[3] {card_name}"
            elif edge == "SOUTH":
                b_pts = [(0, mb_h - 1, 0), (pins - 1, mb_h - 1, 0), (pins - 1, mb_h - 1, c_h), (0, mb_h - 1, c_h)]
                lbl_pos = project_iso_point((pins - 1) / 2.0, mb_h - 1, c_h + 0.5, card=card_name)[:2]
                card_lbl = f"[4] {card_name}"
            elif edge == "VENTRAL":
                dom_cfgs = list(card_info.get("domains", {}).values())
                vx0 = min(float(dc.get("x_offset", 5.5)) for dc in dom_cfgs) if dom_cfgs else 5.5
                vx1 = max(float(dc.get("x_offset", 5.5)) + float(dc.get("cols", 5)) - 1.0 for dc in dom_cfgs) if dom_cfgs else 9.5
                vz = float(dom_cfgs[0].get("z_base", -1.0)) if dom_cfgs else -1.0
                b_pts = [(vx0 - 0.4, -0.4, vz), (vx1 + 0.4, -0.4, vz), (vx1 + 0.4, mb_h - 0.6, vz), (vx0 - 0.4, mb_h - 0.6, vz)]
                lbl_pos = project_iso_point((vx0 + vx1) / 2.0, mb_h - 0.5, vz, card=card_name)[:2]
                card_lbl = f"[5] {card_name} (VENTRAL Z={vz:.0f})"
            elif edge == "DORSAL":
                b_pts = [(-0.4, -0.4, 1.0), (15.4, -0.4, 1.0), (15.4, 11.4, 1.0), (-0.4, 11.4, 1.0)]
                card_poly = [project_iso_point(*pt, card="CARD_PFC_BG")[:2] for pt in b_pts]
                pygame.draw.polygon(alpha_surf, (22, 58, 56, 52), card_poly)
                pygame.draw.polygon(surface, (100, 230, 205), card_poly, width=1)
                dm_a = project_iso_point(7.5, -0.4, 1.0, card="CARD_PFC_BG")[:2]
                dm_b = project_iso_point(7.5, 11.4, 1.0, card="CARD_PFC_BG")[:2]
                pygame.draw.line(surface, (95, 185, 175), dm_a, dm_b, 1)
                lbl_pos = project_iso_point(7.5, -0.8, 1.0, card="CARD_PFC_BG")[:2]
                txt_s = font_mono.render("[6] CARD_PFC_BG (DORSAL MEZZANINE Z=+1)", True, (125, 240, 215))
                surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] - 24))
                continue
            else:
                continue

            card_poly = [project_iso_point(*pt, card=card_name)[:2] for pt in b_pts]
            fill_c = (45, 30, 75, 55) if edge == "VENTRAL" else (25, 45, 65, 45)
            edge_c = (170, 125, 255) if edge == "VENTRAL" else (65, 175, 215)
            pygame.draw.polygon(alpha_surf, fill_c, card_poly)
            pygame.draw.polygon(surface, edge_c, card_poly, width=1)
            txt_s = font_mono.render(card_lbl, True, (205, 165, 255) if edge == "VENTRAL" else (90, 210, 245))
            surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] + (8 if edge == "VENTRAL" else -14)))
        else:
            if edge == "WEST": g_pos = project_iso_point(0, 7.5, 0)[:2]; g_lbl = "WEST 16-PIN GHOST SLOT [1]"; dx, dy = -150, 20
            elif edge == "EAST": g_pos = project_iso_point(mb_w - 1, 7.5, 0)[:2]; g_lbl = "EAST 16-PIN GHOST SLOT [2]"; dx, dy = 30, 20
            elif edge == "NORTH": g_pos = project_iso_point(7.5, 0, 0)[:2]; g_lbl = "NORTH 16-PIN GHOST SLOT [3]"; dx, dy = 0, -35
            elif edge == "SOUTH": g_pos = project_iso_point(7.5, mb_h - 1, 0)[:2]; g_lbl = "SOUTH 16-PIN GHOST SLOT [4]"; dx, dy = 0, 35
            elif edge == "VENTRAL": g_pos = project_iso_point(7.5, 7.5, 0)[:2]; g_lbl = "VENTRAL MIDLINE VIAS [5]"; dx, dy = -105, 40
            elif edge == "DORSAL": g_pos = project_iso_point(7.5, 5.5, 0)[:2]; g_lbl = "DORSAL MEZZANINE VIAS [6]"; dx, dy = -225, -62
            else: continue

            badge_rect = pygame.Rect(g_pos[0] + dx, g_pos[1] + dy, 210, 36)
            pygame.draw.rect(surface, (28, 24, 18), badge_rect, border_radius=6)
            pygame.draw.rect(surface, (240, 190, 60), badge_rect, width=1, border_radius=6)
            txt_g1 = font_mono.render(g_lbl, True, (245, 205, 80))
            txt_g2 = lbl_font_iso.render("Card hidden; pin I/O & Ca2+ live!", True, (200, 180, 140))
            surface.blit(txt_g1, (badge_rect.x + 8, badge_rect.y + 4))
            surface.blit(txt_g2, (badge_rect.x + 8, badge_rect.y + 18))
            pygame.draw.line(surface, (240, 190, 60), (badge_rect.left if dx > 0 else badge_rect.right, badge_rect.centery), g_pos, 1)

    surface.blit(alpha_surf, (0, 0))

    # 5. Projected Coordinates & Depth Sorting
    proj_coords = {}
    node_depths = []
    for i in range(blueprint.num_neurons):
        c3d = blueprint.node_coords_3d[i]
        card_n = blueprint.get_node_card(i)
        u, v, depth = project_iso_point(c3d[0], c3d[1], c3d[2], card=card_n)
        proj_coords[i] = (u, v)
        node_depths.append((depth, i))
    node_depths.sort(key=lambda item: item[0])

    # 6. Neuron Nodes (Sorted Back-to-Front)
    tactile_nodes = getattr(blueprint, 'tactile_sensor_nodes', np.array([getattr(blueprint, 'idx_touch_l', -1), getattr(blueprint, 'idx_touch_r', -1)]))
    idx_bla_set = {n for n in (getattr(blueprint, 'idx_amygdala_bla', -1), getattr(blueprint, 'idx_amygdala_bla_r', -1)) if n >= 0}
    idx_cea_set = {n for n in (getattr(blueprint, 'idx_amygdala_cea', -1), getattr(blueprint, 'idx_amygdala_cea_r', -1)) if n >= 0}
    idx_lhb_lat_set = {n for n in (getattr(blueprint, 'idx_lhb_lateral', -1), getattr(blueprint, 'idx_lhb_lateral_r', -1)) if n >= 0}
    idx_lhb_med_set = {n for n in (getattr(blueprint, 'idx_lhb_medial', -1), getattr(blueprint, 'idx_lhb_medial_r', -1)) if n >= 0}
    spinal_dom_mask = getattr(blueprint, 'spinal_domain_mask', None)
    motor_set_iso = set(blueprint.motor_nodes)
    env_inputs = getattr(env, 'inputs', np.zeros(blueprint.num_neurons)) if env is not None else np.zeros(blueprint.num_neurons)
    physio_dna = getattr(env, 'physio_dna', np.full(36, 0.5)) if env is not None else np.full(36, 0.5)

    for depth, i in node_depths:
        if not is_node_visible(i): continue
        u, v = proj_coords[i]
        intensity = max(0, min(255, int(neuron_health[i] * 255)))
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        d_i_iso = int(env.node_to_domain[i]) if (env is not None and hasattr(env, 'node_to_domain') and i < len(env.node_to_domain)) else -1
        is_cin_inh = (
            spinal_dom_mask is not None and 0 <= d_i_iso < len(spinal_dom_mask)
            and spinal_dom_mask[d_i_iso] and blueprint.neuron_type[i] == 1 and blueprint.node_signs[i] < 0
        )

        if i in blueprint.sensory_and_cpg_nodes:
            base_color = (100, 100, intensity)
        elif i in motor_set_iso:
            base_color = (intensity, 128, 128)
        elif b_type_i == 13:
            base_color = _get_renshaw_node_color(env, blueprint, i, activations)
        elif is_cin_inh:
            base_color = (min(255, int(intensity * 0.90)), int(intensity * 0.38), int(intensity * 0.60))
        else:
            base_color = (150, intensity, 150)

        if i in tactile_nodes and env_inputs[i] > 0.1:
            base_color = (200, 200, 255)
        elif hasattr(blueprint, 'idx_pain_l') and i in [blueprint.idx_pain_l, getattr(blueprint, 'idx_pain_r', -1), getattr(blueprint, 'idx_stomach_cramp', -1), getattr(blueprint, 'idx_pain_int', -1)] and env_inputs[i] > 0.1:
            base_color = (255, 50, 50)
        elif i in idx_bla_set and activations[i] > physio_dna[10]:
            base_color = (255, 100, 100)
        elif i in idx_cea_set and activations[i] > physio_dna[10]:
            base_color = (255, 100, 100)
        elif i in idx_lhb_lat_set or i in idx_lhb_med_set:
            h_t_idx = 4 if i in idx_lhb_lat_set else 5
            h_t_val = float(env.lhb_state[h_t_idx]) if (env is not None and hasattr(env, 'lhb_state') and len(env.lhb_state) > h_t_idx) else 0.0
            if activations[i] > 0.5 or env_inputs[i] > 0.25:
                base_color = (255, 65, 185)   # Anti-Reward Bursting (Crimson-Magenta)
            elif env_inputs[i] < -0.1 or h_t_val > 0.45:
                base_color = (135, 95, 255)   # Hyperpolarized / CaV3.1 T-Type Primed (Rebound Violet-Blue)
            else:
                base_color = (195, 115, 210)  # Resting LHb (Rose-Violet)

        pygame.draw.circle(surface, base_color, (u, v), node_rad)
        if b_type_i == 13:
            # Amber diamond/ring marker for ventral-horn Renshaw interneuron
            pygame.draw.circle(surface, (255, 180, 60), (u, v), node_rad + 1, width=1)

        if activations[i] > 0.5 or env_inputs[i] > 0.5:
            pygame.draw.circle(surface, (255, 255, 255), (u, v), max(1, node_rad // 2))

        if env is not None and hasattr(env, 'calcium') and env.calcium[i] > 0.05:
            calc_intensity = min(1.0, env.calcium[i] / 1.5)
            border_col = (0, int(calc_intensity * 255), int(calc_intensity * 255))
            pygame.draw.circle(surface, border_col, (u, v), node_rad + 2, width=1)

        if env is not None and hasattr(env, 'ecb_2ag') and env.ecb_2ag[i] > 0.15:
            pygame.draw.circle(surface, (255, 210, 50), (u, v), node_rad + 4, width=1)

    # 7. Chemical Telemetry Pods (DA, 5HT, NE, ACh)
    if env is not None and hasattr(env, 'dopamine'):
        chem_colors = CHEM_COLORS
        chem_maxes = CHEM_MAXES
        for d in range(blueprint.num_domains):
            if d not in domain_centers:
                continue
            d_nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
            d_card = blueprint.get_node_card(d_nodes[0]) if d_nodes else ""
            u_pod, v_pod = project_iso_point(*domain_centers[d], card=d_card)[:2]
            levels = [env.dopamine[d], env.serotonin[d], env.norepinephrine[d], env.acetylcholine[d]]
            bar_w = 3 if ISO_COLLAPSE_ALL else 2
            max_h = 11 if ISO_COLLAPSE_ALL else 8
            total_w = 4 * bar_w + 3
            pod_x = u_pod - total_w // 2
            pod_y = v_pod + 5
            pygame.draw.rect(surface, (10, 14, 20), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2))
            pygame.draw.rect(surface, (50, 65, 85), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2), 1)
            for k, lvl in enumerate(levels):
                norm_lvl = lvl / chem_maxes[k]
                h = int(min(1.0, max(0.0, norm_lvl)) * max_h)
                if h > 0:
                    pygame.draw.rect(surface, chem_colors[k], (pod_x + k * (bar_w + 1), pod_y + (max_h - h), bar_w, h))

    # 8. Synaptic Highways (Synapses rendered on top of nodes; sign-coded WM & compact Renshaw loops)
    for i in range(blueprint.num_neurons):
        if not is_node_visible(i): continue
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        for j in range(blueprint.num_neurons):
            if not is_node_visible(j): continue
            w = weights[i * blueprint.num_neurons + j]
            b_type_j = int(blueprint.node_biophysics_type[j]) if hasattr(blueprint, 'node_biophysics_type') else 0
            is_spinal_loop = (b_type_i == 13 or b_type_j == 13 or (blueprint.node_signs[i] < 0 and j in motor_set_iso))
            w_thresh = 0.12 if is_spinal_loop else 0.35
            if abs(w) > w_thresh:
                thickness = max(1, min(6, int(abs(w) * 3)))
                is_active = activations[i] > 0.5
                col = _get_synapse_color(blueprint, i, is_active, inter_card=False)
                off_px = 3.0 if (b_type_i == 13 and j in motor_set_iso) else (-3.0 if (i in motor_set_iso and b_type_j == 13) else 0.0)
                draw_directional_synapse(surface, col, proj_coords[i], proj_coords[j], thickness, offset_px=off_px)

    # 9. Anatomical Badges & Labels
    labels_dict = blueprint.get_node_labels()
    for depth, i in node_depths:
        if not is_node_visible(i): continue
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        if i in labels_dict:
            u, v = proj_coords[i]
            lbl_text = labels_dict[i]
            col = (200, 200, 200)
            if "smell_food" in lbl_text: col = (150, 255, 150)
            elif "smell_bird" in lbl_text: col = (255, 100, 100)
            elif "touch" in lbl_text: col = (200, 200, 255)
            elif "pain" in lbl_text or "cramp" in lbl_text: col = (255, 50, 50)
            elif "out" in lbl_text: col = (255, 255, 255)
            elif "amyg" in lbl_text: col = (255, 120, 120)
            elif "lhb" in lbl_text: col = (255, 140, 220)
            elif lbl_text in ["hunger", "sated", "cpg"]: col = (255, 200, 100)

            y_offset = (15 if ISO_COLLAPSE_ALL else 12) if "out" in lbl_text else (-19 if ISO_COLLAPSE_ALL else -16)
            lbl_surf = lbl_font_iso.render(lbl_text, True, col)
            surface.blit(lbl_surf, (u - lbl_surf.get_width() // 2, v + y_offset))
        elif b_type_i == 13:
            u, v = proj_coords[i]
            rc_surf = lbl_font_iso.render("RC", True, (255, 185, 65))
            surface.blit(rc_surf, (u - rc_surf.get_width() // 2, v - 14))

    # 7. Forensic Top Ribbon HUD
    hud_rect = pygame.Rect(20, 125, surface.get_width() - 40, 32)
    pygame.draw.rect(surface, (22, 28, 38), hud_rect, border_radius=6)
    pygame.draw.rect(surface, (45, 60, 80), hud_rect, width=1, border_radius=6)

    vis_l_str = "ON" if ISO_SHOW_CARD_VIS_L and not ISO_COLLAPSE_ALL else "GHOST"
    vis_r_str = "ON" if ISO_SHOW_CARD_VIS_R and not ISO_COLLAPSE_ALL else "GHOST"
    cog_str = "ON" if ISO_SHOW_CARD_COG_DG and not ISO_COLLAPSE_ALL else "GHOST"
    cb_str = "ON" if ISO_SHOW_CARD_CB and not ISO_COLLAPSE_ALL else "GHOST"
    mid_str = "ON" if ISO_SHOW_CARD_MIDLINE and not ISO_COLLAPSE_ALL else "GHOST"
    pfc_str = "ON" if ISO_SHOW_CARD_PFC_BG and not ISO_COLLAPSE_ALL else "GHOST"
    mb_mode_str = "MB-ONLY" if ISO_COLLAPSE_ALL else ("XRAY" if ISO_GHOST_MOTHERBOARD else "ON")
    hud_text = f"[1]V_L:{vis_l_str} [2]V_R:{vis_r_str} [3]COG:{cog_str} [4]CB:{cb_str} [5]MID:{mid_str} [6]PFC:{pfc_str} [0/M]MB:{mb_mode_str} [Q/E]{ISO_ORBIT_ANGLE}° [I]Iso"
    hud_s = font_mono.render(hud_text, True, (180, 220, 250))
    surface.blit(hud_s, (hud_rect.centerx - hud_s.get_width() // 2, hud_rect.centery - hud_s.get_height() // 2))

    # Bottom Legend
    leg_rect = pygame.Rect(20, surface.get_height() - 65, surface.get_width() - 40, 32)
    pygame.draw.rect(surface, (22, 28, 38), leg_rect, border_radius=6)
    pygame.draw.rect(surface, (45, 60, 80), leg_rect, width=1, border_radius=6)
    leg_text = "LEGEND: WM=Wht(Exc)/Rose(Inh CIN/Gi) | GM=Grn/Red | RC=Amber(Renshaw) | Gold=2-AG | LHb=Mag/Vio"
    leg_s = font_mono.render(leg_text, True, (160, 180, 200))
    surface.blit(leg_s, (leg_rect.centerx - leg_s.get_width() // 2, leg_rect.centery - leg_s.get_height() // 2))

# =========================================================================
# THREE-PANEL ANATOMICAL DISPLAY RENDERING ROUTINES & SHM MONITOR
# =========================================================================

_FONT_CACHE = {}
def get_cached_font(size=14, bold=False, mono=False):
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        if not pygame.font.get_init():
            pygame.font.init()
        name = "monospace" if mono else "Arial"
        _FONT_CACHE[key] = pygame.font.SysFont(name, size, bold=bold)
    return _FONT_CACHE[key]

def draw_card_frame(surface, rect, title, badge_text=""):
    pygame.draw.rect(surface, (18, 23, 33), rect, border_radius=8)
    hdr_h = 28
    header_rect = pygame.Rect(rect.x, rect.y, rect.width, hdr_h)
    pygame.draw.rect(surface, (25, 33, 47), header_rect, border_top_left_radius=8, border_top_right_radius=8)
    pygame.draw.rect(surface, (45, 58, 80), rect, width=1, border_radius=8)
    
    f_title = get_cached_font(14, bold=True)
    t_surf = f_title.render(title, True, (215, 235, 255))
    surface.blit(t_surf, (rect.x + 12, rect.y + 6))
    
    if badge_text:
        f_badge = get_cached_font(11, mono=True)
        b_surf = f_badge.render(badge_text, True, (130, 175, 225))
        surface.blit(b_surf, (rect.right - b_surf.get_width() - 12, rect.y + 7))

def draw_network_multiboard_flat(surface, neuron_health, activations, weights, env, blueprint):
    """
    Renders 2D Flat Multi-Board Brain Architecture with:
    - True individual dimensions for Motherboard and all Daughterboards (16x16 each for v10)
    - 4 distinct PCB chassis cards with headers, pin bus strips, and slot indicators
    - Real-time action potential spikes, intracellular calcium halos, and astrocyte domains
    - Gap junction conduits and chemical telemetry pods
    - Directional synaptic highways (intra-board and inter-board bus highways)
    - Hotkey toggling of individual cards ([1] VIS_L, [2] VIS_R, [3] COG_DG, [0] Motherboard Only)
    """
    global ISO_SHOW_CARD_VIS_L, ISO_SHOW_CARD_VIS_R, ISO_SHOW_CARD_COG_DG, ISO_SHOW_CARD_CB, ISO_SHOW_CARD_MIDLINE, ISO_SHOW_CARD_PFC_BG, ISO_COLLAPSE_ALL

    f_mono_title = get_cached_font(11, bold=True, mono=True)
    f_mono_sub = get_cached_font(9, bold=False, mono=True)
    f_mono_pin = get_cached_font(8, bold=True, mono=True)
    f_dom_tag = get_cached_font(10 if ISO_COLLAPSE_ALL else 8, bold=True, mono=True)
    f_node_lbl = get_cached_font(10 if ISO_COLLAPSE_ALL else 8, bold=False, mono=True)

    has_midline_card = any(blueprint.get_node_card(n) == "CARD_MIDLINE" for n in range(blueprint.num_neurons))
    has_pfc_card = any(blueprint.get_node_card(n) == "CARD_PFC_BG" for n in range(blueprint.num_neurons))
    use_7board = has_pfc_card and (not ISO_COLLAPSE_ALL)

    # Dynamic 16-domain bilateral layout lookup for v12 CARD_COG_DG (zero overlap across 16x16)
    cog_flat_coords = {}
    if hasattr(blueprint, "named_domains") and "POS_HD_L" in blueprint.named_domains:
        cog_row_bases = [
            ("SUBICULUM", 0), ("CA1", 1), ("CA3", 3), ("MEC_GRID", 5),
            ("POS_HD", 7), ("CORE3", 8), ("CORE2", 10), ("CORE1", 13),
        ]
        for prefix, r_base in cog_row_bases:
            for suffix, c_base in (("_L", 0), ("_R", 8)):
                for k, n_idx in enumerate(blueprint.named_domains.get(prefix + suffix, [])):
                    cog_flat_coords[int(n_idx)] = (c_base + (k % 8), r_base + (k // 8))

    if ISO_COLLAPSE_ALL:
        mb_rect = pygame.Rect(25, 146, 850, 802)
        mb_title = "[0] MOTHERBOARD (16x16) • BILATERAL CHASSIS (ZOOMED)"
        board_configs = {
            "CARD_VIS_L": {"title": "[1] CARD_VIS_L", "badge": "WEST BUS", "rect": pygame.Rect(25, 146, 420, 336), "accent": (80, 210, 245), "bus_label": "WEST SLOT BUS (PINS 0..15)", "edge": "WEST", "active": False},
            "CARD_VIS_R": {"title": "[2] CARD_VIS_R", "badge": "EAST BUS", "rect": pygame.Rect(455, 146, 420, 336), "accent": (80, 210, 245), "bus_label": "EAST SLOT BUS (PINS 0..15)", "edge": "EAST", "active": False},
            "CARD_COG_DG": {"title": "[3] CARD_COG_DG", "badge": "NORTH BUS", "rect": pygame.Rect(25, 492, 310, 336), "accent": (190, 130, 255), "bus_label": "NORTH SLOT BUS (PINS 0..15)", "edge": "NORTH", "active": False},
            "MOTHERBOARD": {"title": mb_title, "badge": "BILATERAL 8L/8R (2X)", "rect": mb_rect, "accent": (100, 255, 180), "bus_label": "SLOT RECEPTACLES (N / W / E / S / DORSAL / VENTRAL)", "edge": "MOTHERBOARD", "active": True},
            "CARD_CB": {"title": "[4] CARD_CB", "badge": "SOUTH BUS", "rect": pygame.Rect(25, 838, 850, 114), "accent": (255, 140, 80), "bus_label": "SOUTH SLOT BUS (PINS 0..15)", "edge": "SOUTH", "active": False},
        }
        if has_midline_card:
            board_configs["CARD_MIDLINE"] = {"title": "[5] CARD_MIDLINE (5x16)", "badge": "VENTRAL Z=-1", "rect": pygame.Rect(725, 492, 150, 336), "accent": (205, 150, 255), "bus_label": "VENTRAL VIAS", "edge": "VENTRAL", "active": False}
        if has_pfc_card:
            board_configs["CARD_PFC_BG"] = {"title": "[6] CARD_PFC_BG (16x12)", "badge": "DORSAL Z=+1", "rect": pygame.Rect(25, 644, 850, 198), "accent": (110, 235, 210), "bus_label": "DORSAL THROUGH-BOARD VIAS (Z=+1)", "edge": "DORSAL", "active": False}
    elif use_7board:
        board_configs = {
            "CARD_VIS_L": {
                "title": "[1] CARD_VIS_L (8x8x4) • RETINO-TECTAL",
                "badge": "WEST BUS (16-PIN)",
                "rect": pygame.Rect(25, 142, 420, 238),
                "accent": (80, 210, 245),
                "bus_label": "WEST SLOT BUS (PINS 0..15)",
                "edge": "WEST",
                "active": ISO_SHOW_CARD_VIS_L,
            },
            "CARD_VIS_R": {
                "title": "[2] CARD_VIS_R (8x8x4) • RETINO-TECTAL",
                "badge": "EAST BUS (16-PIN)",
                "rect": pygame.Rect(455, 142, 420, 238),
                "accent": (80, 210, 245),
                "bus_label": "EAST SLOT BUS (PINS 0..15)",
                "edge": "EAST",
                "active": ISO_SHOW_CARD_VIS_R,
            },
            "CARD_COG_DG": {
                "title": "[3] CARD_COG_DG (16x7x3)",
                "badge": "NORTH BUS",
                "rect": pygame.Rect(25, 386, 312, 252),
                "accent": (190, 130, 255),
                "bus_label": "NORTH SLOT BUS (PINS 0..15)",
                "edge": "NORTH",
                "active": ISO_SHOW_CARD_COG_DG,
            },
            "MOTHERBOARD": {
                "title": "[0] MOTHERBOARD (16x16) • BILATERAL",
                "badge": "8L / 8R",
                "rect": pygame.Rect(345, 386, 372, 252),
                "accent": (100, 255, 180),
                "bus_label": "SLOT RECEPTACLES (N / W / E / S / DORSAL / VENTRAL)",
                "edge": "MOTHERBOARD",
                "active": True,
            },
            "CARD_MIDLINE": {
                "title": "[5] MIDLINE",
                "badge": "5x16 Z=-1",
                "rect": pygame.Rect(725, 386, 150, 252),
                "accent": (205, 150, 255),
                "bus_label": "VENTRAL VIAS",
                "edge": "VENTRAL",
                "active": ISO_SHOW_CARD_MIDLINE,
            },
            "CARD_PFC_BG": {
                "title": "[6] CARD_PFC_BG (16x12) • DORSAL PFC / THALAMUS / BG / CTA / GRIP",
                "badge": "DORSAL VIAS Z=+1",
                "rect": pygame.Rect(25, 644, 850, 198),
                "accent": (110, 235, 210),
                "bus_label": "DORSAL THROUGH-BOARD VIAS (Z=+1)",
                "edge": "DORSAL",
                "active": ISO_SHOW_CARD_PFC_BG,
            },
            "CARD_CB": {
                "title": "[4] CARD_CB (16x4) • CEREBELLAR FORWARD MODEL",
                "badge": "SOUTH BUS (16-PIN)",
                "rect": pygame.Rect(25, 848, 850, 104),
                "accent": (255, 140, 80),
                "bus_label": "SOUTH SLOT BUS (PINS 0..15)",
                "edge": "SOUTH",
                "active": ISO_SHOW_CARD_CB,
            },
        }
    else:
        mb_rect = pygame.Rect(455, 492, 420, 336) if not has_midline_card else pygame.Rect(345, 492, 370, 336)
        mb_title = "[0] MOTHERBOARD (16x16) • BILATERAL CHASSIS"
        board_configs = {
            "CARD_VIS_L": {
                "title": "[1] CARD_VIS_L (8x8x4) • RETINO-TECTAL",
                "badge": "WEST BUS (16-PIN)",
                "rect": pygame.Rect(25, 146, 420, 336),
                "accent": (80, 210, 245),
                "bus_label": "WEST SLOT BUS (PINS 0..15)",
                "edge": "WEST",
                "active": ISO_SHOW_CARD_VIS_L,
            },
            "CARD_VIS_R": {
                "title": "[2] CARD_VIS_R (8x8x4) • RETINO-TECTAL",
                "badge": "EAST BUS (16-PIN)",
                "rect": pygame.Rect(455, 146, 420, 336),
                "accent": (80, 210, 245),
                "bus_label": "EAST SLOT BUS (PINS 0..15)",
                "edge": "EAST",
                "active": ISO_SHOW_CARD_VIS_R,
            },
            "CARD_COG_DG": {
                "title": "[3] CARD_COG_DG (16x6x3) • HIPPOCAMPAL CORE",
                "badge": "NORTH BUS (16-PIN)",
                "rect": pygame.Rect(25, 492, 310 if has_midline_card else 420, 336),
                "accent": (190, 130, 255),
                "bus_label": "NORTH SLOT BUS (PINS 0..15)",
                "edge": "NORTH",
                "active": ISO_SHOW_CARD_COG_DG,
            },
            "MOTHERBOARD": {
                "title": mb_title,
                "badge": "BILATERAL 8L/8R",
                "rect": mb_rect,
                "accent": (100, 255, 180),
                "bus_label": "SLOT RECEPTACLES (N / W / E / S / VENTRAL)",
                "edge": "MOTHERBOARD",
                "active": True,
            },
            "CARD_CB": {
                "title": "[4] CARD_CB (16x4) • CEREBELLAR FORWARD MODEL",
                "badge": "SOUTH BUS (16-PIN)",
                "rect": pygame.Rect(25, 838, 850, 114),
                "accent": (255, 140, 80),
                "bus_label": "SOUTH SLOT BUS (PINS 0..15)",
                "edge": "SOUTH",
                "active": ISO_SHOW_CARD_CB,
            },
        }
        if has_midline_card:
            board_configs["CARD_MIDLINE"] = {
                "title": "[5] CARD_MIDLINE (5x16)",
                "badge": "VENTRAL Z=-1",
                "rect": pygame.Rect(725, 492, 150, 336),
                "accent": (205, 150, 255),
                "bus_label": "VENTRAL VIAS",
                "edge": "VENTRAL",
                "active": ISO_SHOW_CARD_MIDLINE,
            }

    if ISO_COLLAPSE_ALL:
        step_x = 48.0
        step_y = 45.0
        grid_w = 15 * step_x
        off_x = (850 - grid_w) / 2.0
        off_y = 58.0
    elif use_7board:
        step_x = 22.0
        step_y = 11.8
        grid_w = 15 * step_x
        off_x = (420 - grid_w) / 2.0
        off_y = 31.0
    else:
        step_x = 22.0
        step_y = 18.0
        grid_w = 15 * step_x
        off_x = (420 - grid_w) / 2.0
        off_y = 28.0

    # Calculate exact screen coordinates for all neurons
    node_screen_pos = {}
    for n in range(blueprint.num_neurons):
        card = blueprint.get_node_card(n)
        b_cfg = board_configs.get(card, board_configs["MOTHERBOARD"])
        bx = b_cfg["rect"].x
        by = b_cfg["rect"].y
        bw = b_cfg["rect"].width

        if card == "CARD_VIS_L":
            layer = n // 64
            local = n % 64
            lc = (layer % 2) * 8 + (local % 8)
            lr = (layer // 2) * 8 + (local // 8)
        elif card == "CARD_VIS_R":
            off = n - 256
            layer = off // 64
            local = off % 64
            lc = (layer % 2) * 8 + (local % 8)
            lr = (layer // 2) * 8 + (local // 8)
        elif card == "CARD_COG_DG":
            if n in cog_flat_coords:
                lc, lr = cog_flat_coords[n]
            elif n >= 672:
                off = n - 672
                lc = off % 16
                lr = 5 + (off // 16)
            elif n >= 592:
                off = n - 592
                lc = off % 16
                lr = off // 16
            else:
                off = n - 512
                lc = off % 16
                lr = 11 + (off // 16)
            if use_7board:
                c_sx = 18.0
                c_sy = 12.6
                c_ox = (bw - 15 * c_sx) / 2.0
                c_oy = 31.0
                node_screen_pos[n] = (int(bx + c_ox + lc * c_sx), int(by + c_oy + lr * c_sy))
                continue
            elif has_midline_card and not ISO_COLLAPSE_ALL:
                c_sx = 18.0
                c_ox = (bw - 15 * c_sx) / 2.0
                node_screen_pos[n] = (int(bx + c_ox + lc * c_sx), int(by + off_y + lr * step_y))
                continue
        elif card in ("CARD_CB", "CB"):
            off = n - 1024
            lc = off % 16
            lr = off // 16
            cb_step_x = 48.0
            cb_step_y = 16.5 if use_7board else 18.0
            cb_off_x = (850 - 15 * cb_step_x) / 2.0
            cb_off_y = 32.0 if use_7board else 30.0
            sx = bx + cb_off_x + lc * cb_step_x
            sy = by + cb_off_y + lr * cb_step_y
            node_screen_pos[n] = (int(sx), int(sy))
            continue
        elif card == "CARD_MIDLINE":
            off = n - 1088
            lc = off % 5
            lr = off // 5
            m_sx = 25.0
            m_sy = 12.6 if use_7board else step_y
            m_oy = 31.0 if use_7board else off_y
            m_ox = (bw - 4 * m_sx) / 2.0
            node_screen_pos[n] = (int(bx + m_ox + lc * m_sx), int(by + m_oy + lr * m_sy))
            continue
        elif card == "CARD_PFC_BG":
            lc = int(round(float(blueprint.node_coords_3d[n, 0])))
            lr = int(round(float(blueprint.node_coords_3d[n, 1])))
            pfc_sx = 48.0
            pfc_sy = 12.2
            pfc_ox = (bw - 15 * pfc_sx) / 2.0
            pfc_oy = 32.0
            node_screen_pos[n] = (int(bx + pfc_ox + lc * pfc_sx), int(by + pfc_oy + lr * pfc_sy))
            continue
        else:
            off = n - 768
            lc = off % 16
            lr = off // 16
            if use_7board:
                m_sx = 21.0
                m_sy = 12.6
                m_ox = (bw - 15 * m_sx) / 2.0
                m_oy = 31.0
                node_screen_pos[n] = (int(bx + m_ox + lc * m_sx), int(by + m_oy + lr * m_sy))
                continue
            elif has_midline_card and not ISO_COLLAPSE_ALL:
                m_sx = 21.0
                m_ox = (bw - 15 * m_sx) / 2.0
                node_screen_pos[n] = (int(bx + m_ox + lc * m_sx), int(by + off_y + lr * step_y))
                continue

        sx = bx + off_x + lc * step_x
        sy = by + off_y + lr * step_y
        node_screen_pos[n] = (int(sx), int(sy))

    # 1. Forensic Top Ribbon HUD
    hud_rect = pygame.Rect(20, 114 if use_7board else 116, surface.get_width() - 40, 24 if use_7board else 26)
    pygame.draw.rect(surface, (20, 26, 36), hud_rect, border_radius=5)
    pygame.draw.rect(surface, (45, 60, 80), hud_rect, width=1, border_radius=5)

    vis_l_str = "ON" if board_configs["CARD_VIS_L"]["active"] else "GHOST"
    vis_r_str = "ON" if board_configs["CARD_VIS_R"]["active"] else "GHOST"
    cog_str = "ON" if board_configs["CARD_COG_DG"]["active"] else "GHOST"
    cb_str = "ON" if board_configs.get("CARD_CB", {}).get("active", False) else "GHOST"
    mid_str = "ON" if board_configs.get("CARD_MIDLINE", {}).get("active", False) else "GHOST"
    pfc_str = "ON" if board_configs.get("CARD_PFC_BG", {}).get("active", False) else "GHOST"
    mb_str = "ZOOMED" if ISO_COLLAPSE_ALL else "ON"
    hud_text = (
        f"[1]VIS_L:{vis_l_str} [2]VIS_R:{vis_r_str} [3]COG:{cog_str} [4]CB:{cb_str} [5]MID:{mid_str} [6]PFC:{pfc_str} [0]MB:{mb_str} [I]Flat"
        if has_pfc_card
        else f"[1]VIS_L:{vis_l_str} [2]VIS_R:{vis_r_str} [3]COG:{cog_str} [4]CB:{cb_str} [5]MID:{mid_str} [0]MB:{mb_str} [I]Flat"
    )
    hud_surf = f_mono_title.render(hud_text, True, (190, 225, 255))
    surface.blit(hud_surf, (hud_rect.centerx - hud_surf.get_width() // 2, hud_rect.centery - hud_surf.get_height() // 2))

    # 2. Draw Board Containers & PCB chassis
    for b_name, b_info in board_configs.items():
        if ISO_COLLAPSE_ALL and b_name != "MOTHERBOARD":
            continue
        rect = b_info["rect"]
        is_active = b_info["active"]

        if is_active:
            pygame.draw.rect(surface, (16, 22, 30), rect, border_radius=8)
            pygame.draw.rect(surface, (40, 56, 76), rect, width=1, border_radius=8)

            hdr_rect = pygame.Rect(rect.x, rect.y, rect.width, 25 if use_7board else 26)
            pygame.draw.rect(surface, (24, 33, 46), hdr_rect, border_top_left_radius=8, border_top_right_radius=8)
            pygame.draw.rect(surface, (45, 65, 90), hdr_rect, width=1, border_top_left_radius=8, border_top_right_radius=8)

            t_surf = f_mono_title.render(b_info["title"], True, b_info["accent"])
            surface.blit(t_surf, (rect.x + 10, rect.y + 6))

            b_surf = f_mono_sub.render(b_info["badge"], True, (140, 175, 215))
            surface.blit(b_surf, (rect.right - b_surf.get_width() - 10, rect.y + 7))

            # Subtle vertical midline fissure guides on bilateral boards
            if b_name in ("CARD_COG_DG", "MOTHERBOARD", "CARD_PFC_BG"):
                mx = rect.centerx
                pygame.draw.line(surface, (58, 76, 102), (mx, rect.y + 28), (mx, rect.bottom - 20), 1)

            # 16-Pin Connector bus (scaled cleanly to each card's own rect)
            if b_name == "CARD_MIDLINE":
                py = rect.bottom - 20 if use_7board else rect.bottom - 24
                pygame.draw.rect(surface, (28, 22, 42), (rect.x + 8, py - 2, rect.width - 16, 18 if use_7board else 20), border_radius=4)
                pygame.draw.rect(surface, (140, 100, 215), (rect.x + 8, py - 2, rect.width - 16, 18 if use_7board else 20), width=1, border_radius=4)
                bus_s = f_mono_pin.render("▲ VENTRAL VIAS (Z=-1)", True, (205, 165, 255))
                surface.blit(bus_s, (rect.centerx - bus_s.get_width() // 2, py + 2))
            elif b_name == "CARD_PFC_BG":
                py = rect.bottom - 20
                pygame.draw.rect(surface, (18, 38, 36), (rect.x + 10, py - 2, rect.width - 20, 18), border_radius=4)
                pygame.draw.rect(surface, (85, 200, 180), (rect.x + 10, py - 2, rect.width - 20, 18), width=1, border_radius=4)
                bus_s = f_mono_pin.render("▼ DORSAL THROUGH-BOARD VIAS (Z=+1)", True, (130, 235, 215))
                surface.blit(bus_s, (rect.centerx - bus_s.get_width() // 2, py + 2))
            elif b_name == "CARD_CB":
                pass  # Compact cerebellar strip already houses its 4 laminar rows cleanly
            elif b_name != "MOTHERBOARD":
                py = rect.bottom - 21 if use_7board else rect.bottom - 26
                c_sx = (rect.width - 40) / 15.0
                c_ox = 20.0
                if not use_7board:
                    pygame.draw.rect(surface, (22, 28, 38), (rect.x + 10, py - 4, rect.width - 20, 24), border_radius=4)
                    pygame.draw.rect(surface, (50, 65, 85), (rect.x + 10, py - 4, rect.width - 20, 24), width=1, border_radius=4)
                    for p in range(16):
                        px = rect.x + c_ox + p * c_sx
                        pygame.draw.rect(surface, (230, 185, 55), (px - 3, py, 6, 7), border_radius=2)
                    bus_s = f_mono_pin.render(f"▼ {b_info['bus_label']}", True, (215, 180, 80))
                    surface.blit(bus_s, (rect.centerx - bus_s.get_width() // 2, py + 9))
                else:
                    for p in range(16):
                        px = rect.x + c_ox + p * c_sx
                        pygame.draw.rect(surface, (230, 185, 55), (px - 2, py, 5, 4), border_radius=1)
                    bus_s = f_mono_pin.render(f"▼ {b_info['bus_label']}", True, (215, 180, 80))
                    surface.blit(bus_s, (rect.centerx - bus_s.get_width() // 2, py + 6))
            else:
                mb_sx = (rect.width - 44) / 15.0
                mb_ox = 22.0
                ny = rect.y + 26
                for p in range(16):
                    px = rect.x + mb_ox + p * mb_sx
                    pygame.draw.rect(surface, (190, 140, 255), (px - 2, ny, 4, 3), border_radius=1)
                mb_bus_lbl = "N(COG) W/E(VIS) S(CB) ▲PFC ▼MID" if has_pfc_card else "N(COG) | W/E(VIS) | S(CB) | ▼ VENTRAL(MID)"
                mb_bus_s = f_mono_pin.render(mb_bus_lbl, True, (130, 215, 180))
                surface.blit(mb_bus_s, (rect.centerx - mb_bus_s.get_width() // 2, rect.bottom - 14))
        else:
            # Ghost Slot / Unseated card chassis
            pygame.draw.rect(surface, (18, 20, 24), rect, border_radius=8)
            pygame.draw.rect(surface, (140, 105, 45), rect, width=1, border_radius=8)

            hdr_rect = pygame.Rect(rect.x, rect.y, rect.width, 25 if use_7board else 26)
            pygame.draw.rect(surface, (28, 24, 18), hdr_rect, border_top_left_radius=8, border_top_right_radius=8)
            t_surf = f_mono_title.render(f"{b_info['title'].split('•')[0]}• UNSEATED", True, (245, 195, 75))
            surface.blit(t_surf, (rect.x + 10, rect.y + 6))

            bw_badge = min(280, rect.width - 16)
            badge_r = pygame.Rect(rect.centerx - bw_badge // 2, rect.centery - 22, bw_badge, 44)
            pygame.draw.rect(surface, (25, 22, 18), badge_r, border_radius=6)
            pygame.draw.rect(surface, (215, 175, 60), badge_r, width=1, border_radius=6)
            g_s1 = f_mono_title.render("UNSEATED" if bw_badge < 180 else "CARD UNSEATED / EMPTY SLOT", True, (245, 205, 80))
            g_s2 = f_mono_sub.render("Press hotkey to seat" if bw_badge < 180 else "Press hotkey to seat card into slot bus", True, (200, 180, 140))
            surface.blit(g_s1, (badge_r.centerx - g_s1.get_width() // 2, badge_r.y + 8))
            surface.blit(g_s2, (badge_r.centerx - g_s2.get_width() // 2, badge_r.y + 24))

    # 3. Astrocyte Domain Backdrops
    named_domains = blueprint.raw_json.get("astrocyte_domains", {}) if hasattr(blueprint, "raw_json") else {}
    dom_names = list(named_domains.keys()) if isinstance(named_domains, dict) else [f"DOM_{d}" for d in range(blueprint.num_domains)]

    domain_centers = {}
    domain_rects = {}
    domain_rect_render = {}
    for d_idx, domain in enumerate(blueprint.astrocyte_domains):
        if not domain: continue
        card = blueprint.get_node_card(domain[0])
        if not board_configs.get(card, {}).get("active", True): continue

        xs = [node_screen_pos[n][0] for n in domain]
        ys = [node_screen_pos[n][1] for n in domain]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        domain_centers[d_idx] = (cx, cy)

        pad_x = 18 if ISO_COLLAPSE_ALL else (7 if use_7board else 9)
        pad_y = 16 if ISO_COLLAPSE_ALL else (5 if use_7board else 8)
        rect = pygame.Rect(min_x - pad_x, min_y - pad_y, (max_x - min_x) + pad_x * 2, (max_y - min_y) + pad_y * 2)
        domain_rects[d_idx] = rect

        gaba = env.ambient_gaba[d_idx] if (env is not None and hasattr(env, 'ambient_gaba')) else 0.0
        intensity = min(235, int((gaba / 2.0) * 235))
        domain_col = domain_colors.get(d_idx, (31, 31, 31))
        border_col = (20 + intensity // 2, 20, 20 + intensity) if intensity > 10 else (domain_col[0] + 25, domain_col[1] + 25, domain_col[2] + 35)
        dom_lbl = dom_names[d_idx] if d_idx < len(dom_names) else f"D{d_idx}"
        domain_rect_render[d_idx] = (rect, domain_col, border_col, intensity, dom_lbl)

    # 3. Gap Junction Conduits (Between domains - rendered BEHIND domain backdrops)
    if hasattr(blueprint, "syncytium_adjacency"):
        adj = blueprint.syncytium_adjacency
        for d1 in range(blueprint.num_domains):
            for d2 in range(d1 + 1, blueprint.num_domains):
                if adj[d1, d2] == 1 and d1 in domain_rects and d2 in domain_rects:
                    r1 = domain_rects[d1]
                    r2 = domain_rects[d2]

                    overlap_x_left = max(r1.left, r2.left)
                    overlap_x_right = min(r1.right, r2.right)
                    overlap_y_top = max(r1.top, r2.top)
                    overlap_y_bottom = min(r1.bottom, r2.bottom)

                    if overlap_x_left <= overlap_x_right:
                        shared_x = (overlap_x_left + overlap_x_right) // 2
                        pts_2d = [(shared_x, r1.centery), (shared_x, r2.centery)]
                    elif overlap_y_top <= overlap_y_bottom:
                        shared_y = (overlap_y_top + overlap_y_bottom) // 2
                        pts_2d = [(r1.centerx, shared_y), (r2.centerx, shared_y)]
                    else:
                        dx = abs(r1.centerx - r2.centerx)
                        dy = abs(r1.centery - r2.centery)
                        if dx > dy:
                            pts_2d = [(r1.centerx, r1.centery), (r2.centerx, r1.centery), (r2.centerx, r2.centery)]
                        else:
                            pts_2d = [(r1.centerx, r1.centery), (r1.centerx, r2.centery), (r2.centerx, r2.centery)]

                    is_open = is_cx43_bridge_open(env, blueprint, d1, d2)
                    c1_f = blueprint.get_node_card(blueprint.astrocyte_domains[d1][0]) if blueprint.astrocyte_domains[d1] else ""
                    c2_f = blueprint.get_node_card(blueprint.astrocyte_domains[d2][0]) if blueprint.astrocyte_domains[d2] else ""
                    is_compact_f = use_7board and (c1_f in ("CARD_COG_DG", "CARD_CB", "CARD_PFC_BG") or c2_f in ("CARD_COG_DG", "CARD_CB", "CARD_PFC_BG"))

                    if is_open:
                        if env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] > 0:
                            gj_col = (100, 200, 255)
                            gj_w = 5 if is_compact_f else 15
                        else:
                            gj_col = (130, 135, 155)
                            gj_w = 3 if is_compact_f else 10
                    else:
                        gj_col = (255, 50, 50)
                        gj_w = 2 if is_compact_f else 5

                    cap_r = max(gj_w // 2, 2)
                    if len(pts_2d) == 2:
                        pygame.draw.line(surface, gj_col, pts_2d[0], pts_2d[1], gj_w)
                        pygame.draw.circle(surface, gj_col, pts_2d[0], cap_r)
                        pygame.draw.circle(surface, gj_col, pts_2d[1], cap_r)
                    else:
                        pygame.draw.lines(surface, gj_col, False, pts_2d, gj_w)
                        for p in pts_2d:
                            pygame.draw.circle(surface, gj_col, p, cap_r)

    # 4. Astrocyte Domain Backdrops (Rendered over gap junction conduits)
    for d_idx, (rect, domain_col, border_col, intensity, dom_lbl) in domain_rect_render.items():
        pygame.draw.rect(surface, domain_col, rect, border_radius=6)
        pygame.draw.rect(surface, border_col, rect, width=2 if intensity > 10 else 1, border_radius=6)

        tag_s = f_dom_tag.render(dom_lbl, True, (160, 195, 230))
        tag_bg = pygame.Rect(rect.x + 4, rect.y + 2, tag_s.get_width() + 4, tag_s.get_height() + 2)
        pygame.draw.rect(surface, (14, 18, 25), tag_bg, border_radius=2)
        surface.blit(tag_s, (rect.x + 6, rect.y + 3))

    # 5. Neuron Nodes & Calcium Halos
    node_rad = 8 if ISO_COLLAPSE_ALL else (4 if use_7board else 5)
    tactile_nodes = getattr(blueprint, 'tactile_sensor_nodes', np.array([getattr(blueprint, 'idx_touch_l', -1), getattr(blueprint, 'idx_touch_r', -1)]))
    idx_bla_set_f = {n for n in (getattr(blueprint, 'idx_amygdala_bla', -1), getattr(blueprint, 'idx_amygdala_bla_r', -1)) if n >= 0}
    idx_cea_set_f = {n for n in (getattr(blueprint, 'idx_amygdala_cea', -1), getattr(blueprint, 'idx_amygdala_cea_r', -1)) if n >= 0}
    idx_lhb_lat_set_f = {n for n in (getattr(blueprint, 'idx_lhb_lateral', -1), getattr(blueprint, 'idx_lhb_lateral_r', -1)) if n >= 0}
    idx_lhb_med_set_f = {n for n in (getattr(blueprint, 'idx_lhb_medial', -1), getattr(blueprint, 'idx_lhb_medial_r', -1)) if n >= 0}
    spinal_dom_mask_f = getattr(blueprint, 'spinal_domain_mask', None)
    motor_set_f = set(blueprint.motor_nodes)
    labels_dict = blueprint.get_node_labels()
    env_inputs = getattr(env, 'inputs', np.zeros(blueprint.num_neurons)) if env is not None else np.zeros(blueprint.num_neurons)
    physio_dna = getattr(env, 'physio_dna', np.full(36, 0.5)) if env is not None else np.full(36, 0.5)

    for i in range(blueprint.num_neurons):
        card = blueprint.get_node_card(i)
        if not board_configs.get(card, {}).get("active", True): continue
        x, y = node_screen_pos[i]
        intensity = max(0, min(255, int(neuron_health[i] * 255)))
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        d_i_f = int(env.node_to_domain[i]) if (env is not None and hasattr(env, 'node_to_domain') and i < len(env.node_to_domain)) else -1
        is_cin_inh_f = (
            spinal_dom_mask_f is not None and 0 <= d_i_f < len(spinal_dom_mask_f)
            and spinal_dom_mask_f[d_i_f] and blueprint.neuron_type[i] == 1 and blueprint.node_signs[i] < 0
        )

        if i in blueprint.sensory_and_cpg_nodes:
            base_col = (100, 100, intensity)
        elif i in motor_set_f:
            base_col = (intensity, 128, 128)
        elif b_type_i == 13:
            base_col = _get_renshaw_node_color(env, blueprint, i, activations)
        elif is_cin_inh_f:
            base_col = (min(255, int(intensity * 0.90)), int(intensity * 0.38), int(intensity * 0.60))
        else:
            base_col = (150, intensity, 150)

        if i in tactile_nodes and env_inputs[i] > 0.1:
            base_col = (200, 200, 255)
        elif hasattr(blueprint, 'idx_pain_l') and i in [blueprint.idx_pain_l, getattr(blueprint, 'idx_pain_r', -1), getattr(blueprint, 'idx_stomach_cramp', -1), getattr(blueprint, 'idx_pain_int', -1)] and env_inputs[i] > 0.1:
            base_col = (255, 50, 50)
        elif i in idx_bla_set_f and activations[i] > physio_dna[10]:
            base_col = (255, 100, 100)
        elif i in idx_cea_set_f and activations[i] > physio_dna[10]:
            base_col = (255, 100, 100)
        elif i in idx_lhb_lat_set_f or i in idx_lhb_med_set_f:
            h_t_idx = 4 if i in idx_lhb_lat_set_f else 5
            h_t_val = float(env.lhb_state[h_t_idx]) if (env is not None and hasattr(env, 'lhb_state') and len(env.lhb_state) > h_t_idx) else 0.0
            if activations[i] > 0.5 or env_inputs[i] > 0.25:
                base_col = (255, 65, 185)   # Anti-Reward Bursting (Crimson-Magenta)
            elif env_inputs[i] < -0.1 or h_t_val > 0.45:
                base_col = (135, 95, 255)   # Hyperpolarized / CaV3.1 T-Type Primed (Rebound Violet-Blue)
            else:
                base_col = (195, 115, 210)  # Resting LHb (Rose-Violet)

        pygame.draw.circle(surface, base_col, (x, y), node_rad)
        if b_type_i == 13:
            pygame.draw.circle(surface, (255, 180, 60), (x, y), node_rad + 1, width=1)

        if activations[i] > 0.5 or env_inputs[i] > 0.5:
            pygame.draw.circle(surface, (255, 255, 255), (x, y), max(1, node_rad // 2))

        if env is not None and hasattr(env, 'calcium') and env.calcium[i] > 0.05:
            c_int = min(1.0, env.calcium[i] / 1.5)
            c_col = (0, int(c_int * 255), int(c_int * 255))
            pygame.draw.circle(surface, c_col, (x, y), node_rad + 2, width=1)

        if env is not None and hasattr(env, 'ecb_2ag') and env.ecb_2ag[i] > 0.15:
            pygame.draw.circle(surface, (255, 210, 50), (x, y), node_rad + 4, width=1)

    # 6. Chemical Telemetry Pods (DA, 5HT, NE, ACh)
    if env is not None and hasattr(env, 'dopamine'):
        chem_colors = CHEM_COLORS
        chem_maxes = CHEM_MAXES
        for d_idx, (cx, cy) in domain_centers.items():
            levels = [env.dopamine[d_idx], env.serotonin[d_idx], env.norepinephrine[d_idx], env.acetylcholine[d_idx]]
            bar_w = 4 if ISO_COLLAPSE_ALL else 2
            max_h = 13 if ISO_COLLAPSE_ALL else 7
            total_w = 4 * bar_w + 3
            pod_x = cx - total_w // 2
            pod_y = cy - max_h // 2
            pygame.draw.rect(surface, (10, 14, 20), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2))
            pygame.draw.rect(surface, (50, 65, 85), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2), 1)
            for k, lvl in enumerate(levels):
                norm_lvl = lvl / chem_maxes[k]
                h = int(min(1.0, max(0.0, norm_lvl)) * max_h)
                if h > 0:
                    pygame.draw.rect(surface, chem_colors[k], (pod_x + k * (bar_w + 1), pod_y + (max_h - h), bar_w, h))

    # 7. Synaptic Highways (Intra-board and Inter-board rendered on top of nodes; sign-coded WM & Renshaw loops)
    for i in range(blueprint.num_neurons):
        card_i = blueprint.get_node_card(i)
        if not board_configs.get(card_i, {}).get("active", True): continue
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        for j in range(blueprint.num_neurons):
            w = weights[i * blueprint.num_neurons + j]
            b_type_j = int(blueprint.node_biophysics_type[j]) if hasattr(blueprint, 'node_biophysics_type') else 0
            is_spinal_loop = (b_type_i == 13 or b_type_j == 13 or (blueprint.node_signs[i] < 0 and j in motor_set_f))
            w_thresh = 0.12 if is_spinal_loop else 0.35
            if abs(w) > w_thresh:
                card_j = blueprint.get_node_card(j)
                if not board_configs.get(card_j, {}).get("active", True): continue
                thickness = max(1, min(4, int(abs(w) * 2.5)))
                is_active = activations[i] > 0.5
                is_inter = (card_i != card_j)
                col = _get_synapse_color(blueprint, i, is_active, inter_card=is_inter)
                if is_inter and is_active:
                    thickness = max(2, thickness)
                off_px = 3.0 if (b_type_i == 13 and j in motor_set_f) else (-3.0 if (i in motor_set_f and b_type_j == 13) else 0.0)

                p1 = node_screen_pos[i]
                p2 = node_screen_pos[j]
                draw_directional_synapse(surface, col, p1, p2, thickness, offset_px=off_px)

    # 8. Anatomical Badges Pass (with vertical staggering + Renshaw RC tags)
    for i in range(blueprint.num_neurons):
        card = blueprint.get_node_card(i)
        if not board_configs.get(card, {}).get("active", True): continue
        b_type_i = int(blueprint.node_biophysics_type[i]) if hasattr(blueprint, 'node_biophysics_type') else 0
        if i in labels_dict:
            x, y = node_screen_pos[i]
            lbl_text = labels_dict[i]
            col = (200, 200, 200)
            if "smell_food" in lbl_text: col = (150, 255, 150)
            elif "smell_bird" in lbl_text: col = (255, 100, 100)
            elif "touch" in lbl_text: col = (200, 200, 255)
            elif "pain" in lbl_text or "cramp" in lbl_text: col = (255, 50, 50)
            elif "out" in lbl_text: col = (255, 255, 255)
            elif "amyg" in lbl_text: col = (255, 120, 120)
            elif "lhb" in lbl_text: col = (255, 140, 220)
            elif lbl_text in ["hunger", "sated", "cpg"]: col = (255, 200, 100)

            if "out" in lbl_text:
                y_offset = (14 if (i % 2 == 0) else 24) if ISO_COLLAPSE_ALL else (10 if (i % 2 == 0) else 18)
            else:
                y_offset = (-16 if (i % 2 == 0) else -26) if ISO_COLLAPSE_ALL else (-12 if (i % 2 == 0) else -21)

            lbl_surf = f_node_lbl.render(lbl_text, True, col)
            badge_bg = pygame.Rect(x - lbl_surf.get_width() // 2 - 2, y + y_offset - 1, lbl_surf.get_width() + 4, lbl_surf.get_height() + 2)
            pygame.draw.rect(surface, (14, 18, 25), badge_bg, border_radius=2)
            surface.blit(lbl_surf, (x - lbl_surf.get_width() // 2, y + y_offset))
        elif b_type_i == 13:
            x, y = node_screen_pos[i]
            y_off_rc = -14 if ISO_COLLAPSE_ALL else -11
            rc_surf = f_node_lbl.render("RC", True, (255, 185, 65))
            badge_bg = pygame.Rect(x - rc_surf.get_width() // 2 - 2, y + y_off_rc - 1, rc_surf.get_width() + 4, rc_surf.get_height() + 2)
            pygame.draw.rect(surface, (14, 18, 25), badge_bg, border_radius=2)
            surface.blit(rc_surf, (x - rc_surf.get_width() // 2, y + y_off_rc))

    # 9. Bottom Legend Ribbon
    leg_rect = pygame.Rect(20, 958, surface.get_width() - 40, 26)
    pygame.draw.rect(surface, (20, 26, 36), leg_rect, border_radius=5)
    pygame.draw.rect(surface, (45, 60, 80), leg_rect, width=1, border_radius=5)
    num_boards = len(board_configs)
    leg_text = (
        f"MOTHERBOARD ZOOMED (16x16) | [0] Restore {num_boards}-Board | [I] 3D Iso | WM:Wht/Rose | RC:Amber | Gold:2-AG"
        if ISO_COLLAPSE_ALL
        else f"{num_boards} BOARDS | [I] 3D Iso | [1-{num_boards - 1}] Toggle Cards | [0] Zoom MB | WM:Wht(Exc)/Rose(Inh) | RC:Amber | Gold:2-AG"
    )
    leg_surf = f_mono_sub.render(leg_text, True, (160, 190, 215))
    surface.blit(leg_surf, (leg_rect.centerx - leg_surf.get_width() // 2, leg_rect.centery - leg_surf.get_height() // 2))

def draw_retina_grid(surface, activations, calcium, x, y, label):
    f_lbl = get_cached_font(11, bold=True, mono=True)
    surface.blit(f_lbl.render(label, True, (140, 215, 185)), (x, y - 16))
    
    cell_size = 11
    margin = 2
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            act = activations[idx] if idx < len(activations) else 0.0
            calc = calcium[idx] if idx < len(calcium) else 0.0
            
            # Match horizontal orientation of old brain map view [C]:
            # Subtracting c from 7 flips column so left in world is left on screen
            visual_col = 7 - c
            cx = x + visual_col * (cell_size + margin)
            cy = y + r * (cell_size + margin)
            
            fill = (220, 255, 220) if act > 0.5 else (18, 23, 31)
            pygame.draw.rect(surface, fill, (cx, cy, cell_size, cell_size))
            
            calc_int = min(1.0, max(0.0, calc / 1.5))
            if calc_int > 0.05:
                border_col = (0, int(220 * calc_int), 255)
                pygame.draw.rect(surface, border_col, (cx, cy, cell_size, cell_size), width=max(1, cell_size // 4))
            else:
                pygame.draw.rect(surface, (36, 46, 58), (cx, cy, cell_size, cell_size), width=1)

def draw_metric_bar(surface, x, y, w, h, value, max_val, color, label):
    ratio = max(0.0, min(1.0, value / max_val)) if max_val > 0 else 0.0
    bg_rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (24, 30, 42), bg_rect, border_radius=4)
    if ratio > 0.0:
        fill_rect = pygame.Rect(x, y, max(2, int(w * ratio)), h)
        pygame.draw.rect(surface, color, fill_rect, border_radius=4)
    pygame.draw.rect(surface, (45, 58, 80), bg_rect, width=1, border_radius=4)
    
    if label:
        f_bar = get_cached_font(11, bold=True)
        lbl_surf = f_bar.render(label, True, (240, 245, 255))
        surface.blit(lbl_surf, (x + 6, y + (h - lbl_surf.get_height()) // 2))

def draw_dg_raster(surface, cells, x, y):
    node_rad = 8
    col_spacing = 31
    row_spacing = 24
    for i in range(32):
        r = i // 8
        c = i % 8
        nx = x + c * col_spacing + 12
        ny = y + r * row_spacing + 12
        is_abgc = (i >= 16)
        is_spiking = (i < len(cells) and cells[i] > 0.5)
        
        base_color = (255, 175, 40) if is_abgc else (70, 150, 245)
        fill_color = (255, 255, 230) if is_spiking else (base_color[0]//4, base_color[1]//4, base_color[2]//4)
        
        pygame.draw.circle(surface, fill_color, (nx, ny), node_rad)
        pygame.draw.circle(surface, (255, 255, 255) if is_spiking else base_color, (nx, ny), node_rad, width=2 if is_abgc else 1)

def draw_oscilloscope(surface, x, y, w, h, history):
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (12, 17, 24), rect, border_radius=4)
    pygame.draw.rect(surface, (35, 48, 68), rect, width=1, border_radius=4)
    cy = y + h // 2
    pygame.draw.line(surface, (25, 38, 52), (x, cy), (x + w, cy), 1)
    
    if history and len(history) >= 2:
        num_pts = len(history)
        pts = [(x + int(i * (w / max(1, num_pts - 1))), cy - int(history[i] * (h // 2 - 8))) for i in range(num_pts)]
        pygame.draw.lines(surface, (0, 240, 200), False, pts, 2)
        last_pt = pts[-1]
        pygame.draw.circle(surface, (255, 255, 255), last_pt, 3)
        pygame.draw.circle(surface, (0, 240, 200), last_pt, 5, 1)

def draw_reflex_chip(surface, x, y, w, h, text, is_active, active_col):
    rect = pygame.Rect(x, y, w, h)
    if is_active:
        fill = (active_col[0] // 3, active_col[1] // 3, active_col[2] // 3)
        border = active_col
        text_col = (255, 255, 255)
    else:
        fill = (20, 26, 36)
        border = (40, 50, 70)
        text_col = (110, 130, 155)
    pygame.draw.rect(surface, fill, rect, border_radius=4)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=4)
    
    f_chip = get_cached_font(11, bold=True)
    t_surf = f_chip.render(text, True, text_col)
    surface.blit(t_surf, (x + (w - t_surf.get_width()) // 2, y + (h - t_surf.get_height()) // 2))

def draw_bite_meter(surface, x, y, w, h, bite_val):
    bg_rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (24, 30, 42), bg_rect, border_radius=4)
    ratio = max(0.0, min(1.0, bite_val))
    fill_col = (60, 240, 110) if bite_val > 0.08 else (110, 130, 155)
    if ratio > 0.0:
        fill_rect = pygame.Rect(x, y, max(2, int(w * ratio)), h)
        pygame.draw.rect(surface, fill_col, fill_rect, border_radius=4)
    pygame.draw.rect(surface, (45, 58, 80), bg_rect, width=1, border_radius=4)
    
    tx = x + int(w * 0.08)
    pygame.draw.line(surface, (255, 80, 80), (tx, y - 2), (tx, y + h + 2), 2)
    
    f_bar = get_cached_font(11, bold=True)
    status_str = "BITING [FEEDING UNLOCKED]" if bite_val > 0.08 else "JAW IDLE"
    lbl_surf = f_bar.render(f"OUT_BITE: {bite_val:.3f} | {status_str}", True, (240, 245, 255))
    surface.blit(lbl_surf, (x + 6, y + (h - lbl_surf.get_height()) // 2))

def draw_pill(surface, x, y, w, h, text, border_col):
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (20, 26, 36), rect, border_radius=4)
    pygame.draw.rect(surface, border_col, rect, width=1, border_radius=4)
    f_pill = get_cached_font(11, bold=True)
    t_surf = f_pill.render(text, True, border_col)
    surface.blit(t_surf, (x + (w - t_surf.get_width()) // 2, y + (h - t_surf.get_height()) // 2))


def draw_wind_indicator(surface, env, cx, cy, radius=26):
    """Draws an arena wind compass with an arrow pointing downwind and sized by wind strength."""
    if env is None:
        return
    wind_vec = getattr(env, 'wind_vec', None)
    wx = float(wind_vec[0]) if (wind_vec is not None and len(wind_vec) >= 2) else 0.0
    wy = float(wind_vec[1]) if (wind_vec is not None and len(wind_vec) >= 2) else 0.0
    mag = math.hypot(wx, wy)

    # Translucent dark circular badge so the compass remains readable at both noon and midnight
    badge_size = (radius * 2) + 8
    badge = pygame.Surface((badge_size, badge_size), pygame.SRCALPHA)
    bc = badge_size // 2
    pygame.draw.circle(badge, (12, 18, 28, 175), (bc, bc), radius)
    rim_col = (90, 210, 245, 220) if mag > 1e-4 else (110, 125, 145, 170)
    pygame.draw.circle(badge, rim_col, (bc, bc), radius, 2)
    # Subtle cardinal ticks
    for tick_ang in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
        tx1 = bc + math.cos(tick_ang) * (radius - 4)
        ty1 = bc + math.sin(tick_ang) * (radius - 4)
        tx2 = bc + math.cos(tick_ang) * (radius - 1)
        ty2 = bc + math.sin(tick_ang) * (radius - 1)
        pygame.draw.line(badge, (140, 165, 190, 140), (int(tx1), int(ty1)), (int(tx2), int(ty2)), 1)
    surface.blit(badge, (int(cx - bc), int(cy - bc)))

    f_lbl = get_cached_font(10, bold=True)
    if mag < 1e-4:
        pygame.draw.circle(surface, (150, 165, 180), (int(cx), int(cy)), 3)
        lbl = f_lbl.render("WIND CALM", True, (170, 185, 200))
    else:
        ux = wx / mag
        uy = wy / mag
        strength_clamped = min(1.5, mag)
        # Total arrow span scales proportionally with wind strength (light breeze vs strong wind)
        half_len = 5.0 + (12.0 * strength_clamped)
        head_len = 5.0 + (4.0 * strength_clamped)
        head_half_w = 3.5 + (2.5 * strength_clamped)
        shaft_w = 3 if mag >= 0.75 else 2
        arrow_col = (80, 245, 255) if mag >= 0.75 else (120, 210, 245)

        tip_x = cx + (ux * half_len)
        tip_y = cy + (uy * half_len)
        tail_x = cx - (ux * half_len)
        tail_y = cy - (uy * half_len)

        base_x = tip_x - (ux * head_len)
        base_y = tip_y - (uy * head_len)
        perp_x = -uy
        perp_y = ux
        left_pt = (int(base_x + perp_x * head_half_w), int(base_y + perp_y * head_half_w))
        right_pt = (int(base_x - perp_x * head_half_w), int(base_y - perp_y * head_half_w))

        pygame.draw.line(surface, arrow_col, (int(tail_x), int(tail_y)), (int(base_x), int(base_y)), shaft_w)
        pygame.draw.polygon(surface, arrow_col, [(int(tip_x), int(tip_y)), left_pt, right_pt])
        lbl = f_lbl.render(f"WIND {mag:.1f}", True, arrow_col)

    surface.blit(lbl, (int(cx - (lbl.get_width() // 2)), int(cy + radius + 3)))


def _compute_active_sleep_telemetry(env, blueprint):
    """Computes active-domain Process S/C sleep telemetry aligned with core/physiology_engine.py."""
    num_doms = getattr(blueprint, 'num_domains', len(env.adenosine_pool))
    dom_list = getattr(blueprint, 'astrocyte_domains', [])
    allowed = getattr(env, 'allowed_node_mask', None)
    act_doms = []
    for d in range(min(num_doms, len(env.adenosine_pool))):
        if d < len(dom_list) and allowed is not None:
            if any(allowed[n] for n in dom_list[d] if 0 <= n < len(allowed)):
                act_doms.append(d)
        else:
            act_doms.append(d)
    if not act_doms:
        act_doms = list(range(len(env.adenosine_pool)))

    act_ado = float(np.mean(env.adenosine_pool[act_doms])) if len(env.adenosine_pool) > 0 else 0.0
    a1_act = float(np.mean(env.a1_receptors[act_doms])) if (hasattr(env, 'a1_receptors') and len(env.a1_receptors) > 0) else 0.0
    mel = float(env.melatonin[0]) if (hasattr(env, 'melatonin') and len(env.melatonin) > 0) else 0.0
    phi = float(env.circadian_phase[0]) if (hasattr(env, 'circadian_phase') and len(env.circadian_phase) > 0) else 0.0

    psi_c = phi + 1.8305
    c_alert = -(
        0.97 * math.sin(psi_c)
        + 0.22 * math.sin(2.0 * psi_c)
        + 0.07 * math.sin(3.0 * psi_c)
        + 0.03 * math.sin(4.0 * psi_c)
        + 0.001 * math.sin(5.0 * psi_c)
    )
    dna = getattr(env, 'physio_dna', blueprint.physio_start)
    emb_dur = max(1.0, float(dna[18]))
    juv_dur = max(1.0, float(dna[19]))
    p_circ_amp = float(dna[37]) if (len(dna) > 37 and dna[37] > 0.0) else float(blueprint.physio_start[37])
    circ_mid = emb_dur + (0.5 * juv_dur)
    circ_k = 6.0 / max(100.0, juv_dur)
    t_lived = float(getattr(env, 'frames_lived', 0))
    m_circ = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, circ_k * (t_lived - circ_mid)))))
    circ_scale = (p_circ_amp / 0.12) * (0.25 + (0.75 * m_circ))

    circ_wake_pos = max(0.0, 0.50 + (0.50 * c_alert))
    circ_orexin = (0.25 + (0.75 * m_circ)) * 0.55 * circ_wake_pos * (1.0 - (0.80 * mel))
    ghr = float(env.satiety_ghrelin[0]) if (hasattr(env, 'satiety_ghrelin') and len(env.satiety_ghrelin) > 0) else 0.0
    lep = float(env.satiety_leptin[0]) if (hasattr(env, 'satiety_leptin') and len(env.satiety_leptin) > 0) else 0.5
    cck = float(env.satiety_cck[0]) if (hasattr(env, 'satiety_cck') and len(env.satiety_cck) > 0) else 0.0
    emg_orx = float(env.iprgc_melanopsin[1]) if (hasattr(env, 'iprgc_melanopsin') and len(env.iprgc_melanopsin) >= 2) else 0.0
    metab_orexin = (ghr * 0.65) + ((1.0 - lep) * 0.35) - (cck * 0.25)
    orexin_lvl = max(0.0, min(1.0, max(circ_orexin, (0.35 * circ_orexin) + metab_orexin) + emg_orx))

    eff_c_alert = (c_alert * (1.0 - (0.35 * mel))) - (0.30 * mel)
    p_sleep = float(getattr(blueprint, 'sleep_threshold', 50.0))
    hist_lvl = min(1.0, 0.40 * (1.0 - mel) + 0.60 * orexin_lvl)
    h_upper = max(25.0, p_sleep + (16.0 * circ_scale * eff_c_alert) + (orexin_lvl * 40.0) + (hist_lvl * 30.0) - (mel * 26.0))
    h_lower = max(7.5, 18.0 + (12.0 * circ_scale * c_alert) - (6.0 * mel))

    a2a_drive = ((act_ado * act_ado) / ((act_ado * act_ado) + (42.0 * 42.0))) * 100.0 if act_ado > 0.0 else 0.0
    mean_5ht = float(np.mean(env.serotonin)) if (hasattr(env, 'serotonin') and len(env.serotonin) > 0) else 0.0
    type2_drive = a2a_drive * (1.0 + (0.40 * min(1.0, mean_5ht)))
    pressure_pct = max(0.0, min(1.0, max(act_ado, type2_drive) / max(25.0, h_upper)))

    phi_mod = phi % (2.0 * math.pi)
    if c_alert >= 0.75:
        phase_tag = "WMZ (EVENING)"
    elif c_alert <= -0.75:
        phase_tag = "CBTmin (NIGHT)"
    elif phi_mod < 0.52:
        phase_tag = "DAWN"
    elif 2.85 <= phi_mod < 3.65:
        phase_tag = "DUSK"
    elif phi_mod >= math.pi:
        phase_tag = "NIGHT"
    else:
        phase_tag = "DAY"

    vlpo = getattr(env, 'vlpo_state', np.zeros(5, dtype=np.int32))
    if len(vlpo) > 0 and vlpo[0] == 2:
        state_lbl = "BI-REM"
    elif len(vlpo) > 0 and vlpo[0] == 1:
        state_lbl = "BI-NREM"
    elif len(vlpo) >= 5 and vlpo[3] > 0:
        state_lbl = "USWS:L"
    elif len(vlpo) >= 5 and vlpo[4] > 0:
        state_lbl = "USWS:R"
    else:
        state_lbl = "AWAKE"

    rem_arr = getattr(env, 'rem_ach', None)
    inos_val = float(rem_arr[3]) if (rem_arr is not None and len(rem_arr) >= 6) else 0.0
    a1_upreg = float(rem_arr[4]) if (rem_arr is not None and len(rem_arr) >= 6) else 0.0

    return {
        "act_ado": act_ado,
        "a1_act": a1_act,
        "h_upper": h_upper,
        "h_lower": h_lower,
        "pressure_pct": pressure_pct,
        "c_alert": c_alert,
        "phase_tag": phase_tag,
        "state_lbl": state_lbl,
        "mel": mel,
        "inos": inos_val,
        "a1_upreg": a1_upreg,
        "n_act_doms": len(act_doms),
    }

def draw_three_panel_anatomical_display(dash_surface, env, blueprint, width, shm_ctx=None, shm_slot=0, cpg_history=None):
    dash_surface.fill((14, 18, 25))
    
    if shm_ctx is not None:
        sensory = shm_ctx.sensory_ring[shm_slot]
        axon_vis = shm_ctx.callosum_l2r_ring[shm_slot]
        axon_cog = shm_ctx.callosum_r2l_ring[shm_slot]
        egress = shm_ctx.egress_ring[shm_slot]
        
        tick = int(sensory[0])
        hp = float(sensory[6])
        stomach = float(sensory[5])
        max_stomach = float(getattr(blueprint, 'max_stomach', 6000.0))
        is_asleep = int(egress[0]) == 1
        
        vis_activations = axon_vis[:64]
        vis_calcium = np.zeros(64)
        right_eye_act = axon_vis[64:128] if len(axon_vis) >= 128 else axon_vis[:64]
        right_eye_calc = np.zeros(64)
        sac_ach = float(np.mean(np.abs(axon_vis[:32]))) * 2.0
        sac_gaba = float(np.mean(np.abs(axon_vis[32:64]))) * 1.5
        muller_clearance = max(0.0, 1.0 - float(np.max(np.abs(axon_vis[:64]))) * 0.3)
        retinal_gaba = sac_gaba * 0.8
        excitotoxicity_alert = bool(np.max(np.abs(axon_vis[:64])) > 1.8)
        
        dg_cells = axon_cog[:32]
        dg_spikes = int(np.count_nonzero(dg_cells > 0.5))
        mc_cells = axon_cog[32:48]
        mc_spikes = int(np.count_nonzero(mc_cells > 0.5))
        basket_gaba = min(1.0, dg_spikes * 0.25)
        hunger_val = float(axon_cog[51]) if len(axon_cog) > 51 else max(0.0, 1.0 - stomach / max_stomach)
        fear_val = float(axon_cog[52]) if len(axon_cog) > 52 else float(sensory[15])
        sleep_pressure = float(axon_cog[53]) if len(axon_cog) > 53 else (0.8 if is_asleep else 0.2)
        sun_int_shm = float(sensory[7]) if len(sensory) > 7 else (0.0 if is_asleep else 1.0)
        scn_is_night = (sun_int_shm <= 0.001)
        bla_val = fear_val
        cea_val = fear_val * 0.9
        sated_val = max(0.0, min(1.0, stomach / max_stomach))
        lhb_lat_val = 0.0
        lhb_med_val = 0.0
        lhb_expect = 0.0
        lhb_ht = 0.0
        lhb_k_mm = 3.0
        mean_2ag = 0.0
        max_2ag = 0.0
        mean_ip3 = 0.0
        mean_lactate = 0.5
        mean_dser = 0.35
        mean_bcm_theta = 0.14
        occ_1a = 0.58
        occ_2a = 0.05
        
        cpg_period = int(getattr(blueprint, 'cpg_period', 16))
        cpg_phase = tick * (2.0 * math.pi / float(cpg_period))
        cpg_osc = math.sin(cpg_phase)
        if cpg_history is not None:
            cpg_history.append(cpg_osc)
            if len(cpg_history) > 60:
                cpg_history.pop(0)
        cpg_node_act = max(0.0, cpg_osc)
        rc_l_act, rc_r_act = 0.0, 0.0
        rc_switch_lbl, rc_switch_col = "BASAL (1.0x)", (140, 175, 210)
        g34_rho0, g35_rc = 0.25, 1.00
        tr_ml, tr_mr = 0.0, 0.0
        cin_l_act, cin_r_act = 0.0, 0.0
        mot_2ag, mot_a1_dse, kcc2_gain = 0.0, 0.0, 1.0
        shunt_l, shunt_r = 0.0, 0.0
        exc_l_drv, exc_r_drv = 0.0, 0.0
        
        touch_l = bool(sensory[11] > 0.5)
        touch_r = bool(sensory[12] > 0.5)
        pain_l = bool(sensory[13] > 0.5)
        pain_r = bool(sensory[14] > 0.5)
        bird_strike = bool(sensory[15] > 0.5)
        
        motor_l = float(egress[3])
        motor_r = float(egress[4])
        num_m = int(egress[2])
        bite_val = float(egress[5]) if num_m >= 3 else 0.0
        total_eggs = 0
        oes_stage = int(sensory[EXT_OESTRUS_STAGE]) if len(sensory) > EXT_OESTRUS_STAGE else OESTRUS_DIOESTRUS
        oes_phase = float(sensory[EXT_OESTRUS_PHASE]) if len(sensory) > EXT_OESTRUS_PHASE else 0.0
    else:
        tick = env.frames_lived
        hp = float(env.worm_health[0])
        stomach = float(env.stomach[0])
        max_stomach = float(env.max_stomach)
        is_asleep = bool(env.vlpo_state[0] > 0)
        
        left_eye_indices = getattr(blueprint, 'idx_eye_l', 0)
        right_eye_indices = getattr(blueprint, 'idx_eye_r', 256) if blueprint.num_neurons >= 320 else 0
        vis_activations = env.activations[left_eye_indices : left_eye_indices + 64] if len(env.activations) >= left_eye_indices + 64 else env.activations[:min(64, len(env.activations))]
        vis_calcium = env.calcium[left_eye_indices : left_eye_indices + 64] if len(env.calcium) >= left_eye_indices + 64 else env.calcium[:min(64, len(env.calcium))]
        right_eye_act = env.activations[right_eye_indices : right_eye_indices + 64] if len(env.activations) >= right_eye_indices + 64 else vis_activations
        right_eye_calc = env.calcium[right_eye_indices : right_eye_indices + 64] if len(env.calcium) >= right_eye_indices + 64 else vis_calcium
        
        vis_dom = 0 if blueprint.num_domains > 0 else 0
        sac_ach = float(env.acetylcholine[vis_dom]) if len(env.acetylcholine) > vis_dom else 0.5
        sac_gaba = float(env.ambient_gaba[vis_dom]) if len(env.ambient_gaba) > vis_dom else 0.4
        muller_clearance = max(0.0, min(1.0, 1.0 - float(np.mean(vis_calcium)) / 2.0))
        retinal_gaba = float(env.ambient_gaba[vis_dom]) if len(env.ambient_gaba) > vis_dom else 0.3
        excitotoxicity_alert = bool(np.max(vis_calcium) > 2.0)
        
        # Cognitive Core (Dentate Gyrus Mature, abGC, and Hilar Mossy Cells — supports unified v10 & split L/R v11)
        named_doms = getattr(blueprint, 'named_domains', {})
        c1_nodes = list(named_doms.get('CORE1', [])) or (list(named_doms.get('CORE1_L', [])) + list(named_doms.get('CORE1_R', [])))
        c2_nodes = list(named_doms.get('CORE2', [])) or (list(named_doms.get('CORE2_L', [])) + list(named_doms.get('CORE2_R', [])))
        c3_nodes = list(named_doms.get('CORE3', [])) or (list(named_doms.get('CORE3_L', [])) + list(named_doms.get('CORE3_R', [])))

        cog_dom_names = [k for k in ('CORE1', 'CORE2', 'CORE3', 'CORE1_L', 'CORE1_R', 'CORE2_L', 'CORE2_R', 'CORE3_L', 'CORE3_R') if k in named_doms]
        cog_doms = [blueprint.domain_name_to_idx[k] for k in cog_dom_names if hasattr(blueprint, 'domain_name_to_idx') and k in blueprint.domain_name_to_idx]

        dg_mature_nodes = c1_nodes if c1_nodes else list(range(512, min(592, blueprint.num_neurons)))
        dg_abgc_nodes = c2_nodes if c2_nodes else list(range(592, min(672, blueprint.num_neurons)))
        mc_nodes_all = c3_nodes if c3_nodes else list(range(672, min(768, blueprint.num_neurons)))

        dg_mature_sample = dg_mature_nodes[:16]
        dg_abgc_sample = dg_abgc_nodes[:16]
        mc_sample = mc_nodes_all[:16]

        dg_cells_mature = env.activations[dg_mature_sample] if len(dg_mature_sample) > 0 else np.zeros(16)
        dg_cells_abgc = env.activations[dg_abgc_sample] if len(dg_abgc_sample) > 0 else np.zeros(16)
        dg_cells = np.concatenate([dg_cells_mature, dg_cells_abgc])
        dg_spikes = int(np.count_nonzero(dg_cells > 0.5))

        mc_cells = env.activations[mc_sample] if len(mc_sample) > 0 else np.zeros(16)
        mc_spikes = int(np.count_nonzero(mc_cells > 0.5))

        # Real biophysical ambient GABA feedback pool on the cognitive board
        cog_doms = [d for d in cog_doms if d >= 0 and hasattr(env, 'ambient_gaba') and d < len(env.ambient_gaba)]
        if cog_doms:
            basket_gaba = min(1.0, float(np.mean([env.ambient_gaba[d] for d in cog_doms])))
        else:
            basket_gaba = min(1.0, dg_spikes * 0.25)
        
        idx_hunger = getattr(blueprint, 'idx_hunger_hypothalamus', -1)
        idx_sated = getattr(blueprint, 'idx_sated', -1)
        idx_bla = getattr(blueprint, 'idx_amygdala_bla', -1)
        idx_cea = getattr(blueprint, 'idx_amygdala_cea', -1)
        idx_bla_r = getattr(blueprint, 'idx_amygdala_bla_r', -1)
        idx_cea_r = getattr(blueprint, 'idx_amygdala_cea_r', -1)
        idx_lhb_lat = getattr(blueprint, 'idx_lhb_lateral', -1)
        idx_lhb_med = getattr(blueprint, 'idx_lhb_medial', -1)
        idx_lhb_lat_r = getattr(blueprint, 'idx_lhb_lateral_r', -1)
        idx_lhb_med_r = getattr(blueprint, 'idx_lhb_medial_r', -1)
        
        hunger_val = float(env.inputs[idx_hunger]) if idx_hunger >= 0 else max(0.0, 1.0 - stomach / max_stomach)
        sated_val = float(env.inputs[idx_sated]) if idx_sated >= 0 else max(0.0, min(1.0, stomach / max_stomach))
        bla_val = max(
            float(env.activations[idx_bla]) if idx_bla >= 0 else 0.0,
            float(env.activations[idx_bla_r]) if idx_bla_r >= 0 else 0.0
        )
        cea_val = max(
            float(env.activations[idx_cea]) if idx_cea >= 0 else 0.0,
            float(env.activations[idx_cea_r]) if idx_cea_r >= 0 else 0.0
        )
        lhb_lat_val = max(
            min(1.0, max(float(env.calcium[idx_lhb_lat]) / 1.2, max(0.0, float(env.inputs[idx_lhb_lat])))) if (idx_lhb_lat >= 0 and env.allowed_node_mask[idx_lhb_lat]) else 0.0,
            min(1.0, max(float(env.calcium[idx_lhb_lat_r]) / 1.2, max(0.0, float(env.inputs[idx_lhb_lat_r])))) if (idx_lhb_lat_r >= 0 and env.allowed_node_mask[idx_lhb_lat_r]) else 0.0
        )
        lhb_med_val = max(
            min(1.0, max(float(env.calcium[idx_lhb_med]) / 1.2, max(0.0, float(env.inputs[idx_lhb_med])))) if (idx_lhb_med >= 0 and env.allowed_node_mask[idx_lhb_med]) else 0.0,
            min(1.0, max(float(env.calcium[idx_lhb_med_r]) / 1.2, max(0.0, float(env.inputs[idx_lhb_med_r])))) if (idx_lhb_med_r >= 0 and env.allowed_node_mask[idx_lhb_med_r]) else 0.0
        )
        lhb_expect = float(env.lhb_state[0]) if hasattr(env, 'lhb_state') and len(env.lhb_state) > 0 else 0.0
        if hasattr(env, 'lhb_state') and len(env.lhb_state) >= 6:
            med_unlocked = (idx_lhb_med >= 0 and env.allowed_node_mask[idx_lhb_med])
            lhb_ht = float(max(env.lhb_state[4], env.lhb_state[5])) if med_unlocked else float(env.lhb_state[4])
        else:
            lhb_ht = 0.0
        lhb_dom = int(env.node_to_domain[idx_lhb_lat]) if (idx_lhb_lat >= 0 and hasattr(env, 'node_to_domain') and idx_lhb_lat < len(env.node_to_domain)) else (8 if blueprint.num_domains > 8 else 0)
        lhb_k_mm = float(env.domain_potassium[lhb_dom]) if hasattr(env, 'domain_potassium') and len(env.domain_potassium) > lhb_dom else 4.0
        mean_2ag = float(np.mean(env.ecb_2ag)) if hasattr(env, 'ecb_2ag') else 0.0
        max_2ag = float(np.max(env.ecb_2ag)) if hasattr(env, 'ecb_2ag') else 0.0
        mean_ip3 = float(np.mean(env.domain_ip3)) if hasattr(env, 'domain_ip3') else 0.0
        mean_lactate = float(np.mean(env.domain_lactate)) if hasattr(env, 'domain_lactate') else 0.5
        if hasattr(env, 'domain_d_serine') and len(env.domain_d_serine) > 0:
            non_motor = ~blueprint.motor_domain_mask if hasattr(blueprint, 'motor_domain_mask') and np.any(~blueprint.motor_domain_mask) else np.ones(len(env.domain_d_serine), dtype=bool)
            mean_dser = float(np.mean(env.domain_d_serine[non_motor]))
        else:
            mean_dser = 0.35
        o_syn_vis = (mean_dser / (mean_dser + 0.35)) / (1.0 + 0.65 * max(0.0, mean_dser - 1.25))
        mean_bcm_theta = max(0.06, min(0.42, 0.14 + 0.24 * (0.50 - o_syn_vis)))
        s_mean = max(0.0, float(np.mean(env.serotonin))) if hasattr(env, 'serotonin') else 0.30
        g_1a = float(env.physio_dna[24]) if (hasattr(env, 'physio_dna') and len(env.physio_dna) > 24 and env.physio_dna[24] > 0.0) else 1.0
        g_2a = float(env.physio_dna[25]) if (hasattr(env, 'physio_dna') and len(env.physio_dna) > 25 and env.physio_dna[25] > 0.0) else 1.0
        occ_2a = min(1.5, g_2a * ((s_mean * s_mean) / ((s_mean * s_mean) + 1.8225)))
        occ_1a = min(1.5, g_1a * (s_mean / (s_mean + 0.22)) * max(0.20, 1.0 - (0.65 * occ_2a)))
        sleep_tel = _compute_active_sleep_telemetry(env, blueprint)
        sleep_pressure = sleep_tel["pressure_pct"]
        scn_phase_val = float(env.circadian_phase[0]) if (hasattr(env, 'circadian_phase') and len(env.circadian_phase) > 0) else 0.0
        scn_sig_disp = max(0.0, math.sin(scn_phase_val))
        mel_disp = sleep_tel["mel"]
        sun_int_env = float(getattr(env, 'sun_intensity', scn_sig_disp))
        scn_is_night = (sun_int_env <= 0.001 and scn_sig_disp < 0.2) or (scn_sig_disp < 0.2 and mel_disp > 0.15)
        
        cpg_period = max(1, int(getattr(env, 'worm_cpg', getattr(env, 'cpg_period', 16))))
        cpg_phase = env.frames_lived * (2.0 * math.pi / float(cpg_period))
        cpg_osc = math.sin(cpg_phase)
        idx_cpg_node = getattr(blueprint, 'idx_cpg_pacemaker', -1)
        cpg_node_act = float(env.activations[idx_cpg_node]) if (idx_cpg_node >= 0 and idx_cpg_node < len(env.activations)) else 0.0

        # Ventral-horn Renshaw, V0d CIN, spinal 2-AG / A1R DSE, KCC2, and Vogels iSTDP telemetry
        g34_rho0 = float(env.physio_dna[34]) if (hasattr(env, 'physio_dna') and len(env.physio_dna) > 34 and env.physio_dna[34] > 0.0) else 0.25
        g35_rc = float(env.physio_dna[35]) if (hasattr(env, 'physio_dna') and len(env.physio_dna) > 35 and env.physio_dna[35] > 0.0) else 1.00
        btypes = getattr(blueprint, 'node_biophysics_type', None)
        out_l_dom_nodes = list(named_doms.get('OUT_L', []))
        out_r_dom_nodes = list(named_doms.get('OUT_R', []))
        rc_l_nodes = [n for n in out_l_dom_nodes if btypes is not None and int(btypes[n]) == 13]
        rc_r_nodes = [n for n in out_r_dom_nodes if btypes is not None and int(btypes[n]) == 13]
        rc_l_act = float(np.mean([max(env.activations[n], env.node_traces[n]) for n in rc_l_nodes])) if rc_l_nodes else 0.0
        rc_r_act = float(np.mean([max(env.activations[n], env.node_traces[n]) for n in rc_r_nodes])) if rc_r_nodes else 0.0

        mot_dom_indices = [d for d in range(blueprint.num_domains) if hasattr(blueprint, 'motor_domain_mask') and blueprint.motor_domain_mask[d]]
        mot_ser = float(np.mean([env.serotonin[d] for d in mot_dom_indices])) if (mot_dom_indices and hasattr(env, 'serotonin')) else s_mean
        mot_ne = float(np.mean([env.norepinephrine[d] for d in mot_dom_indices])) if (mot_dom_indices and hasattr(env, 'norepinephrine')) else 0.1
        mot_occ_2a = min(1.5, g_2a * ((mot_ser * mot_ser) / ((mot_ser * mot_ser) + 1.8225)))
        kcc2_gain = 1.0 + (0.35 * mot_occ_2a * 0.85)
        if hasattr(env, 'vlpo_state') and env.vlpo_state[0] == 2:
            rc_switch_lbl, rc_switch_col = "REM ATONIA (-85%)", (185, 130, 255)
        elif mot_ne > 0.65:
            rc_switch_lbl, rc_switch_col = "LC-NE BRAKE (SPRINT)", (80, 225, 255)
        elif mot_occ_2a > 0.25:
            rc_switch_lbl, rc_switch_col = "5-HT2A BOOST (STAB)", (255, 185, 65)
        else:
            rc_switch_lbl, rc_switch_col = "BASAL (1.0x)", (140, 175, 210)

        tr_ml = float(np.mean(env.node_traces[blueprint.motor_l])) if len(blueprint.motor_l) > 0 else 0.0
        tr_mr = float(np.mean(env.node_traces[blueprint.motor_r])) if len(blueprint.motor_r) > 0 else 0.0

        sr_l_cin = [n for n in named_doms.get('SPINAL_REFLEX_L', []) if blueprint.neuron_type[n] == 1 and blueprint.node_signs[n] < 0]
        sr_r_cin = [n for n in named_doms.get('SPINAL_REFLEX_R', []) if blueprint.neuron_type[n] == 1 and blueprint.node_signs[n] < 0]
        cin_l_act = float(np.mean([max(env.activations[n], env.node_traces[n]) for n in sr_l_cin])) if sr_l_cin else 0.0
        cin_r_act = float(np.mean([max(env.activations[n], env.node_traces[n]) for n in sr_r_cin])) if sr_r_cin else 0.0

        mot_nodes_all = list(blueprint.motor_nodes)
        mot_2ag = float(np.mean([env.ecb_2ag[n] for n in mot_nodes_all])) if (mot_nodes_all and hasattr(env, 'ecb_2ag')) else 0.0
        mot_ip3 = float(np.mean([env.domain_ip3[d] for d in mot_dom_indices])) if (mot_dom_indices and hasattr(env, 'domain_ip3')) else 0.0
        mot_ado = float(np.mean([env.adenosine_pool[d] for d in mot_dom_indices])) if (mot_dom_indices and hasattr(env, 'adenosine_pool')) else 0.0
        mot_a1 = mot_ado / (mot_ado + 60.0)
        ip3_eff_m = mot_ip3 + (0.45 * mot_2ag)
        mot_a1_dse = min(0.35, 0.35 * (ip3_eff_m / (ip3_eff_m + 0.30)) * (0.55 + (0.45 * mot_a1))) if ip3_eff_m > 0.01 else 0.0

        # Instantaneous incoming excitatory vs inhibitory drive onto OUT_L_1/2 and OUT_R_1/2
        w_mat = env.weights.reshape((blueprint.num_neurons, blueprint.num_neurons))
        sig_arr = getattr(env, 'signals', np.zeros(blueprint.num_neurons))
        inh_sigs = np.where(blueprint.node_signs < 0, np.abs(sig_arr), 0.0)
        exc_sigs = np.where(blueprint.node_signs > 0, np.abs(sig_arr), 0.0)
        shunt_l = float(np.mean([np.dot(inh_sigs, np.abs(w_mat[:, m])) for m in blueprint.motor_l])) * kcc2_gain if len(blueprint.motor_l) > 0 else 0.0
        shunt_r = float(np.mean([np.dot(inh_sigs, np.abs(w_mat[:, m])) for m in blueprint.motor_r])) * kcc2_gain if len(blueprint.motor_r) > 0 else 0.0
        exc_l_drv = float(np.mean([np.dot(exc_sigs, np.abs(w_mat[:, m])) for m in blueprint.motor_l])) if len(blueprint.motor_l) > 0 else 0.0
        exc_r_drv = float(np.mean([np.dot(exc_sigs, np.abs(w_mat[:, m])) for m in blueprint.motor_r])) if len(blueprint.motor_r) > 0 else 0.0
        
        idx_tl = getattr(blueprint, 'idx_touch_l', -1)
        idx_tr = getattr(blueprint, 'idx_touch_r', -1)
        idx_pl = getattr(blueprint, 'idx_pain_l', -1)
        idx_pr = getattr(blueprint, 'idx_pain_r', -1)
        
        touch_l = bool(idx_tl >= 0 and env.inputs[idx_tl] > 0.1)
        touch_r = bool(idx_tr >= 0 and env.inputs[idx_tr] > 0.1)
        if hasattr(blueprint, 'tactile_sensor_nodes') and hasattr(blueprint, 'tactile_sensor_angles'):
            for t_i in range(len(blueprint.tactile_sensor_nodes)):
                t_idx = blueprint.tactile_sensor_nodes[t_i]
                if t_idx >= 0 and t_idx < len(env.inputs) and env.inputs[t_idx] > 0.1:
                    if blueprint.tactile_sensor_angles[t_i] < -0.01:
                        touch_l = True
                    elif blueprint.tactile_sensor_angles[t_i] > 0.01:
                        touch_r = True
        pain_l = bool(idx_pl >= 0 and env.inputs[idx_pl] > 0.1)
        pain_r = bool(idx_pr >= 0 and env.inputs[idx_pr] > 0.1)
        bird_strike = bool(hasattr(env, 'bird_attacking') and env.bird_attacking)
        
        motor_l = float(getattr(env, 'motor_l', np.mean(env.activations[blueprint.motor_l]) if len(blueprint.motor_l) > 0 else 0.0))
        motor_r = float(getattr(env, 'motor_r', np.mean(env.activations[blueprint.motor_r]) if len(blueprint.motor_r) > 0 else 0.0))
        idx_bite = getattr(blueprint, 'idx_bite', -1)
        bite_val = float(getattr(env, 'bite_power', env.activations[idx_bite] if idx_bite >= 0 else 0.0))
        total_eggs = int(getattr(env, 'eggs_laid_total', 0))
        oes_stage = int(getattr(env, 'oestrous_stage', OESTRUS_DIOESTRUS))
        oes_phase = float(getattr(env, 'oestrous_phase', 0.0))

    # Top Header Card
    hdr_rect = pygame.Rect(10, 8, width - 20, 52)
    pygame.draw.rect(dash_surface, (20, 26, 38), hdr_rect, border_radius=8)
    pygame.draw.rect(dash_surface, (45, 60, 85), hdr_rect, width=1, border_radius=8)
    
    f_title = get_cached_font(16, bold=True)
    f_sub = get_cached_font(12)
    f_tag = get_cached_font(12, bold=True, mono=True)
    
    dash_surface.blit(f_title.render("🧬 ANATOMICAL PARTITION MONITOR", True, (200, 230, 255)), (22, 14))
    mode_str = f"SHM MONITOR (ID #{shm_ctx.client_id})" if shm_ctx else "IN-PROCESS JIT SIMULATION"
    dash_surface.blit(f_sub.render(f"Multi-Domain Microservice Telemetry  |  Mode: {mode_str}", True, (130, 155, 185)), (24, 38))
    
    chip_x = width - 440
    dash_surface.blit(f_tag.render(f"TICK: {tick:05d}", True, (255, 215, 0)), (chip_x, 18))
    hp_col = (100, 255, 140) if hp > 50 else (255, 100, 100)
    dash_surface.blit(f_tag.render(f"HP: {hp:.1f}%", True, hp_col), (chip_x + 100, 18))
    stm_pct = (stomach / max_stomach) * 100.0 if max_stomach > 0 else 0.0
    dash_surface.blit(f_tag.render(f"STM: {stm_pct:.1f}%", True, (120, 200, 255)), (chip_x + 195, 18))
    if is_asleep:
        is_rem_pill = (
            (env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] == 2)
            or (shm_ctx is not None and int(shm_ctx.egress_ring[shm_slot, 1]) == 2)
        )
        state_pill = "BI-REM" if is_rem_pill else "BI-NREM"
        state_col = (200, 140, 255) if is_rem_pill else (100, 200, 255)
    elif env is not None and hasattr(env, 'vlpo_state') and len(env.vlpo_state) >= 5 and (env.vlpo_state[3] > 0 or env.vlpo_state[4] > 0):
        state_pill = "USWS:L" if env.vlpo_state[3] > 0 else "USWS:R"
        state_col = (120, 220, 255)
    else:
        state_pill = "AWAKE"
        state_col = (100, 255, 150)
    dash_surface.blit(f_tag.render(state_pill, True, state_col), (chip_x + 330, 18))

    # Panel 1: VISUAL PARTITION
    p1_rect = pygame.Rect(10, 66, width - 20, 296)
    draw_card_frame(dash_surface, p1_rect, "👁️ PANEL 1: VISUAL PARTITION (RETINOTOPIC CORTEX)", "PORT 5556 | 8x8 STEREO | SAC ACh/GABA")
    draw_retina_grid(dash_surface, vis_activations, vis_calcium, 28, 114, "L EYE (8x8)")
    draw_retina_grid(dash_surface, right_eye_act, right_eye_calc, 154, 114, "R EYE (8x8)")
    
    mid_x = 286
    sub_font = get_cached_font(12, bold=True)
    small_font = get_cached_font(11)
    dash_surface.blit(sub_font.render("STARBURST AMACRINE CELLS (SAC)", True, (180, 215, 255)), (mid_x, 104))
    dash_surface.blit(small_font.render("Direction-Selective Acetylcholine / GABA Microcircuit", True, (120, 140, 170)), (mid_x, 124))
    draw_metric_bar(dash_surface, mid_x, 148, 270, 16, sac_ach, 1.0, (0, 230, 255), f"SAC ACh (ChAT): {sac_ach*100:.1f}%")
    draw_metric_bar(dash_surface, mid_x, 182, 270, 16, sac_gaba, 1.0, (255, 60, 180), f"SAC GABA (GAD67): {sac_gaba*100:.1f}%")
    bias = (sac_ach - sac_gaba) * 0.5
    dash_surface.blit(small_font.render(f"Direction Vector Bias: {'L <--' if bias < -0.1 else ('--> R' if bias > 0.1 else 'OMNIDIRECTIONAL')}", True, (200, 220, 240)), (mid_x, 218))
    dash_surface.blit(small_font.render("ChAT Rapid Burst + GAD67 Lateral Delay", True, (110, 130, 155)), (mid_x, 240))

    r_x = 580
    dash_surface.blit(sub_font.render("MÜLLER GLIA METABOLIC BUFFER", True, (180, 215, 255)), (r_x, 104))
    dash_surface.blit(small_font.render("Retinal Glutamate / Ion Clearance Capacity", True, (120, 140, 170)), (r_x, 124))
    draw_metric_bar(dash_surface, r_x, 148, 290, 16, muller_clearance, 1.0, (0, 230, 130), f"Glutamate Clearance: {muller_clearance*100:.1f}%")
    draw_metric_bar(dash_surface, r_x, 182, 290, 16, retinal_gaba, 1.0, (180, 120, 255), f"Ambient GABA Saturation: {retinal_gaba*100:.1f}%")
    alert_col = (255, 80, 80) if excitotoxicity_alert else (80, 240, 120)
    alert_txt = "⚠️ ALERT: RUNAWAY [Ca2+] EXCITOTOXICITY" if excitotoxicity_alert else "✅ EXCITOTOXICITY MARGIN: NOMINAL"
    draw_pill(dash_surface, r_x, 218, 290, 24, alert_txt, alert_col)
    dash_surface.blit(small_font.render("Inter-Partition Visual Latency: < 0.25 ms (Zero-Copy SHM)", True, (100, 130, 160)), (r_x, 250))

    # Panel 2: COGNITIVE CORE
    p2_rect = pygame.Rect(10, 370, width - 20, 296)
    draw_card_frame(dash_surface, p2_rect, "🧠 PANEL 2: COGNITIVE CORE (DENTATE GYRUS & LIMBIC CIRCUIT)", "PORT 5557 | DG SPARSE CODING | abGC NEUROGENESIS | EIF MOSSY CELLS")
    dash_surface.blit(sub_font.render("DENTATE GYRUS (DG) 32-UNIT RASTER", True, (180, 215, 255)), (28, 408))
    draw_dg_raster(dash_surface, dg_cells, 28, 432)
    ceil_col = (100, 240, 120) if dg_spikes <= 4 else (255, 100, 100)
    dash_surface.blit(small_font.render(f"DG Active Spikes: {dg_spikes} / 4 Allowed  (Winner-Take-All Ceiling)", True, ceil_col), (28, 546))
    dash_surface.blit(small_font.render("Immature abGC: Hyper-Excitable (0.85x Thresh) | 2.20x STC Boost", True, (255, 200, 80)), (28, 566))
    dash_surface.blit(small_font.render("Mature GC: High Precision (1.00x Thresh) | NR2A Subunit Settled", True, (120, 180, 255)), (28, 586))

    dash_surface.blit(sub_font.render("HILAR MOSSY CELLS & BASKET INHIBITION", True, (180, 215, 255)), (mid_x, 408))
    draw_metric_bar(dash_surface, mid_x, 432, 250, 16, mc_spikes / 16.0, 1.0, (160, 120, 255), f"Mossy Cell Activity: {mc_spikes}/16 Cells")
    draw_metric_bar(dash_surface, mid_x, 466, 250, 16, basket_gaba, 1.0, (255, 100, 160), f"Basket GABA Feedback: {basket_gaba*100:.1f}%")
    dash_surface.blit(sub_font.render("CIRCADIAN CLOCK & SLEEP GATE", True, (180, 215, 255)), (mid_x, 502))
    if shm_ctx is None and 'sleep_tel' in locals():
        ado_lbl = f"Process S: {sleep_pressure*100:.0f}% ({sleep_tel['act_ado']:.1f}/{sleep_tel['h_upper']:.0f}uM)"
        draw_metric_bar(dash_surface, mid_x, 526, 250, 16, sleep_pressure, 1.0, (100, 180, 255), ado_lbl)
        dash_surface.blit(small_font.render(f"Process C: {sleep_tel['phase_tag']} (C={sleep_tel['c_alert']:+.2f} | Mel={sleep_tel['mel']:.2f})", True, (140, 175, 210)), (mid_x, 548))
        dash_surface.blit(small_font.render(f"A1R:{sleep_tel['a1_act']:.2f} (+{sleep_tel['a1_upreg']*100:.0f}%) | iNOS:{sleep_tel['inos']:.2f} | H-:{sleep_tel['h_lower']:.0f}", True, (125, 160, 195)), (mid_x, 566))
    else:
        draw_metric_bar(dash_surface, mid_x, 526, 250, 16, sleep_pressure, 1.0, (100, 180, 255), f"Adenosine Somnogen: {sleep_pressure*100:.1f}%")
        dash_surface.blit(small_font.render(f"SCN Pacemaker Phase: {'NIGHT (Melatonin Active)' if scn_is_night else 'DAY (Photosensitive)'}", True, (140, 165, 195)), (mid_x, 552))

    dash_surface.blit(sub_font.render("LIMBIC AFFECT, LHb ANTI-REWARD & GLIOTRANSMISSION", True, (180, 215, 255)), (r_x, 408))
    draw_metric_bar(dash_surface, r_x, 430, 290, 15, max(bla_val, cea_val), 1.0, (255, 90, 60), f"Amygdala BLA/CeA: {bla_val*100:.0f}% / {cea_val*100:.0f}%")
    lhb_peak = max(lhb_lat_val, lhb_med_val)
    lhb_bar_col = (255, 65, 185) if lhb_peak > 0.5 else ((135, 95, 255) if lhb_ht > 0.45 else (195, 115, 210))
    draw_metric_bar(dash_surface, r_x, 460, 290, 15, lhb_peak, 1.0, lhb_bar_col, f"LHbL/M Anti-Reward: {lhb_lat_val*100:.0f}% / {lhb_med_val*100:.0f}%")
    draw_metric_bar(dash_surface, r_x, 490, 290, 15, hunger_val, 1.0, (255, 180, 50), f"Hypothalamus Hunger Drive: {hunger_val*100:.1f}%")
    draw_metric_bar(dash_surface, r_x, 520, 290, 15, sated_val, 1.0, (80, 220, 120), f"Sated Caloric Satisfaction: {sated_val*100:.1f}%")
    dash_surface.blit(small_font.render(f"LHb V_exp:{lhb_expect:.2f} | CaV3.1 h_T:{lhb_ht:.2f} | [K+]o:{lhb_k_mm:.2f}mM", True, (235, 165, 235)), (r_x, 548))
    dash_surface.blit(small_font.render(f"eCB 2-AG Max:{max_2ag:.2f} | Astro IP3:{mean_ip3:.2f} | Lac:{mean_lactate:.2f}", True, (255, 215, 110)), (r_x, 568))
    coping_mode = "ACTIVE 2A/REBUS" if occ_2a > 0.35 else ("PASSIVE 1A" if occ_1a > 0.25 else "BASAL")
    coping_col = (255, 130, 90) if occ_2a > 0.35 else (130, 220, 255)
    dash_surface.blit(small_font.render(f"5-HT1A:{occ_1a:.2f} | 5-HT2A:{occ_2a:.2f} [{coping_mode}]", True, coping_col), (r_x, 588))
    dser_col = (120, 250, 195) if mean_dser >= 0.45 else ((255, 185, 100) if mean_dser < 0.20 else (180, 225, 210))
    dash_surface.blit(small_font.render(f"Glial D-Ser:{mean_dser:.2f} | BCM θm:{mean_bcm_theta:.2f}", True, dser_col), (r_x, 608))
    cb_cancel = env.cb_state[10] if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 0.0
    cb_mprop = env.cb_state[7] if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 1.0
    cb_wbg = env.cb_state[6] if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 1.0
    cb_spe = max(env.cb_state[8], env.cb_state[9]) if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 0.0
    cb_col = (100, 220, 255) if cb_mprop > 0.70 else ((255, 140, 80) if cb_mprop < 0.35 else (200, 200, 140))
    dash_surface.blit(small_font.render(f"CB Cancel:{cb_cancel:.2f} | M_prop:{cb_mprop:.2f} | SPE:{cb_spe:.2f} | W_BG:{cb_wbg:.2f}", True, cb_col), (r_x, 626))
    lc_r_disp = float(env.lc_state[0]) if (env is not None and hasattr(env, 'lc_state') and len(env.lc_state) >= 10) else 0.0
    lc_p_disp = float(env.lc_state[4]) if (env is not None and hasattr(env, 'lc_state') and len(env.lc_state) >= 10) else 0.5
    lc_g_disp = float(env.lc_state[8]) if (env is not None and hasattr(env, 'lc_state') and len(env.lc_state) >= 10) else 1.0
    dop_max = float(np.max(env.dopegal)) if (env is not None and hasattr(env, 'dopegal') and len(env.dopegal) > 0) else 1.4
    lc_mode = "REM-OFF" if (env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] == 2) else ("PHASIC" if lc_p_disp >= 0.55 else "TONIC")
    lc_col = (255, 110, 90) if dop_max > 6.0 else ((130, 230, 255) if lc_mode == "PHASIC" else ((180, 170, 255) if lc_mode == "REM-OFF" else (245, 210, 120)))
    dash_surface.blit(small_font.render(f"LC:{lc_r_disp:.2f}Hz [{lc_mode}] g:{lc_g_disp:.2f} | DOPEGAL:{dop_max:.1f}uM", True, lc_col), (r_x, 644))

    # Panel 3: MOTOR HUB
    p3_rect = pygame.Rect(10, 674, width - 20, 296)
    draw_card_frame(dash_surface, p3_rect, "🦾 PANEL 3: MOTOR HUB (VENTRAL HORN, RENSHAW, SPINAL E:I & ACTUATORS)", "PORT 5558 | EVOLVED CPG | V0d CIN | RENSHAW + VOGELS iSTDP")

    # Left Column: CPG Pacemaker + Renshaw Loop + Vogels iSTDP Target Rate
    dash_surface.blit(sub_font.render("CPG PACEMAKER & RENSHAW LOOP", True, (180, 215, 255)), (28, 710))
    draw_oscilloscope(dash_surface, 28, 730, 246, 62, cpg_history)
    cpg_state_txt = f"Period: {cpg_period}f | CPG_NODE: {'FIRE' if cpg_node_act > 0.5 else 'IDLE'} (Evolved)"
    dash_surface.blit(small_font.render(cpg_state_txt, True, (140, 180, 220)), (28, 798))
    dash_surface.blit(sub_font.render(f"RENSHAW BRAKE (G35:{g35_rc:.2f})", True, (255, 195, 100)), (28, 818))
    draw_metric_bar(dash_surface, 28, 836, 118, 15, rc_l_act, 1.0, (255, 155, 45), f"RC L: {rc_l_act*100:.0f}%")
    draw_metric_bar(dash_surface, 154, 836, 120, 15, rc_r_act, 1.0, (255, 155, 45), f"RC R: {rc_r_act*100:.0f}%")
    draw_pill(dash_surface, 28, 858, 246, 22, f"RC SWITCH: {rc_switch_lbl}", rc_switch_col)

    tr_col = (100, 245, 150) if (abs(tr_ml - g34_rho0) < 0.22 and abs(tr_mr - g34_rho0) < 0.22) else ((255, 145, 70) if max(tr_ml, tr_mr) > g34_rho0 + 0.22 else (130, 195, 245))
    dash_surface.blit(small_font.render(f"Vogels iSTDP ρ₀(G34): {g34_rho0:.2f} | Tr L:{tr_ml:.2f} R:{tr_mr:.2f}", True, tr_col), (28, 888))
    draw_metric_bar(dash_surface, 28, 906, 118, 14, tr_ml, 1.0, (90, 215, 165), f"Tr L: {tr_ml:.2f}")
    draw_metric_bar(dash_surface, 154, 906, 120, 14, tr_mr, 1.0, (90, 215, 165), f"Tr R: {tr_mr:.2f}")
    # Red target-rate ticks on both motor trace bars showing Gene 34 rho_0 equilibrium
    for bx_t, bw_t in ((28, 118), (154, 120)):
        tx_rho = bx_t + int(bw_t * max(0.0, min(1.0, g34_rho0)))
        pygame.draw.line(dash_surface, (255, 85, 85), (tx_rho, 904), (tx_rho, 922), 2)
    dash_surface.blit(small_font.render("iSTDP: Ca2+ iLTP Above ρ₀ | Uncond. Floor Below", True, (115, 140, 170)), (28, 928))

    # Middle Column: Spinal Reflex Arc + V0d/dI6 Commissural & Spinal 2-AG
    dash_surface.blit(sub_font.render("SPINAL REFLEX & COMMISSURAL (V0d)", True, (180, 215, 255)), (mid_x, 710))
    draw_reflex_chip(dash_surface, mid_x, 732, 120, 23, "WHISKER L", touch_l, (0, 240, 255))
    draw_reflex_chip(dash_surface, mid_x + 130, 732, 120, 23, "WHISKER R", touch_r, (0, 240, 255))
    draw_reflex_chip(dash_surface, mid_x, 761, 120, 23, "PAIN L", pain_l, (255, 60, 60))
    draw_reflex_chip(dash_surface, mid_x + 130, 761, 120, 23, "PAIN R", pain_r, (255, 60, 60))
    draw_reflex_chip(dash_surface, mid_x, 790, 250, 23, "PREDATOR ESCAPE BYPASS", bird_strike, (255, 50, 80))

    dash_surface.blit(sub_font.render("LAMINA VIII V0d CIN & SPINAL 2-AG", True, (255, 130, 185)), (mid_x, 822))
    draw_metric_bar(dash_surface, mid_x, 840, 120, 15, cin_l_act, 1.0, (255, 80, 150), f"V0d L->R:{cin_l_act*100:.0f}%")
    draw_metric_bar(dash_surface, mid_x + 130, 840, 120, 15, cin_r_act, 1.0, (255, 80, 150), f"V0d R->L:{cin_r_act*100:.0f}%")
    dash_surface.blit(small_font.render(f"Motor 2-AG: {mot_2ag:.2f} (Spinal CB1R DSI <= 30%)", True, (255, 215, 110)), (mid_x, 864))
    dash_surface.blit(small_font.render(f"Astro A1R DSE: {mot_a1_dse*100:.0f}% | 5-HT2A KCC2: {kcc2_gain:.2f}x", True, (150, 225, 210)), (mid_x, 884))
    has_sp_arch = bool(getattr(blueprint, 'spinal_inhibition_architecture', False))
    arch_pill_txt = "SPINAL ARCH: V0d + RC + DIV SHUNT" if has_sp_arch else "LEGACY v10 MOTOR ARCH"
    arch_pill_col = (100, 235, 185) if has_sp_arch else (140, 160, 185)
    draw_pill(dash_surface, mid_x, 906, 250, 22, arch_pill_txt, arch_pill_col)
    dash_surface.blit(small_font.render("Ventral Commissure: tau=1f | OUT_BITE: No RC", True, (115, 140, 170)), (mid_x, 936))

    # Right Column: Neuromuscular Actuation + Divisive Perisomatic Shunting
    dash_surface.blit(sub_font.render("NEUROMUSCULAR ACTUATION & SHUNTING", True, (180, 215, 255)), (r_x, 710))
    draw_metric_bar(dash_surface, r_x, 732, 140, 16, motor_l, 1.0, (80, 200, 255), f"Thrust L: {motor_l*100:.1f}%")
    draw_metric_bar(dash_surface, r_x + 150, 732, 140, 16, motor_r, 1.0, (80, 200, 255), f"Thrust R: {motor_r*100:.1f}%")
    draw_bite_meter(dash_surface, r_x, 756, 290, 18, bite_val)

    dash_surface.blit(sub_font.render("PERISOMATIC DIVISIVE SHUNT (F-TYPE + RC)", True, (255, 150, 140)), (r_x, 782))
    draw_metric_bar(dash_surface, r_x, 800, 140, 15, shunt_l, 2.5, (255, 95, 110), f"Shunt L: {shunt_l:.2f}")
    draw_metric_bar(dash_surface, r_x + 150, 800, 140, 15, shunt_r, 2.5, (255, 95, 110), f"Shunt R: {shunt_r:.2f}")
    dash_surface.blit(small_font.render(f"Live Exc/Inh Drive  L:{exc_l_drv:.2f}/{shunt_l:.2f}  |  R:{exc_r_drv:.2f}/{shunt_r:.2f}", True, (195, 210, 230)), (r_x, 822))

    oes_idx = max(0, min(3, int(oes_stage)))
    oes_lbl = OESTRUS_STAGE_NAMES[oes_idx]
    oes_pct = (float(oes_phase) % TWO_PI) / TWO_PI * 100.0
    oes_col_map = (
        (115, 130, 155),  # DIOESTRUS
        (255, 195, 80),   # PRO-OESTRUS
        (255, 95, 195),   # OESTRUS
        (170, 135, 220),  # METOESTRUS
    )
    metab_ready = bool(stomach >= 0.7 * max_stomach)
    ovi_ready = (oes_idx == OESTRUS_OESTRUS) and metab_ready
    if ovi_ready:
        ovi_col = (255, 95, 195)
        ovi_txt = f"🥚 OESTRUS READY ({oes_pct:.0f}% | Clutch: {total_eggs})"
    elif oes_idx != OESTRUS_OESTRUS:
        ovi_col = oes_col_map[oes_idx]
        ovi_txt = f"🥚 {oes_lbl} ({oes_pct:.0f}% | Clutch: {total_eggs})"
    else:
        ovi_col = (255, 195, 80)
        ovi_txt = f"🥚 OESTRUS ({stm_pct:.0f}%/70% | Clutch: {total_eggs})"
    draw_pill(dash_surface, r_x, 846, 290, 22, ovi_txt, ovi_col)
    dash_surface.blit(small_font.render("Biomechanical Feeding: Passive Disabled | Bite > 0.08", True, (120, 145, 175)), (r_x, 878))
    dash_surface.blit(small_font.render("OUT_L/R: 70% Local Inh + Divisive Shunt + Renshaw", True, (115, 145, 175)), (r_x, 898))
    dash_surface.blit(small_font.render("OUT_BITE: Masticatory 56% Inh (CCK Satiety, No RC)", True, (115, 145, 175)), (r_x, 918))

    # Footer Hotkeys
    dash_surface.blit(small_font.render("Hotkeys:  [3 / P] Toggle 3-Panel vs Network  |  [V] Retinotopic Mode  |  [F] Fast Sim  |  [ESC] Exit", True, (130, 150, 180)), (20, 978))

def render_shm_arena(sim_surface, shm_ctx, slot, env_blueprint):
    sim_surface.fill((20, 24, 32))
    arena_rect = pygame.Rect(10, 10, int(env_blueprint.width - 20), int(env_blueprint.height - 20))
    pygame.draw.rect(sim_surface, (60, 70, 90), arena_rect, 4, border_radius=10)

    sensory_slot = shm_ctx.sensory_ring[slot]
    w_x = sensory_slot[2]
    w_y = sensory_slot[3]
    w_angle = sensory_slot[4]
    num_foods = int(sensory_slot[17])
    num_birds = int(sensory_slot[18])

    for f in range(min(num_foods, MAX_FOODS)):
        fx = int(sensory_slot[20 + f * 2])
        fy = int(sensory_slot[20 + f * 2 + 1])
        if fx > 0 or fy > 0:
            pygame.draw.circle(sim_surface, (100, 255, 120), (fx, fy), 5)

    b_offset = 20 + (MAX_FOODS * 2)
    for b in range(min(num_birds, MAX_BIRDS)):
        bx = int(sensory_slot[b_offset + b * 2])
        by = int(sensory_slot[b_offset + b * 2 + 1])
        if bx > 0 or by > 0:
            pygame.draw.polygon(sim_surface, (255, 80, 80), [(bx, by - 10), (bx - 10, by + 10), (bx + 10, by + 10)])

    wx, wy = int(w_x), int(w_y)
    shm_oes_stage = int(sensory_slot[EXT_OESTRUS_STAGE]) if len(sensory_slot) > EXT_OESTRUS_STAGE else OESTRUS_DIOESTRUS
    if shm_oes_stage == OESTRUS_OESTRUS:
        pygame.draw.circle(sim_surface, (255, 95, 195), (wx, wy), 14, 2)
    elif shm_oes_stage == OESTRUS_PROESTRUS:
        pygame.draw.circle(sim_surface, (255, 195, 80), (wx, wy), 13, 1)
    pygame.draw.circle(sim_surface, (190, 215, 255), (wx, wy), 8)
    hx = wx + math.cos(w_angle) * 12
    hy = wy + math.sin(w_angle) * 12
    pygame.draw.circle(sim_surface, (255, 255, 255), (int(hx), int(hy)), 4)

    touch_l = sensory_slot[11] > 0.5
    touch_r = sensory_slot[12] > 0.5
    w_col_l = (0, 255, 255) if touch_l else (100, 110, 140)
    w_col_r = (0, 255, 255) if touch_r else (100, 110, 140)
    ang_l = w_angle - 0.6
    ang_r = w_angle + 0.6
    pygame.draw.line(sim_surface, w_col_l, (wx, wy), (int(wx + math.cos(ang_l) * 22), int(wy + math.sin(ang_l) * 22)), 2)
    pygame.draw.line(sim_surface, w_col_r, (wx, wy), (int(wx + math.cos(ang_r) * 22), int(wy + math.sin(ang_r) * 22)), 2)

    sun_intensity = sensory_slot[7]
    if sun_intensity < 1.0:
        darkness = int(220 * max(0.0, 1.0 - sun_intensity))
        night_surf = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)), pygame.SRCALPHA)
        night_surf.fill((0, 0, 20, darkness))
        sim_surface.blit(night_surf, (0, 0))

def render_shm_fallback_dashboard(dash_surface, shm_ctx, slot):
    dash_surface.fill((16, 20, 28))
    f_title = get_cached_font(20, bold=True)
    f_sub = get_cached_font(14)
    sensory = shm_ctx.sensory_ring[slot]
    dash_surface.blit(f_title.render(f"🛰️ SHM MONITOR: ORGANISM #{shm_ctx.client_id}", True, (255, 215, 0)), (20, 20))
    dash_surface.blit(f_sub.render(f"Tick: {int(sensory[0])} | Health: {sensory[6]:.1f}% | Stomach: {sensory[5]:.1f}", True, (200, 220, 255)), (20, 55))
    dash_surface.blit(f_sub.render("Press [3] or [P] to view Three-Panel Anatomical Display", True, (100, 255, 180)), (20, 90))

def run_shm_monitor(client_id, blueprint, env_blueprint, screen, sim_surface, dash_surface, clock):
    print("=========================================================")
    print(f"🛰️ ATTACHING ZERO-COPY SHM FORENSIC MONITOR [ID #{client_id}]")
    print("=========================================================")
    start_wait = time.time()
    shm_ctx = None
    while time.time() - start_wait < 10.0:
        try:
            shm_ctx = OrganismSharedMemory(client_id=client_id, create=False)
            print(f"✅ Successfully attached to Organism #{client_id} SHM buffers.")
            break
        except FileNotFoundError:
            time.sleep(0.5)
            print(".", end="", flush=True)
    if shm_ctx is None:
        print(f"\n❌ Timed out waiting for Organism #{client_id} shared memory.")
        return

    pygame.display.set_caption(f"Neuro-Glial Worm: SHM Zero-Copy Monitor [Organism #{client_id}]")
    show_three_panel = True
    cpg_wave_history = [0.0] * 60
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_3, pygame.K_p):
                        show_three_panel = not show_three_panel

            best_slot = 0
            best_tick = -1
            for s in range(RING_BUFFER_DEPTH):
                t = int(shm_ctx.sensory_ring[s, 0])
                if t > best_tick:
                    best_tick = t
                    best_slot = s

            render_shm_arena(sim_surface, shm_ctx, best_slot, env_blueprint)

            if show_three_panel:
                draw_three_panel_anatomical_display(
                    dash_surface, env=None, blueprint=blueprint,
                    width=int(env_blueprint.width),
                    shm_ctx=shm_ctx, shm_slot=best_slot,
                    cpg_history=cpg_wave_history
                )
            else:
                render_shm_fallback_dashboard(dash_surface, shm_ctx, best_slot)

            screen.blit(sim_surface, (0, 0))
            screen.blit(dash_surface, (int(env_blueprint.width), 0))
            pygame.display.flip()
            clock.tick(30)
    finally:
        shm_ctx.close()
        print(f"🛑 SHM Monitor safely detached from Organism #{client_id}.")


def run_main_visualizer():
    global SHOW_VISION_HEATMAP, SHOW_ISOMETRIC, ISO_SHOW_CARD_VIS_L, ISO_SHOW_CARD_VIS_R, ISO_SHOW_CARD_COG_DG, ISO_SHOW_CARD_CB, ISO_SHOW_CARD_MIDLINE, ISO_SHOW_CARD_PFC_BG, ISO_GHOST_MOTHERBOARD, ISO_COLLAPSE_ALL, ISO_ORBIT_ANGLE, env, initial_dna
    SHOW_THREE_PANEL = getattr(args, 'three_panel', False) if args is not None else False
    cpg_wave_history = [0.0] * 60
    fast_mode = False
    is_2_5d = blueprint.raw_json.get("topology_2_5d", {}).get("enabled", False) if hasattr(blueprint, "raw_json") else False

    spawn_x = env.worm_x[0]
    spawn_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
    max_x = spawn_x
    min_x = spawn_x
    max_y = spawn_y
    min_y = spawn_y
    max_distance_traveled = 0.0

    food_eaten_count = 0
    bird_attack_count = 0
    last_stomach = env.stomach[0]
    last_health = float(np.mean(env.neuron_health))

    # STREAMING_CHUNK:Executing JIT compilation and warmup screen... 
    screen.fill((20, 20, 20))
    loading_font = pygame.font.SysFont("Arial", 32, bold=True)
    text_surf = loading_font.render("⚙️ JIT Compiling Neural Engine... (Please wait)", True, (255, 255, 0))
    screen.blit(text_surf, text_surf.get_rect(center=(screen.get_width() // 2, screen.get_height() // 2)))
    pygame.display.flip()

    env.step(fast_mode=False)
    logger = TelemetryLogger()
    print("✅ Compilation Complete. Entering forensic visual loop.")

    running = True
    debugchem = False

    # STREAMING_CHUNK:Starting main visualizer loop... 
    while running:
        if env.frames_lived % 10 == 0 and debugchem :
            logger.log_chemical_state(env, env.frames_lived, blueprint.num_domains, blueprint)

        for event in pygame.event.get():
            if event.type == pygame.QUIT: 
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_f:
                    fast_mode = not fast_mode
                elif event.key in (pygame.K_v, pygame.K_c):
                    SHOW_VISION_HEATMAP = not SHOW_VISION_HEATMAP
                    mode_str = "Stereoscopic Vision (2x 8x8 Grids)" if SHOW_VISION_HEATMAP else "Full Brain Calcium Map"
                    print(f"👁️ Visualizer Display Mode Toggled -> {mode_str}")
                elif event.key == pygame.K_p:
                    SHOW_THREE_PANEL = not SHOW_THREE_PANEL
                    mode_str = "Three-Panel Anatomical Display" if SHOW_THREE_PANEL else "Full Brain Network Diagram"
                    print(f"📊 Visualizer View Mode Toggled -> {mode_str}")
                elif event.key == pygame.K_i:
                    SHOW_ISOMETRIC = not SHOW_ISOMETRIC
                    mode_str = "2.5D Isometric 3D View" if SHOW_ISOMETRIC else ("2D Flat Multi-Board View" if is_2_5d else "2D Flat Grid View")
                    print(f"📐 Brain Visualizer Projection Toggled -> {mode_str}")
                elif event.key == pygame.K_1:
                    ISO_SHOW_CARD_VIS_L = not ISO_SHOW_CARD_VIS_L
                    print(f"🃏 CARD_VIS_L Toggled -> {'ON' if ISO_SHOW_CARD_VIS_L else 'OFF (Ghost Slot)'}")
                elif event.key == pygame.K_2:
                    ISO_SHOW_CARD_VIS_R = not ISO_SHOW_CARD_VIS_R
                    print(f"🃏 CARD_VIS_R Toggled -> {'ON' if ISO_SHOW_CARD_VIS_R else 'OFF (Ghost Slot)'}")
                elif event.key == pygame.K_3:
                    if SHOW_ISOMETRIC or is_2_5d:
                        ISO_SHOW_CARD_COG_DG = not ISO_SHOW_CARD_COG_DG
                        print(f"🃏 CARD_COG_DG Toggled -> {'ON' if ISO_SHOW_CARD_COG_DG else 'OFF (Ghost Slot)'}")
                    else:
                        SHOW_THREE_PANEL = not SHOW_THREE_PANEL
                elif event.key == pygame.K_4:
                    ISO_SHOW_CARD_CB = not ISO_SHOW_CARD_CB
                    print(f"🃏 CARD_CB Toggled -> {'ON' if ISO_SHOW_CARD_CB else 'OFF (Ghost Slot)'}")
                elif event.key == pygame.K_5:
                    ISO_SHOW_CARD_MIDLINE = not ISO_SHOW_CARD_MIDLINE
                    print(f"🃏 CARD_MIDLINE (Ventral) Toggled -> {'ON' if ISO_SHOW_CARD_MIDLINE else 'OFF (Ghost Vias)'}")
                elif event.key == pygame.K_6:
                    ISO_SHOW_CARD_PFC_BG = not ISO_SHOW_CARD_PFC_BG
                    print(f"🃏 CARD_PFC_BG (Dorsal Mezzanine) Toggled -> {'ON' if ISO_SHOW_CARD_PFC_BG else 'OFF (Ghost Vias)'}")
                elif event.key == pygame.K_m:
                    ISO_GHOST_MOTHERBOARD = not ISO_GHOST_MOTHERBOARD
                    print(f"🔎 Motherboard X-Ray Mode -> {'ON (Translucent)' if ISO_GHOST_MOTHERBOARD else 'OFF (Standard)'}")
                elif event.key == pygame.K_0:
                    ISO_COLLAPSE_ALL = not ISO_COLLAPSE_ALL
                    print(f"🏢 Motherboard Only Mode -> {'ON (Collapsed)' if ISO_COLLAPSE_ALL else 'OFF (Restored)'}")
                elif event.key == pygame.K_q:
                    ISO_ORBIT_ANGLE = (ISO_ORBIT_ANGLE - 90) % 360
                    print(f"🔄 Isometric Orbit -> {ISO_ORBIT_ANGLE}°")
                elif event.key == pygame.K_e:
                    ISO_ORBIT_ANGLE = (ISO_ORBIT_ANGLE + 90) % 360
                    print(f"🔄 Isometric Orbit -> {ISO_ORBIT_ANGLE}°")
        is_dead, death_reason, meal_triggered, _ = env.step(fast_mode=fast_mode)
        dyn_mutation = curriculum.get_active_mutation_rate(TARGET_TIER) 

        cpg_period = getattr(env, 'cpg_period', 16)
        cpg_phase = env.frames_lived * (2.0 * math.pi / float(cpg_period))
        cpg_wave_history.append(math.sin(cpg_phase))
        if len(cpg_wave_history) > 60:
            cpg_wave_history.pop(0) 

        current_y = getattr(env, 'worm_y', [spawn_y])[0]
        if env.worm_x[0] > max_x: max_x = env.worm_x[0]
        if env.worm_x[0] < min_x: min_x = env.worm_x[0]
        if current_y > max_y: max_y = current_y
        if current_y < min_y: min_y = current_y

        if env.stomach[0] > last_stomach + 50.0: 
            food_eaten_count += 1
        last_stomach = env.stomach[0]

        current_health = float(np.mean(env.neuron_health))
        if current_health < last_health - 0.1: 
            bird_attack_count += 1
        last_health = current_health

        if ENABLE_DEEP_LOGGING:
            with open(DEBUG_FILE, "a") as f:
                if env.frames_lived == 1:
                    f.write(f"========================================\n")
                    f.write(f"🐛 SPAWNING GENERATION {generation}\n")
                    f.write(f"========================================\n")

                if env.frames_lived % 10 == 0:
                    f.write(f"[Gen {generation} | Frame {env.frames_lived:04d}] --- DEEP STATE DUMP ---\n")

                    active_inputs = np.where(env.inputs > 0)[0]


                    # ---> NEW: Extract Chemical States <---
                    da = np.mean(env.dopamine)
                    se = np.mean(env.serotonin)
                    ne = np.mean(env.norepinephrine)
                    ach = np.mean(env.acetylcholine)
                    mel = np.mean(env.melatonin)
                    sleep_tel_log = _compute_active_sleep_telemetry(env, blueprint)
                    sleep_pressure = sleep_tel_log["act_ado"]
                    # Determine Sleep State
                    is_asleep_bool = bool(env.vlpo_state[0] > 0)
                    is_asleep_str = "YES" if is_asleep_bool else "NO"
                    rem_state = sleep_tel_log["state_lbl"]


                    # Format Astro Demands & dynamic sensor indices safely
                    astro_demands_list = [f"{d:.2f}" for d in env.ambient_gaba]
                    astro_demands_str = "[" + ", ".join(astro_demands_list) + "]"
                    amap = getattr(blueprint, 'anatomy_map', {})
                    sf_l1 = amap.get('SMELL_FOOD_L_1', 16)
                    sf_l2 = amap.get('SMELL_FOOD_L_2', 17)
                    sf_r1 = amap.get('SMELL_FOOD_R_1', 40)
                    sf_r2 = amap.get('SMELL_FOOD_R_2', 41)
                    rc_nodes_dbg = [n for n in range(blueprint.num_neurons) if hasattr(blueprint, 'node_biophysics_type') and int(blueprint.node_biophysics_type[n]) == 13]
                    rc_act_dbg = float(np.mean(env.activations[rc_nodes_dbg])) if rc_nodes_dbg else 0.0
                    g34_dbg = float(env.physio_dna[34]) if len(env.physio_dna) > 34 else 0.25
                    g35_dbg = float(env.physio_dna[35]) if len(env.physio_dna) > 35 else 1.00
                    tr_l_dbg = float(np.mean(env.node_traces[blueprint.motor_l])) if len(blueprint.motor_l) > 0 else 0.0
                    tr_r_dbg = float(np.mean(env.node_traces[blueprint.motor_r])) if len(blueprint.motor_r) > 0 else 0.0
                    log_str = f"""
    [Gen {generation} | Frame {env.frames_lived:04d}] --- DEEP STATE DUMP ---
      Inputs Fired : {active_inputs.tolist()}
      Position     : Worm_X={env.worm_x[0]:.1f} | Foods_X={env.foods_x[:5]}...
      Stomach      : {env.stomach[0]:.2f} / {env.max_stomach:.2f}
      Vesicles     : Avg {np.mean(env.vesicles):.2f} / {env.max_vesicle_pool:.2f} / 1.00 | Min: {np.min(env.vesicles):.2f}
      Calcium (STP): Avg {np.mean(env.calcium):.3f} | Max: {np.max(env.calcium):.3f}   <-- Working Memory
      Activations  : {np.sum(env.activations > 0.5)}/{blueprint.num_neurons} nodes firing | Max Signal: {np.max(env.activations):.4f}
      Traces       : Mean: {np.mean(env.node_traces):.4f} | Max: {np.max(env.node_traces):.4f}
      Sleep Tags   : Mean: {np.mean(env.synaptic_tags):.4f} | Max: {np.max(env.synaptic_tags):.4f}
      Health       : Min: {np.min(env.neuron_health):.4f} | Max: {np.max(env.neuron_health):.4f} | Dead: {np.sum(env.neuron_health <= 0)}/{blueprint.num_neurons}
      Astro Demands: {astro_demands_str}
      Weights      : Min: {np.min(env.weights):.4f} | Max: {np.max(env.weights):.4f} | Mean: {np.mean(env.weights):.4f}

      --- SENSOR DEBUG ---

                      value              health
      smell_food_l_1: {env.inputs[sf_l1]:.4f}   {env.neuron_health[sf_l1]:.4f}
      smell_food_l_2: {env.inputs[sf_l2]:.4f}   {env.neuron_health[sf_l2]:.4f}
      smell_food_r_1: {env.inputs[sf_r1]:.4f}   {env.neuron_health[sf_r1]:.4f}
      smell_food_r_2: {env.inputs[sf_r2]:.4f}   {env.neuron_health[sf_r2]:.4f}

      🧪 --- CHEMICAL COMPASS ---
      State        : Asleep: {is_asleep_str} | Phase: {rem_state} | Circadian: {sleep_tel_log['phase_tag']} (C={sleep_tel_log['c_alert']:+.2f}) | Oestrus: {env.oestrous_stage_name} ({(env.oestrous_phase / TWO_PI) * 100.0:.0f}%)
      Adenosine    : {sleep_pressure:.2f} uM / H+:{sleep_tel_log['h_upper']:.1f} (H-:{sleep_tel_log['h_lower']:.1f}, {sleep_tel_log['pressure_pct']*100:.0f}% active [{sleep_tel_log['n_act_doms']} doms], A1R:{sleep_tel_log['a1_act']:.2f}, iNOS:{sleep_tel_log['inos']:.2f})
      Melatonin    : {mel:.3f} (Darkness)
      Acetylcholine: {ach:.3f} (Focus/Learning)
      Dopamine     : {da:.3f} (Reward/LTP)
      Serotonin    : {se:.3f} (5-HT1A:{(se/(se+0.22))*max(0.20, 1.0-0.65*((se*se)/(se*se+1.8225))):.2f} | 5-HT2A:{(se*se)/(se*se+1.8225):.2f})
      Norepinephrine:{ne:.3f} (Panic/Vasomotion)
      2-AG / Astro : 2-AG Mean/Max: {np.mean(env.ecb_2ag):.3f}/{np.max(env.ecb_2ag):.3f} | IP3 Mean: {np.mean(env.domain_ip3):.3f} | Lactate Mean: {np.mean(env.domain_lactate):.3f}
      D-Ser / Gly  : D-Ser Mean/Max: {np.mean(env.domain_d_serine):.3f}/{np.max(env.domain_d_serine):.3f} | Glycine Mean: {np.mean(env.domain_glycine):.3f}
      LHb Anti-Rwd : V_expect: {env.lhb_state[0]:.3f} | h_T: {env.lhb_state[1]:.3f} | R_recent: {env.lhb_state[2]:.3f} | [K+]o Min/Max: {np.min(env.domain_potassium):.2f}/{np.max(env.domain_potassium):.2f} mM
      CB Forward   : Cancel: {env.cb_state[10]:.3f} | M_prop: {env.cb_state[7]:.3f} | SPE L/R: {env.cb_state[8]:.2f}/{env.cb_state[9]:.2f} | W_BG: {env.cb_state[6]:.2f}
      Spinal E:I   : Renshaw Act: {rc_act_dbg:.2f} (G35:{g35_dbg:.2f}) | Motor Trace L/R: {tr_l_dbg:.2f}/{tr_r_dbg:.2f} (iSTDP rho_0 G34:{g34_dbg:.2f})
    """
                    f.write(log_str)
                    f.write("-" * 50 + "\n")
                    formatted_params = [f"[{i}]:{val:.4f}" for i, val in enumerate(env.physio_dna)]
                    f.write(", ".join(formatted_params) + "\n")
                    f.write("-" * 50 + "\n")

                if meal_triggered:
                    decay_val = env.physio_dna[1]  # Dopamine Decay Tax
                    lr_val = env.physio_dna[0]     # Hebbian Learning Rate
                    f.write(f"[Frame {env.frames_lived}] 🟢 MEAL TRIGGERED! Stomach -> {env.max_stomach:.1f} | Applied Tax: {decay_val:.4f} | LR: {lr_val:.4f}\n")

                if len(env.neurogenesis_events) > 0:
                    f.write(f"[Frame {env.frames_lived}] ⚡ NEUROGENESIS: {len(env.neurogenesis_events)} pathways structurally reinforced.\n")

                if is_dead:
                    f.write(f"[Frame {env.frames_lived}] 💀 DEATH: {death_reason}\n\n")



        if is_dead:
            max_distance_traveled = max(abs(max_x - spawn_x), abs(min_x - spawn_x), abs(max_y - spawn_y), abs(min_y - spawn_y))
            safe_dist = float(max_distance_traveled)
            if env.spawn_radius is not None:
                safe_dist = min(float(env.spawn_radius), safe_dist)
            life_score = int((env.frames_lived // 10) + (safe_dist * 2) + (food_eaten_count * 100) - (bird_attack_count * 100))
            print(f"☠️ Worm Died ({env.death_reason}) | Frames: {env.frames_lived} | Clutch: {env.eggs_laid_total} | Score: {life_score}")

            # Check for egg adoption
            if len(env.hatched_pool) > 0:
                adopted = env.hatched_pool.pop(0)
                initial_dna = np.copy(adopted.dna)
                print(f"🐣 [REINCARNATION] Worm adopted its own Hatched Egg #{adopted.egg_id}! Reincarnating.")
            else:
                print(f"🔄 Respawning Tier {TARGET_TIER} Champion for further observation...")

            current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
            env = WormEnvironment(
                dna=initial_dna, 
                blueprint=blueprint,
                curriculum=curriculum,
                starting_yolk=current_starting_yolk,
                env_blueprint=env_blueprint, 
                curriculum_tier=TARGET_TIER
            )
            spawn_x = env.worm_x[0]
            spawn_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
            max_x, min_x = spawn_x, spawn_x
            max_y, min_y = spawn_y, spawn_y
            food_eaten_count = 0
            bird_attack_count = 0
            last_stomach = env.stomach[0]
            last_health = float(np.mean(env.neuron_health))

        if not fast_mode:
            sim_surface.fill((30, 30, 30))
            if SHOW_THREE_PANEL or SHOW_ISOMETRIC or is_2_5d:
                dash_surface.fill((14, 18, 25))
            else:
                dash_surface.fill((50, 50, 50))
            screen.fill((20, 20, 20))

            # 1. Arena Bounds
            arena_rect = pygame.Rect(10, 10, int(env_blueprint.width - 20), int(env_blueprint.height - 20))
            pygame.draw.rect(sim_surface, (70, 70, 90), arena_rect, 4, border_radius=10)

            # 1b. Priority 4 Ecological Features (Thermal zones, Burrows, Rocks, Pebbles)
            eo = getattr(env, 'env_objects', None)
            fm = getattr(env, 'foods_meta', None)
            if eo is not None and eo.shape[0] >= 31:
                # Thermal microclimates (rows 0..5)
                for z_i in range(6):
                    if eo[z_i, 4] > 0.5:
                        zx, zy, zr, dc = int(eo[z_i, 0]), int(eo[z_i, 1]), max(4, int(eo[z_i, 2])), float(eo[z_i, 3])
                        halo = pygame.Surface((zr * 2, zr * 2), pygame.SRCALPHA)
                        col_rgb = (255, 110, 50) if dc > 0.0 else (65, 185, 255)
                        pygame.draw.circle(halo, (*col_rgb, 28), (zr, zr), zr)
                        pygame.draw.circle(halo, (*col_rgb, 60), (zr, zr), int(zr * 0.55))
                        sim_surface.blit(halo, (zx - zr, zy - zr))
                # Safe burrows (rows 16..18)
                for b_i in range(3):
                    if eo[16 + b_i, 4] > 0.5:
                        bx, by, br = int(eo[16 + b_i, 0]), int(eo[16 + b_i, 1]), max(6, int(eo[16 + b_i, 2]))
                        pygame.draw.circle(sim_surface, (118, 96, 72), (bx, by), br)
                        pygame.draw.circle(sim_surface, (28, 22, 18), (bx, by), max(4, int(br * 0.78)))
                # Solid rock obstacles (rows 6..11)
                for r_i in range(6):
                    if eo[6 + r_i, 4] > 0.5:
                        rx, ry, rr = int(eo[6 + r_i, 0]), int(eo[6 + r_i, 1]), max(6, int(eo[6 + r_i, 2]))
                        pygame.draw.circle(sim_surface, (95, 98, 108), (rx, ry), rr)
                        pygame.draw.circle(sim_surface, (145, 150, 162), (rx - max(1, rr // 4), ry - max(1, rr // 4)), max(2, int(rr * 0.52)))
                        pygame.draw.circle(sim_surface, (55, 58, 66), (rx, ry), rr, 2)
                # Carryable stone pebbles (rows 19..24)
                for p_i in range(6):
                    if eo[19 + p_i, 4] > 0.5:
                        px, py = int(eo[19 + p_i, 0]), int(eo[19 + p_i, 1])
                        pygame.draw.circle(sim_surface, (195, 200, 212), (px, py), 5)
                        pygame.draw.circle(sim_surface, (105, 110, 125), (px, py), 5, 1)

            # 2. Food Particles (Berries, Morphs & Hard-Shelled Nuts)
            foods_y = getattr(env, 'foods_y', [env_blueprint.height / 2] * len(env.foods_x))
            worm_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
            worm_angle = getattr(env, 'worm_angle', [0.0])[0]

            for i in range(len(env.foods_x)):
                if env.foods_active[i]:
                    fx = int(env.foods_x[i])
                    fy = int(foods_y[i])
                    if fm is not None and i < len(fm) and fm[i, 0] > 1.5:
                        # Hard-shelled nut (amber shell)
                        pygame.draw.circle(sim_surface, (220, 155, 55), (fx, fy), 6)
                        pygame.draw.circle(sim_surface, (125, 80, 25), (fx, fy), 6, 1)
                    elif fm is not None and i < len(fm) and fm[i, 1] > 1.5:
                        # Chemotype B berry (teal-green tint)
                        pygame.draw.circle(sim_surface, (80, 235, 185), (fx, fy), 5)
                    else:
                        pygame.draw.circle(sim_surface, (100, 255, 100), (fx, fy), 5)
                    #pygame.draw.circle(sim_surface, (50, 150, 50), (fx, fy), 12, 2)

            # 3. Incubating Eggs on Canvas
            for egg in env.eggs:
                ex, ey = int(egg.x), int(egg.y)
                progress = egg.progress
                shell_col = (int(180 + 75 * progress), int(160 + 80 * progress), 120)
                pygame.draw.ellipse(sim_surface, shell_col, (ex - 8, ey - 11, 16, 22))
                pygame.draw.ellipse(sim_surface, (255, 255, 255), (ex - 8, ey - 11, 16, 22), 1)

                sweep_angle = progress * 2.0 * math.pi
                if sweep_angle > 0.1:
                    arc_rect = pygame.Rect(ex - 15, ey - 15, 30, 30)
                    pygame.draw.arc(sim_surface, (0, 255, 255), arc_rect, 0, sweep_angle, 2)

                hp_w = max(1, int(18 * (egg.health / 50.0)))
                pygame.draw.rect(sim_surface, (255, 60, 60), (ex - 9, ey + 14, 18, 3))
                pygame.draw.rect(sim_surface, (60, 255, 60), (ex - 9, ey + 14, hp_w, 3))

                lbl = lbl_font.render(f"#{egg.egg_id}", True, (200, 220, 255))
                sim_surface.blit(lbl, (ex - 10, ey - 25))


            # 4. Worm Body & Heading (with oestrous halo)
            wx, wy = int(env.worm_x[0]), int(worm_y)
            w_oes_stage = int(getattr(env, 'oestrous_stage', OESTRUS_DIOESTRUS))
            if w_oes_stage == OESTRUS_OESTRUS:
                pygame.draw.circle(sim_surface, (255, 95, 195), (wx, wy), 14, 2)
            elif w_oes_stage == OESTRUS_PROESTRUS:
                pygame.draw.circle(sim_surface, (255, 195, 80), (wx, wy), 13, 1)
            pygame.draw.circle(sim_surface, (200, 200, 255), (wx, wy), 8)
            hx = wx + math.cos(worm_angle) * 12
            hy = wy + math.sin(worm_angle) * 12
            pygame.draw.circle(sim_surface, (255, 255, 255), (int(hx), int(hy)), 4)

            # Draw tactile whiskers on worm (glows cyan when sensor contacts food/wall)
            if hasattr(blueprint, 'tactile_sensor_nodes'):
                for t_i in range(len(blueprint.tactile_sensor_nodes)):
                    t_idx = blueprint.tactile_sensor_nodes[t_i]
                    if t_idx >= 0:
                        t_ang = worm_angle + blueprint.tactile_sensor_angles[t_i]
                        t_rad = blueprint.head_radius * blueprint.tactile_sensor_radii[t_i]
                        tx = wx + math.cos(t_ang) * t_rad
                        ty = wy + math.sin(t_ang) * t_rad
                        is_active = env.inputs[t_idx] > 0.1
                        w_col = (0, 255, 255) if is_active else (120, 120, 160)
                        pygame.draw.line(sim_surface, w_col, (wx, wy), (int(tx), int(ty)), 2 if is_active else 1)
                        pygame.draw.circle(sim_surface, w_col, (int(tx), int(ty)), 3 if is_active else 2)

            # 5. Birds & Bots
            if hasattr(env, 'birds_active'):
                for b in range(len(env.birds_active)):
                    if env.birds_active[b]:
                        bx = int(env.birds_x[b])
                        by = int(env.birds_y[b])
                        b_state = env.birds_state[b]
                        color = (0, 255, 0)
                        if b_state == 1: color = (255, 255, 0)
                        elif b_state == 2: color = (255, 0, 0)
                        elif b_state == 3: color = (0, 0, 255)
                        pygame.draw.polygon(sim_surface, color, [(bx, by - 10), (bx - 10, by + 10), (bx + 10, by + 10)])

            if hasattr(env, 'bots_active'):
                for b in range(len(env.bots_active)):
                    if env.bots_active[b]:
                        bx = int(env.bots_x[b])
                        by = int(env.bots_y[b])
                        b_state = env.bots_state[b]
                        if hasattr(env, 'bots_oestrous_phase') and b < len(env.bots_oestrous_phase):
                            b_oes = compute_oestrous_stage(env.bots_oestrous_phase[b])
                            if b_oes == OESTRUS_OESTRUS:
                                pygame.draw.circle(sim_surface, (255, 95, 195), (bx, by), 13, 2)
                            elif b_oes == OESTRUS_PROESTRUS:
                                pygame.draw.circle(sim_surface, (255, 195, 80), (bx, by), 12, 1)
                        color = (0, 255, 0) if b_state == 0 else ((64, 192, 64) if b_state == 1 else (0, 255, 255))
                        pygame.draw.circle(sim_surface, color, (bx, by), 8)

            # 6. Celestial Night Overlay
            if hasattr(env, 'sun_intensity') and env.sun_intensity < 1.0:
                darkness = int(223 * (1.0 - env.sun_intensity)) 
                night_surface = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)))
                night_surface.set_alpha(darkness)
                night_surface.fill((0, 0, 15))
                sim_surface.blit(night_surface, (0, 0))

            if hasattr(env, 'sun_intensity') and env.sun_intensity > 0.0:
                pygame.draw.circle(sim_surface, (255, 255, 200), (int(env.sun_x), int(env.sun_y - 400)), 15)
                halo_radius = int(30 * env.sun_intensity)
                pygame.draw.circle(sim_surface, (255, 200, 0), (int(env.sun_x), int(env.sun_y - 400)), halo_radius, 2)

            # 6b. Ambient Wind Compass Indicator (direction + arrow size scaled by wind strength)
            draw_wind_indicator(sim_surface, env, int(env_blueprint.width) - 44, 44, radius=26)

            # 7. Dashboard View (Three-Panel Anatomical Display vs Forensic Brain Network)
            if SHOW_THREE_PANEL:
                draw_three_panel_anatomical_display(
                    dash_surface, env=env, blueprint=blueprint,
                    width=int(env_blueprint.width),
                    cpg_history=cpg_wave_history
                )
            else:
                tier_font = pygame.font.SysFont("Arial", 24, bold=True)
                tier_text = tier_font.render(f"🧬 TIER: {TARGET_TIER}", True, (0, 255, 255))
                dash_surface.blit(tier_text, (20, 20))
                dash_surface.blit(font.render(f"Gen: {generation} | Life: {env.frames_lived}f", True, (255, 255, 255)), (10, 10))
                dash_surface.blit(font.render(f"Best: {best_score}f", True, (255, 215, 0)), (10, 35))
                dash_surface.blit(font.render(f"EPOCH: {phase_name}", True, phase_color), (10, 60))
                dash_surface.blit(font.render(f"Mutation Rate: {dyn_mutation:.3f}", True, (200, 150, 255)), (10, 85))
                hud_oes_idx = max(0, min(3, int(getattr(env, 'oestrous_stage', OESTRUS_DIOESTRUS))))
                hud_oes_pct = (float(getattr(env, 'oestrous_phase', 0.0)) % TWO_PI) / TWO_PI * 100.0
                hud_oes_cols = ((140, 155, 180), (255, 195, 80), (255, 95, 195), (170, 135, 220))
                dash_surface.blit(font.render(f"Oestrus: {OESTRUS_STAGE_NAMES[hud_oes_idx]} ({hud_oes_pct:.0f}%)", True, hud_oes_cols[hud_oes_idx]), (10, 110))

                # Vitals Bars
                bar_width = 180
                bar_height = 18
                bar_x = int(env_blueprint.width - bar_width - 20)
                bar_y = 20

                stomach_pct = max(0.0, min(1.0, env.stomach[0] / env.max_stomach))
                pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x, bar_y, bar_width, bar_height), border_radius=5)
                fill_col = (100, 255, 100) if stomach_pct > 0.8 else ((255, 255, 100) if stomach_pct > 0.2 else (255, 100, 100))
                pygame.draw.rect(dash_surface, fill_col, (bar_x, bar_y, int(bar_width * stomach_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x, bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"STOMACH: {stomach_pct*100:.1f}%", True, (255, 255, 255)), (bar_x, bar_y + 22))

                v_bar_y = bar_y + 45
                vesicle_pct = np.mean(env.vesicles) / env.max_vesicle_pool
                pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x, v_bar_y, bar_width, bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (0, 255, 255), (bar_x, v_bar_y, int(bar_width * vesicle_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x, v_bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"VESICLES: {int(vesicle_pct*100)}%", True, (255, 255, 255)), (bar_x, v_bar_y + 22))

                # Sleep Pressure (Active-Domain Process S normalized to Process C H_upper) & Health Bars
                hud_sleep_tel = _compute_active_sleep_telemetry(env, blueprint)
                sleep_pressure_pct = hud_sleep_tel["pressure_pct"]
                a_bar_x = bar_x - bar_width - 15
                pygame.draw.rect(dash_surface, (50, 50, 50), (a_bar_x, bar_y, bar_width, bar_height), border_radius=5)
                s_bar_col = (195, 135, 255) if hud_sleep_tel["state_lbl"] == "BI-REM" else ((115, 220, 255) if hud_sleep_tel["state_lbl"].startswith("USWS") else (100, 200, 255))
                pygame.draw.rect(dash_surface, s_bar_col, (a_bar_x, bar_y, int(bar_width * sleep_pressure_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (a_bar_x, bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"SLEEP: {int(sleep_pressure_pct*100)}% ({hud_sleep_tel['act_ado']:.0f}/{hud_sleep_tel['h_upper']:.0f}) [{hud_sleep_tel['state_lbl']}]", True, (255, 255, 255)), (a_bar_x, bar_y + 22))

                hp_pct = max(0.0, min(1.0, env.worm_health[0] / 100.0))
                pygame.draw.rect(dash_surface, (50, 50, 50), (a_bar_x, v_bar_y, bar_width, bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (50, 255, 100), (a_bar_x, v_bar_y, int(bar_width * hp_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (a_bar_x, v_bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"HEALTH: {env.worm_health[0]:.1f}%", True, (255, 255, 255)), (a_bar_x, v_bar_y + 22))

                # 8. Render Forensic Brain Network
                if SHOW_ISOMETRIC:
                    draw_network_isometric(dash_surface, env.neuron_health, env.activations, env.weights, env, blueprint)
                    if SHOW_VISION_HEATMAP:
                        draw_vision_heatmap(dash_surface, env.activations, env.calcium, 20, 165)
                else:
                    if is_2_5d:
                        draw_network_multiboard_flat(dash_surface, env.neuron_health, env.activations, env.weights, env, blueprint)
                        if SHOW_VISION_HEATMAP:
                            draw_vision_heatmap(dash_surface, env.activations, env.calcium, 20, 165)
                    else:
                        ui_grid_width = int(math.sqrt(blueprint.num_neurons))
                        ui_margin_x = 50
                        ui_margin_y = 190 
                        ui_spacing_x = min(100, 800 // max(1, ui_grid_width)) 
                        ui_spacing_y = min(100, 800 // max(1, ui_grid_width)) 

                        draw_activation_heatmap(dash_surface, env.activations, env.calcium, 250, 5)
                        draw_gap_junctions(dash_surface, env, blueprint, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
                        draw_network(dash_surface, env.neuron_health, env.activations, env.weights, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
                        draw_telemetry_pods(dash_surface, env, blueprint, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)

            screen.blit(sim_surface, (0, 0))
            screen.blit(dash_surface, (int(env_blueprint.width), 0))
            pygame.display.flip()
            clock.tick(30)

    pygame.quit()

if __name__ == "__main__":
    if args.shm_monitor is not None:
        run_shm_monitor(
            client_id=args.shm_monitor, blueprint=blueprint, env_blueprint=env_blueprint,
            screen=screen, sim_surface=sim_surface, dash_surface=dash_surface, clock=clock
        )
        sys.exit(0)
    run_main_visualizer()
