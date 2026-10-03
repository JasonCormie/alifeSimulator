import pygame
import numpy as np
import math
import argparse
import os
import sys
import colorsys
import pickle

from systems.state_manager import save_and_log_state, load_or_initialize_state
from systems.simulator import WormEnvironment
from core.genetics import generate_dna, mutate_dna
from models.organism import *
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.telemetry import TelemetryLogger

CHAMPIONS_DIR = "champions"
DEBUG_FILE = "worm_debug_log.txt"
ENABLE_DEEP_LOGGING = False
# Toggle state for heatmap visualization:
# False = Full Brain Activation & Calcium Grid
# True  = Mini Stereoscopic Vision Retinotopic Calcium Map (2x 8x8 Grids)
SHOW_VISION_HEATMAP = False

parser = argparse.ArgumentParser(description="Neuro-Glial Engine Visualizer")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to visualize (0-5).")
parser.add_argument('--species', type=str, default="species_org_v1.json", help="Path to species JSON blueprint.")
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

blueprint = OrganismBlueprint(json_path=args.species)
curriculum = Curriculum(blueprint=blueprint, base_mutation_rate=0.1)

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
    best_dna = generate_dna(blueprint, curriculum, TARGET_TIER)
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
domain_colors = {}
# Safely guarantee a list of node lists regardless of JSON format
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
def draw_directional_synapse(surface, color, start_pos, end_pos, thickness):
    x1, y1 = start_pos
    x2, y2 = end_pos
    dx = x2 - x1
    dy = y2 - y1
    distance = math.hypot(dx, dy)
    if distance < 30: 
        return
    angle = math.atan2(dy, dx)
    end_x = x2 - 15 * math.cos(angle)
    end_y = y2 - 15 * math.sin(angle)
    pygame.draw.line(surface, color, (x1, y1), (end_x, end_y), thickness)
    arrow_length = 10
    arrow_angle = math.pi / 6 
    p1 = (end_x - arrow_length * math.cos(angle - arrow_angle), end_y - arrow_length * math.sin(angle - arrow_angle))
    p2 = (end_x - arrow_length * math.cos(angle + arrow_angle), end_y - arrow_length * math.sin(angle + arrow_angle))
    pygame.draw.polygon(surface, color, [(end_x, end_y), p1, p2]) 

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
                
                if overlap_x_left < overlap_x_right:
                    shared_x = (overlap_x_left + overlap_x_right) // 2
                    start_pt = (shared_x, r1["cy"])
                    end_pt = (shared_x, r2["cy"])
                elif overlap_y_top < overlap_y_bot:
                    shared_y = (overlap_y_top + overlap_y_bot) // 2
                    start_pt = (r1["cx"], shared_y)
                    end_pt = (r2["cx"], shared_y)
                else:
                    dx = abs(r1["cx"] - r2["cx"])
                    dy = abs(r1["cy"] - r2["cy"])
                    if dx > dy:
                        shared_y = r1["cy"] if r1["h"] <= r2["h"] else r2["cy"]
                        start_pt = (r1["cx"], shared_y)
                        end_pt = (r2["cx"], shared_y)
                    else:
                        shared_x = r1["cx"] if r1["w"] <= r2["w"] else r2["cx"]
                        start_pt = (shared_x, r1["cy"])
                        end_pt = (shared_x, r2["cy"])

                is_open = True
                if env.stomach[0] < (blueprint.max_stomach * 0.1):
                    is_open = False
                if env.norepinephrine[d1] > 0.5 or env.norepinephrine[d2] > 0.5:
                    is_open = False
                
                if is_open:
                    if env.vlpo_state[0] == 1:
                        color = (100, 200, 255)
                        width = 10
                    else:
                        color = (150, 150, 160)
                        width = max(3, int(5 * (100 / spacing_x)))
                else:
                    color = (255, 50, 50)
                    width = max(1, int(3 * (100 / spacing_x)))
                    
                pygame.draw.line(surface, color, start_pt, end_pt, width)

# STREAMING_CHUNK:Defining chemical telemetry pod renderer... 
def draw_telemetry_pods(surface, env, blueprint, offset_x, offset_y, grid_spacing_x, grid_spacing_y):
    chem_colors = [(255, 50, 255), (255, 255, 50), (50, 255, 255), (50, 255, 50)]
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
            h = int(min(1.0, max(0.0, level)) * max_h)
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

    for eye_name, start_idx, origin_x in eye_configs:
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
    for i in range(blueprint.num_neurons): 
        for j in range(blueprint.num_neurons): 
            weight = weights[i * blueprint.num_neurons + j]
            if abs(weight) > 0.3:
                c_i, r_i = i // grid_size, i % grid_size
                c_j, r_j = j // grid_size, j % grid_size
                x_i = margin_x + c_i * spacing_x
                y_i = margin_y + r_i * spacing_y
                x_j = margin_x + c_j * spacing_x
                y_j = margin_y + r_j * spacing_y
                
                thickness = max(1, min(8, int(abs(weight) * 3)))
                is_active = activations[i] > 0.5 
                
                if blueprint.neuron_type[i] == 1:
                    color = (255, 255, 255) if is_active else (75, 80, 95)
                else:
                    if blueprint.node_signs[i] > 0:
                        color = (100, 255, 100) if is_active else (20, 80, 20)
                    else:
                        color = (255, 100, 100) if is_active else (90, 25, 25)
                        
                draw_directional_synapse(screen, color, (x_i, y_i), (x_j, y_j), thickness)      

    # 3. Neuron Nodes & Anatomical Badges
    for i in range(blueprint.num_neurons):
        c, r = i // grid_size, i % grid_size
        x = margin_x + c * spacing_x
        y = margin_y + r * spacing_y
        intensity = max(0, min(255, int(neuron_health[i] * 255)))
        
        if i in blueprint.sensory_and_cpg_nodes: 
            base_color = (100, 100, intensity)
        elif i in blueprint.motor_nodes: 
            base_color = (intensity, 128, 128)
        else: 
            base_color = (150, intensity, 150)
            
        tactile_nodes = getattr(env.blueprint, 'tactile_sensor_nodes', np.array([getattr(env.blueprint, 'idx_touch_l', -1), getattr(env.blueprint, 'idx_touch_r', -1)]))
        if i in tactile_nodes and env.inputs[i] > 0.1: 
            base_color = (200, 200, 255) 
        elif hasattr(env.blueprint, 'idx_pain_l') and i in [env.blueprint.idx_pain_l, getattr(env.blueprint, 'idx_pain_r', -1), getattr(env.blueprint, 'idx_stomach_cramp', -1), getattr(env.blueprint, 'idx_pain_int', -1)] and env.inputs[i] > 0.1: 
            base_color = (255, 50, 50)   
        elif hasattr(env.blueprint, 'idx_amygdala_bla') and i == env.blueprint.idx_amygdala_bla and env.activations[env.blueprint.idx_amygdala_bla] > env.physio_dna[10]: 
            base_color = (255, 100, 100) 
        elif hasattr(env.blueprint, 'idx_amygdala_cea') and i == env.blueprint.idx_amygdala_cea and env.activations[env.blueprint.idx_amygdala_cea] > env.physio_dna[10]: 
            base_color = (255, 100, 100) 

        node_rad = max(3, min(8, spacing_x // 6))
        pygame.draw.circle(screen, base_color, (x, y), node_rad)
        if activations[i] > 0.5 or env.inputs[i] > 0.5:
            pygame.draw.circle(screen, (255, 255, 255), (x, y), max(1, node_rad // 2))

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
            elif lbl_text in ["hunger", "sated", "cpg"]: color = (255, 200, 100) 

            y_offset = 20 if "out" in lbl_text else -30
            lbl_surface = lbl_font.render(lbl_text, True, color)
            screen.blit(lbl_surface, (x - lbl_surface.get_width() // 2, y + y_offset))

max_x = spawn_x
min_x = spawn_x
max_y = spawn_y
min_y = spawn_y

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
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_f:
            fast_mode = not fast_mode
        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_v, pygame.K_c):
            SHOW_VISION_HEATMAP = not SHOW_VISION_HEATMAP
            mode_str = "Stereoscopic Vision (2x 8x8 Grids)" if SHOW_VISION_HEATMAP else "Full Brain Calcium Map"
            print(f"👁️ Visualizer Display Mode Toggled -> {mode_str}")
    is_dead, death_reason, meal_triggered, bird_attacking = env.step(fast_mode=fast_mode)
    dyn_mutation = curriculum.get_active_mutation_rate(TARGET_TIER) 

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
                foods_str = ", ".join([f"{fx:.1f}" for fx in env.foods_x])
                
                
                # ---> NEW: Extract Chemical States <---
                da = np.mean(env.dopamine)
                se = np.mean(env.serotonin)
                ne = np.mean(env.norepinephrine)
                ach = np.mean(env.acetylcholine)
                mel = np.mean(env.melatonin)
                sleep_pressure = np.mean(env.adenosine_pool)
                # Determine Sleep State
                is_asleep_bool = env.vlpo_state[0] == 1
                is_asleep_str = "YES" if is_asleep_bool else "NO"
        
                if is_asleep_bool:
                 # ---> FIX: Read the ACh Latch to accurately determine REM state!
                    rem_state = "REM" if ach > 0.5 else "NREM"
                else:
                    rem_state = "AWAKE"
                

                 # Format Astro Demands safely
                astro_demands_list = [f"{d:.2f}" for d in env.ambient_gaba]
                astro_demands_str = "[" + ", ".join(astro_demands_list) + "]"
                log_str = f"""
[Gen {generation} | Frame {env.frames_lived:04d}] --- DEEP STATE DUMP ---
  Inputs Fired : {active_inputs.tolist()}
  Position     : Worm_X={env.worm_x[0]:.1f} | Foods_X={env.foods_x[:5]}...
  Stomach      : {env.stomach[0]:.2f} / {env.max_stomach:.2f}
  Vesicles     : Avg {np.mean(env.vesicles):.2f} / {env.max_vesicle_pool:.2f} / 1.00 | Min: {np.min(env.vesicles):.2f}
  Calcium (STP): Avg {np.mean(env.calcium):.3f} | Max: {np.max(env.calcium):.3f} | Max: {np.max(env.calcium):.3f}   <-- Working Memory
  Activations  : {np.sum(env.activations > 0.5)}/{blueprint.num_neurons} nodes firing | Max Signal: {np.max(env.activations):.4f}
  Traces       : Mean: {np.mean(env.traces):.4f} | Max: {np.max(env.traces):.4f}
  Sleep Tags   : Mean: {np.mean(env.synaptic_tags):.4f} | Max: {np.max(env.synaptic_tags):.4f}
  Health       : Min: {np.min(env.neuron_health):.4f} | Max: {np.max(env.neuron_health):.4f} | Dead: {np.sum(env.neuron_health <= 0)}/{blueprint.num_neurons}
  Astro Demands: [f"{astro_demands_str}" for dom in blueprint.astrocyte_domains]
  Weights      : Min: {np.min(env.weights):.4f} | Max: {np.max(env.weights):.4f} | Mean: {np.mean(env.weights):.4f}"

  --- SENSOR DEBUG ---

                  value              health
  smell_food_l_1: {env.inputs[16]}   {env.neuron_health[16]}
  smell_food_l_2: {env.inputs[17]}   {env.neuron_health[17]}
  smell_food_r_1: {env.inputs[40]}   {env.neuron_health[40]}
  smell_food_r_2: {env.inputs[41]}   {env.neuron_health[41]}
  
  🧪 --- CHEMICAL COMPASS ---
  State        : Asleep: {is_asleep_str} | Phase: {rem_state}
  Adenosine    : {sleep_pressure:.2f} (Sleep Pressure)
  Melatonin    : {mel:.3f} (Darkness)
  Acetylcholine: {ach:.3f} (Focus/Learning)
  Dopamine     : {da:.3f} (Reward/LTP)
  Serotonin    : {se:.3f} (Patience/LTD)
  Norepinephrine:{ne:.3f} (Panic/Vasomotion)
"""
                f.write(log_str)
                f.write("-" * 50 + "\n")
                formatted_params = [f"[{i}]:{val:.4f}" for i, val in enumerate(env.physio_dna)]
                f.write(", ".join(formatted_params) + "\n")
                f.write("-" * 50 + "\n")

            if meal_triggered:
                decay_val = env.physio_dna[IDX_DECAY]
                lr_val = env.physio_dna[IDX_LEARN_RATE]
                f.write(f"[Frame {env.frames_lived}] 🟢 MEAL TRIGGERED! Stomach -> {env.max_stomach:.1f} | Applied Tax: {decay_val:.4f} | LR: {lr_val:.4f}\n")

            if len(env.neurogenesis_events) > 0:
                f.write(f"[Frame {env.frames_lived}] ⚡ NEUROGENESIS: {len(env.neurogenesis_events)} pathways structurally reinforced.\n")

            if is_dead:
                f.write(f"[Frame {env.frames_lived}] 💀 DEATH: {death_reason}\n\n")



    if is_dead:
        max_distance_traveled = max(abs(max_x - spawn_x), abs(min_x - spawn_x), abs(max_y - spawn_y), abs(min_y - spawn_y))
        safe_dist = float(max_distance_traveled)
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
        dash_surface.fill((50, 50, 50))
        screen.fill((20, 20, 20))

        # 1. Arena Bounds
        arena_rect = pygame.Rect(10, 10, int(env_blueprint.width - 20), int(env_blueprint.height - 20))
        pygame.draw.rect(sim_surface, (70, 70, 90), arena_rect, 4, border_radius=10)

        # 2. Food Particles
        foods_y = getattr(env, 'foods_y', [env_blueprint.height / 2] * len(env.foods_x))
        worm_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
        worm_angle = getattr(env, 'worm_angle', [0.0])[0]

        for i in range(len(env.foods_x)):
            if env.foods_active[i]:
                fx = int(env.foods_x[i])
                fy = int(foods_y[i])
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
           

        # 4. Worm Body & Heading
        wx, wy = int(env.worm_x[0]), int(worm_y)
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

        # 7. Left Dashboard HUD Text & Vitals
        tier_font = pygame.font.SysFont("Arial", 24, bold=True)
        tier_text = tier_font.render(f"🧬 TIER: {TARGET_TIER}", True, (0, 255, 255))
        dash_surface.blit(tier_text, (20, 20))
        dash_surface.blit(font.render(f"Gen: {generation} | Life: {env.frames_lived}f", True, (255, 255, 255)), (10, 10))
        dash_surface.blit(font.render(f"Best: {best_score}f", True, (255, 215, 0)), (10, 35))
        dash_surface.blit(font.render(f"EPOCH: {phase_name}", True, phase_color), (10, 60))
        dash_surface.blit(font.render(f"Mutation Rate: {dyn_mutation:.3f}", True, (200, 150, 255)), (10, 85))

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

        # Sleep Pressure (Adenosine) & Health Bars
        sleep_pressure_pct = min(1.0, np.mean(env.adenosine_pool) / 200.0)
        a_bar_x = bar_x - bar_width - 15
        pygame.draw.rect(dash_surface, (50, 50, 50), (a_bar_x, bar_y, bar_width, bar_height), border_radius=5)
        pygame.draw.rect(dash_surface, (100, 200, 255), (a_bar_x, bar_y, int(bar_width * sleep_pressure_pct), bar_height), border_radius=5)
        pygame.draw.rect(dash_surface, (200, 200, 200), (a_bar_x, bar_y, bar_width, bar_height), 2, border_radius=5)
        dash_surface.blit(lbl_font.render(f"SLEEP PRESSURE: {int(sleep_pressure_pct*100)}%", True, (255, 255, 255)), (a_bar_x, bar_y + 22))

        hp_pct = max(0.0, min(1.0, env.worm_health[0] / 100.0))
        pygame.draw.rect(dash_surface, (50, 50, 50), (a_bar_x, v_bar_y, bar_width, bar_height), border_radius=5)
        pygame.draw.rect(dash_surface, (50, 255, 100), (a_bar_x, v_bar_y, int(bar_width * hp_pct), bar_height), border_radius=5)
        pygame.draw.rect(dash_surface, (200, 200, 200), (a_bar_x, v_bar_y, bar_width, bar_height), 2, border_radius=5)
        dash_surface.blit(lbl_font.render(f"HEALTH: {env.worm_health[0]:.1f}%", True, (255, 255, 255)), (a_bar_x, v_bar_y + 22))

        # 8. Render Forensic Brain Network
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
