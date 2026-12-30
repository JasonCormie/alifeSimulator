import os
import pickle
import re
import numpy as np

from core.genetics import generate_dna, randomize_new_tier_nodes
from core.curriculum import Curriculum
from models.organism import OrganismBlueprint

CHAMPIONS_DIR = "champions"
HISTORY_DIR = "history"
BENCHMARK_CSV_HEADER = (
    "gen,event,vault_val_mean,vault_val_tm,vault_val_med,"
    "vault_val_avgf,vault_val_eggs,best_isl_id,best_isl_val_tm"
)


def generate_validation_seeds(lineage_seed, tier, count=60):
    """Deterministically derives `count` fixed unseen validation seeds disjoint from training CRN draws."""
    seed_int = abs(int(lineage_seed)) if lineage_seed is not None else 0
    tier_int = abs(int(tier))
    count_int = max(1, int(count))
    ss = np.random.SeedSequence([seed_int, tier_int, 20261212, count_int])
    rng = np.random.Generator(np.random.PCG64(ss))
    return tuple(int(s) for s in rng.integers(1, 2**31 - 1, size=count_int))


def generate_vault_guard_seeds(lineage_seed, tier, count=60):
    """Deterministically derives `count` fixed Vault-guard seeds strictly disjoint from VALIDATION_SEEDS."""
    seed_int = abs(int(lineage_seed)) if lineage_seed is not None else 0
    tier_int = abs(int(tier))
    count_int = max(1, int(count))
    ss = np.random.SeedSequence([seed_int, tier_int, 20261219, count_int])
    rng = np.random.Generator(np.random.PCG64(ss))
    return tuple(int(s) for s in rng.integers(1, 2**31 - 1, size=count_int))


def append_benchmark_log(
    tier,
    generation,
    event,
    vault_val_mean,
    vault_val_tm,
    vault_val_med,
    vault_val_avgf,
    vault_val_eggs,
    best_isl_id,
    best_isl_val_tm,
    history_dir=None,
):
    """Appends one fixed-seed validation benchmark snapshot to history/benchmark_tier_{tier}.csv."""
    out_dir = history_dir if history_dir is not None else HISTORY_DIR
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"benchmark_tier_{tier}.csv")
    needs_header = (not os.path.exists(csv_path)) or (os.path.getsize(csv_path) == 0)
    safe_event = str(event or "periodic").replace(",", ";").replace("\n", " ").strip()
    with open(csv_path, "a") as f:
        if needs_header:
            f.write(BENCHMARK_CSV_HEADER + "\n")
        f.write(
            f"{int(generation)},{safe_event},{int(round(vault_val_mean))},{int(round(vault_val_tm))},"
            f"{int(round(vault_val_med))},{int(round(vault_val_avgf))},{int(vault_val_eggs)},"
            f"{int(best_isl_id)},{int(round(best_isl_val_tm))}\n"
        )
    return csv_path


def get_persisted_seed(tier):
    """Retrieves persisted lineage seed for a specific tier if checkpoint exists."""
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    if os.path.exists(tier_state_file):
        try:
            with open(tier_state_file, "rb") as f:
                state = pickle.load(f)
            if isinstance(state, dict) and 'seed' in state and state['seed'] is not None:
                return int(state['seed'])
        except Exception:
            pass
            
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    if os.path.exists(tier_save_file):
        try:
            data = np.load(tier_save_file)
            if 'seed' in data and data['seed'] is not None:
                return int(data['seed'])
        except Exception:
            pass
    return None


def find_ancestor_seed(tier):
    """Searches backwards through ancestor tiers (tier-1 down to 0) for a persisted lineage seed."""
    for t in range(tier - 1, -1, -1):
        s = get_persisted_seed(t)
        if s is not None:
            return t, s
    return None, None


def audit_tier0_seed(species_path_or_dict, seed):
    """
    Performs an ultra-fast (<5ms) algebraic graph audit on a candidate lineage seed
    at Curriculum Tier 0 to verify structural steering viability before simulation.
    
    Checks:
    1. Projection neuron density (path bandwidth across motherboard/domains).
    2. GABAergic ratio (inhibitory balance under Dale's principle).
    3. Bilateral sensorimotor path counts (2-hop and 3-hop Smell -> Motors).
    4. Contralateral steering arcs (Cross-hemispheric communication).
    5. Motor hub presynaptic inhibition (avoids motor freezing / hyperpolarization).
    
    Returns a dict with metrics, red_flags, score (0-100), and viability status.
    """
    bp = OrganismBlueprint(species_path_or_dict, seed=seed)
    curr = Curriculum(bp, seed=seed)
    unlocked = np.array(curr.get_all_unlocked_nodes_up_to(0))
    N = bp.num_neurons

    anatomy_2d = bp.flat_anatomy_mask.reshape((N, N))
    dist_2d = bp.distance_buffer.reshape((N, N))
    is_local = (bp.neuron_type == 0).reshape(N, 1)
    spatial_invalid = is_local & (dist_2d > bp.r_max)
    allowed = (anatomy_2d > 0) & (~spatial_invalid)
    tier_allowed = allowed[np.ix_(unlocked, unlocked)].astype(float)

    labels = bp.get_node_labels()
    u_map = {n: i for i, n in enumerate(unlocked)}
    
    smell_l = [u_map[idx] for idx, name in labels.items() if 'SMELL_FOOD_L' in name and idx in u_map]
    smell_r = [u_map[idx] for idx, name in labels.items() if 'SMELL_FOOD_R' in name and idx in u_map]
    motor_l = [u_map[idx] for idx, name in labels.items() if 'OUT_L' in name and idx in u_map]
    motor_r = [u_map[idx] for idx, name in labels.items() if 'OUT_R' in name and idx in u_map]

    if not smell_l and hasattr(bp, 'idx_smell_food_l_1') and bp.idx_smell_food_l_1 in u_map:
        smell_l.append(u_map[bp.idx_smell_food_l_1])
    if not smell_r and hasattr(bp, 'idx_smell_food_r_1') and bp.idx_smell_food_r_1 in u_map:
        smell_r.append(u_map[bp.idx_smell_food_r_1])
    if not motor_l and hasattr(bp, 'motor_l'):
        motor_l.extend([u_map[n] for n in bp.motor_l if n in u_map])
    if not motor_r and hasattr(bp, 'motor_r'):
        motor_r.extend([u_map[n] for n in bp.motor_r if n in u_map])

    signs = bp.node_signs[unlocked]
    num_unlocked = len(unlocked)
    num_proj = np.sum(bp.neuron_type[unlocked] == 1)
    num_inhib = np.sum(signs == -1.0)

    proj_ratio = num_proj / max(1, num_unlocked)
    inhib_ratio = num_inhib / max(1, num_unlocked)

    A = tier_allowed
    A2 = A @ A
    A3 = A2 @ A

    all_motors = list(set(motor_l + motor_r))
    paths_l = float(np.sum(A2[smell_l, :][:, all_motors]) + np.sum(A3[smell_l, :][:, all_motors])) if smell_l and all_motors else 0.0
    paths_r = float(np.sum(A2[smell_r, :][:, all_motors]) + np.sum(A3[smell_r, :][:, all_motors])) if smell_r and all_motors else 0.0

    contra_l = float(np.sum(A2[smell_l, :][:, motor_r]) + np.sum(A3[smell_l, :][:, motor_r])) if smell_l and motor_r else 0.0
    contra_r = float(np.sum(A2[smell_r, :][:, motor_l]) + np.sum(A3[smell_r, :][:, motor_l])) if smell_r and motor_l else 0.0

    if all_motors:
        presyn = np.where(A[:, all_motors].sum(axis=1) > 0)[0]
        motor_inhib_frac = float(np.mean(signs[presyn] == -1.0)) if len(presyn) > 0 else 0.0
    else:
        motor_inhib_frac = 0.0

    # Diagnostic census of ventral-horn Renshaw cells & contralateral inhibitory V0d/dI6 CINs in Tier 0
    renshaw_count = int(np.sum(bp.node_biophysics_type[unlocked] == 13)) if hasattr(bp, 'node_biophysics_type') else 0
    contra_inhib_cins = 0
    if hasattr(bp, 'node_hemisphere') and motor_l and motor_r:
        hemi_u = bp.node_hemisphere[unlocked]
        for idx_u in range(num_unlocked):
            if signs[idx_u] < 0.0 and bp.neuron_type[unlocked[idx_u]] == 1:
                if (hemi_u[idx_u] == -1 and A[idx_u, motor_r].sum() > 0) or (hemi_u[idx_u] == 1 and A[idx_u, motor_l].sum() > 0):
                    contra_inhib_cins += 1

    total_paths = paths_l + paths_r
    asymmetry = abs(paths_l - paths_r) / max(1.0, max(paths_l, paths_r))

    red_flags = []
    if paths_l == 0 or paths_r == 0:
        red_flags.append("DISCONNECTED_SENSORIMOTOR")
    if contra_l == 0 and contra_r == 0:
        red_flags.append("NO_CONTRALATERAL_ROUTING")
    is_spinal_arch = bool(getattr(bp, 'spinal_inhibition_architecture', False))
    inhib_hi = 0.48 if is_spinal_arch else 0.35
    if inhib_ratio < 0.12:
        red_flags.append(f"GABA_STARVED ({inhib_ratio*100:.1f}%)")
    elif inhib_ratio > inhib_hi:
        red_flags.append(f"GABA_DROWNED ({inhib_ratio*100:.1f}%)")
    if is_spinal_arch:
        if motor_inhib_frac < 0.18:
            red_flags.append(f"MOTOR_INHIB_STARVED ({motor_inhib_frac*100:.1f}%)")
        elif motor_inhib_frac > 0.65:
            red_flags.append(f"MOTOR_INHIB_CHOKED ({motor_inhib_frac*100:.1f}%)")
    else:
        if motor_inhib_frac > 0.35:
            red_flags.append(f"MOTOR_INHIB_CHOKED ({motor_inhib_frac*100:.1f}%)")
    if proj_ratio < 0.12:
        red_flags.append(f"PROJECTION_STARVED ({proj_ratio*100:.1f}%)")
    if total_paths < 300:
        red_flags.append(f"LOW_BANDWIDTH ({int(total_paths)} paths)")

    # Composite score (0 to 100)
    score = 100.0
    inhib_target = 0.35 if is_spinal_arch else 0.24
    score -= min(35.0, abs(inhib_ratio - inhib_target) * 140.0)
    score -= min(25.0, abs(proj_ratio - 0.30) * 80.0)
    if is_spinal_arch:
        # Reward balanced ventral-horn perisomatic + commissural inhibitory stoichiometry (~38%)
        score -= min(20.0, abs(motor_inhib_frac - 0.38) * 60.0)
    else:
        score -= min(20.0, motor_inhib_frac * 50.0)
    score -= min(20.0, asymmetry * 40.0)
    if total_paths < 600:
        score -= min(20.0, (600 - total_paths) / 20.0)
    for _ in red_flags:
        score -= 15.0
    score = max(0.0, min(100.0, score))

    viable = len(red_flags) == 0
    status = 'HEALTHY' if score >= 75 else ('ADEQUATE' if score >= 55 else 'MARGINAL')

    return {
        'seed': seed,
        'viable': viable,
        'score': score,
        'status': status,
        'unlocked_count': num_unlocked,
        'proj_ratio': proj_ratio,
        'inhib_ratio': inhib_ratio,
        'paths_l': paths_l,
        'paths_r': paths_r,
        'total_paths': total_paths,
        'contra_paths': contra_l + contra_r,
        'motor_inhib_frac': motor_inhib_frac,
        'renshaw_count': renshaw_count,
        'contra_inhib_cins': contra_inhib_cins,
        'asymmetry': asymmetry,
        'red_flags': red_flags
    }


def find_viable_tier0_seed(species_path_or_dict, max_attempts=50):
    """
    Quickly generates and audits candidate seeds until a healthy, viable
    Tier 0 architecture is found. Typically succeeds in 1-3 attempts (<15ms).
    """
    best_seed = None
    best_audit = None
    best_score = -1.0

    for _ in range(max_attempts):
        cand = int(np.random.randint(1, 1000000))
        audit = audit_tier0_seed(species_path_or_dict, cand)
        if audit['viable'] and audit['score'] > best_score:
            best_seed = cand
            best_audit = audit
            best_score = audit['score']
            if audit['score'] >= 75.0:  # Strong candidate found
                return best_seed, best_audit

    if best_seed is not None:
        return best_seed, best_audit
    
    cand = int(np.random.randint(1, 1000000))
    return cand, audit_tier0_seed(species_path_or_dict, cand)


def screen_candidate_seeds_report(species_path_or_dict, count=10):
    """
    Scans candidate seeds for Tier 0 viability and prints a formatted diagnostic report.
    """
    species_name = species_path_or_dict if isinstance(species_path_or_dict, str) else "Active Blueprint"
    print("=" * 105)
    print(f"🔬 TIER 0 LINEAGE SEED PRE-FLIGHT AUDIT ({species_name})")
    print(f"   Screening {count} candidate random seeds for topological steering viability...")
    print("=" * 105)
    print(f"{'Rank':<5} {'Seed':<9} {'Score':<7} {'Status':<10} {'Proj%':<7} {'GABA%':<7} {'Paths (L/R)':<17} {'MotorInhib%':<12} {'Flags'}")
    print("-" * 105)

    results = []
    for _ in range(count):
        cand = int(np.random.randint(1, 1000000))
        results.append(audit_tier0_seed(species_path_or_dict, cand))

    sorted_res = sorted(results, key=lambda x: x['score'], reverse=True)
    for rank, r in enumerate(sorted_res, start=1):
        paths_str = f"{int(r['paths_l'])} / {int(r['paths_r'])}"
        proj_str = f"{r['proj_ratio']*100:.1f}%"
        gaba_str = f"{r['inhib_ratio']*100:.1f}%"
        motor_in_str = f"{r['motor_inhib_frac']*100:.1f}%"
        flags_str = ', '.join(r['red_flags']) if r['red_flags'] else '-'
        print(f"{rank:<5} {r['seed']:<9} {r['score']:<7.1f} {r['status']:<10} {proj_str:<7} {gaba_str:<7} {paths_str:<17} {motor_in_str:<12} {flags_str}")
    print("=" * 105)
    best = sorted_res[0]
    print(f"⭐ Recommended Seed: {best['seed']} (Score: {best['score']:.1f}/100 - {best['status']})")
    print(f"   Run headless: python3 runners/headless.py --tier 0 --seed {best['seed']}")
    print(f"   Run headed:   python3 runners/headed.py --tier 0 --seed {best['seed']}")
    print("=" * 105)
    return sorted_res


def resolve_lineage_seed(tier, explicit_seed=None, species_path="species_org_v12.json", default_fallback=42):
    """
    Resolves the authoritative lineage seed for an organism bloodline.
    
    1. If current tier checkpoint exists:
       - Resumes with existing persisted seed.
       - Warns if user provided a conflicting --seed argument.
    2. If starting a new tier > 0:
       - Inherits lineage seed from previous tier champion (phylogenetic inheritance).
       - Warns if user provided a conflicting --seed argument.
    3. If starting a new Tier 0 lineage:
       - Uses explicit_seed if provided via CLI (--seed).
       - Otherwise screens candidates and selects a verified viable seed.
    """
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    has_current_checkpoint = os.path.exists(tier_state_file) or os.path.exists(tier_save_file)

    # 1. Check current tier's existing checkpoint
    if has_current_checkpoint:
        current_seed = get_persisted_seed(tier)
        if current_seed is not None:
            if explicit_seed is not None and int(explicit_seed) != current_seed:
                print(f"⚠️ Existing Tier {tier} session found with persisted lineage seed {current_seed}.")
                print(f"   Ignoring requested --seed {explicit_seed} to prevent neural topology corruption.")
                print(f"   (To start fresh with seed {explicit_seed}, delete or archive '{CHAMPIONS_DIR}/').")
            else:
                print(f"🔄 Resuming Tier {tier} lineage with persisted seed: {current_seed}")
            return current_seed
        else:
            # Legacy checkpoint without seed
            legacy_seed = int(explicit_seed) if explicit_seed is not None else int(default_fallback)
            print(f"🔄 Resuming legacy Tier {tier} session (using seed: {legacy_seed})")
            return legacy_seed

    # 2. If tier > 0, inherit from ancestor
    if tier > 0:
        anc_tier, anc_seed = find_ancestor_seed(tier)
        if anc_seed is not None:
            if explicit_seed is not None and int(explicit_seed) != anc_seed:
                print(f"⚠️ Phylogenetic Inheritance: Found Tier {anc_tier} ancestor with seed {anc_seed}.")
                print(f"   Overriding requested --seed {explicit_seed} with {anc_seed} to preserve ancestral brain topology.")
            else:
                print(f"🧬 Inheriting foundational lineage seed {anc_seed} from Tier {anc_tier} Champion.")
            return anc_seed
        # Check if an ancestor checkpoint exists even if it lacked 'seed' (legacy ancestor)
        for t in range(tier - 1, -1, -1):
            if os.path.exists(os.path.join(CHAMPIONS_DIR, f"tier_{t}_state.pkl")) or os.path.exists(os.path.join(CHAMPIONS_DIR, f"tier_{t}_best.npz")):
                legacy_seed = int(explicit_seed) if explicit_seed is not None else int(default_fallback)
                print(f"🧬 Inheriting from legacy Tier {t} Champion (using seed: {legacy_seed}).")
                return legacy_seed

        if explicit_seed is not None:
            return int(explicit_seed)
        return int(default_fallback)

    # 3. New Tier 0 Lineage
    if explicit_seed is not None:
        seed = int(explicit_seed)
        audit = audit_tier0_seed(species_path, seed)
        if audit['viable']:
            print(f"🌱 Spawning new Tier 0 lineage with explicit seed: {seed} [Viability: {audit['score']:.1f}/100 - {audit['status']}]")
        else:
            print(f"⚠️ Spawning new Tier 0 lineage with explicit seed: {seed} [WARNING: {', '.join(audit['red_flags'])} | Score: {audit['score']:.1f}/100 - {audit['status']}]")
        return seed
    else:
        seed, audit = find_viable_tier0_seed(species_path)
        print(f"🎲 Rolled verified viable Tier 0 lineage seed: {seed} [Score: {audit['score']:.1f}/100 - {audit['status']} | Paths: {int(audit['total_paths'])} | GABA: {audit['inhib_ratio']*100:.1f}%]")
        return seed


def _write_champion_npz(tier_save_file, champ_score, champ_dna, seed=None):
    """Atomically writes the tier's champion weights and earned score to .npz."""
    if champ_dna is None:
        return
    save_tmp_file = f"{tier_save_file}.tmp.npz"
    if seed is not None:
        np.savez(save_tmp_file, time=int(champ_score), weights=champ_dna, seed=int(seed))
    else:
        np.savez(save_tmp_file, time=int(champ_score), weights=champ_dna)
    os.replace(save_tmp_file, tier_save_file)


_DOT_NODE_ID_RE = re.compile(r'^\s*"([^"]+)"')
_DOT_EDGE_RE = re.compile(r'^\s*"([^"]+)"\s*->\s*"([^"]+)"(.*)$')
_DOT_ISLAND_TAG_RE = re.compile(r'(?:^i|_i)(\d+)_')
_DOT_GEN_RE = re.compile(r'_(\d+)$')

_ISLAND_CLUSTER_STYLE = {
    'elite': ('ELITE (25L MF Polisher)', '#eef9ee', '#2e7d32'),
    'branch_a': ('NEUTRAL DRIFT (12L NI Walk)', '#eef5ff', '#1565c0'),
    'branch_b': ('HILL CLIMBER (21L MF Climber)', '#fffbe6', '#b78103'),
    'wasteland': ('RADIOACTIVE WASTELAND (12L Mutator)', '#f9eefb', '#7b1fa2'),
}


def _extract_dot_node_id(node_line):
    m_id = _DOT_NODE_ID_RE.match(node_line)
    return m_id.group(1) if m_id else None


def _extract_dot_gen(nid):
    if not nid:
        return -1
    m_g = _DOT_GEN_RE.search(nid)
    return int(m_g.group(1)) if m_g else -1


def _dot_execution_phase(nid):
    """Sub-generation ordering: normal events (0) -> Tournament (1) -> post-Tournament winner/reseed (2) -> Heroic Winner (3)."""
    if not nid:
        return 0
    if nid.startswith("hero_"):
        return 3
    if nid.startswith(("doom_reseed_", "doom_winner_")):
        return 2
    if nid.startswith("doom_"):
        return 1
    return 0


def _classify_dot_node_island(node_line, wasteland_idx=3):
    """Maps a Graphviz DOT node declaration to its island index, or None for global/legacy trunk nodes."""
    nid = _extract_dot_node_id(node_line)
    if not nid:
        return None
    m_isl = _DOT_ISLAND_TAG_RE.search(nid)
    if m_isl:
        return int(m_isl.group(1))
    if nid.startswith("elite_reanchor_"):
        return 0
    if nid.startswith("waste_"):
        return wasteland_idx
    return None


def _write_lineage_dot(tier_dot_file, nodes, edges, islands=None):
    """
    Atomically writes the Graphviz lineage DOT file.
    When multi-island evolution is active (either `islands` is provided or island-tagged
    nodes exist), uses `newrank=true` + an invisible chronological generation spine so
    vertical height strictly mirrors execution order:
      - Island swimlanes are split cleanly across Tournament epochs (`Era 1`, `Era 2`, ...),
        preventing any cluster from wrapping around a Tournament node and reversing arrows.
      - All competing islands point DOWN into each Cross-Island Tournament (`compete`/`winner`).
      - Each Tournament points DOWN to the Elite winner (`winner -> I0`) and any weakest-branch
        hybrid re-seed (`sex`).
      - Legacy single-lineage checkpoints remain compact and flat.
    """
    num_islands_hint = len(islands) if (isinstance(islands, list) and len(islands) >= 2) else 4
    wasteland_idx = num_islands_hint - 1

    parsed_nodes = []
    island_gens = []
    for line in nodes:
        nid = _extract_dot_node_id(line)
        isl_idx = _classify_dot_node_island(line, wasteland_idx=wasteland_idx)
        gen_num = _extract_dot_gen(nid)
        phase = _dot_execution_phase(nid)
        parsed_nodes.append((line, nid, isl_idx, gen_num, phase))
        if isl_idx is not None and gen_num >= 0:
            island_gens.append(gen_num)

    use_island_layout = (isinstance(islands, list) and len(islands) >= 2) or (len(island_gens) > 0)

    dot_tmp_file = f"{tier_dot_file}.tmp"
    with open(dot_tmp_file, "w") as f:
        f.write("digraph EvolutionTree {\n")
        if not use_island_layout:
            f.write('  node [shape=box, style=filled, fontname="Arial"];\n')
            if nodes:
                f.write("\n".join(nodes) + "\n")
            if edges:
                f.write("\n".join(edges) + "\n")
            f.write("}\n")
        else:
            f.write('  rankdir=TB;\n')
            f.write('  newrank=true;\n')
            f.write('  compound=true;\n')
            # Use curved splines (`splines=true`) on modest trees for readability,
            # but switch to straight segments (`splines=line`) on tall trees (>150 nodes):
            # Graphviz 2.42.4 segfaults in routesplines/checkpath on tall multi-island graphs
            # with long-span `constraint=false` cross-island sex/graft/rollback edges.
            spline_mode = "line" if len(nodes) > 150 else "true"
            f.write(f'  splines={spline_mode};\n')
            f.write('  nodesep=0.45;\n')
            f.write('  ranksep=0.48;\n')
            f.write('  fontname="Arial";\n')
            f.write('  node [shape=box, style=filled, fontname="Arial", fontsize=10];\n')
            f.write('  edge [fontname="Arial", fontsize=9];\n\n')

            # Compact visual legend for islands + sexual recombination + tournament flow
            f.write('  subgraph cluster_legend {\n')
            f.write('    label="4-Island & Sexual Recombination Legend";\n')
            f.write('    style="rounded,filled";\n')
            f.write('    fillcolor="#fafafa";\n')
            f.write('    color="#888888";\n')
            f.write('    fontsize=11;\n')
            f.write('    "legend_key" [shape=plaintext, style="", fillcolor="none", label=<\n')
            f.write('      <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">\n')
            f.write('        <TR><TD COLSPAN="4" BGCOLOR="#eaeaea"><B>Islands (Chronological Swimlanes)</B></TD></TR>\n')
            f.write('        <TR>\n')
            f.write('          <TD BGCOLOR="lightgreen">I0: ELITE (25L MF)</TD>\n')
            f.write('          <TD BGCOLOR="lightskyblue">I1: NEUTRAL DRIFT (12L NI)</TD>\n')
            f.write('          <TD BGCOLOR="khaki">I2: HILL CLIMBER (21L MF)</TD>\n')
            f.write('          <TD BGCOLOR="plum">I3: WASTELAND (12L Mut)</TD>\n')
            f.write('        </TR>\n')
            f.write('        <TR><TD COLSPAN="4" BGCOLOR="#eaeaea"><B>Sexual Recombination, Mutation &amp; Tournament Events</B></TD></TR>\n')
            f.write('        <TR>\n')
            f.write('          <TD BGCOLOR="cyan">Hexagon: Sex (domain_block)</TD>\n')
            f.write('          <TD BGCOLOR="aquamarine">Hexagon: Wasteland Graft</TD>\n')
            f.write('          <TD BGCOLOR="orange">Orange: Repop / Hybrid Re-Seed</TD>\n')
            f.write('          <TD BGCOLOR="mediumpurple"><FONT COLOR="white">Double-Oct: Tournament</FONT></TD>\n')
            f.write('        </TR>\n')
            f.write('        <TR>\n')
            f.write('          <TD BGCOLOR="white">Box: Asexual (micro/std/macro)</TD>\n')
            f.write('          <TD BGCOLOR="lightyellow">Double Gold Border: Vault Peak (Strict Up)</TD>\n')
            f.write('          <TD BGCOLOR="gold"><B>Gold Double-Oct: Heroic Winner</B></TD>\n')
            f.write('          <TD BGCOLOR="lightcoral">Red: Stagnation Rollback</TD>\n')
            f.write('        </TR>\n')
            f.write('        <TR>\n')
            f.write('          <TD COLSPAN="4" BGCOLOR="white"><FONT COLOR="dodgerblue3">--&gt; sex</FONT> | <FONT COLOR="darkmagenta">--&gt; graft</FONT> | <FONT COLOR="indigo">=&gt; winner</FONT> | <FONT COLOR="darkorange3">=&gt; repop</FONT> | <FONT COLOR="darkgoldenrod4"><B>=&gt; HEROIC WINNER</B></FONT></TD>\n')
            f.write('        </TR>\n')
            f.write('      </TABLE>\n')
            f.write('    >];\n')
            f.write('  }\n\n')

            isl_start_gen = min(island_gens) if island_gens else None

            # Identify multi-island Cross-Island Tournament nodes (phase == 1, gen >= isl_start_gen)
            tourney_nodes = []
            if isl_start_gen is not None:
                for _, nid, isl_idx, gen_num, phase in parsed_nodes:
                    if isl_idx is None and phase == 1 and gen_num >= isl_start_gen:
                        tourney_nodes.append((gen_num, nid))
            tourney_nodes.sort()
            tourney_gens = [g for g, _ in tourney_nodes]
            tourney_nids = {nid for _, nid in tourney_nodes}

            def _node_epoch(gen_num, phase):
                ep = 0
                for tg in tourney_gens:
                    if gen_num > tg or (gen_num == tg and phase >= 2):
                        ep += 1
                return ep

            global_nodes = []
            epoch_clusters = {}  # (epoch, isl_idx) -> [node_lines]
            rank_groups = {}     # (gen_num, phase) -> [nid]
            island_indices_seen = set()

            for line, nid, isl_idx, gen_num, phase in parsed_nodes:
                if isl_start_gen is not None and gen_num >= isl_start_gen and nid is not None:
                    rank_groups.setdefault((gen_num, phase), []).append(nid)
                if isl_idx is None:
                    global_nodes.append(line)
                else:
                    island_indices_seen.add(isl_idx)
                    ep = _node_epoch(gen_num, phase) if (gen_num >= 0 and tourney_gens) else 0
                    epoch_clusters.setdefault((ep, isl_idx), []).append(line)

            # Top-level legacy trunk & global tournament nodes
            if global_nodes:
                f.write("  // Ancestral Single-Lineage Trunk & Global Tournaments\n")
                for line in global_nodes:
                    f.write(f"  {line}\n")
                f.write("\n")

            # Per-island visual swimlane clusters (split cleanly across Tournament epochs)
            role_by_idx = {}
            if isinstance(islands, list):
                for isl in islands:
                    if isinstance(isl, dict) and 'id' in isl:
                        role_by_idx[int(isl['id'])] = str(isl.get('role', ''))

            for ep, k in sorted(epoch_clusters.keys()):
                role = role_by_idx.get(k, '')
                if not role:
                    if k == 0:
                        role = 'elite'
                    elif k == wasteland_idx:
                        role = 'wasteland'
                    elif k == 1:
                        role = 'branch_a'
                    elif k == 2:
                        role = 'branch_b'
                    else:
                        role = f'branch_{chr(ord("a") + max(0, k - 1))}'

                title_suffix, bg_hex, border_hex = _ISLAND_CLUSTER_STYLE.get(
                    role,
                    (f'{role.upper()} (Core Source)', '#f4f6f8', '#546e7a')
                )
                era_label = f" (Era {ep + 1})" if len(tourney_gens) > 0 else ""
                cluster_name = f"cluster_island_{k}" if ep == 0 else f"cluster_e{ep}_island_{k}"
                f.write(f'  subgraph {cluster_name} {{\n')
                f.write(f'    label="Island {k}: {title_suffix}{era_label}";\n')
                f.write('    style="rounded,filled";\n')
                f.write(f'    fillcolor="{bg_hex}";\n')
                f.write(f'    color="{border_hex}";\n')
                f.write('    penwidth=1.5;\n')
                f.write('    fontsize=12;\n')
                for line in epoch_clusters[(ep, k)]:
                    f.write(f'    {line}\n')
                f.write('  }\n\n')

            # Chronological invisible timeline spine enforcing execution-order vertical rank
            if len(rank_groups) >= 2:
                f.write("  // Chronological Execution-Order Timeline Spine\n")
                sorted_keys = sorted(rank_groups.keys())
                spine_ids = [f"_rank_t_{idx}" for idx in range(len(sorted_keys))]
                for sid in spine_ids:
                    f.write(f'  "{sid}" [label="", shape=point, width=0.01, height=0.01, style=invis];\n')
                for idx in range(len(spine_ids) - 1):
                    f.write(f'  "{spine_ids[idx]}" -> "{spine_ids[idx + 1]}" [style=invis, weight=100];\n')
                for idx, key in enumerate(sorted_keys):
                    members = " ".join(f'"{nid}";' for nid in rank_groups[key])
                    f.write(f'  {{ rank=same; "{spine_ids[idx]}"; {members} }}\n')
                f.write("\n")

            # Normalize edges around Cross-Island Tournaments so competitors always point DOWN into
            # the tournament and the tournament always points DOWN to its winner & branch re-seed.
            nid_to_island = {nid: isl_idx for _, nid, isl_idx, _, _ in parsed_nodes if nid is not None}
            normalized_edges = []
            existing_islands_to_tourney = {t_nid: set() for _, t_nid in tourney_nodes}
            for e in edges:
                m_e = _DOT_EDGE_RE.match(e)
                if not m_e or not tourney_nids:
                    normalized_edges.append(e)
                    continue
                src, dst, rest = m_e.group(1), m_e.group(2), m_e.group(3)
                if dst in tourney_nids:
                    src_isl = nid_to_island.get(src)
                    if src_isl is not None:
                        existing_islands_to_tourney[dst].add(src_isl)
                    rest_clean = re.sub(r',?\s*constraint=false', '', rest)
                    if 'label=' not in rest_clean:
                        rest_clean = ' [label="compete", style=dashed, color="mediumpurple3", fontcolor="mediumpurple3", penwidth=1.2];'
                    normalized_edges.append(f'"{src}" -> "{dst}"{rest_clean}')
                elif src in tourney_nids:
                    rest_clean = re.sub(r',?\s*constraint=false', '', rest)
                    if 'label=' not in rest_clean and (dst.startswith("champ_i0_") or dst.startswith("doom_winner_")):
                        rest_clean = ' [label="winner -> I0", style=bold, color="indigo", fontcolor="indigo", penwidth=2.2];'
                    normalized_edges.append(f'"{src}" -> "{dst}"{rest_clean}')
                else:
                    normalized_edges.append(e)

            # Backfill missing competitor edges for historical pre-patch Tournament nodes (at most 1 per island)
            all_island_ks = sorted(island_indices_seen)
            for t_gen, t_nid in tourney_nodes:
                for k in all_island_ks:
                    if k in existing_islands_to_tourney[t_nid]:
                        continue
                    cands = [
                        (gen_num, nid)
                        for _, nid, isl_idx, gen_num, _ in parsed_nodes
                        if isl_idx == k and 0 <= gen_num < t_gen and nid and not nid.startswith("stag_")
                    ]
                    if cands:
                        latest_nid = max(cands)[1]
                        normalized_edges.append(
                            f'"{latest_nid}" -> "{t_nid}" [label="compete", style=dashed, color="mediumpurple3", fontcolor="mediumpurple3", penwidth=1.2];'
                        )

            # All lineage, mating, grafting, tournament, repopulation, and rollback edges
            if normalized_edges:
                f.write("  // Lineage, Sexual Recombination, Graft, Tournament & Migration Edges\n")
                for line in normalized_edges:
                    f.write(f"  {line}\n")
            f.write("}\n")
    os.replace(dot_tmp_file, tier_dot_file)


def _pack_sparse_dna(dna):
    """Losslessly compresses a dense 1D DNA numpy array into sparse (int32 idx, float64 val)."""
    if not isinstance(dna, np.ndarray) or dna.ndim != 1:
        return dna
    nz_idx = np.flatnonzero(dna).astype(np.int32)
    return {
        '__sparse_dna__': True,
        'length': int(len(dna)),
        'dtype': str(dna.dtype),
        'idx': nz_idx,
        'val': np.ascontiguousarray(dna[nz_idx]),
    }


def _unpack_sparse_dna(obj):
    """Restores a sparse-encoded DNA dict back to an exact dense 1D numpy array (passes legacy dense through)."""
    if isinstance(obj, dict) and obj.get('__sparse_dna__', False):
        length = int(obj['length'])
        dtype = np.dtype(obj.get('dtype', 'float64'))
        dense = np.zeros(length, dtype=dtype)
        idx = obj['idx']
        if len(idx) > 0:
            dense[idx] = obj['val']
        return dense
    return obj


def _pack_stack_sparse(stack):
    """Returns a new list with entry[0] sparse-packed without mutating caller objects."""
    packed = []
    for entry in stack:
        if entry is None:
            continue
        packed.append((_pack_sparse_dna(entry[0]),) + tuple(entry[1:]))
    return packed


def _pack_islands_sparse(islands):
    """Returns shallow-copied island dicts with DNA arrays sparse-packed without mutating caller state."""
    packed_islands = []
    for isl in islands:
        if not isinstance(isl, dict):
            packed_islands.append(isl)
            continue
        isl_copy = dict(isl)
        if 'dna' in isl_copy:
            isl_copy['dna'] = _pack_sparse_dna(isl_copy['dna'])
        if 'anchor_dna' in isl_copy:
            isl_copy['anchor_dna'] = _pack_sparse_dna(isl_copy['anchor_dna'])
        if isinstance(isl_copy.get('ancestry_stack', None), list):
            isl_copy['ancestry_stack'] = _pack_stack_sparse(isl_copy['ancestry_stack'])
        packed_islands.append(isl_copy)
    return packed_islands


def _pack_hof_sparse(hof_archive):
    """Returns shallow-copied Hall-of-Fame entries with DNA sparse-packed without mutating caller state."""
    packed = []
    for entry in hof_archive:
        if isinstance(entry, dict) and 'dna' in entry:
            e_copy = dict(entry)
            e_copy['dna'] = _pack_sparse_dna(entry['dna'])
            packed.append(e_copy)
        else:
            packed.append(entry)
    return packed


def _stacks_match(stack_a, stack_b):
    """Fast structural equality check to avoid duplicating islands[0]['ancestry_stack'] at top-level."""
    if stack_a is stack_b:
        return True
    if not isinstance(stack_a, list) or not isinstance(stack_b, list) or len(stack_a) != len(stack_b):
        return False
    for ea, eb in zip(stack_a, stack_b):
        if ea is None or eb is None or len(ea) != len(eb):
            return False
        if tuple(ea[1:]) != tuple(eb[1:]):
            return False
        if isinstance(ea[0], np.ndarray) and isinstance(eb[0], np.ndarray):
            if ea[0] is not eb[0] and not np.array_equal(ea[0], eb[0]):
                return False
        elif ea[0] != eb[0]:
            return False
    return True


def save_and_log_state(
    generation,
    best_score,
    stag_counter,
    ancestry,
    node_id,
    nodes,
    edges,
    dna,
    lineage_total,
    lineage_count,
    tier,
    local_target_score=None,
    seed=None,
    absolute_best_dna=None,
    absolute_ceiling_score=None,
    local_best_score=None,
    doom_counter=0,
    rollback_count=0,
    lineage_age=0,
    islands=None,
    island_wave_idx=0,
    force_vault_overwrite=False,
    dethrone_streak=0,
    last_benchmark_gen=0,
    hof_archive=None,
    vault_node_id=None,
):
    """
    Saves the DNA, the visual Graphviz tree, and full session memory atomically.
    Using temporary files with os.replace ensures interruptions (Ctrl+C) cannot
    leave truncated or unreadable checkpoints on disk.

    `local_target_score` tracks the active branch's selection hurdle (which may
    start at 75% of the prior tier's champion and step down via root punctures),
    whereas `tier_{tier}_best.npz` strictly tracks the highest score actually
    earned by an organism evaluated on `tier`.
    """
    os.makedirs(CHAMPIONS_DIR, exist_ok=True)

    tier_dot_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_lineage.dot")
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")

    # 1. Update Graphviz visual tree atomically (with island swimlanes & sexual recombination legend)
    _write_lineage_dot(tier_dot_file, nodes, edges, islands=islands)

    # 2. Serialize evolutionary memory state (separating active search from earned vault)
    # Losslessly sparse-pack all 1D DNA arrays inside tier_*_state.pkl (888 MB -> ~12 MB)
    # while leaving tier_*_best.npz dense and backward-compatible.
    target_score_to_save = int(local_target_score if local_target_score is not None else best_score)
    local_best_to_save = int(local_best_score if local_best_score is not None else best_score)
    earned_ceiling = int(absolute_ceiling_score) if absolute_ceiling_score is not None else None
    ancestry_list = list(ancestry)
    ancestry_from_island0 = (
        islands is not None
        and len(islands) > 0
        and isinstance(islands[0], dict)
        and _stacks_match(ancestry_list, islands[0].get('ancestry_stack', None))
    )
    state = {
        'generation': generation,
        'best_score': local_best_to_save,
        'local_target_score': target_score_to_save,
        'stagnation_counter': stag_counter,
        'ancestry_stack': [] if ancestry_from_island0 else _pack_stack_sparse(ancestry_list),
        'ancestry_from_island0': bool(ancestry_from_island0),
        'current_node_id': node_id,
        'dot_nodes': nodes,
        'dot_edges': edges,
        'active_dna': _pack_sparse_dna(dna),
        'lineage_total': lineage_total,
        'lineage_count': lineage_count,
        'seed': int(seed) if seed is not None else None,
        'absolute_ceiling_score': earned_ceiling,
        'doom_counter': int(doom_counter),
        'rollback_count': int(rollback_count),
        'lineage_age': int(lineage_age),
        'dethrone_streak': max(0, int(dethrone_streak)),
        'last_benchmark_gen': max(0, int(last_benchmark_gen)),
    }
    if islands is not None:
        state['islands'] = _pack_islands_sparse(islands)
        state['island_wave_idx'] = int(island_wave_idx)
    if hof_archive is not None:
        state['hof_archive'] = _pack_hof_sparse(list(hof_archive)[:12])
    if vault_node_id is not None:
        state['vault_node_id'] = str(vault_node_id)

    state_tmp_file = f"{tier_state_file}.tmp"
    with open(state_tmp_file, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(state_tmp_file, tier_state_file)

    # 3. Save physical DNA for the highest score genuinely earned on this tier
    if earned_ceiling is not None:
        champ_score_to_save = earned_ceiling
        champ_dna_to_save = absolute_best_dna if absolute_best_dna is not None else dna
    else:
        champ_score_to_save = int(best_score)
        champ_dna_to_save = dna

    if not force_vault_overwrite and os.path.exists(tier_save_file) and champ_score_to_save > 0:
        try:
            with np.load(tier_save_file) as prev_npz:
                prev_best_time = int(prev_npz['time']) if 'time' in prev_npz else 0
                if (
                    prev_best_time > champ_score_to_save
                    and 'weights' in prev_npz
                    and champ_dna_to_save is not None
                    and len(prev_npz['weights']) == len(champ_dna_to_save)
                ):
                    champ_score_to_save = prev_best_time
                    champ_dna_to_save = prev_npz['weights'].copy()
        except Exception:
            pass

    _write_champion_npz(tier_save_file, champ_score_to_save, champ_dna_to_save, seed=seed)


def _upgrade_physio_tail_if_compatible(dna, blueprint, expected_len, label=None):
    """
    Upgrades checkpoints saved with fewer physiological tail genes on the active
    connectome size (blueprint.synapse_count) by appending blueprint.physio_start defaults.
    """
    if not isinstance(dna, np.ndarray):
        return dna
    N_new = getattr(blueprint, "num_neurons", 1360)
    syn_new = getattr(blueprint, "synapse_count", N_new * N_new)
    physio_new = len(blueprint.physio_start) if hasattr(blueprint, "physio_start") else 0
    target_len = syn_new + physio_new if expected_len is None else expected_len

    if len(dna) == target_len:
        return dna

    # Exact connectome match, only physio tail needs extension
    if syn_new <= len(dna) < target_len:
        missing_start = len(dna) - syn_new
        added = target_len - len(dna)
        upgraded = np.concatenate((dna, blueprint.physio_start[missing_start:].copy()))
        if label:
            print(f"🧬 Upgraded {label} physiological genome: +{added} new gene(s) ({len(dna)} -> {len(upgraded)}) from blueprint defaults.")
        return upgraded

    return dna


def _parse_legacy_dot_scores(dot_nodes):
    """Extracts the initial tier hurdle and recorded champion scores from Graphviz labels."""
    start_target = None
    champ_scores_by_id = {}
    start_re = re.compile(r'Tier \d+ Start(?:\\n|\n)Target (\d+)')
    champ_re = re.compile(r'"(champ_[^"]+)"\s*\[label="Gen \d+(?:\\n|\n)Score (\d+)"')
    for line in dot_nodes:
        m_start = start_re.search(line)
        if m_start:
            start_target = int(m_start.group(1))
        m_champ = champ_re.search(line)
        if m_champ:
            champ_scores_by_id[m_champ.group(1)] = int(m_champ.group(2))
    return start_target, champ_scores_by_id


def _upgrade_stack(ancestry_stack, blueprint, expected_len):
    """Upgrades compatible ancestor DNA vectors to the active blueprint length without mutating aliased lists."""
    valid_stack = []
    for entry in ancestry_stack:
        if entry is None:
            continue
        anc_dna = _unpack_sparse_dna(entry[0])
        anc_dna = _upgrade_physio_tail_if_compatible(anc_dna, blueprint, expected_len)
        if isinstance(anc_dna, np.ndarray) and len(anc_dna) == expected_len:
            valid_stack.append((anc_dna,) + tuple(entry[1:]))
    if len(valid_stack) != len(ancestry_stack):
        print(f"🧹 Purged {len(ancestry_stack) - len(valid_stack)} legacy ancestors with schema mismatches.")
    return valid_stack


def _upgrade_islands(islands, blueprint, expected_len):
    """Upgrades serialized island DNA vectors and per-island ancestry stacks to active blueprint length."""
    if not isinstance(islands, list):
        return None
    upgraded_islands = []
    for isl in islands:
        if not isinstance(isl, dict) or 'dna' not in isl:
            return None
        isl_copy = dict(isl)
        isl_dna = _unpack_sparse_dna(isl_copy['dna'])
        isl_dna = _upgrade_physio_tail_if_compatible(isl_dna, blueprint, expected_len)
        if not isinstance(isl_dna, np.ndarray) or len(isl_dna) != expected_len:
            return None
        isl_copy['dna'] = isl_dna.copy()
        raw_anc = _unpack_sparse_dna(isl_copy.get('anchor_dna', None))
        if isinstance(raw_anc, np.ndarray):
            anc_dna = _upgrade_physio_tail_if_compatible(raw_anc, blueprint, expected_len)
            if isinstance(anc_dna, np.ndarray) and len(anc_dna) == expected_len:
                isl_copy['anchor_dna'] = anc_dna.copy()
            else:
                isl_copy['anchor_dna'] = isl_dna.copy()
        if 'ancestry_stack' in isl_copy and isinstance(isl_copy['ancestry_stack'], list):
            isl_copy['ancestry_stack'] = _upgrade_stack(isl_copy['ancestry_stack'], blueprint, expected_len)
        upgraded_islands.append(isl_copy)
    return upgraded_islands


def _upgrade_hof_archive(hof_archive, blueprint, expected_len, max_size=12):
    """Upgrades serialized Hall-of-Fame archive genomes to active blueprint length."""
    if not isinstance(hof_archive, list):
        return []
    upgraded = []
    for entry in hof_archive:
        if not isinstance(entry, dict) or 'dna' not in entry:
            continue
        e_dna = _unpack_sparse_dna(entry['dna'])
        e_dna = _upgrade_physio_tail_if_compatible(e_dna, blueprint, expected_len)
        if not isinstance(e_dna, np.ndarray) or len(e_dna) != expected_len:
            continue
        upgraded.append({
            'dna': e_dna.copy(),
            'node_id': str(entry.get('node_id', 'hof')),
            'score': int(entry.get('score', 0)),
            'gen': int(entry.get('gen', 0)),
        })
        if len(upgraded) >= int(max_size):
            break
    return upgraded


def load_or_initialize_state(generate_dna_func, blueprint, curriculum, tier, seed=None, return_dict=False):
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    local_target_score = 0
    local_best_score = 0
    absolute_ceiling_score = 0
    absolute_best_dna = None
    doom_counter = 0
    rollback_count = 0
    lineage_age = 0
    islands = None
    island_wave_idx = 0
    dethrone_streak = 0
    last_benchmark_gen = 0
    hof_archive = []
    vault_node_id = None
    if seed is None:
        seed = getattr(curriculum, 'seed', getattr(blueprint, 'topology_seed', getattr(blueprint, 'seed', None)))

    try:
        # 1. Load Session Context for this specific Tier
        with open(tier_state_file, "rb") as f:
            state = pickle.load(f)

        generation = state['generation']
        stagnation_counter = state['stagnation_counter']
        ancestry_stack = state['ancestry_stack']
        current_node_id = state['current_node_id']
        dot_nodes = state['dot_nodes']
        dot_edges = state['dot_edges']
        lineage_total = state.get('lineage_total', 0.0)
        lineage_count = state.get('lineage_count', 0)
        if isinstance(state, dict) and 'seed' in state and state['seed'] is not None:
            seed = int(state['seed'])

        # 2. Load Physical Vault DNA (.npz)
        with np.load(tier_save_file) as data:
            npz_dna = data['weights'].copy()
            npz_time = int(data['time']) if 'time' in data else 0
            if 'seed' in data and data['seed'] is not None:
                seed = int(data['seed'])

        expected_dna = generate_dna_func()
        npz_dna = _upgrade_physio_tail_if_compatible(
            npz_dna, blueprint, len(expected_dna), label=f"Tier {tier} champion"
        )
        if len(npz_dna) != len(expected_dna):
            print(f"⚠️ Blueprint schema mismatch for Tier {tier}!")
            print(f"   Loaded Champion DNA: {len(npz_dna)} genes | Active Blueprint: {len(expected_dna)} genes")
            print(f"🔄 Discarding incompatible champion and regenerating state for '{getattr(blueprint, 'json_path', 'active species')}'...")
            raise KeyError("Species blueprint schema mismatch")

        ancestry_stack = _upgrade_stack(ancestry_stack, blueprint, len(expected_dna))
        raw_islands = state.get('islands', None)
        if isinstance(raw_islands, list):
            islands = _upgrade_islands(raw_islands, blueprint, len(expected_dna))
            island_wave_idx = int(state.get('island_wave_idx', 0))
            if state.get('ancestry_from_island0', False) and islands and len(islands) > 0:
                ancestry_stack = list(islands[0].get('ancestry_stack', []))
        hof_archive = _upgrade_hof_archive(state.get('hof_archive', []), blueprint, len(expected_dna))
        vault_node_id = state.get('vault_node_id', None)

        # 3. Restore modern vs. legacy state, guarding against unearned inherited hurdles in .npz
        has_modern_ceiling = ('absolute_ceiling_score' in state and state['absolute_ceiling_score'] is not None)
        if has_modern_ceiling:
            local_target_score = int(state.get('local_target_score', npz_time))
            local_best_score = int(state.get('best_score', local_target_score))
            absolute_ceiling_score = int(state['absolute_ceiling_score'])
            doom_counter = int(state.get('doom_counter', 0))
            rollback_count = int(state.get('rollback_count', 0))
            lineage_age = int(state.get('lineage_age', 0))
            dethrone_streak = max(0, int(state.get('dethrone_streak', 0)))
            last_benchmark_gen = max(0, int(state.get('last_benchmark_gen', 0)))

            active_cand = _unpack_sparse_dna(state.get('active_dna', None))
            if isinstance(active_cand, np.ndarray):
                active_cand = _upgrade_physio_tail_if_compatible(active_cand, blueprint, len(expected_dna))
            if isinstance(active_cand, np.ndarray) and len(active_cand) == len(expected_dna):
                best_dna = active_cand.copy()
            elif len(ancestry_stack) > 0:
                best_dna = ancestry_stack[-1][0].copy()
            else:
                best_dna = npz_dna.copy()

            absolute_best_dna = npz_dna.copy() if absolute_ceiling_score > 0 else best_dna.copy()
        else:
            start_target, champ_scores_by_id = _parse_legacy_dot_scores(dot_nodes)
            max_champ_score = max(champ_scores_by_id.values(), default=0)
            npz_is_unearned_hurdle = (
                start_target is not None
                and npz_time == start_target
                and max_champ_score < start_target
            )

            # Recover active branch target & DNA from ancestry_stack top when aligned or repairing Ctrl+C clobber
            top = ancestry_stack[-1] if len(ancestry_stack) > 0 else None
            if top is not None and (top[1] == current_node_id or npz_is_unearned_hurdle):
                best_dna = top[0].copy()
                current_node_id = top[1]
                local_target_score = int(top[3])
                local_best_score = int(top[4])
                rollback_count = int(top[5]) if len(top) > 5 else 0
            else:
                local_target_score = int(state.get('local_target_score', npz_time))
                local_best_score = int(state.get('best_score', local_target_score))
                best_dna = top[0].copy() if top is not None else npz_dna.copy()

            if npz_is_unearned_hurdle:
                # Reconstruct the highest genuine Tier-N champion still on ancestry_stack
                best_champ_dna = None
                best_champ_score = 0
                for entry in ancestry_stack:
                    sc = champ_scores_by_id.get(entry[1], 0)
                    if sc > best_champ_score:
                        best_champ_score = sc
                        best_champ_dna = entry[0].copy()
                absolute_ceiling_score = best_champ_score
                absolute_best_dna = best_champ_dna if best_champ_dna is not None else best_dna.copy()
                _write_champion_npz(tier_save_file, absolute_ceiling_score, absolute_best_dna, seed=seed)
                print(
                    f"🔧 Reconciled legacy Tier {tier} .npz: replaced unearned hurdle ({npz_time}) "
                    f"with earned checkpoint ({absolute_ceiling_score})."
                )
            else:
                absolute_ceiling_score = npz_time
                absolute_best_dna = npz_dna.copy()

        isl_suffix = f" | Islands: {len(islands)}" if islands is not None else ""
        print(
            f"Resuming Tier {tier} Session! Gen {generation} | Node: {current_node_id} | "
            f"Target: {local_target_score} | Earned Peak: {absolute_ceiling_score} | Seed: {seed}{isl_suffix}"
        )

    except (FileNotFoundError, KeyError):
        print(f"No previous state found for Tier {tier}.")

        # --- PHYLOGENETIC INHERITANCE ---
        if tier > 0:
            prev_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier - 1}_best.npz")
            if prev_save_file and os.path.exists(prev_save_file):
                print(f"🧬 Inheriting foundational DNA from Tier {tier - 1} Champion!")
                with np.load(prev_save_file) as data:
                    best_dna = data['weights'].copy()
                    previous_score = int(data['time']) if 'time' in data else 0
                    if 'seed' in data and data['seed'] is not None:
                        seed = int(data['seed'])
                expected_dna = generate_dna_func()
                best_dna = _upgrade_physio_tail_if_compatible(
                    best_dna, blueprint, len(expected_dna), label=f"Tier {tier - 1} ancestor"
                )
                if len(best_dna) != len(expected_dna):
                    print(f"⚠️ Tier {tier - 1} champion connectome mismatch ({len(best_dna)} vs {len(expected_dna)}). Starting fresh with 0 hurdle.")
                    best_dna = expected_dna
                    local_target_score = 0
                    local_best_score = 0
                    current_node_id = f"t{tier}_start_0"
                    ancestry_stack = []
                else:
                    best_dna = randomize_new_tier_nodes(best_dna, tier, blueprint, curriculum, seed=(seed + tier) if seed is not None else None)
                    baseline_hurdle = int(previous_score * 0.75)
                    print(f"⚖️ Setting Baseline Competency Hurdle to {baseline_hurdle} (75% of {previous_score})")
                    local_target_score = baseline_hurdle
                    local_best_score = baseline_hurdle
                    current_node_id = f"t{tier}_start_0"
                    ancestry_stack = [(best_dna.copy(), current_node_id, 0.0, baseline_hurdle, baseline_hurdle, 0)]
            else:
                raise FileNotFoundError(f"CRITICAL: Cannot start Tier {tier}. No champion found for Tier {tier - 1}!")
        else:
            print(f"Generating fresh DNA for Tier 0 (lineage seed: {seed}).")
            best_dna = generate_dna(blueprint, curriculum, tier, seed=seed)
            local_target_score = 0
            local_best_score = 0
            current_node_id = f"t{tier}_start_0"
            ancestry_stack = []

        # No organism has been evaluated on this tier yet; .npz starts at earned score 0.
        absolute_ceiling_score = 0
        absolute_best_dna = best_dna.copy()

        # Initialize fresh tree for this curriculum stage
        generation = 1
        stagnation_counter = 0
        if local_target_score == 0:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start", fillcolor="lightblue"];']
        else:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start\\nTarget {local_target_score}", fillcolor="lightblue"];']
        dot_edges = []
        lineage_total = 0.0
        lineage_count = 0

        save_and_log_state(
            generation, local_target_score, stagnation_counter, ancestry_stack,
            current_node_id, dot_nodes, dot_edges, best_dna, lineage_total,
            lineage_count, tier,
            local_target_score=local_target_score,
            seed=seed,
            absolute_best_dna=absolute_best_dna,
            absolute_ceiling_score=absolute_ceiling_score,
            local_best_score=local_best_score,
            doom_counter=0,
            rollback_count=0,
            lineage_age=0,
        )

    if return_dict:
        return {
            'generation': generation,
            'local_target_score': local_target_score,
            'local_best_score': local_best_score,
            'local_stagnation_counter': stagnation_counter,
            'ancestry_stack': ancestry_stack,
            'current_node_id': current_node_id,
            'dot_nodes': dot_nodes,
            'dot_edges': dot_edges,
            'best_dna': best_dna,
            'lineage_total': lineage_total,
            'lineage_count': lineage_count,
            'absolute_best_dna': absolute_best_dna,
            'absolute_ceiling_score': absolute_ceiling_score,
            'doom_counter': doom_counter,
            'rollback_count': rollback_count,
            'lineage_age': lineage_age,
            'islands': islands,
            'island_wave_idx': island_wave_idx,
            'dethrone_streak': dethrone_streak,
            'last_benchmark_gen': last_benchmark_gen,
            'hof_archive': hof_archive,
            'vault_node_id': vault_node_id,
        }

    return (
        generation, local_target_score, stagnation_counter, ancestry_stack,
        current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count
    )
