#!/usr/bin/env python3
import numpy as np
import os
import sys
import argparse
import json
import glob
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum

# ==========================================================
# 1. ARGUMENT PARSING
# ==========================================================
parser = argparse.ArgumentParser(description="DNA Forensics & Microservice Lab")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to inspect.")
parser.add_argument('--species', type=str, default="species_org_v12.json", help="Path to species JSON blueprint.")
parser.add_argument('--file', type=str, default="", help="Optional explicit path to .npz champion file.")
parser.add_argument('--seed', type=int, default=None, help="Optional lineage seed override.")
args = parser.parse_args()

# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================
BIOPHYSICS_NAMES = {
    0: "CANONICAL_LIF",
    1: "ANALOG_RETINA",
    2: "SAC_AMACRINE",
    3: "DG_GRANULE",
    4: "HILAR_MOSSY",
    5: "CPG_BURST",
    6: "SC_WFV_LOOMING",
    7: "SC_PREMOTOR_VEC",
    8: "SC_FIXATION_OPN",
    9: "LHB_ANTIREWARD",
    10: "UBC_GRANULE_BASIS",
    11: "PURKINJE_DUAL_SPIKE",
    12: "DCN_VESTIBULAR_COMP",
    13: "RENSHAW_INTERNEURON",
    14: "POS_HEAD_DIRECTION",
    15: "MEC_GRID_TORUS",
    16: "CA3_AUTOASSOC",
    17: "CA1_COMPARATOR",
    18: "SUBICULUM_READOUT",
    19: "MPFC_PERSISTENT",
    20: "MD_THALAMIC_RELAY",
    21: "STRIATAL_D1_MSN",
    22: "STRIATAL_D2_MSN",
    23: "STRIATAL_TS_MSN",
    24: "BG_PALLIDONIGRAL",
    25: "INSULA_PBN_CTA",
    26: "TRIGEMINAL_GRIP_SERVO"
}

def _build_node_partition_map(blueprint, partitions):
    """Maps every node index to its assigned microservice partition (supports domain-list v11 and legacy node-range schemas)."""
    mapping = {}
    for name, cfg in partitions.items():
        if "domains" in cfg:
            for d_name in cfg["domains"]:
                for n_idx in blueprint.named_domains.get(d_name, ()):
                    mapping[int(n_idx)] = name
        elif "nodes" in cfg:
            n_range = cfg["nodes"]
            if len(n_range) >= 2:
                for n_idx in range(int(n_range[0]), int(n_range[1]) + 1):
                    mapping[int(n_idx)] = name
    return mapping

def get_node_partition(node_id, partitions, node_part_map=None):
    """Maps a node index to its assigned microservice partition."""
    if node_part_map is not None:
        return node_part_map.get(int(node_id), "UNKNOWN")
    for name, bounds in partitions.items():
        n_range = bounds.get("nodes", [-1, -1])
        if n_range[0] <= node_id <= n_range[1]:
            return name
    return "UNKNOWN"

# ==========================================================
# 3. FORENSICS ENGINE
# ==========================================================
def inspect(tier_id, species_file, explicit_file, explicit_seed=None):
    filename = explicit_file if explicit_file else f"champions/tier_{tier_id}_best.npz"
    if not os.path.exists(filename):
        print(f"❌ Error: Could not find '{filename}'. Train Tier {tier_id} first.")
        return

    print("=" * 65)
    print(f"🧬 DNA FORENSICS & ONTOGENETIC AUDIT: {filename}")
    print(f"📖 Blueprint: {species_file}")
    print("=" * 65)

    try:
        data = np.load(filename)
        dna = data['weights'] if 'weights' in data else data['dna']

        if 'time' in data:
            lifespan = int(data['time'])
            print(f"🏆 Recorded Champion Score: {lifespan} frames")
            print(f"   -> Evaluated on Curriculum: Tier {tier_id}")

        # Resolve Lineage Seed
        lineage_seed = None
        if explicit_seed is not None:
            lineage_seed = int(explicit_seed)
        elif 'seed' in data and data['seed'] is not None:
            lineage_seed = int(data['seed'])
        else:
            try:
                from systems.state_manager import get_persisted_seed
                lineage_seed = get_persisted_seed(tier_id)
            except Exception:
                pass

        if lineage_seed is not None:
            print(f"🌱 Lineage Seed: {lineage_seed} (Phylogenetically Bound)\n")
        else:
            print("🌱 Lineage Seed: None (using blueprint default 42)\n")

        blueprint = OrganismBlueprint(species_file, seed=lineage_seed)
        num_neurons = blueprint.num_neurons
        num_synapses = blueprint.synapse_count

        # Auto-upgrade compatible legacy DNA before schema mismatch check
        expected_len = num_synapses + len(blueprint.physio_start)
        from systems.state_manager import _upgrade_physio_tail_if_compatible
        dna = _upgrade_physio_tail_if_compatible(dna, blueprint, expected_len, label=f"DNA '{filename}'")

        # Schema Mismatch Auto-Resolution:
        if not (num_synapses <= len(dna) <= expected_len):
            print(f"⚠️ Schema Discrepancy Detected:")
            print(f"   DNA array has {len(dna):,} entries, but '{species_file}' expects {expected_len:,} ({num_neurons} neurons).")
            # Auto-detect matching species file
            found_match = False
            for cand_path in sorted(glob.glob("species*.json"), reverse=True):
                try:
                    cand_bp = OrganismBlueprint(cand_path, seed=lineage_seed)
                    cand_max = cand_bp.synapse_count + len(cand_bp.physio_start)
                    if cand_bp.synapse_count <= len(dna) <= cand_max:
                        print(f"   💡 Auto-switched to matching species blueprint: '{cand_path}' ({cand_bp.num_neurons} neurons).\n")
                        species_file = cand_path
                        blueprint = cand_bp
                        num_neurons = blueprint.num_neurons
                        num_synapses = blueprint.synapse_count
                        found_match = True
                        break
                except Exception:
                    pass
            if not found_match:
                print(f"   ❌ Critical: Could not find matching blueprint for genome size {len(dna)}.")
                return

        labels = blueprint.get_node_labels()
        curriculum = Curriculum(blueprint=blueprint, seed=lineage_seed)

        # Load raw JSON for partition and profile definitions
        with open(species_file, "r") as f:
            raw_json = json.load(f)
        partitions = raw_json.get("microservice_partitions", {})
        profiles_cfg = raw_json.get("biophysics_profiles", {})
        node_part_map = _build_node_partition_map(blueprint, partitions)

        # Split Structural Matrix from Physiological Genome
        structural_weights = dna[:num_synapses].reshape(num_neurons, num_neurons)
        physio_dna = dna[num_synapses:].copy()
        if len(physio_dna) < len(blueprint.physio_start):
            physio_dna = np.concatenate((physio_dna, blueprint.physio_start[len(physio_dna):].copy()))

        # Extract Biophysics Array
        if hasattr(blueprint, 'node_biophysics_type'):
            b_types = blueprint.node_biophysics_type
        else:
            b_types = np.zeros(num_neurons, dtype=np.int32)

        # --- 1. SYNAPTIC WEIGHT STATS ---
        print("⚖️ --- SYNAPTIC WEIGHT STATISTICS ---")
        active_mask = (structural_weights != 0.0)
        active_weights = structural_weights[active_mask]
        active_count = len(active_weights)
        sparsity = ((num_synapses - active_count) / num_synapses) * 100.0

        if active_count > 0:
            print(f"  Active Synapses: {active_count:,} / {num_synapses:,} ({100.0 - sparsity:.2f}% connected)")
            print(f"  Brain Sparsity : {sparsity:.2f}% pruned by Astrocytes")
            print(f"  Min Weight     : {np.min(active_weights):>7.4f}")
            print(f"  Max Weight     : {np.max(active_weights):>7.4f}")
            print(f"  Mean Weight    : {np.mean(active_weights):>7.4f}\n")
        else:
            print("  🚨 BRAIN DEAD: 0 Active Synapses Detected!\n")

        # --- 2. VECTORIZED DALE'S PRINCIPLE AUDIT ---
        print("⚡ --- DALE'S PRINCIPLE AUDIT ---")
        drift_pos = np.sum(structural_weights > 0.0)
        drift_neg = np.sum(structural_weights < 0.0)

        # Enforce Dale's Principle via vectorized sign multiplication
        node_signs_2d = blueprint.node_signs[:, np.newaxis]
        true_weights = np.abs(structural_weights) * node_signs_2d
        true_weights[structural_weights == 0.0] = 0.0

        actual_pos = np.sum(true_weights > 0.0)
        actual_neg = np.sum(true_weights < 0.0)
        rebellious_synapses = abs(actual_pos - drift_pos)

        print(f"  Runtime Synapses : {actual_pos:,} Excitatory | {actual_neg:,} Inhibitory")
        print(f"  Raw DNA Drift    : {drift_pos:,} Positive   | {drift_neg:,} Negative")
        print(f"  Sign Overrides   : {rebellious_synapses:,} synapses bounded by somatic polarity.\n")

        # --- 3. MICROSERVICE INTER-PARTITION TRAFFIC MATRIX ---
        print("🏛️ --- MICROSERVICE PARTITION CONNECTIVITY MATRIX ---")
        part_names = list(partitions.keys())
        matrix_counts = np.zeros((len(part_names), len(part_names)), dtype=np.int32)
        matrix_weights = np.zeros((len(part_names), len(part_names)), dtype=np.float64)

        active_srcs, active_dsts = np.nonzero(structural_weights)
        for s, d in zip(active_srcs, active_dsts):
            s_part = get_node_partition(s, partitions, node_part_map)
            d_part = get_node_partition(d, partitions, node_part_map)
            if s_part in part_names and d_part in part_names:
                s_i = part_names.index(s_part)
                d_i = part_names.index(d_part)
                matrix_counts[s_i, d_i] += 1
                matrix_weights[s_i, d_i] += abs(structural_weights[s, d])

        # Print table header
        header = f"  {'FROM \\ TO':<16} | " + " | ".join([f"{p[:12]:<12}" for p in part_names])
        print(header)
        print("  " + "-" * (len(header) - 2))

        for i, src_p in enumerate(part_names):
            row_vals = [f"{matrix_counts[i, j]:>12,}" for j in range(len(part_names))]
            print(f"  {src_p:<16} | " + " | ".join(row_vals))

        # Check for backwards feedforward violations
        if "MOTOR_HUB" in part_names and "VISUAL_CORTEX" in part_names:
            m_idx = part_names.index("MOTOR_HUB")
            v_idx = part_names.index("VISUAL_CORTEX")
            if matrix_counts[m_idx, v_idx] > 0:
                print(f"  ⚠️ Warning: Detected {matrix_counts[m_idx, v_idx]} backward synapses from Motor Hub -> Visual Cortex!")
        print()

        # --- 4. BIOPHYSICAL PROFILE DISTRIBUTIONS ---
        print("🔬 --- BIOPHYSICAL PROFILE SPECIALIZATION AUDIT ---")
        print(f"  {'Profile Type':<22} | {'Nodes':<6} | {'In-Edges':<10} | {'Out-Edges':<10} | {'Mean Weight':<12}")
        print("  " + "-" * 68)

        for type_id, type_name in BIOPHYSICS_NAMES.items():
            type_nodes = np.where(b_types == type_id)[0]
            if len(type_nodes) == 0:
                continue

            in_synapses = np.sum(structural_weights[:, type_nodes] != 0.0)
            out_synapses = np.sum(structural_weights[type_nodes, :] != 0.0)
            all_type_weights = structural_weights[type_nodes, :][structural_weights[type_nodes, :] != 0.0]
            mean_w = np.mean(np.abs(all_type_weights)) if len(all_type_weights) > 0 else 0.0

            print(f"  {type_name:<22} | {len(type_nodes):<6} | {in_synapses:<10,} | {out_synapses:<10,} | {mean_w:>10.4f}")
        
        sac_nodes = np.where(b_types == 2)[0]
        retina_nodes = np.where(b_types == 1)[0]
        dg_nodes = np.where(b_types == 3)[0]
        mc_nodes = np.where(b_types == 4)[0]
        if len(sac_nodes) > 0:
            print(f"  ⚡ SAC Directional Filter: {len(sac_nodes)} nodes co-releasing rapid ACh (τ≈5.5ms) and delayed GABA (τ≈54.2ms).")
        if len(retina_nodes) > 0:
            print(f"  🔄 mGluR6-TRPM1 Cascade : Non-canonical sign-inversion active on odd-parity ON-bipolar pathways.")
            print(f"  🛡️ EAAT5 Chloride Shunt : Presynaptic feedback clamping active on {len(retina_nodes)} photoreceptors.")
            print(f"  🌟 Müller Glia Support  : 1.15x optical waveguiding, accelerated GLAST clearance & taurine buffering active across {len(retina_nodes) + len(sac_nodes)} visual nodes.")
        if len(dg_nodes) > 0:
            print(f"  🧠 DG Sparse Coding     : {len(dg_nodes)} Granule Cells enforced <=10% firing ceiling & Tsodyks-Markram detonation.")
        if len(mc_nodes) > 0:
            print(f"  ⚡ Hilar Mossy Cells    : {len(mc_nodes)} MCs with EIF dynamics, adaptive threshold & wide-field basket inhibition.")
        lhb_nodes = np.where(b_types == 9)[0]
        if len(lhb_nodes) > 0:
            print(f"  🛑 LHb Anti-Reward Hub  : {len(lhb_nodes)} epithalamic VGLUT2+ burst nodes (T-VSCC + NMDAR rebound, Kir4.1 [K+]o coupled).")
        print()

        # --- 5. THE RETINA SHIELD & BLOOD-BRAIN BARRIER AUDIT ---
        print("🛡️ --- CIRCUIT INTEGRITY & BLOOD-BRAIN BARRIER AUDIT ---")

        # Check 1: The Retina Shield (Incoming connections to pure photoreceptors)
        retina_nodes = np.where(b_types == 1)[0]
        retina_infiltrations = np.sum(structural_weights[:, retina_nodes] != 0.0)
        if retina_infiltrations == 0:
            print(f"  ✅ Retina Shield Intact: 0 cortical back-projections into {len(retina_nodes)} photoreceptors.")
        else:
            print(f"  ❌ RETINA LEAK: {retina_infiltrations} feedback connections detected into photoreceptors (causes hallucinations)!")

        # Check 2: Sensory -> Motor Blood-Brain Barrier (excluding reflex sensors)
        illegal_sensory_to_motor = 0
        illegal_motor_to_sensory = 0
        sensory_set = set(blueprint.sensory_and_cpg_nodes)
        motor_set = set(blueprint.motor_nodes)
        reflex_set = set(blueprint.reflex_sensors)

        for s_node in sensory_set:
            for m_node in motor_set:
                if s_node not in reflex_set and structural_weights[s_node, m_node] != 0:
                    illegal_sensory_to_motor += 1
                if structural_weights[m_node, s_node] != 0:
                    illegal_motor_to_sensory += 1

        if illegal_sensory_to_motor == 0:
            print("  ✅ Blood-Brain Barrier Intact: 0 direct non-reflex sensory-to-motor connections.")
        else:
            print(f"  ❌ BBB LEAK: {illegal_sensory_to_motor} direct sensory-to-motor connections bypass Grey Matter interneurons!")

        if illegal_motor_to_sensory == 0:
            print("  ✅ Upstream Flow Intact: 0 motor-to-sensory feedback loops.")
        else:
            print(f"  ❌ FEEDBACK LEAK: {illegal_motor_to_sensory} illegal motor-to-sensory feedback loops!")

        # Check 3: Motor-to-Motor Recurrent Isolation (Option 1A)
        motor_to_motor_synapses = 0
        for m1 in motor_set:
            for m2 in motor_set:
                if structural_weights[m1, m2] != 0:
                    motor_to_motor_synapses += 1

        if motor_to_motor_synapses == 0:
            print("  ✅ Motor Actuator Isolation Intact: 0 recurrent motor-to-motor synapses.")
        else:
            print(f"  ❌ MOTOR LATCH LEAK: {motor_to_motor_synapses} direct motor-to-motor synapses (risks positive feedback latch)!")

        # Check 4: Rule 12 Lateral Habenula (LHbL / LHbM) Epithalamic Isolation & Unidirectional Routing
        lhb_lat = getattr(blueprint, 'idx_lhb_lateral', -1)
        lhb_med = getattr(blueprint, 'idx_lhb_medial', -1)
        if lhb_lat >= 0 and lhb_med >= 0:
            lhb_motor_leaks = 0
            for n_lhb in (lhb_lat, lhb_med):
                for m_node in motor_set:
                    if structural_weights[n_lhb, m_node] != 0 or structural_weights[m_node, n_lhb] != 0:
                        lhb_motor_leaks += 1
            rev_lhb = (structural_weights[lhb_lat, lhb_med] != 0.0)
            if lhb_motor_leaks == 0 and not rev_lhb:
                print("  ✅ Epithalamic LHb Isolation Intact: 0 direct motor leaks & unidirectional LHbM->LHbL enforced.")
            else:
                print(f"  ❌ LHB CIRCUIT LEAK: {lhb_motor_leaks} motor leaks, reverse LHbL->LHbM={rev_lhb}!")

        self_connections = np.sum(np.diag(structural_weights) != 0.0)
        if self_connections == 0:
            print("  ✅ Autapse Check: Node self-connections properly zeroed.")
        else:
            print(f"  ❌ LOOP DETECTED: {self_connections} nodes connect directly to themselves!")
        print()

        # --- 6. PCDH-GAMMA EMBRYONIC CULLING AUDIT ---
        print("🔬 --- PCDH-GAMMA EMBRYONIC CULLING AUDIT ---")
        try:
            from core.physiology_engine import apply_pcdh_culling

            # Audit under Tier-specific unlocked mask & phylogenetic protection
            tier_unlocked = curriculum.get_all_unlocked_nodes_up_to(tier_id)
            tier_mask = np.zeros(num_neurons, dtype=bool)
            tier_mask[tier_unlocked] = True

            phylogenetic_mask = np.zeros(num_neurons, dtype=bool)
            if tier_id > 0:
                ancestor_nodes = curriculum.get_all_unlocked_nodes_up_to(tier_id - 1)
                phylogenetic_mask[ancestor_nodes] = True

            test_weights = structural_weights.flatten().copy()
            test_health = np.zeros(num_neurons, dtype=np.float64)
            test_health[tier_mask] = 1.0

            culled_embryonic = apply_pcdh_culling(
                num_neurons,
                test_weights,
                test_health,
                blueprint.distance_buffer,
                blueprint.protected_nodes_mask,
                b_types,
                r_crowd=3.5,
                crowd_capacity=6,
                survival_coeff=0.08,
                phylogenetic_mask=phylogenetic_mask
            )

            living_embryonic = np.count_nonzero(test_health > 0.0)
            cull_pct = (culled_embryonic / float(max(1, len(tier_unlocked)))) * 100.0

            print(f"  Tier {tier_id} Active Nodes     : {len(tier_unlocked):,} unlocked")
            if tier_id > 0:
                print(f"  Phylogenetic Ancestor Nodes: {np.sum(phylogenetic_mask):,} protected from embryonic Bax apoptosis")
            print(f"  Overcrowded Culled Nodes : {culled_embryonic:,} / {len(tier_unlocked):,} ({cull_pct:.1f}%)")
            print(f"  Surviving Embryonic Nodes: {living_embryonic:,} nodes ready for Stage 2 Critical Period")

            # Check if vital hub interneurons were killed by PCDH crowding
            culled_indices = [idx for idx in tier_unlocked if test_health[idx] <= 0.0 and not blueprint.protected_nodes_mask[idx]]
            culled_with_edges = [idx for idx in culled_indices if np.sum(structural_weights[idx, :] != 0) > 0 or np.sum(structural_weights[:, idx] != 0) > 0]
            if culled_with_edges:
                print(f"  ⚠️ Warning: PCDH culling eliminated {len(culled_with_edges)} functional delta nodes with active synapses!")
                print(f"     Culled functional nodes: {[labels.get(n, f'N_{n}') for n in culled_with_edges[:8]]}" + ("..." if len(culled_with_edges) > 8 else ""))
            else:
                print("  ✅ All phylogenetically inherited circuits and functional hubs survived PCDH embryonic density filtering.")
        except ModuleNotFoundError as e:
            print(f"  ℹ️ Skipping compiled PCDH culling audit ({e}). Run with `/home/jason/.venvs/worm/bin/python` for full audit.")
        print()

        # --- 7. THE HARROWING & DEPOLARIZING GABA ONTOGENETIC AUDIT ---
        print("🌱 --- THE HARROWING & DEPOLARIZING GABA ONTOGENETIC AUDIT ---")
        # A. Depolarizing GABA Switch (NKCC1 > KCC2 Developmental Trajectory)
        p_emb = physio_dna[18]
        p_juv = physio_dna[19]
        p_adult = p_emb + p_juv
        f0_pol = 1.0 - (2.0 * (0.0 / max(1.0, p_emb)))
        f_mid_pol = 1.0 - (2.0 * ((0.5 * p_emb) / max(1.0, p_emb)))
        f_end_pol = 1.0 - (2.0 * (p_emb / max(1.0, p_emb)))
        print(f"  🧬 Depolarizing GABA Maturation Curve (NKCC1 -> KCC2):")
        print(f"    • Frame   0 (Stage 1 Start): Polarity = {f0_pol:>+5.2f}  [NKCC1 Dominant: Depolarizing Trophic Growth]")
        print(f"    • Frame {int(0.5*p_emb):3d} (Stage 1 Mid)  : Polarity = {f_mid_pol:>+5.2f}  [Equilibrium: Shunting Inversion Threshold]")
        print(f"    • Frame {int(p_emb):3d} (Stage 2 Start): Polarity = {f_end_pol:>+5.2f}  [KCC2 Upregulated: Canonical Hyperpolarizing Inhibition]")
        print(f"    • Frame {int(p_adult):3d} (Stage 3 Adult): Polarity = -1.00  [Adult Baseline: Hyperpolarizing Brake]")

        # B. The Harrowing: Embryonic Astrocyte Synaptic Pruning Audit
        try:
            from core.physiology_engine import apply_the_harrowing
            print("  ✂️ The Harrowing (Embryonic Connectome Pruning):")
            dense_embryonic_w = np.random.uniform(0.01, 0.25, (num_neurons, num_neurons)) * blueprint.node_signs[:, np.newaxis]
            dense_flat = dense_embryonic_w.flatten()
            init_synapses = np.count_nonzero(dense_flat)

            harrow_tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
            harrow_traces = np.zeros(num_neurons, dtype=np.float64)
            pruned_count, surviving_count = apply_the_harrowing(
                num_neurons,
                dense_flat,
                harrow_tags,
                harrow_traces,
                blueprint.protected_nodes_mask
            )
            prune_ratio = (pruned_count / float(init_synapses)) * 100.0
            surv_ratio = (surviving_count / float(init_synapses)) * 100.0
            print(f"    • Embryonic Initial Density : {init_synapses:,} synapses")
            print(f"    • Astrocytic Phagocytosed    : {pruned_count:,} uncoordinated connections pruned ({prune_ratio:.1f}%)")
            print(f"    • Surviving Functional Core : {surviving_count:,} synapses delivered to Stage 2 ({surv_ratio:.1f}%)")
        except ModuleNotFoundError as e:
            print(f"    ℹ️ Skipping Harrowing compiled audit ({e}).")

        sample_frames = [
            (int(p_emb), "Stage 2 Start"),
            (int(p_emb + 0.5 * p_juv), "Stage 2 Mid  "),
            (int(p_adult), "Stage 3 Adult")
        ]
        print(f"\n  💊 Inhibitory Maturation & Neurosteroid Decay (5α,3α-THPROG) [Embryo: {p_emb:.1f}f, Juvenile: {p_juv:.1f}f, Adult: {p_adult:.1f}f]:")
        p_thprog_dur = min(max(1.0, p_juv), 250.0)
        for f, lbl in sample_frames:
            thprog = max(0.0, min(1.0, 1.0 - ((f - p_emb) / p_thprog_dur))) if (f - p_emb) < p_thprog_dur else 0.0
            tau_m = 5.0 + (20.0 * thprog)
            allo_m = 1.0 + (1.2 * thprog)
            mode = "Slow Juvenile mIPSC (Broad Window)" if thprog > 0.5 else ("Kinetic Acceleration" if thprog > 0 else "Fast Precision mIPSC (Crisp Shunt)")
            print(f"    • Frame {f:3d} ({lbl}): THPROG = {thprog:.2f} | mIPSC Tau = {tau_m:4.1f} ms | Allosteric Gain = {allo_m:.2f}x  [{mode}]")

        # Adult-Born Granule Cell Integration
        print(f"\n  🌱 Adult-Born Granule Cell (abGC) Integration & Dentate Gyrus Neurogenesis:")
        dg_nodes = [idx for idx in range(num_neurons) if b_types[idx] == 3]
        node_to_d = np.zeros(num_neurons, dtype=np.int32)
        for d_i, d_nodes in enumerate(blueprint.astrocyte_domains):
            for n_idx in d_nodes:
                node_to_d[n_idx] = d_i
        dg_mature = [idx for idx in dg_nodes if blueprint.dg_domains_mask[node_to_d[idx]] and not blueprint.abgc_domains_mask[node_to_d[idx]]]
        dg_abgc = [idx for idx in dg_nodes if blueprint.abgc_domains_mask[node_to_d[idx]]]
        neuro_domain_names = [blueprint.domain_labels[d_i] for d_i in range(len(blueprint.neuro_domains_mask)) if blueprint.neuro_domains_mask[d_i]]
        print(f"    • Dentate Gyrus Allocation   : {len(dg_nodes)} GCs ({len(dg_mature)} Mature DG, {len(dg_abgc)} Juvenile abGC)")
        print(f"    • Neurogenesis Domains       : {', '.join(neuro_domain_names)}")
        print()

        # --- 8. TIER 1 MOTILITY & AXONAL RETRACTION VULNERABILITY AUDIT ---
        print("🏥 --- TIER TRANSITION HEALTH & MOTILITY FORENSICS ---")
        # A. CPG & SCN Motility Drive Check (Sloth Risk)
        motor_nodes = list(blueprint.motor_nodes)
        cpg_node = getattr(blueprint, 'idx_cpg_pacemaker', 896)
        scn_node = getattr(blueprint, 'idx_scn', 600)

        cpg_direct = [m for m in motor_nodes if structural_weights[cpg_node, m] != 0.0]
        # Check 1-hop via interneurons
        cpg_targets = np.where(structural_weights[cpg_node, :] != 0.0)[0]
        cpg_2hop = set()
        for tgt in cpg_targets:
            for m in motor_nodes:
                if structural_weights[tgt, m] != 0.0:
                    cpg_2hop.add(m)

        print(f"  🏃 Spontaneous Gait Drive (CPG / SCN -> Motor Hub):")
        print(f"    • CPG Direct Motor Synapses  : {len(cpg_direct)} / {len(motor_nodes)} motors directly driven")
        print(f"    • CPG 2-Hop Motor Pathways   : {len(cpg_2hop)} / {len(motor_nodes)} motors reachable via interneurons")
        if len(cpg_direct) == 0 and len(cpg_2hop) == 0:
            print(f"    🚨 HIGH RISK OF SLOTH EXECUTION: Organism has 0 motor connections from CPG Pacemaker!")
            print(f"       In Tier 1 (spawn_radius=300), lack of spontaneous CPG motility risks frame 75 death (dist < 5.0).")
        else:
            print(f"    ✅ CPG Pacemaker rhythm can reach {len(cpg_2hop | set(cpg_direct))} motor outputs.")

        # B. Axonal Retraction Risk under Retrograde Neurotrophin Competition
        wire_len_sq = (blueprint.distance_buffer.reshape(num_neurons, num_neurons) ** 2)
        white_tax = 0.015 * (1.0 + (0.005 * wire_len_sq))
        grey_tax = 0.010
        maintenance_cost = np.where(blueprint.neuron_type[:, np.newaxis] == 1, white_tax, grey_tax)

        fragile_axons = 0
        for s, d in zip(active_srcs, active_dsts):
            w = abs(structural_weights[s, d])
            cost = maintenance_cost[s, d]
            # When presynaptic activity is low (baseline trace ~0.01), retrograde return is roughly w * 0.01 / 0.05
            baseline_return = 0.20 * (w * 0.01) / 0.05
            if baseline_return < cost:
                fragile_axons += 1

        fragile_pct = (fragile_axons / float(max(1, active_count))) * 100.0
        print(f"\n  📉 Retrograde Axonal Retraction Risk:")
        print(f"    • Fragile Synapses at Baseline: {fragile_axons:,} / {active_count:,} ({fragile_pct:.1f}%)")
        if fragile_pct > 75.0:
            print(f"    ⚠️ RETRACTION SENSITIVITY: Over {fragile_pct:.1f}% of synapses require co-excitation to balance wire cost.")
            print(f"       Under inactive conditions, weights decay by ~0.2% per frame (halved in ~350 frames).")
        else:
            print(f"    ✅ Synaptic maintenance balanced against metabolic distance costs.")
        print()

        # --- 9. METABOLIC GENES & ONTOGENETIC ALLELES ---
        print("🩸 --- METABOLIC GENES & ONTOGENETIC ALLELES ---")
        gene_labels = blueprint.get_physio_labels()
        for i in range(min(len(physio_dna), len(gene_labels))):
            val = physio_dna[i]
            label = gene_labels[i]
            flag = ""
            if i == 2:    flag = "[CPG Basal Rhythm]"
            elif i == 7:  flag = "[GABA Depol/Inhib Switch Thresh]"
            elif i == 9:  flag = "[Apoptosis Calcium Ceiling]"
            elif i == 17: flag = "[Hunger Veto / Fear Override]"
            elif i == 18: flag = "[Embryonic Development Period]"
            elif i == 19: flag = "[Juvenile Plasticity Period / Critical Window]"
            elif i == 20: flag = "[DAGLα On-Demand Postsynaptic 2-AG Synthesis (DSI/DSE)]"
            elif i == 21: flag = "[MAGL Presynaptic & Glial 2-AG Hydrolysis Clearance]"
            elif i == 22: flag = "[Tac1+ LHbL Reward-Omission Negative RPE Gain]"
            elif i == 23: flag = "[Disynaptic LHbL->RMTg->VTA Dopamine Brake & DRN Gate]"
            elif i == 24: flag = "[Gi/o 5-HT1A AIS Impulse Restraint & Glial S100B/EAAT2]"
            elif i == 25: flag = "[Gq/11 5-HT2A Apical Sensory Gain, IP3/D-Serine & REBUS]"
            elif i == 26: flag = "[Astrocytic PHGDH L-Serine & Theta SNARE D-Serine Gain]"
            elif i == 27: flag = "[Regional Peroxisomal DAAO & GlyT1 Glycine Sink Gate]"
            print(f"  -> {label:<28}: {val:>8.4f}  {flag}")
        print()

        # --- 10. WIRING ECONOMY (CAJAL'S LAW) ---
        print("🏛️ --- WIRING ECONOMY AUDIT ---")
        grey_mask = (blueprint.neuron_type[active_srcs] == 0)
        white_mask = (blueprint.neuron_type[active_srcs] == 1)
        grey_count = np.sum(grey_mask)
        white_count = np.sum(white_mask)
        hub_ratio = (white_count / active_count * 100.0) if active_count > 0 else 0.0

        print(f"  🔘 Grey Matter (Local Interneurons): {grey_count:,} synapses")
        print(f"  ⚪ White Matter (Projection Hubs)   : {white_count:,} synapses")
        print(f"  Projection Hub Ratio               : {hub_ratio:.1f}%\n")

        # --- 11. TOP 50 STRONGEST NEURAL PATHWAYS ---
        print("🧠 --- TOP 50 STRONGEST NEURAL PATHWAYS ---")
        connections = []
        for s, d in zip(active_srcs, active_dsts):
            w = structural_weights[s, d]
            s_part = get_node_partition(s, partitions, node_part_map)
            d_part = get_node_partition(d, partitions, node_part_map)
            s_bio = BIOPHYSICS_NAMES.get(b_types[s], "LIF")
            d_bio = BIOPHYSICS_NAMES.get(b_types[d], "LIF")
            s_label = labels.get(s, f"N_{s}")
            d_label = labels.get(d, f"N_{d}")
            is_white = (blueprint.neuron_type[s] == 1)

            connections.append((
                f"{s_label} [{s_part[:3]}:{s_bio[:4]}]",
                f"{d_label} [{d_part[:3]}:{d_bio[:4]}]",
                w,
                is_white
            ))

        connections.sort(key=lambda x: abs(x[2]), reverse=True)

        for source_str, dest_str, weight, is_white in connections[:50]:
            sign = "⚡ EXCITATORY" if weight > 0 else "🛑 INHIBITORY"
            matter_tag = "[⚪ WHITE]" if is_white else "[🔘 GREY ]"
            print(f"  {source_str:>28}  --->  {dest_str:<28} | Weight: {weight:>7.4f}  {sign}  {matter_tag}")

        print("=" * 65)

    except Exception as e:
        print(f"❌ Error during DNA forensic inspection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    inspect(args.tier, args.species, args.file, args.seed)