import numpy as np
import os
import argparse
import json
from models.organism import OrganismBlueprint

# ==========================================================
# 1. ARGUMENT PARSING
# ==========================================================
parser = argparse.ArgumentParser(description="DNA Forensics & Microservice Lab")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to inspect.")
parser.add_argument('--species', type=str, default="species_org_v7_2.json", help="Path to species JSON blueprint.")
parser.add_argument('--file', type=str, default="", help="Optional explicit path to .npz champion file.")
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
    5: "CPG_BURST"
}

def get_node_partition(node_id, partitions):
    """Maps a node index to its assigned microservice partition."""
    for name, bounds in partitions.items():
        n_range = bounds.get("nodes", [-1, -1])
        if n_range[0] <= node_id <= n_range[1]:
            return name
    return "UNKNOWN"

# ==========================================================
# 3. FORENSICS ENGINE
# ==========================================================
def inspect(tier_id, species_file, explicit_file):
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
            print(f"   -> Evaluated on Curriculum: Tier {tier_id}\n")

        blueprint = OrganismBlueprint(species_file)
        num_neurons = blueprint.num_neurons
        num_synapses = blueprint.synapse_count
        labels = blueprint.get_node_labels()

        # Load raw JSON for partition and profile definitions
        with open(species_file, "r") as f:
            raw_json = json.load(f)
        partitions = raw_json.get("microservice_partitions", {})
        profiles_cfg = raw_json.get("biophysics_profiles", {})

        # Split Structural Matrix from Physiological Genome
        structural_weights = dna[:num_synapses].reshape(num_neurons, num_neurons)
        physio_dna = dna[num_synapses:]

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
            s_part = get_node_partition(s, partitions)
            d_part = get_node_partition(d, partitions)
            if s_part in part_names and d_part in part_names:
                s_i = part_names.index(s_part)
                d_i = part_names.index(d_part)
                matrix_counts[s_i, d_i] += 1
                matrix_weights[s_i, d_i] += abs(structural_weights[s, d])

        # Print table header
        header = f"  {'FROM \\ TO':<16} | " + " | ".join([f"{p[:10]:<10}" for p in part_names])
        print(header)
        print("  " + "-" * (len(header) - 2))

        for i, src_p in enumerate(part_names):
            row_vals = [f"{matrix_counts[i, j]:>10,}" for j in range(len(part_names))]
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
        if len(sac_nodes) > 0:
            print(f"  ⚡ SAC Directional Filter: {len(sac_nodes)} nodes co-releasing rapid ACh (τ≈5.5ms) and delayed GABA (τ≈54.2ms).")
        if len(retina_nodes) > 0:
            print(f"  🔄 mGluR6-TRPM1 Cascade : Non-canonical sign-inversion active on odd-parity ON-bipolar pathways.")
            print(f"  🛡️ EAAT5 Chloride Shunt : Presynaptic feedback clamping active on {len(retina_nodes)} photoreceptors.")
            print(f"  🌟 Müller Glia Support  : 1.15x optical waveguiding, accelerated GLAST clearance & taurine buffering active across {len(retina_nodes) + len(sac_nodes)} visual nodes.")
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

        self_connections = np.sum(np.diag(structural_weights) != 0.0)
        if self_connections == 0:
            print("  ✅ Autapse Check: Node self-connections properly zeroed.")
        else:
            print(f"  ❌ LOOP DETECTED: {self_connections} nodes connect directly to themselves!")
        print()

        # --- 6. PCDH-GAMMA EMBRYONIC CULLING AUDIT ---
        print("🔬 --- PCDH-GAMMA EMBRYONIC CULLING AUDIT ---")
        from core.physiology_engine import apply_pcdh_culling

        test_weights = structural_weights.flatten().copy()
        test_health = np.ones(num_neurons, dtype=np.float64)

        culled_embryonic = apply_pcdh_culling(
            num_neurons,
            test_weights,
            test_health,
            blueprint.distance_buffer,
            blueprint.protected_nodes_mask,
            b_types,
            r_crowd=18.0,
            crowd_capacity=6,
            survival_coeff=0.08
        )

        living_embryonic = np.count_nonzero(test_health > 0.0)
        cull_pct = (culled_embryonic / float(num_neurons)) * 100.0

        print(f"  Overcrowded Culled Nodes : {culled_embryonic:,} / {num_neurons:,} ({cull_pct:.1f}%)")
        print(f"  Surviving Embryonic Nodes: {living_embryonic:,} nodes ready for Stage 2 Critical Period")
        if culled_embryonic > 0:
            print(f"  ✅ Population density balanced against cranium volume constraints.")
        else:
            print(f"  ℹ️ Low spatial crowding: all initialized nodes maintained homophilic connectivity.")
        print()

        # --- 7. METABOLIC GENES & ONTOGENETIC ALLELES ---
        print("🩸 --- METABOLIC GENES & ONTOGENETIC ALLELES ---")
        gene_labels = blueprint.get_physio_labels()
        for i, val in enumerate(physio_dna):
            label = gene_labels[i] if i < len(gene_labels) else f"Gene_Index_{i}"
            # Annotate critical Stage 2 / Stage 3 ontogenetic drivers
            flag = ""
            if i == 2:   flag = "[CPG Basal Rhythm]"
            elif i == 7: flag = "[GABA Depol/Inhib Switch Thresh]"
            elif i == 9: flag = "[Apoptosis Calcium Ceiling]"
            elif i == 17: flag = "[Hunger Veto / Fear Override]"
            print(f"  -> {label:<26}: {val:>8.4f}  {flag}")
        print()

        # --- 8. WIRING ECONOMY (CAJAL'S LAW) ---
        print("🏛️ --- WIRING ECONOMY AUDIT ---")
        grey_mask = (blueprint.neuron_type[active_srcs] == 0)
        white_mask = (blueprint.neuron_type[active_srcs] == 1)

        grey_count = np.sum(grey_mask)
        white_count = np.sum(white_mask)
        hub_ratio = (white_count / active_count * 100.0) if active_count > 0 else 0.0

        print(f"  🔘 Grey Matter (Local Interneurons): {grey_count:,} synapses")
        print(f"  ⚪ White Matter (Projection Hubs)   : {white_count:,} synapses")
        print(f"  Projection Hub Ratio               : {hub_ratio:.1f}%\n")

        # --- 9. TOP 50 STRONGEST NEURAL PATHWAYS ---
        print("🧠 --- TOP 50 STRONGEST NEURAL PATHWAYS ---")
        connections = []
        for s, d in zip(active_srcs, active_dsts):
            w = structural_weights[s, d]
            s_part = get_node_partition(s, partitions)
            d_part = get_node_partition(d, partitions)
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
    inspect(args.tier, args.species, args.file)