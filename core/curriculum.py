import math
import random
import zlib
import numpy as np

class CurriculumTier:
    """Defines the rules, unlocks, and difficulty for a specific evolutionary stage."""
    def __init__(
        self, 
        tier_id, 
        name, 
        score_threshold, 
        mutation_multiplier=None, 
        spawn_radius=None, 
        unlocked_nodes=None, 
        spawn_predators=False, 
        num_birds=0, 
        stagnation_patience=None, 
        base_patience=None, 
        hero_threshold=6000, 
        starting_yolk=None,
        wind_strength=0.0,
        max_stomach=None,
        food_yield=None,
        egg_cost=None,
        num_thermal_zones=0,
        num_rocks=0,
        num_food_patches=0,
        toxic_food_fraction=0.0,
        num_burrows=0,
        num_pebbles=0,
        hard_nut_fraction=0.0,
    ):
        self.tier_id = tier_id
        self.name = name
        self.score_threshold = score_threshold
        self.mutation_multiplier = mutation_multiplier
        self.spawn_radius = spawn_radius
        self.unlocked_nodes = list(unlocked_nodes) if unlocked_nodes is not None else []
        self.spawn_predators = spawn_predators
        self.num_birds = num_birds
        self.stagnation_patience = stagnation_patience
        self.base_patience = base_patience
        self.hero_threshold = hero_threshold
        self.starting_yolk = starting_yolk
        self.wind_strength = float(wind_strength)
        self.max_stomach = float(max_stomach) if max_stomach is not None else None
        self.food_yield = float(food_yield) if food_yield is not None else None
        self.egg_cost = float(egg_cost) if egg_cost is not None else None
        self.num_thermal_zones = int(num_thermal_zones)
        self.num_rocks = int(num_rocks)
        self.num_food_patches = int(num_food_patches)
        self.toxic_food_fraction = float(toxic_food_fraction)
        self.num_burrows = int(num_burrows)
        self.num_pebbles = int(num_pebbles)
        self.hard_nut_fraction = float(hard_nut_fraction)
        self.connectome_ratio_u = 1.0
        self.radius_ratio_r = 1.0

        # Topology scaling telemetry (populated by Curriculum._compute_scaled_tier_parameters)
        self.active_nodes_count = 0
        self.new_nodes_count = len(self.unlocked_nodes)
        self.active_valid_synapses = 0
        self.new_plastic_synapses = 0


class Curriculum:
    """Manages the overall phylogenetic staging and progression."""
    def __init__(self, blueprint, base_mutation_rate=0.1, seed=None, yolk_squeeze=1.0, max_stagnation_cap=30000):
        self.blueprint = blueprint
        self.base_mutation_rate = base_mutation_rate
        self.yolk_squeeze = float(yolk_squeeze)
        self.max_stagnation_cap = int(max_stagnation_cap)
        if seed is not None:
            self.seed = int(seed)
        else:
            self.seed = int(getattr(blueprint, 'topology_seed', getattr(blueprint, 'seed', 42)))
        self.tiers = {}
        self.domain_hidden_pools = {}
        self._build_domain_hidden_pools()
        self._build_default_curriculum()
        self._sanitize_nodes()
        self._compute_scaled_tier_parameters()

    def _resolve_nodes(self, node_names):
        """Converts string names into actual JSON node indices (supports unpaired v10 & paired bilateral v11 hubs)."""
        resolved = []
        labels = self.blueprint.get_node_labels()
        name_to_id = {v: k for k, v in labels.items()}
        bilateral_expansions = {
            "AMYGDALA_BLA": ("AMYGDALA_BLA_L", "AMYGDALA_BLA_R"),
            "AMYGDALA_CEA": ("AMYGDALA_CEA_L", "AMYGDALA_CEA_R"),
            "LHB_LATERAL": ("LHB_LATERAL_L", "LHB_LATERAL_R"),
            "LHB_MEDIAL": ("LHB_MEDIAL_L", "LHB_MEDIAL_R", "IPN_MIDLINE"),
        }
        for name in node_names:
            if name in name_to_id:
                idx = name_to_id[name]
                if "EYE" in name:
                    resolved.extend(range(idx, idx + 64))
                else:
                    resolved.append(idx)
            elif name in bilateral_expansions and any(sub in name_to_id for sub in bilateral_expansions[name]):
                for sub in bilateral_expansions[name]:
                    if sub in name_to_id:
                        resolved.append(name_to_id[sub])
            elif not (str(name).startswith("LHB_") and getattr(self.blueprint, "num_neurons", 1024) < 512) \
                    and not (str(name).startswith(("IO_CLIMBING_", "VESTIB_PROPRIO_")) and getattr(self.blueprint, "num_neurons", 1024) <= 1024):
                print(f"⚠️ Warning: Node '{name}' not found in blueprint.")
        return resolved

    def _build_domain_hidden_pools(self):
        """
        Extracts and deterministically shuffles the hidden interneurons 
        for every named astrocyte domain independently.
        """
        all_special = set(self.blueprint.sensory_and_cpg_nodes + self.blueprint.motor_nodes)
        for attr in (
            "idx_lhb_lateral", "idx_lhb_medial",
            "idx_lhb_lateral_l", "idx_lhb_lateral_r",
            "idx_lhb_medial_l", "idx_lhb_medial_r",
            "idx_ipn_midline",
            "idx_amygdala_bla_l", "idx_amygdala_bla_r",
            "idx_amygdala_cea_l", "idx_amygdala_cea_r",
            "idx_io_climbing_l", "idx_io_climbing_r",
        ):
            n_sp = getattr(self.blueprint, attr, -1)
            if n_sp >= 0:
                all_special.add(n_sp)
        
        for name, nodes in self.blueprint.named_domains.items():
            # Filter out sensory and motor endpoints located within this domain
            pool = [n for n in nodes if n not in all_special]
            # crc32 + lineage seed is 100% deterministic across all Python runs
            seed_val = self.seed + (zlib.crc32(name.encode('utf-8')) % 100000)
            rng = random.Random(seed_val)
            rng.shuffle(pool)
            self.domain_hidden_pools[name] = pool

        # Stratified ventral-horn & premotor unlock ordering (Spinal Inhibition Architecture):
        # Round-robin interleave functional neuron classes within key motor/spinal/premotor
        # domains before L <-> R mirroring so Tier 0..2 slices deterministically unlock balanced
        # Renshaw, perisomatic F-type inhibitory, commissural (V0d/V0v), and descending inhibitory
        # cohorts without random "zero-inhibition motor deserts" on any seed.
        if getattr(self.blueprint, "spinal_inhibition_architecture", False):
            bp = self.blueprint
            id_renshaw = 13
            N = bp.num_neurons
            dist_2d = bp.distance_buffer.reshape((N, N))
            r_max = float(getattr(bp, "r_max", 3.2))

            def _round_robin(buckets):
                merged = []
                max_len = max((len(b) for b in buckets), default=0)
                for idx_b in range(max_len):
                    for b in buckets:
                        if idx_b < len(b):
                            merged.append(b[idx_b])
                return merged

            # 1. OUT_L: [Renshaw, Perisomatic F-type Inh, Local Exc, Perisomatic F-type Inh2] -> then medial border
            if "OUT_L" in self.domain_hidden_pools and len(getattr(bp, "motor_l", [])) > 0:
                pool = self.domain_hidden_pools["OUT_L"]
                motor_l = bp.motor_l
                rc_b, loc_inh_b, loc_exc_b, med_b = [], [], [], []
                for n in pool:
                    d_m = min(float(dist_2d[n, m]) for m in motor_l)
                    if int(bp.node_biophysics_type[n]) == id_renshaw:
                        rc_b.append(n)
                    elif d_m <= r_max and bp.node_signs[n] < 0.0:
                        loc_inh_b.append(n)
                    elif d_m <= r_max:
                        loc_exc_b.append(n)
                    else:
                        med_b.append(n)
                # Split local F-type inhibitors into two streams so Tier 0 (4 cells) gets:
                # 1 Renshaw + 2 perisomatic F-type inhibitors + 1 local excitatory relay
                half_li = (len(loc_inh_b) + 1) // 2
                li_a, li_b = loc_inh_b[:half_li], loc_inh_b[half_li:]
                local_ordered = _round_robin([rc_b, li_a, loc_exc_b, li_b])
                self.domain_hidden_pools["OUT_L"] = local_ordered + med_b

            # 2. OUT_M (masticatory jaw pool, no Renshaw): [Inh, Exc]
            if "OUT_M" in self.domain_hidden_pools:
                pool = self.domain_hidden_pools["OUT_M"]
                inh_m = [n for n in pool if bp.node_signs[n] < 0.0]
                exc_m = [n for n in pool if bp.node_signs[n] > 0.0]
                self.domain_hidden_pools["OUT_M"] = _round_robin([inh_m, exc_m])

            # 3. SPINAL_REFLEX_L: [V0d/dI6 contra inh CIN, ipsi IaIN inh, ipsi V2a exc, V0v/V3 contra exc CIN]
            if "SPINAL_REFLEX_L" in self.domain_hidden_pools:
                pool = self.domain_hidden_pools["SPINAL_REFLEX_L"]
                cin_inh = [n for n in pool if bp.neuron_type[n] == 1 and bp.node_signs[n] < 0.0]
                ipsi_inh = [n for n in pool if bp.neuron_type[n] == 0 and bp.node_signs[n] < 0.0]
                ipsi_exc = [n for n in pool if bp.neuron_type[n] == 0 and bp.node_signs[n] > 0.0]
                cin_exc = [n for n in pool if bp.neuron_type[n] == 1 and bp.node_signs[n] > 0.0]
                self.domain_hidden_pools["SPINAL_REFLEX_L"] = _round_robin([cin_inh, ipsi_inh, ipsi_exc, cin_exc])

            # 4. GEN3_L: biologically ~25-30% inhibitory (1:3 inh:exc ratio across WM & GM)
            #    so Tier 0 unlocks >=2 descending inhibitory WM axons per hemisphere without
            #    inflating whole-Tier-0 inhibitory ratio above physiological bounds.
            if "GEN3_L" in self.domain_hidden_pools:
                pool = self.domain_hidden_pools["GEN3_L"]
                wm_inh = [n for n in pool if bp.neuron_type[n] == 1 and bp.node_signs[n] < 0.0]
                wm_exc = [n for n in pool if bp.neuron_type[n] == 1 and bp.node_signs[n] > 0.0]
                gm_inh = [n for n in pool if bp.neuron_type[n] == 0 and bp.node_signs[n] < 0.0]
                gm_exc = [n for n in pool if bp.neuron_type[n] == 0 and bp.node_signs[n] > 0.0]
                # Split excitatory streams (2 WM-exc, 3 GM-exc) against 1 WM-inh + 1 GM-inh -> ~28% inh
                wm_exc_a, wm_exc_b = wm_exc[0::2], wm_exc[1::2]
                gm_exc_a, gm_exc_b, gm_exc_c = gm_exc[0::3], gm_exc[1::3], gm_exc[2::3]
                self.domain_hidden_pools["GEN3_L"] = _round_robin(
                    [wm_inh, wm_exc_a, gm_exc_a, gm_exc_b, gm_inh, wm_exc_b, gm_exc_c]
                )

            # 5. PULSE: [WM inh, WM exc, GM inh, GM exc]
            if "PULSE" in self.domain_hidden_pools:
                pool = self.domain_hidden_pools["PULSE"]
                wm_inh = [n for n in pool if bp.neuron_type[n] == 1 and bp.node_signs[n] < 0.0]
                wm_exc = [n for n in pool if bp.neuron_type[n] == 1 and bp.node_signs[n] > 0.0]
                gm_inh = [n for n in pool if bp.neuron_type[n] == 0 and bp.node_signs[n] < 0.0]
                gm_exc = [n for n in pool if bp.neuron_type[n] == 0 and bp.node_signs[n] > 0.0]
                self.domain_hidden_pools["PULSE"] = _round_robin([wm_inh, wm_exc, gm_inh, gm_exc])

            # 6. INSULA_PBN_L: [AIC_GUST_a, ELPBN_CGRP, Local GABA Inh, AIC_GUST_b]
            # Ensures Tier 4's 0..50% slice unlocks balanced gustatory + visceral + inhibitory cells
            # (mirrored onto INSULA_PBN_R by bilateral_mirror below; Tiers 0-3 remain unchanged).
            if "INSULA_PBN_L" in self.domain_hidden_pools and hasattr(bp, "node_subtype_id"):
                pool = self.domain_hidden_pools["INSULA_PBN_L"]
                aic = [n for n in pool if int(bp.node_subtype_id[n]) == 13]
                pbn = [n for n in pool if int(bp.node_subtype_id[n]) == 14]
                inh = [n for n in pool if bp.node_signs[n] < 0.0]
                assigned = set(aic) | set(pbn) | set(inh)
                other = [n for n in pool if n not in assigned]
                aic_a, aic_b = aic[0::2], aic[1::2]
                self.domain_hidden_pools["INSULA_PBN_L"] = _round_robin([aic_a, pbn, inh, aic_b]) + other

        # Preserve bilateral genetic mirroring across incremental tier unlocks:
        # When the blueprint mirrors L <-> R homologous pairs (e.g. v11), mirror each
        # _L domain's shuffled unlock order onto its paired _R domain so every tier
        # unlocks exact homologous cohorts (matching WM hubs, Dale's signs, and layers).
        if getattr(self.blueprint, "bilateral_mirror", False) and hasattr(self.blueprint, "mirror_partner"):
            mirror_partner = self.blueprint.mirror_partner
            for name in list(self.domain_hidden_pools.keys()):
                if not name.endswith("_L"):
                    continue
                r_name = name[:-2] + "_R"
                if r_name not in self.domain_hidden_pools:
                    continue
                r_pool = self.domain_hidden_pools[r_name]
                r_avail = set(r_pool)
                mirrored_r = []
                for n_l in self.domain_hidden_pools[name]:
                    if 0 <= n_l < len(mirror_partner):
                        p = int(mirror_partner[n_l])
                        if p in r_avail:
                            mirrored_r.append(p)
                            r_avail.remove(p)
                if r_avail:
                    mirrored_r.extend(n_r for n_r in r_pool if n_r in r_avail)
                self.domain_hidden_pools[r_name] = mirrored_r
            
    def _get_hidden_slice(self, domain_names, start_ratio, end_ratio):
        """
        Extracts an incremental slice of hidden interneurons from one or more domains.
        Using (start_ratio, end_ratio) ensures each tier unlocks a distinct delta of nodes,
        preserving phylogenetic freezing in genetics.py.
        """
        if isinstance(domain_names, str):
            domain_names = [domain_names]

        # Domain alias resolution for seamless compatibility across v7_3, v8+, and v10 2.5D schemas
        alias_map = {
            # Forward (generic -> subdomains)
            "SENSORY": ["OLFACTORY", "THERMAL", "OLFACTORY_L", "OLFACTORY_R", "THERMAL_L", "THERMAL_R"],
            "SOMATOSENSORY": ["AMYGDALA", "INTERO"],
            "OLFACTORY": ["OLFACTORY_L", "OLFACTORY_R", "SENSORY"],
            "THERMAL": ["THERMAL_L", "THERMAL_R", "SENSORY"],
            "VISUAL_CORTEX_L": ["SAC_L", "SSC_L"],
            "VISUAL_CORTEX_R": ["SAC_R", "SSC_R"],
            "GEN2": ["GEN3_L", "GEN3_R", "GEN3"],
            "GEN3": ["GEN3_L", "GEN3_R"],
            "GEN4": ["OLFACTORY_L", "OLFACTORY_R", "THERMAL_L", "THERMAL_R"],
            "SOMA2": ["AMYGDALA", "INTERO"],
            "CORE4": ["PULSE"],
            "SPINAL_REFLEX": ["SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"],

            # Reverse (subdomains -> generic for v7_3)
            "OLFACTORY_L": ["OLFACTORY", "SENSORY"],
            "OLFACTORY_R": ["OLFACTORY", "SENSORY"],
            "THERMAL_L": ["THERMAL", "SENSORY"],
            "THERMAL_R": ["THERMAL", "SENSORY"],
            "GEN3_L": ["GEN3", "GEN2"],
            "GEN3_R": ["GEN3", "GEN2"],
            "SPINAL_REFLEX_L": ["SPINAL_REFLEX"],
            "SPINAL_REFLEX_M": ["SPINAL_REFLEX"],
            "SPINAL_REFLEX_R": ["SPINAL_REFLEX"],
            "PULSE": ["CORE4"],
            "AMYGDALA": ["AMYGDALA_L", "AMYGDALA_R", "SOMATOSENSORY", "SOMA2"],
            "HABENULA": ["HABENULA_L", "HABENULA_R"],
            "INTERO": ["HYPOTHALAMUS", "NEUROENDOCRINE", "IPN_HUB", "SOMATOSENSORY", "SOMA2"],
            "CORE1": ["CORE1_L", "CORE1_R"],
            "CORE2": ["CORE2_L", "CORE2_R"],
            "CORE3": ["CORE3_L", "CORE3_R"],
            "CB_NUCLEI_IO": ["CB_NUCLEI_L", "CB_VERMIS_NUCLEI", "CB_NUCLEI_R"],
            "CB_GRANULAR_UBC": ["CB_GRANULAR_L", "CB_VERMIS_GRANULAR", "CB_GRANULAR_R"],
            "CB_PURKINJE_PLCB4": ["CB_PURKINJE_PLCB4_L", "CB_VERMIS_PLCB4", "CB_PURKINJE_PLCB4_R"],
            "CB_PURKINJE_ALDOC": ["CB_PURKINJE_ALDOC_L", "CB_VERMIS_ALDOC", "CB_PURKINJE_ALDOC_R"],
            "HIPP_LOOP": ["POS_HD_L", "POS_HD_R", "MEC_GRID_L", "MEC_GRID_R", "CA3_L", "CA3_R", "CA1_L", "CA1_R", "SUBICULUM_L", "SUBICULUM_R", "LATERAL_SEPTUM_L", "LATERAL_SEPTUM_R"],
            "TRIGEMINAL_GRIP": ["TRIGEMINAL_GRIP_L", "TRIGEMINAL_GRIP_R"],
            "PFC_BG": ["MPFC_L", "MPFC_R", "MD_THALAMUS_L", "MD_THALAMUS_R", "STRIATUM_D1_L", "STRIATUM_D1_R", "STRIATUM_D2_L", "STRIATUM_D2_R", "BG_GATING_L", "BG_GATING_R"],
            "INSULA_PBN": ["INSULA_PBN_L", "INSULA_PBN_R"],
            "STRIATUM_TS": ["STRIATUM_TS_L", "STRIATUM_TS_R"],
            "SAC_L": ["VISUAL_CORTEX_L"],
            "SSC_L": ["VISUAL_CORTEX_L"],
            "SAC_R": ["VISUAL_CORTEX_R"],
            "SSC_R": ["VISUAL_CORTEX_R"],
        }

        resolved_domains = []
        for d_name in domain_names:
            if d_name in self.domain_hidden_pools and d_name not in resolved_domains:
                resolved_domains.append(d_name)
            for alt in alias_map.get(d_name, []):
                if alt in self.domain_hidden_pools and alt not in resolved_domains:
                    resolved_domains.append(alt)

        selected = []
        for d_name in resolved_domains:
            pool = self.domain_hidden_pools[d_name]
            start_idx = int(len(pool) * start_ratio)
            end_idx = int(len(pool) * end_ratio)
            selected.extend(pool[start_idx:end_idx])
            
        return selected     
        
    def _sanitize_nodes(self, nodes=None, previously_unlocked=None):
        """
        Sanity checks the current blueprint/JSON layout for mistakes and
        sanitizes / validates curriculum node index allocations.

        When called with nodes (list):
          - Filters out non-integer or out-of-bounds node indices (< 0 or >= num_neurons).
          - Eliminates duplicates within the tier and cross-tier overlaps with previously_unlocked.
        When called without arguments (e.g. automatically in __init__):
          - Validates total neuron count and bounds.
          - Audits astrocyte domains for invalid node indices, overlaps, and coverage.
          - Validates microservice partition boundaries (VISUAL, COGNITIVE, MOTOR).
          - Detects anatomy collisions (e.g. sensory node overlapping motor actuator).
          - Sanity checks all curriculum tiers to guarantee phylogenetic freezing integrity.
        """
        max_neurons = getattr(self.blueprint, "num_neurons", 1024)

        if nodes is not None:
            prev = set(previously_unlocked) if previously_unlocked is not None else set()
            clean = []
            for n in nodes:
                if isinstance(n, (int, np.integer)) and 0 <= int(n) < max_neurons:
                    n_int = int(n)
                    if n_int not in prev and n_int not in clean:
                        clean.append(n_int)
                else:
                    print(f"⚠️ Layout Sanity Warning: Pruned invalid/out-of-bounds node {n} (num_neurons={max_neurons})")
            return clean

        # --- Comprehensive JSON Layout Sanity Audit ---
        issues = []
        raw = getattr(self.blueprint, "raw_json", {})

        # 1. Astrocyte domain accounting & overlaps
        if hasattr(self.blueprint, "astrocyte_domains"):
            all_d_nodes = []
            seen_nodes = set()
            domain_dupes = set()
            for d_idx, d_nodes in enumerate(self.blueprint.astrocyte_domains):
                for n in d_nodes:
                    if not (0 <= n < max_neurons):
                        issues.append(f"Domain {d_idx} contains out-of-bounds node index {n} (num_neurons={max_neurons})")
                    if n in seen_nodes:
                        domain_dupes.add(n)
                    seen_nodes.add(n)
                    all_d_nodes.append(n)

            if domain_dupes:
                issues.append(f"Astrocyte domain node overlap detected across {len(domain_dupes)} nodes: {sorted(list(domain_dupes))[:10]}")

        # 2. Microservice partition boundary checks (supports contiguous 'nodes' or domain-based 'domains' partitions)
        partitions = raw.get("microservice_partitions", {})
        if partitions and hasattr(self.blueprint, "named_domains"):
            for d_name, d_nodes in self.blueprint.named_domains.items():
                if not d_nodes:
                    continue
                min_n, max_n = min(d_nodes), max(d_nodes)
                matched = False
                for p_name, p_info in partitions.items():
                    if "domains" in p_info:
                        if d_name in p_info["domains"]:
                            matched = True
                            break
                    elif "nodes" in p_info:
                        p_min, p_max = p_info["nodes"]
                        if p_min <= min_n and max_n <= p_max:
                            matched = True
                            break
                if not matched:
                    issues.append(f"Domain '{d_name}' nodes [{min_n}..{max_n}] span across microservice partition bounds")

        # 3. Anatomy collisions (sensory vs motor)
        anatomy = raw.get("anatomy", {})
        sensory_nodes = set()
        for s_name, s_idx in anatomy.get("sensory", {}).items():
            resolved = self.blueprint.resolve_node_id(s_idx) if hasattr(self.blueprint, "resolve_node_id") else s_idx
            if 0 <= resolved < max_neurons:
                sensory_nodes.add(resolved)
        for m_name, m_idx in anatomy.get("motors", {}).items():
            resolved = self.blueprint.resolve_node_id(m_idx) if hasattr(self.blueprint, "resolve_node_id") else m_idx
            if resolved in sensory_nodes:
                issues.append(f"Anatomy collision: motor '{m_name}' (node {resolved}) is also registered as sensory")

        # 4. Curriculum tier unlocks integrity & deduplication
        if hasattr(self, "tiers"):
            seen_unlocked = set()
            for t_id, tier in sorted(self.tiers.items()):
                clean_tier = []
                for n in tier.unlocked_nodes:
                    if 0 <= n < max_neurons:
                        if n not in seen_unlocked:
                            clean_tier.append(n)
                            seen_unlocked.add(n)
                    else:
                        issues.append(f"Tier {t_id} unlocked node {n} is out of bounds (num_neurons={max_neurons})")
                tier.unlocked_nodes = clean_tier

        if issues:
            for issue in issues:
                print(f"⚠️ Layout Sanity Warning: {issue}")

        return issues

    def _compute_scaled_tier_parameters(self):
        """
        Calculates topology-aware tier parameters after node sanitization so evolutionary
        dynamics remain scale-invariant across blueprint sizes (v7_3, v10, v11, future v12+):

        - mutation_multiplier: Mammalian quarter-power allometric germline load scaling
          (Bergeron et al. 2023; Lynch Drift-Barrier Hypothesis). Expected mutated new
          synapses per child grows gently as R_t^0.25 => mut_mult = clamp(R_t^-0.75, 0.03, 1.50),
          avoiding mutational meltdown as valid plastic synapses expand 50x+ across tiers.
        - base_patience & stagnation_patience: Sublinear log2 scaling with newly plastic
          synapse ratio R_t, bounded by max_stagnation_cap.
        - starting_yolk: Kleiber 3/4 active-brain metabolic scaling + spawn_radius foraging
          reserve, modulated by yolk_squeeze and hard-capped <= 45% of max_stomach (well below
          the 70% oviposition threshold).

        Any parameter explicitly set to a non-None value on a CurriculumTier is preserved.
        """
        if not self.tiers:
            return

        bp = self.blueprint
        N = max(1, int(getattr(bp, "num_neurons", 1)))
        base_max_stomach = float(getattr(bp, "max_stomach", 6000.0))
        max_stomach = base_max_stomach

        # Construct valid anatomical synapse matrix (BBB mask + Grey Matter r_max cutoff)
        valid = None
        if hasattr(bp, "flat_anatomy_mask") and bp.flat_anatomy_mask is not None:
            try:
                anat = np.asarray(bp.flat_anatomy_mask).reshape((N, N)) > 0
                if (
                    hasattr(bp, "distance_buffer")
                    and bp.distance_buffer is not None
                    and hasattr(bp, "neuron_type")
                    and bp.neuron_type is not None
                ):
                    dist = np.asarray(bp.distance_buffer).reshape((N, N))
                    is_gm = (np.asarray(bp.neuron_type) == 0).reshape((N, 1))
                    r_max = float(getattr(bp, "r_max", 3.2))
                    valid = anat & (~(is_gm & (dist > r_max)))
                else:
                    valid = anat
            except Exception:
                valid = None

        sorted_tier_ids = sorted(self.tiers.keys())
        cumulative_nodes = []
        prev_nodes_count = 0
        prev_valid_syn = 0
        s0_new = None
        n0_nodes = None

        for t_id in sorted_tier_ids:
            tier = self.tiers[t_id]
            cumulative_nodes.extend(tier.unlocked_nodes)
            all_u = sorted(set(cumulative_nodes))
            active_nodes_count = len(all_u)
            new_nodes_count = max(0, active_nodes_count - prev_nodes_count)
            if n0_nodes is None:
                n0_nodes = float(max(1, active_nodes_count))

            if valid is not None and active_nodes_count > 0:
                idx_arr = np.asarray(all_u, dtype=np.int64)
                tot_valid_syn = int(valid[np.ix_(idx_arr, idx_arr)].sum())
            else:
                # Fallback for minimal synthetic test blueprints without anatomy/distance buffers
                tot_valid_syn = active_nodes_count * max(0, active_nodes_count - 1)

            new_plastic_syn = max(1, tot_valid_syn - prev_valid_syn)
            if s0_new is None:
                s0_new = float(new_plastic_syn)

            tier.active_nodes_count = active_nodes_count
            tier.new_nodes_count = new_nodes_count
            tier.active_valid_synapses = tot_valid_syn
            tier.new_plastic_synapses = new_plastic_syn

            ratio = max(1.0, float(new_plastic_syn) / max(1.0, s0_new))
            log_r = math.log2(ratio)

            if tier.mutation_multiplier is None:
                tier.mutation_multiplier = float(round(max(0.03, min(1.50, ratio ** -0.75)), 4))

            if tier.base_patience is None:
                tier.base_patience = int(round((1200.0 * (1.0 + 0.15 * log_r)) / 50.0) * 50)

            if tier.stagnation_patience is None:
                raw_stag = round((14000.0 * (1.0 + 0.16 * log_r)) / 500.0) * 500
                tier.stagnation_patience = int(min(self.max_stagnation_cap, raw_stag))

            if tier.starting_yolk is None:
                active_frac = min(1.0, float(active_nodes_count) / float(N))
                eff_rad = float(tier.spawn_radius) if tier.spawn_radius is not None else 700.0
                raw_yolk = (800.0 + (900.0 * (active_frac ** 0.75)) + (0.45 * eff_rad)) * self.yolk_squeeze
                yolk_cap = max_stomach * 0.45
                yolk_floor = min(800.0, yolk_cap)
                bounded_yolk = min(yolk_cap, max(yolk_floor, raw_yolk))
                tier.starting_yolk = float(round(bounded_yolk / 50.0) * 50.0)

            # Allometric foraging/bioenergetic scaling (preserves starting_yolk invariant above)
            u_ratio = max(1.0, float(active_nodes_count) / max(1.0, n0_nodes))
            eff_forage_rad = float(tier.spawn_radius) if tier.spawn_radius is not None else 720.0
            r_ratio = max(1.0, eff_forage_rad / 225.0)
            tier.connectome_ratio_u = float(u_ratio)
            tier.radius_ratio_r = float(r_ratio)
            if tier.max_stomach is None:
                tier.max_stomach = float(round(base_max_stomach * (u_ratio ** 0.18) * (r_ratio ** 0.15), 1))
            if tier.food_yield is None:
                tier.food_yield = float(round(500.0 * (u_ratio ** 0.15) * (r_ratio ** 0.65), 1))
            if tier.egg_cost is None:
                tier.egg_cost = float(round(0.30 * base_max_stomach * (u_ratio ** 0.20), 1))

            prev_nodes_count = active_nodes_count
            prev_valid_syn = tot_valid_syn

    def _build_default_curriculum(self):
        """Constructs progression with dedicated sensory cortex reservation."""
        
        

        # Tier 0: The Forager (Basic smell tracking, moderate radius to require real chemotaxis)
        self.tiers[0] = CurriculumTier(
            tier_id=0,
            name="PHASE 0: FORAGER",
            score_threshold=500,
            spawn_radius=225,
            unlocked_nodes=self._resolve_nodes(["SMELL_FOOD_L_1", "SMELL_FOOD_L_2", "SMELL_FOOD_R_1", "SMELL_FOOD_R_2", "OUT_L_1", "OUT_L_2", "OUT_R_1", "OUT_R_2", "OUT_BITE", "TOUCH_M_L", "TOUCH_M_R" ]) 
             + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.00, 0.30),
            spawn_predators=False,
            num_birds=0,
            hero_threshold=55000
        )
        
        # Tier 1: Oscillators (The CPG & Circadian Pacemaker)
        self.tiers[1] = CurriculumTier(
            tier_id=1,
            name="PHASE 1: GAIT OPTIMIZATION & Circadian time sense",
            score_threshold=1000,
            spawn_radius=300, 
            unlocked_nodes=self._resolve_nodes(["CPG_PACEMAKER", "SCN_CLOCK", "TEMP_HOT_R", "TEMP_COLD_R", "TEMP_HOT_L", "TEMP_COLD_L"]) 
             + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.30, 0.40)
             + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.00, 0.30)
             + self._get_hidden_slice(["HIPP_LOOP"], 0.00, 0.30),
            spawn_predators=False,
            num_birds=0,
            hero_threshold=50000,
            num_thermal_zones=2
        )
    
        # Tier 2: Spatial Boundaries & Cerebellar Forward Model (Touch + Pain + Proprioception)
        self.tiers[2] = CurriculumTier(
            tier_id=2,
            name="PHASE 2: BUMPER CARS",
            score_threshold=1500,
            spawn_radius=350,
            unlocked_nodes=self._resolve_nodes(["TOUCH_L", "TOUCH_R", "PAIN_L", "PAIN_R"]) 
            + self._get_hidden_slice(["SOMA1"], 0.00, 0.40)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.40, 0.50)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.30, 0.40)
            # Cerebellar Forward Model (CARD_CB): vestibular/proprioceptive afferents, IO climbing fibres
            # and the first DCN / UBC / Purkinje cohort come online with wall contact
            + self._resolve_nodes(["VESTIB_PROPRIO_L", "VESTIB_PROPRIO_R", "IO_CLIMBING_L", "IO_CLIMBING_R"])
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.00, 0.40)
            + self._get_hidden_slice(["HIPP_LOOP"], 0.30, 0.40)
            + self._get_hidden_slice(["TRIGEMINAL_GRIP"], 0.00, 0.40),
            spawn_predators=False,
            num_birds=0,
            hero_threshold=45000,
            wind_strength=0.5,
            num_thermal_zones=2,
            num_rocks=3,
            num_food_patches=3
        )

        # Tier 3: Retinotopic Vision & Avian Predators (Sight + Visual Cortex)
        self.tiers[3] = CurriculumTier(
            tier_id=3,
            name="PHASE 3: SIGHT & SKY",
            score_threshold=1750,
            spawn_radius=400,
            unlocked_nodes=self._resolve_nodes(["EYE_L", "EYE_R"])
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R"], 0.00, 0.40)
            + self._get_hidden_slice(["PFC_BG"], 0.00, 0.40),
            spawn_predators=True,
            num_birds=3,
            hero_threshold=40000,
            wind_strength=1.0,
            num_thermal_zones=2,
            num_rocks=4,
            num_food_patches=4
        )

        # Tier 4: Metabolic Awareness & Epithalamic Omission RPE (Hunger, Satiety & Lateral Habenula LHbL)
        self.tiers[4] = CurriculumTier(
            tier_id=4,
            name="PHASE 4: RESOURCE MANAGEMENT",
            score_threshold=2000,
            spawn_radius=500, 
            unlocked_nodes=self._resolve_nodes([ "HUNGER_HYPOTHALAMUS", "SATED", "STOMACH_CRAMP", "PAIN_INT", "LHB_LATERAL" ]) 
            + self._get_hidden_slice(["INTERO", "HABENULA"], 0.00, 0.50)
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R","SOMA1"], 0.40, 0.50)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.50, 0.60)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.40, 0.50)
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.40, 0.55)
            + self._get_hidden_slice(["HIPP_LOOP"], 0.40, 0.50)
            + self._get_hidden_slice(["TRIGEMINAL_GRIP"], 0.40, 0.55)
            + self._get_hidden_slice(["PFC_BG"], 0.40, 0.55)
            + self._get_hidden_slice(["INSULA_PBN"], 0.00, 0.50),
            spawn_predators=True,
            num_birds=4,
            hero_threshold=35000,
            wind_strength=1.0,
            num_thermal_zones=2,
            num_rocks=4,
            num_food_patches=4,
            toxic_food_fraction=0.0,
            num_burrows=2
        )
        
        # Tier 5: Dynamic Threats, Amygdala Fear & Medial Habenular Stress Gating (LHbM -> DRN)
        self.tiers[5] = CurriculumTier(
            tier_id=5,
            name="PHASE 5: THE PREY",
            score_threshold=3000,
            spawn_radius=600, 
            unlocked_nodes=self._resolve_nodes(["AMYGDALA_BLA", "AMYGDALA_CEA", "LHB_MEDIAL", "SMELL_BIRD_L_1", "SMELL_BIRD_R_1"]) 
            + self._get_hidden_slice(["AMYGDALA"], 0.0, 0.50)
            + self._get_hidden_slice(["INTERO", "HABENULA"], 0.50, 0.70)
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R","SOMA1"], 0.50, 0.70)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.60, 0.70)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.50, 0.70)
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.55, 0.75)
            + self._get_hidden_slice(["HIPP_LOOP"], 0.50, 0.70)
            + self._get_hidden_slice(["TRIGEMINAL_GRIP"], 0.55, 0.75)
            + self._get_hidden_slice(["PFC_BG"], 0.55, 0.75)
            + self._get_hidden_slice(["INSULA_PBN"], 0.50, 0.75)
            + self._get_hidden_slice(["STRIATUM_TS"], 0.00, 0.60),
            spawn_predators=True,
            num_birds=10,
            hero_threshold=35000,
            wind_strength=1.0,
            num_thermal_zones=3,
            num_rocks=4,
            num_food_patches=4,
            toxic_food_fraction=0.24,
            num_burrows=2,
            num_pebbles=4,
            hard_nut_fraction=0.16
        )
		
        # Tier 6: Proto-Social Ecosystem
        self.tiers[6] = CurriculumTier(
            tier_id=6,
            name="PHASE 6: FRIENDS",
            score_threshold=7000,
            spawn_radius=None, 
            unlocked_nodes=self._resolve_nodes(["SMELL_BOTS_L", "SMELL_BOTS_R", "OXYTOCIN_PVN"]) 
            + self._get_hidden_slice(["AMYGDALA"], 0.50, 1.00)
            + self._get_hidden_slice(["INTERO", "HABENULA"], 0.70, 1.00)
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R","SOMA1"], 0.70,1.00)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.70, 1.00)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.70, 1.00)
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.75, 1.00)
            + self._get_hidden_slice(["HIPP_LOOP"], 0.70, 1.00)
            + self._get_hidden_slice(["TRIGEMINAL_GRIP"], 0.75, 1.00)
            + self._get_hidden_slice(["PFC_BG"], 0.75, 1.00)
            + self._get_hidden_slice(["INSULA_PBN"], 0.75, 1.00)
            + self._get_hidden_slice(["STRIATUM_TS"], 0.60, 1.00),
            spawn_predators=True,
            num_birds=10,
            hero_threshold=35000,
            wind_strength=1.0,
            num_thermal_zones=4,
            num_rocks=4,
            num_food_patches=4,
            toxic_food_fraction=0.28,
            num_burrows=2,
            num_pebbles=5,
            hard_nut_fraction=0.20
        )

    def get_tier(self, tier_id):
        """Returns the specific CurriculumTier object."""
        if tier_id not in self.tiers:
            raise ValueError(f"Tier {tier_id} is not defined in the curriculum.")
        return self.tiers[tier_id]

    def get_active_mutation_rate(self, tier_id):
        """Calculates the absolute mutation rate for the given tier."""
        tier = self.get_tier(tier_id)
        return self.base_mutation_rate * tier.mutation_multiplier

    def get_all_unlocked_nodes_up_to(self, target_tier):
        """Returns a flat, sorted, unique list of all nodes unlocked from Tier 0 up to the target tier."""
        unlocked = []
        for t in range(target_tier + 1):
            if t in self.tiers:
                unlocked.extend(self.tiers[t].unlocked_nodes)
        return sorted(list(set(unlocked)))
