class CurriculumTier:
    """Defines the rules, unlocks, and difficulty for a specific evolutionary stage."""
    def __init__(
        self, 
        tier_id, 
        name, 
        score_threshold, 
        mutation_multiplier, 
        spawn_radius, 
        unlocked_nodes, 
        spawn_predators=False, 
        num_birds=0, 
        stagnation_patience=2000, 
        base_patience=200, 
        hero_threshold=6000, 
        starting_yolk=500.0
    ):
        self.tier_id = tier_id
        self.name = name
        self.score_threshold = score_threshold
        self.mutation_multiplier = mutation_multiplier
        self.spawn_radius = spawn_radius
        self.unlocked_nodes = unlocked_nodes
        self.spawn_predators = spawn_predators
        self.num_birds = num_birds
        self.stagnation_patience = stagnation_patience
        self.base_patience = base_patience
        self.hero_threshold = hero_threshold
        self.starting_yolk = starting_yolk


class Curriculum:
    """Manages the overall phylogenetic staging and progression."""
    def __init__(self, blueprint, base_mutation_rate=0.1):
        self.blueprint = blueprint
        self.base_mutation_rate = base_mutation_rate
        self.tiers = {}
        self._build_default_curriculum()
        
    def _resolve_nodes(self, node_names):
        """
        Converts a list of string names into their actual JSON node indices.
        Supports fallback alias resolution (e.g. SMELL_BIRD_R_1 vs SMELL_BIRD_R_2).
        """
        resolved = []
        name_to_id = {}
        
        # 1. Try resolving via blueprint helper if available
        if hasattr(self.blueprint, "get_node_labels"):
            labels = self.blueprint.get_node_labels()
            name_to_id = {v: k for k, v in labels.items()}
        elif hasattr(self.blueprint, "raw_json"):
            anatomy = self.blueprint.raw_json.get("anatomy", {})
            for section in ["sensory", "motor", "interoception", "actuators"]:
                for k, v in anatomy.get(section, {}).items():
                    name_to_id[k] = v

        for name in node_names:
            if name in name_to_id:
                resolved.append(name_to_id[name])
            elif name == "SMELL_BIRD_R_1" and "SMELL_BIRD_R_2" in name_to_id:
                # Automatic alias fallback for morphological nostril naming
                resolved.append(name_to_id["SMELL_BIRD_R_2"])
            elif name == "SMELL_BIRD_R_2" and "SMELL_BIRD_R_1" in name_to_id:
                resolved.append(name_to_id["SMELL_BIRD_R_1"])
            else:
                print(f"⚠️ Warning: Curriculum requested node '{name}', but it doesn't exist in blueprint.")
                
        return resolved       

    def _sanitize_nodes(self, nodes, previously_unlocked):
        """
        Filters out out-of-bounds node indices and eliminates cross-tier duplicates
        to protect phylogenetic memories from being randomized during tier promotions.
        """
        max_neurons = getattr(self.blueprint, "num_neurons", 256)
        clean = []
        for n in nodes:
            if isinstance(n, int) and 0 <= n < max_neurons:
                if n not in previously_unlocked and n not in clean:
                    clean.append(n)
        return clean

    def _build_default_curriculum(self):
        """Constructs the standard Neuro-Glial progression with strict phylogenetic isolation."""
        seen_nodes = set()

        # Tier 0: The Forager (Basic smell tracking, small radius)
        t0_named = self._resolve_nodes([
            "SMELL_FOOD_L_1", "SMELL_FOOD_L_2", "SMELL_FOOD_R_1", "SMELL_FOOD_R_2",
            "OUT_L_1", "OUT_L_2", "OUT_R_1", "OUT_R_2", "OUT_BITE", 
            "TOUCH_M_L", "TOUCH_M_R"
        ])
        t0_hidden = [
            128, 80, 160, 66, 178, 69, 70, 181, 182, 62, 43, 206, 219, 
            95, 175, 35, 211, 124, 140, 103, 106, 151, 154
        ]
        t0_nodes = self._sanitize_nodes(t0_named + t0_hidden, seen_nodes)
        seen_nodes.update(t0_nodes)

        self.tiers[0] = CurriculumTier(
            tier_id=0,
            name="PHASE 0: FORAGER",
            score_threshold=500,
            mutation_multiplier=1.0,
            spawn_radius=150,
            unlocked_nodes=t0_nodes,
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=14000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=1000.0
        )
        
        # Tier 1: Oscillators (The CPG & Circadian Pacemaker)
        t1_named = self._resolve_nodes([
            "CPG_PACEMAKER", "SCN_CLOCK", 
            "TEMP_HOT_R", "TEMP_COLD_R", "TEMP_HOT_L", "TEMP_COLD_L"
        ])
        t1_hidden = [
            113, 129, 83, 163, 36, 212, 87, 167, 21, 22, 229, 230, 
            105, 153, 126, 142, 109, 157
        ]
        t1_nodes = self._sanitize_nodes(t1_named + t1_hidden, seen_nodes)
        seen_nodes.update(t1_nodes)

        self.tiers[1] = CurriculumTier(
            tier_id=1,
            name="PHASE 1: GAIT OPTIMIZATION",
            score_threshold=1000,
            mutation_multiplier=0.75,
            spawn_radius=300, 
            unlocked_nodes=t1_nodes,
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=18000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=2000.0
        )

        # Tier 2: Spatial Boundaries (Touch + Pain)
        t2_named = self._resolve_nodes(["TOUCH_L", "TOUCH_R", "PAIN_L", "PAIN_R"])
        t2_hidden = [
            7, 10, 24, 25, 27, 29, 78, 190, 247, 250, 232, 233, 235, 237, 3, 243
        ]
        t2_nodes = self._sanitize_nodes(t2_named + t2_hidden, seen_nodes)
        seen_nodes.update(t2_nodes)

        self.tiers[2] = CurriculumTier(
            tier_id=2,
            name="PHASE 2: BUMPER CARS",
            score_threshold=1500,
            mutation_multiplier=0.70,
            spawn_radius=400,
            unlocked_nodes=t2_nodes,
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=20000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=4000.0
        )

        # Tier 3: Metabolic Awareness (Hunger & Satiety)
        t3_named = self._resolve_nodes([
            "HUNGER_HYPOTHALAMUS", "SATED", "STOMACH_CRAMP", "PAIN_INT"
        ])
        t3_hidden = [
            31, 239, 12, 252, 127, 143, 96, 144, 115, 132, 117, 134, 49, 193, 226, 
            18, 99, 100, 101, 89, 169, 147, 148, 149
        ]
        t3_nodes = self._sanitize_nodes(t3_named + t3_hidden, seen_nodes)
        seen_nodes.update(t3_nodes)

        self.tiers[3] = CurriculumTier(
            tier_id=3,
            name="PHASE 3: RESOURCE MANAGEMENT",
            score_threshold=2000,
            mutation_multiplier=0.60,
            spawn_radius=None, 
            unlocked_nodes=t3_nodes,
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=22000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=6000.0
        )
        
        # Tier 4: Dynamic Threats (Bird Smell + Amygdala)
        t4_named = self._resolve_nodes([
            "AMYGDALA_BLA", "AMYGDALA_CEA", "SMELL_BIRD_L_1", "SMELL_BIRD_R_1"
        ])
        t4_hidden = [
            118, 119, 121, 135, 137, 138, 97, 145, 65, 177, 32, 208, 2, 242, 19, 
            227, 214, 38, 86, 198, 60, 204, 123, 125, 139, 141, 111, 159, 73, 
            56, 58, 185, 200, 202
        ]
        t4_nodes = self._sanitize_nodes(t4_named + t4_hidden, seen_nodes)
        seen_nodes.update(t4_nodes)

        self.tiers[4] = CurriculumTier(
            tier_id=4,
            name="PHASE 4: THE PREY",
            score_threshold=3000,
            mutation_multiplier=0.50,
            spawn_radius=600, 
            unlocked_nodes=t4_nodes,
            spawn_predators=True,
            num_birds=10,
            stagnation_patience=24000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=4000.0
        )

        # Tier 5: Proto-Social Ecosystem
        t5_named = self._resolve_nodes(["SMELL_BOTS_L", "SMELL_BOTS_R"])
        t5_hidden = [16, 23, 48, 55]
        t5_nodes = self._sanitize_nodes(t5_named + t5_hidden, seen_nodes)
        seen_nodes.update(t5_nodes)

        self.tiers[5] = CurriculumTier(
            tier_id=5,
            name="PHASE 5: FRIENDS",
            score_threshold=7000,
            mutation_multiplier=0.325,
            spawn_radius=None, 
            unlocked_nodes=t5_nodes,
            spawn_predators=True,
            num_birds=10,
            stagnation_patience=26000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=4000.0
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
