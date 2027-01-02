# models/organism.py
# Single Source of Truth for Organism Blueprint & Dynamic Anatomy.
# Strictly uses Python # comments throughout.
import numpy as np
import math
import json

# =====================================================================
# 42-GENE UNIFIED PHYSIOLOGY GENOME (physio_dna)
# =====================================================================
# All physiological, metabolic, and ontogenetic parameters are packed into
# a 1D float64 array (self.physio_dna) appended to the synaptic weights in DNA.
# Simulation engines index these alleles directly:
#
#   Index | Allele Name              | Description
#   ------|--------------------------|----------------------------------------------------------
#     0   | Hebbian Learning Rate    | Rate of Neo-Hebbian STDP weight updates (dw)
#     1   | Dopamine Decay Tax       | Astrocyte-mediated synaptic pruning tax on unreinforced weights
#     2   | CPG Pacemaker            | Basal period/frequency of central pattern generator oscillations
#     3   | Basal Metabolism         | Baseline metabolic ATP/stomach drain per frame
#     4   | Astrocyte Refill Cost    | Metabolic tax paid to astrocytes for vesicle recycling & GABA synthesis
#     5   | Heal Multiplier          | Somatic health restoration rate during rest and sleep
#     6   | Excitotox Damage         | Damage penalty when intracellular calcium exceeds apoptosis threshold
#     7   | GABA Start Threshold     | Calcium threshold triggering active astrocytic GABA release
#     8   | GABA Action Multiplier   | Inhibitory shunting potency of ambient GABA on post-synaptic current
#     9   | Apoptosis Threshold      | Critical calcium concentration initiating programmed cell death
#    10   | Activation Threshold     | Voltage threshold required for excitatory neuron spike initiation
#    11   | Global Inhibition (GABA) | Baseline lateral feedback inhibition from central interneurons
#    12   | Gasp Fuel Cost           | Minimum vesicle threshold required for emergency gasping locomotion
#    13   | Gasp Action Cost         | Minimum activity threshold required for emergency gasping locomotion
#    14   | Neurogenesis Prob        | Basal probability of adult neurogenesis sprouting during deep sleep
#    15   | Neurogenesis Demand      | Trophic astrocytic demand required to trigger neurogenesis
#    16   | GABA Fear Threshold      | CeA amygdalar sensitivity threshold triggering pan-cortical GABA freeze
#    17   | Hunger Fear Override     | Hypothalamic hunger drive strength required to veto fear paralysis
#    18   | Embryonic Stage Duration | Frame duration of Stage 1 embryonic development (PCDH & Harrowing)
#    19   | Juvenile Stage Duration  | Frame duration of Stage 2 juvenile critical period (NMDA maturation)
#    20   | 2-AG Synthesis Rate      | DAGLα rate-limiting on-demand endocannabinoid synthesis gain
#    21   | MAGL Clearance Rate      | Presynaptic/glial monoacylglycerol lipase 2-AG hydrolysis rate
#    22   | LHb Omission Gain        | Lateral Habenula negative-RPE burst sensitivity to reward omission
#    23   | RMTg GABA Brake          | Disynaptic LHbL->RMTg->VTA dopamine pause & controllability gate strength
#    24   | 5-HT1A Impulse Gain      | Gi/o AIS impulse restraint, passive coping, noise clamp & glial S100B/EAAT2
#    25   | 5-HT2A Sensory/Plast Gain| Gq/11 apical sensory gain, sAHP relief, astrocyte IP3/D-serine & REBUS
#    26   | Serine Shuttle Gain      | Astrocytic PHGDH L-serine synthesis & theta-tuned SNARE D-serine release
#    27   | DAAO / GlyT1 Gate        | Regional peroxisomal DAAO catabolism & perisynaptic GlyT1 glycine clearance
#    28   | Cerebellar Forward Gain  | Purkinje/DCN forward-model reafference cancellation gain (CARD_CB)
#    29   | Climbing Fiber LTD Gate  | IO climbing-fibre PF-PC LTD strength & Aldoc+/EAAT4 glutamate sink
#    30   | LC Phasic Utility Gain   | Aston-Jones/Cohen adaptive LC gain & beta2-AR glycogenolysis sensitivity
#    31   | Alpha2A-GIRK Brake       | Somatodendritic/presynaptic alpha2A-AR Gi/o refractory pause & CaV2 brake
#    32   | OCT3 CORT Sensitivity    | Corticosterone-gated astrocytic OCT3 catecholamine uptake inhibition
#    33   | Cx43 Ser365 Shield       | PKA/Ezrin Ser365 gap-junction shield vs PKC Ser368/Src Tyr247 closure
#    34   | iSTDP Target Rate rho_0  | Vogels/Froemke homeostatic motor target firing rate (central = 0.72*rho_0)
#    35   | Renshaw Feedback Gain    | Ipsilateral locomotor Renshaw recurrent inhibition & 5-HT/NE switch gain
#    36   | Homeostatic tau_i        | Borbely Process S waking buildup time constant (1500..3300f @ 125 f/h; default 2275f = 18.2h)
#    37   | Circadian Amplitude      | Daan 5-harmonic Process C threshold amplitude (0.06..0.16; default 0.12)
#    38   | BTSP & M4 Retrieval Gain | CA1 BTSP plasticity & Hasselmo M4 cholinergic retrieval switch gain
#    39   | SWR & p_struct Gain      | NREM SO-spindle-SWR consolidation & structural spine scaffold rate
#    40   | mPFC-MD GluN2B WM Gain   | Prefrontal-thalamic GluN2B/alpha2A working-memory persistence gain
#    41   | Aversion & CTA Gain      | Opponent BLA/D2/TS aversive readout & delayed PBN-CGRP visceral CTA gain
# =====================================================================

PROFILE_MAP = {
    "CANONICAL_LIF": 0,
    "ANALOG_PHOTORECEPTOR": 1,
    "SAC_DUAL_TRANSMITTER": 2,
    "DG_GRANULE_CELL": 3,
    "HILAR_MOSSY_CELL": 4,
    "CPG_BURST_OSCILLATOR": 5,
    "SC_WFV_LOOMING": 6,
    "SC_PREMOTOR_VECTOR": 7,
    "SC_FIXATION_OPN": 8,
    "LHB_ANTIREWARD_BURST": 9,
    "UBC_GRANULE_BASIS": 10,
    "PURKINJE_DUAL_SPIKE": 11,
    "DCN_VESTIBULAR_COMPARATOR": 12,
    "RENSHAW_INTERNEURON": 13,
    "POS_HEAD_DIRECTION": 14,
    "MEC_GRID_TORUS": 15,
    "CA3_AUTOASSOC": 16,
    "CA1_COMPARATOR": 17,
    "SUBICULUM_READOUT": 18,
    "MPFC_PERSISTENT": 19,
    "MD_THALAMIC_RELAY": 20,
    "STRIATAL_D1_MSN": 21,
    "STRIATAL_D2_MSN": 22,
    "STRIATAL_TS_MSN": 23,
    "BG_PALLIDONIGRAL": 24,
    "INSULA_PBN_CTA": 25,
    "TRIGEMINAL_GRIP_SERVO": 26
}

SUBTYPE_NONE = 0
SUBTYPE_BLA_RSPO2 = 1
SUBTYPE_BLA_PPP1R1B = 2
SUBTYPE_BLA_VIP = 3
SUBTYPE_ITCDM = 4
SUBTYPE_ITCVM = 5
SUBTYPE_SOX14_NO = 6
SUBTYPE_MPFC_PL = 7
SUBTYPE_MPFC_IL = 8
SUBTYPE_SNR_MD = 9
SUBTYPE_SNR_LSC_ORO = 10
SUBTYPE_VP_VGLUT2 = 11
SUBTYPE_STN = 12
SUBTYPE_AIC_GUST = 13
SUBTYPE_ELPBN_CGRP = 14
SUBTYPE_MESV = 15
SUBTYPE_SU5 = 16
SUBTYPE_SUP5_PHOX2B = 17
SUBTYPE_ZIM_TAC1 = 18

# Neurons 0..LEGACY_BASE_NEURONS-1 are the original 4-card brain. Topology RNG draws for this
# block are always performed first so that adding daughtercards above it (e.g. CARD_CB 1024..1087)
# never perturbs Dale's signs / neuron types of existing lineages.
LEGACY_BASE_NEURONS = 1024

class OrganismBlueprint:
    """Base blueprint for an Artificial Life entity."""
    def __init__(self, json_path="species_org_v12.json", seed=None):
        # Support dict, raw JSON string, or file path
        if isinstance(json_path, dict):
            species_data = json_path
        elif isinstance(json_path, str) and json_path.strip().startswith("{"):
            species_data = json.loads(json_path)
        else:
            with open(json_path, 'r') as f:
                species_data = json.load(f)
                
        self.raw_json = species_data
        self.num_domains = len(species_data.get("astrocyte_domains", []))
        self.num_neurons = species_data.get("num_neurons", 64)
        self.synapse_count = self.num_neurons * self.num_neurons
        self.max_stomach = float(species_data.get("max_stomach", 1000.0))        
                
                    

        # 1. Parse Anatomy Dynamically
        anatomy = species_data.get("anatomy", {})
        motors = anatomy.get("motors", {})
        sensory = anatomy.get("sensory", {})
        intero = anatomy.get("interoception", {})

        # Unified anatomy map: maps string labels to integer neuron indices
        self.anatomy_map = {}
        for category in ["sensory", "interoception", "motors"]:
            for name, idx in anatomy.get(category, {}).items():
                if isinstance(idx, (int, np.integer)):
                    self.anatomy_map[name] = int(idx)

        self.motor_nodes = [self.resolve_node_id(v) for v in motors.values() if self.resolve_node_id(v) >= 0]
        # ---> DYNAMIC RETINA EXPANSION <---
        # Epithalamic Lateral Habenula hubs (LHB_LATERAL, LHB_MEDIAL) are integrative subcortical nuclei
        # that receive convergent network afferents rather than peripheral sensory transducers.
        # Inferior Olive climbing-fibre hubs (IO_CLIMBING_*) are likewise integrative comparators
        # (they receive kinematic SPE drive AND nucleo-olivary DCN inhibition), so they are excluded.
        self.sensory_and_cpg_nodes = [
            self.resolve_node_id(v) for k, v in intero.items()
            if self.resolve_node_id(v) >= 0
            and not str(k).upper().startswith(("LHB_", "IPN_", "IO_CLIMBING_", "VESTIB_PROPRIO_"))
        ]
        for name, idx_val in sensory.items():
            idx = self.resolve_node_id(idx_val)
            if idx >= 0:
                if "EYE" in name:
                    # Auto-expand into a full 64-node stereoscopic array
                    self.sensory_and_cpg_nodes.extend(range(idx, idx + 64))
                else:
                    self.sensory_and_cpg_nodes.append(idx)
        # Vestibular / proprioceptive primary afferents (CARD_CB) are true transducers; appended last
        # so the ordering of every pre-existing sensory node is unchanged.
        for k, v in intero.items():
            if str(k).upper().startswith("VESTIB_PROPRIO_") and self.resolve_node_id(v) >= 0:
                self.sensory_and_cpg_nodes.append(self.resolve_node_id(v))

        # Dynamic Reflex Sensors detection (Pain / Touch bypasses the brain)
        detected_reflex = []
        for name, idx_val in sensory.items():
            idx = self.resolve_node_id(idx_val)
            if idx >= 0 and ("PAIN" in name or "TOUCH" in name):
                detected_reflex.append(idx)
        for name, idx_val in intero.items():
            idx = self.resolve_node_id(idx_val)
            if idx >= 0 and "PAIN" in name:
                detected_reflex.append(idx)

        # Allow explicit override from JSON if provided (labels or integer IDs), otherwise preserve detected reflex sensors
        raw_reflex = species_data.get("reflex_sensors", detected_reflex)
        resolved_reflex = []
        for item in raw_reflex:
            node_idx = self.resolve_node_id(item)
            if 0 <= node_idx < self.num_neurons:
                resolved_reflex.append(node_idx)
        self.reflex_sensors = list(dict.fromkeys(resolved_reflex))

        # Clamp all node arrays to valid neuron indices (< self.num_neurons)
        self.sensory_and_cpg_nodes = [n for n in self.sensory_and_cpg_nodes if 0 <= n < self.num_neurons]
        self.motor_nodes = [n for n in self.motor_nodes if 0 <= n < self.num_neurons]
        self.reflex_sensors = [n for n in self.reflex_sensors if 0 <= n < self.num_neurons]

        # Thermal receptors
        hot_nodes = [self.resolve_node_id(idx) for name, idx in sensory.items() if "TEMP_HOT" in name and self.resolve_node_id(idx) >= 0]
        cold_nodes = [self.resolve_node_id(idx) for name, idx in sensory.items() if "TEMP_COLD" in name and self.resolve_node_id(idx) >= 0]
        self.hot_sensor_indices = np.array(hot_nodes if hot_nodes else [-1], dtype=np.int64)
        self.cold_sensor_indices = np.array(cold_nodes if cold_nodes else [-1], dtype=np.int64)

        # Tactile & Whisker Sensors
        tactile_nodes = []
        tactile_angles = []
        tactile_radii = []
        morphology = species_data.get('morphology', {})
        if 'sensors' in morphology:
            for name, props in morphology['sensors'].items():
                if props.get('modality') == 'tactile':
                    node_id = sensory.get(name, -1)
                    if node_id != -1:
                        tactile_nodes.append(node_id)
                        tactile_angles.append(math.radians(props.get('angle_deg', 0.0)))
                        tactile_radii.append(props.get('radius_mult', 1.0))

        self.tactile_sensor_nodes = np.array(tactile_nodes if tactile_nodes else [-1], dtype=np.int64)
        self.tactile_sensor_angles = np.array(tactile_angles if tactile_angles else [0.0], dtype=np.float64)
        self.tactile_sensor_radii = np.array(tactile_radii if tactile_radii else [1.0], dtype=np.float64)

        # Strict Specific Organ Indices (supports both unpaired v10 and paired bilateral v11 hubs)
        self.idx_hunger_hypothalamus = self.resolve_node_id(intero.get("HUNGER_HYPOTHALAMUS", 2))
        self.idx_sated = self.resolve_node_id(intero.get("SATED", 10))
        self.idx_pain_int = self.resolve_node_id(intero.get("PAIN_INT", 14))
        self.idx_stomach_cramp = self.resolve_node_id(intero.get("STOMACH_CRAMP", 18))
        self.idx_amygdala_bla_l = self.resolve_node_id(intero.get("AMYGDALA_BLA_L", -1))
        self.idx_amygdala_bla_r = self.resolve_node_id(intero.get("AMYGDALA_BLA_R", -1))
        self.idx_amygdala_cea_l = self.resolve_node_id(intero.get("AMYGDALA_CEA_L", -1))
        self.idx_amygdala_cea_r = self.resolve_node_id(intero.get("AMYGDALA_CEA_R", -1))
        self.idx_amygdala_bla = self.idx_amygdala_bla_l if self.idx_amygdala_bla_l >= 0 else self.resolve_node_id(intero.get("AMYGDALA_BLA", 4))
        self.idx_amygdala_cea = self.idx_amygdala_cea_l if self.idx_amygdala_cea_l >= 0 else self.resolve_node_id(intero.get("AMYGDALA_CEA", 5))
        self.idx_cpg_pacemaker = self.resolve_node_id(intero.get("CPG_PACEMAKER", 42))
        self.idx_scn = self.resolve_node_id(intero.get("SCN_CLOCK", 43))
        self.idx_lhb_lateral_l = self.resolve_node_id(intero.get("LHB_LATERAL_L", -1))
        self.idx_lhb_lateral_r = self.resolve_node_id(intero.get("LHB_LATERAL_R", -1))
        self.idx_lhb_medial_l = self.resolve_node_id(intero.get("LHB_MEDIAL_L", -1))
        self.idx_lhb_medial_r = self.resolve_node_id(intero.get("LHB_MEDIAL_R", -1))
        self.idx_lhb_lateral = self.idx_lhb_lateral_l if self.idx_lhb_lateral_l >= 0 else self.resolve_node_id(intero.get("LHB_LATERAL", -1))
        self.idx_lhb_medial = self.idx_lhb_medial_l if self.idx_lhb_medial_l >= 0 else self.resolve_node_id(intero.get("LHB_MEDIAL", -1))
        self.idx_ipn_midline = self.resolve_node_id(intero.get("IPN_MIDLINE", -1))
        # Cerebellar forward-model hubs (CARD_CB); -1 on blueprints without a cerebellum
        self.idx_io_climbing_l = self.resolve_node_id(intero.get("IO_CLIMBING_L", -1))
        self.idx_io_climbing_r = self.resolve_node_id(intero.get("IO_CLIMBING_R", -1))
        self.idx_vestib_proprio_l = self.resolve_node_id(intero.get("VESTIB_PROPRIO_L", -1))
        self.idx_vestib_proprio_r = self.resolve_node_id(intero.get("VESTIB_PROPRIO_R", -1))
        # Hypothalamic Oxytocin Hub (PVN/SON)
        self.idx_oxytocin_pvn = self.resolve_node_id(intero.get("OXYTOCIN_PVN", 822 if self.num_neurons > 822 else -1))
        for _attr in ("idx_io_climbing_l", "idx_io_climbing_r", "idx_vestib_proprio_l", "idx_vestib_proprio_r", "idx_oxytocin_pvn"):
            if not (0 <= getattr(self, _attr) < self.num_neurons):
                setattr(self, _attr, -1)

        # Central integrative limbic & neuroendocrine hubs (kept in sensory_and_cpg_nodes
        # above solely to preserve bit-identical topology_rng draws on existing checkpoints,
        # but permitted convergent afferent inputs inside _generate_blood_brain_barrier).
        self.integrative_hub_nodes = sorted({
            n for n in (
                self.idx_amygdala_bla, self.idx_amygdala_bla_r,
                self.idx_amygdala_cea, self.idx_amygdala_cea_r,
                self.idx_oxytocin_pvn,
            )
            if 0 <= n < self.num_neurons
        })

        self.idx_eye_l = self.resolve_node_id(sensory.get("EYE_L", 25))
        self.idx_eye_r = self.resolve_node_id(sensory.get("EYE_R", 33))
        self.idx_pain_l = self.resolve_node_id(sensory.get("PAIN_L", 9))
        self.idx_pain_r = self.resolve_node_id(sensory.get("PAIN_R", 49))
        self.idx_touch_l = self.resolve_node_id(sensory.get("TOUCH_L", 1))
        self.idx_touch_r = self.resolve_node_id(sensory.get("TOUCH_R", 57))
        self.idx_smell_food_l_1 = self.resolve_node_id(sensory.get("SMELL_FOOD_L_1", 0))
        self.idx_smell_food_r_1 = self.resolve_node_id(sensory.get("SMELL_FOOD_R_1", 48))
        self.idx_smell_food_l_2 = self.resolve_node_id(sensory.get("SMELL_FOOD_L_2", 1))
        self.idx_smell_food_r_2 = self.resolve_node_id(sensory.get("SMELL_FOOD_R_2", 56))
        self.idx_smell_bird_l_1 = self.resolve_node_id(sensory.get("SMELL_BIRD_L_1", 16))
        self.idx_smell_bird_r_1 = self.resolve_node_id(sensory.get("SMELL_BIRD_R_1", 32))
        self.idx_smell_bird_r_2 = self.resolve_node_id(sensory.get("SMELL_BIRD_R_2", 40))
        self.idx_smell_bots_l = self.resolve_node_id(sensory.get("SMELL_BOTS_L", -1))
        self.idx_smell_bots_r = self.resolve_node_id(sensory.get("SMELL_BOTS_R", -1))
        for _attr in ("idx_smell_bots_l", "idx_smell_bots_r"):
            if not (0 <= getattr(self, _attr) < self.num_neurons):
                setattr(self, _attr, -1)

        # Dual Muscle outputs
        self.idx_out_l_1 = self.resolve_node_id(motors.get("OUT_L_1", 23))
        self.idx_out_l_2 = self.resolve_node_id(motors.get("OUT_L_2", 31))
        self.idx_out_r_1 = self.resolve_node_id(motors.get("OUT_R_1", 39))
        self.idx_out_r_2 = self.resolve_node_id(motors.get("OUT_R_2", 47))

        # 2. Parse Morphological Actuators (Thrust, Vector Placements, Forces & Mouth Jaw)
        actuators_cfg = morphology.get("actuators", {})
        self.actuator_nodes = []
        self.actuator_angles = []
        self.actuator_forces = []
        self.actuator_segments = []
        self.actuator_types = []  # 0 = Thruster, 1 = Bite / Mouth Jaw
        self.idx_bite = -1
        self.bite_motor_idx = -1
        self.bite_force = 1.0

        motor_groupings = species_data.get("motor_groupings", {})
        raw_motor_l = motor_groupings.get("LEFT", [])
        raw_motor_r = motor_groupings.get("RIGHT", [])
        resolved_l = [self.resolve_node_id(m) for m in raw_motor_l if self.resolve_node_id(m) >= 0]
        resolved_r = [self.resolve_node_id(m) for m in raw_motor_r if self.resolve_node_id(m) >= 0]
        self.motor_l = np.array(resolved_l, dtype=np.int32)
        self.motor_r = np.array(resolved_r, dtype=np.int32)

        # Check explicit actuator configs in morphology
        if actuators_cfg:
            for act_name, cfg in actuators_cfg.items():
                if act_name in motors:
                    node_id = motors[act_name]
                    raw_ang = cfg.get("force_vector_deg", cfg.get("angle_deg", cfg.get("angle", cfg.get("force_vector", 0.0))))
                    ang = math.radians(float(raw_ang))

                    t_str = str(cfg.get("type", "thruster")).lower()
                    is_bite = ("bite" in t_str) or ("bite" in act_name.lower()) or ("mouth" in t_str)
                    act_type = 1 if is_bite else 0

                    default_frc = 1.0 if is_bite else 1.5
                    raw_frc = cfg.get("max_torque", cfg.get("torque", cfg.get("force", cfg.get("degree_of_force", cfg.get("force_mult", default_frc)))))
                    frc = float(raw_frc)

                    seg = int(cfg.get("body_segment", cfg.get("segment", 0)))

                    if is_bite:
                        self.idx_bite = node_id
                        self.bite_force = frc

                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(ang)
                    self.actuator_forces.append(frc)
                    self.actuator_segments.append(seg)
                    self.actuator_types.append(act_type)

        # Fallback for minimal synthetic test dicts without morphology.actuators
        if not self.actuator_nodes:
            for m_name, node_id in motors.items():
                if "BITE" in m_name.upper() or "MOUTH" in m_name.upper():
                    self.idx_bite = node_id
                    self.bite_force = 1.0
                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(0.0)
                    self.actuator_forces.append(1.0)
                    self.actuator_segments.append(0)
                    self.actuator_types.append(1)
                elif node_id in self.motor_l:
                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(math.radians(-145.0))
                    self.actuator_forces.append(1.5)
                    self.actuator_segments.append(0)
                    self.actuator_types.append(0)
                elif node_id in self.motor_r:
                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(math.radians(145.0))
                    self.actuator_forces.append(1.5)
                    self.actuator_segments.append(0)
                    self.actuator_types.append(0)

        # Identify bite position inside motor_nodes array
        if self.idx_bite != -1 and self.idx_bite in self.motor_nodes:
            self.bite_motor_idx = self.motor_nodes.index(self.idx_bite)

        # If motor_l / motor_r were empty, derive them from actuator angles
        if len(self.motor_l) == 0 or len(self.motor_r) == 0:
            derived_l = []
            derived_r = []
            for n_id, a_rad, a_typ in zip(self.actuator_nodes, self.actuator_angles, self.actuator_types):
                if a_typ == 0:  # Thruster
                    if a_rad < 0:
                        derived_l.append(n_id)
                    elif a_rad > 0:
                        derived_r.append(n_id)
            self.motor_l = np.array(derived_l, dtype=np.int32)
            self.motor_r = np.array(derived_r, dtype=np.int32)

        self.actuator_nodes = np.array(self.actuator_nodes, dtype=np.int32)
        self.actuator_angles = np.array(self.actuator_angles, dtype=np.float64)
        self.actuator_forces = np.array(self.actuator_forces, dtype=np.float64)
        self.actuator_segments = np.array(self.actuator_segments, dtype=np.int32)
        self.actuator_types = np.array(self.actuator_types, dtype=np.int32)

        # 3. Load Astrocytes & Flatten for Numba
        raw_domains = species_data.get("astrocyte_domains", {})

        if isinstance(raw_domains, dict):
            resolved_named = {}
            for dom_name, nodes in raw_domains.items():
                res_nodes = []
                for n in nodes:
                    n_idx = self.resolve_node_id(n)
                    if 0 <= n_idx < self.num_neurons:
                        res_nodes.append(n_idx)
                resolved_named[dom_name] = res_nodes
            self.named_domains = resolved_named
            self.domain_labels = list(resolved_named.keys())
            self.astrocyte_domains = list(resolved_named.values())
            self.domain_name_to_idx = {name: i for i, name in enumerate(self.domain_labels)}
        else:
            # Backward compatibility for legacy list-of-lists
            self.named_domains = {f"DOMAIN_{i}": [self.resolve_node_id(n) for n in raw_domains[i] if self.resolve_node_id(n) >= 0] for i in range(len(raw_domains))}
            self.domain_labels = [f"DOMAIN_{i}" for i in range(len(raw_domains))]
            self.astrocyte_domains = list(self.named_domains.values())
            self.domain_name_to_idx = {f"DOMAIN_{i}": i for i in range(len(raw_domains))}

        self.num_domains = len(self.astrocyte_domains)

        self.biophysics_profiles = species_data.get("biophysics_profiles", {})
        self.node_biophysics_type = np.zeros(self.num_neurons, dtype=np.int32)

        for domain_name, nodes in self.named_domains.items():
            profile_str = self.biophysics_profiles.get(domain_name, "CANONICAL_LIF")
            type_id = PROFILE_MAP.get(profile_str, 0)
            for n in nodes:
                if n < self.num_neurons:
                    self.node_biophysics_type[n] = type_id

        # Assign Lateral Habenula epithalamic burst profile (Type 9: LHB_ANTIREWARD_BURST)
        id_lhb = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
        for n_lhb in (
            self.idx_lhb_lateral, self.idx_lhb_medial,
            self.idx_lhb_lateral_l, self.idx_lhb_lateral_r,
            self.idx_lhb_medial_l, self.idx_lhb_medial_r,
        ):
            if 0 <= n_lhb < self.num_neurons:
                self.node_biophysics_type[n_lhb] = id_lhb

        # Inferior Olive climbing-fibre hubs and vestibular/proprioceptive afferents on CARD_CB
        # are canonical LIF nodes driven directly by the kinematic forward-model comparator.
        for n_cb_hub in (self.idx_io_climbing_l, self.idx_io_climbing_r,
                         self.idx_vestib_proprio_l, self.idx_vestib_proprio_r):
            if 0 <= n_cb_hub < self.num_neurons:
                self.node_biophysics_type[n_cb_hub] = 0

        # Superior Colliculus Mediolateral Partition:
        # - Medial Colliculus (mSC): Upper visual field (rows 0..3) looming threat / defense
        # - Lateral Colliculus (lSC): Lower visual field (rows 4..7) Pitx2+ appetitive prey capture
        self.msc_nodes = []
        self.lsc_nodes = []
        for dom_name in ("SSC_L", "SSC_R"):
            nodes = self.named_domains.get(dom_name, [])
            if len(nodes) >= 64:
                self.msc_nodes.extend(nodes[:32])   # Medial: rows 0..3 (looming defense)
                self.lsc_nodes.extend(nodes[32:])  # Lateral: rows 4..7 (Pitx2+ prey capture)
            elif len(nodes) > 0:
                half = len(nodes) // 2
                self.msc_nodes.extend(nodes[:half])
                self.lsc_nodes.extend(nodes[half:])

        self.msc_premotor_nodes = []
        self.lsc_premotor_nodes = []
        for dom_name in ("GEN3_L", "GEN3_R"):
            nodes = self.named_domains.get(dom_name, [])
            if len(nodes) > 0:
                half = len(nodes) // 2
                self.msc_premotor_nodes.extend(nodes[:half])  # Medial premotor: uncrossed flight
                self.lsc_premotor_nodes.extend(nodes[half:]) # Lateral premotor: Pitx2+ crossed orienting
                    


        # Contiguous C-buffers for Numba remain completely unchanged
        flat_list = []
        offsets = [0]
        for domain in self.astrocyte_domains:
            flat_list.extend(domain)
            offsets.append(len(flat_list))

        self.flat_domains = np.array(flat_list, dtype=np.int32)
        self.domain_offsets = np.array(offsets, dtype=np.int32)

        # Motor domain mask
        self.motor_domain_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        motor_set = set(self.motor_nodes)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            for node in d_nodes:
                if node in motor_set:
                    self.motor_domain_mask[d] = True
                    break

        # Spinal cord & CPG domain mask (SPINAL_REFLEX_* + PULSE / CPG_BURST_OSCILLATOR)
        # Identifies non-cortical ventral-horn / spinal reflex microcircuits for calibrated
        # 30% spinal CB1R DSI, astroglial A1R DSE, and spinal 5-HT2A/KCC2 protection.
        self.spinal_domain_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        id_cpg_mask = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            d_label = (self.domain_labels[d] if d < len(self.domain_labels) else "").upper()
            if (
                "SPINAL_REFLEX" in d_label
                or d_label == "PULSE"
                or any(self.node_biophysics_type[n] == id_cpg_mask for n in d_nodes)
            ):
                self.spinal_domain_mask[d] = True

        # 4. Wiring Economy & Distance Buffer (Slot-Routed 2.5D Topology)
        self.bilateral_mirror = bool(species_data.get("bilateral_mirror", False))
        self.hemispheric_split_rules = bool(species_data.get("hemispheric_split_rules", False))
        self.spinal_inhibition_architecture = bool(species_data.get("spinal_inhibition_architecture", False))
        self.tau_callosum = int(species_data.get("tau_callosum", 2 if self.hemispheric_split_rules else 0))
        self.tau_callosum_fast = int(species_data.get("tau_callosum_fast", 1 if self.hemispheric_split_rules else 0))

        self.neuron_type = np.zeros(self.num_neurons, dtype=np.int32)
        topo_2_5d = species_data.get("topology_2_5d", {})
        self.r_max = float(species_data.get("r_max", topo_2_5d.get("motherboard", {}).get("r_max", 3.2)))

        if seed is not None:
            self.topology_seed = int(seed)
        else:
            self.topology_seed = int(species_data.get("topology_seed", 42))
        self.seed = self.topology_seed
        topology_rng = np.random.RandomState(self.topology_seed)

        special_nodes = set(self.sensory_and_cpg_nodes + self.motor_nodes)
        # Cerebellar card nodes (CARD_CB: UBC/GrC, Purkinje, DCN/VO, IO) are all projection-class neurons.
        # Non-cerebellar daughtercard extensions above 1024 (e.g., ventral CARD_MIDLINE 1088..1167) draw
        # standard 15% White Matter / 85% Grey Matter from topology_rng after legacy_base_neurons.
        cb_card_cfg = topo_2_5d.get("daughterboards", {}).get("CARD_CB", {})
        cb_node_set = set()
        for d_cb in cb_card_cfg.get("domains", {}).keys():
            cb_node_set.update(self.named_domains.get(d_cb, []))
        self._cb_node_set = cb_node_set

        self.legacy_base_neurons = min(self.num_neurons, LEGACY_BASE_NEURONS)
        for i in range(self.legacy_base_neurons):
            if i in special_nodes or topology_rng.rand() < 0.15:
                self.neuron_type[i] = 1
            else:
                self.neuron_type[i] = 0
        for i in range(self.legacy_base_neurons, self.num_neurons):
            if i in cb_node_set:
                self.neuron_type[i] = 1
            elif i in special_nodes or topology_rng.rand() < 0.15:
                self.neuron_type[i] = 1
            else:
                self.neuron_type[i] = 0
        # Superficial Superior Colliculus wide-field vertical (SC_WFV_LOOMING) output cells are
        # long-range tectal projection neurons (tectobulbar/tectopontine tract -> GEN3 & AMYGDALA),
        # applied post-RNG so legacy topology_rng draws across nodes 0..1023 remain 100% bit-identical.
        id_sc_wfv_proj = PROFILE_MAP.get("SC_WFV_LOOMING", 6)
        for i in range(self.num_neurons):
            if self.node_biophysics_type[i] == id_sc_wfv_proj:
                self.neuron_type[i] = 1
        # Splenial Vertical-Meridian Callosal Fibers (Rule 3): When hemispheric_split_rules is enabled,
        # ensure every elevation row (py=0..7) on the innermost binocular meridian column (px=7 L / px=0 R)
        # of VISUAL_CORTEX has a myelinated splenial callosal projection neuron (applied post-RNG).
        if self.hemispheric_split_rules:
            for dom_name, col_idx in (("VISUAL_CORTEX_L", 7), ("VISUAL_CORTEX_R", 0)):
                v_nodes = self.named_domains.get(dom_name, [])
                if len(v_nodes) == 64:
                    for k, n in enumerate(v_nodes):
                        if (k % 8) == col_idx:
                            self.neuron_type[n] = 1

        self.distance_buffer = self._build_distance_buffer(species_data)

        # 5. Genomic Bounds
        self._build_genome_bounds()
        self.dna_length = self.synapse_count + len(self.physio_start)

        # Physiological Constants
        self.max_vesicle_pool = 1.0
        self.vesicle_depletion_rate = 0.15
        self.vesicle_recovery_rate = 0.5
        self.max_astrocyte_gaba = 10.0
        self.gaba_recovery_rate = 0.10
        self.gaba_atp_tax = 0.10
        self.calcium_spike = 0.8
        self.calcium_decay = 0.85
        self.trace_decay = 0.90
        self.decay_rate = 0.0003

        self.smell_falloff = 50.0
        self.eat_distance = 15.0
        self.bird_kill_distance = 20.0
        self.bird_awareness = 150.0

        self.coma_threshold = 100
        self.seizure_threshold = 1.5
        self.toxic_threshold = 10.0
        self.sleep_threshold = 50.0

        # Build Masks
        self.protected_nodes_mask = np.zeros(self.num_neurons, dtype=np.bool_)
        # Iterate through sensory, interoception, motor, etc.
        for category, mappings in species_data.get("anatomy", {}).items():
            for node_name, node_val in mappings.items():
                node_idx = self.resolve_node_id(node_val)
                if 0 <= node_idx < self.num_neurons:
                    if "EYE" in node_name:
                        # Protect the entire array from Apoptosis
                        self.protected_nodes_mask[node_idx : node_idx + 64] = True
                    else:
                        self.protected_nodes_mask[node_idx] = True

        # Support explicit protected_nodes list from JSON (labels or integer IDs)
        for p in species_data.get("protected_nodes", []):
            p_idx = self.resolve_node_id(p)
            if 0 <= p_idx < self.num_neurons:
                self.protected_nodes_mask[p_idx] = True

        self.neuro_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        for d in species_data.get("neurogenesis_domains", []):
            d_idx = self.resolve_domain_idx(d)
            if 0 <= d_idx < len(self.neuro_domains_mask):
                self.neuro_domains_mask[d_idx] = True

        # 6. Cognitive & Limbic Fear Gating Domains Mask:
        # Targets the cognitive & hippocampal core (Hippocampus + associative interneurons)
        # while strictly protecting motor actuators, spinal reflexes, and retinal sensory cells.
        self.fear_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        id_photo = PROFILE_MAP.get("ANALOG_PHOTORECEPTOR", 1)
        id_sac = PROFILE_MAP.get("SAC_DUAL_TRANSMITTER", 2)
        id_cpg = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)
        id_sc_pm = PROFILE_MAP.get("SC_PREMOTOR_VECTOR", 7)
        id_sc_opn = PROFILE_MAP.get("SC_FIXATION_OPN", 8)

        cog_bounds = species_data.get("microservice_partitions", {}).get("COGNITIVE_CORE", {}).get("nodes", None)
        if cog_bounds is not None and len(cog_bounds) >= 2:
            low_b = cog_bounds[0]
            high_b = cog_bounds[1]
            if isinstance(low_b, str):
                if low_b in self.anatomy_map:
                    low_b = self.anatomy_map[low_b]
                elif low_b in self.named_domains and len(self.named_domains[low_b]) > 0:
                    low_b = min(self.named_domains[low_b])
                elif low_b.isdigit():
                    low_b = int(low_b)
            if isinstance(high_b, str):
                if high_b in self.anatomy_map:
                    high_b = self.anatomy_map[high_b]
                elif high_b in self.named_domains and len(self.named_domains[high_b]) > 0:
                    high_b = max(self.named_domains[high_b])
                elif high_b.isdigit():
                    high_b = int(high_b)
            try:
                cog_bounds = (int(low_b), int(high_b))
            except (ValueError, TypeError):
                cog_bounds = None

        sensory_set = set([self.resolve_node_id(v) for v in species_data.get("anatomy", {}).get("sensory", {}).values()])
        reflex_set = set(self.reflex_sensors)
        motor_set = set(self.motor_nodes)

        for d, d_nodes in enumerate(self.astrocyte_domains):
            # Exclude motor, CPG, and reflex domains
            if self.motor_domain_mask[d]:
                continue
            if any(self.node_biophysics_type[n] == id_cpg for n in d_nodes):
                continue
            if any(n in motor_set or n in reflex_set for n in d_nodes):
                continue
            # Exclude retinal / visual / collicular premotor & fixation OPN domains
            if any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv, id_sc_pm, id_sc_opn) for n in d_nodes):
                continue
            # Exclude pure peripheral sensory receptor domains
            if any(n in sensory_set for n in d_nodes):
                continue
            # Exclude dedicated Amygdala, Habenula, Visual Cortex, Cerebellar, and v12 Hippocampal/PFC/BG/LS/Insula/Trigeminal domains
            # from CeA global fear GABA wipe (Zone 2 freezing clamps motor output strictly downstream via LPGi & Motor-STN -> SNr_LSC_ORO)
            d_label = self.domain_labels[d] if d < len(self.domain_labels) else ""
            d_up = d_label.upper()
            if any(tag in d_up for tag in (
                "AMYGDALA", "HABENULA", "VISUAL", "CB_",
                "CORE1", "CORE2", "CORE3", "POS_HD", "MEC_GRID", "CA3", "CA1", "SUBICULUM",
                "MPFC", "MD_THALAMUS", "LATERAL_SEPTUM", "STRIATUM", "BG_GATING",
                "INSULA_PBN", "TRIGEMINAL_GRIP",
            )):
                continue
            # If microservice partitions exist, must belong to cognitive core (when defined)
            if cog_bounds is not None:
                if not any(cog_bounds[0] <= n <= cog_bounds[1] for n in d_nodes):
                    continue
            self.fear_domains_mask[d] = True

        # Fallback to neuro_domains_mask if no domains matched (legacy blueprints)
        if not np.any(self.fear_domains_mask):
            self.fear_domains_mask = self.neuro_domains_mask.copy()

        # 6b. Dentate Gyrus (DG), Juvenile abGC Cohort, and Visual Processing Domain Masks
        id_dg = PROFILE_MAP.get("DG_GRANULE_CELL", 3)
        self.dg_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        dg_domain_indices = []
        for d, d_nodes in enumerate(self.astrocyte_domains):
            if any(self.node_biophysics_type[n] == id_dg for n in d_nodes):
                self.dg_domains_mask[d] = True
                dg_domain_indices.append(d)

        self.abgc_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        raw_abgc = species_data.get("abgc_domains", None)
        if raw_abgc is not None:
            for d_item in raw_abgc:
                d_idx = self.resolve_domain_idx(d_item)
                if 0 <= d_idx < len(self.abgc_domains_mask):
                    self.abgc_domains_mask[d_idx] = True
        elif any(k.startswith("CORE2") for k in self.domain_name_to_idx):
            for k_c2, idx_c2 in self.domain_name_to_idx.items():
                if k_c2 == "CORE2" or k_c2.startswith("CORE2_"):
                    self.abgc_domains_mask[idx_c2] = True
        elif len(dg_domain_indices) >= 2:
            # First DG domain is mature cohort (CORE1); subsequent DG domains are juvenile abGC cohorts (CORE2+)
            for d_idx in dg_domain_indices[1:]:
                self.abgc_domains_mask[d_idx] = True

        # Physical chemosensory domain mask for anatomically localized visceral CTA flavor_tag (cog_state[5])
        # Strictly OLFACTORY_* and INSULA_PBN_* (never TEMP, TOUCH, PAIN, SCN, CPG, or VISUAL).
        id_ic_cta = PROFILE_MAP.get("INSULA_PBN_CTA", 25)
        self.chemosensory_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            d_label = self.domain_labels[d] if d < len(self.domain_labels) else ""
            d_up = d_label.upper()
            if d_up.startswith("OLFACTORY") or d_up.startswith("INSULA_PBN"):
                self.chemosensory_domains_mask[d] = True
            elif any(self.node_biophysics_type[n] == id_ic_cta for n in d_nodes):
                self.chemosensory_domains_mask[d] = True

        self.visual_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        vis_bounds = species_data.get("microservice_partitions", {}).get("VISUAL_CORTEX", {}).get("nodes", None)
        if vis_bounds is not None and len(vis_bounds) >= 2:
            low_v, high_v = vis_bounds[0], vis_bounds[1]
            if isinstance(low_v, str):
                if low_v in self.anatomy_map:
                    low_v = self.anatomy_map[low_v]
                elif low_v in self.named_domains and len(self.named_domains[low_v]) > 0:
                    low_v = min(self.named_domains[low_v])
                elif low_v.isdigit():
                    low_v = int(low_v)
            if isinstance(high_v, str):
                if high_v in self.anatomy_map:
                    high_v = self.anatomy_map[high_v]
                elif high_v in self.named_domains and len(self.named_domains[high_v]) > 0:
                    high_v = max(self.named_domains[high_v])
                elif high_v.isdigit():
                    high_v = int(high_v)
            try:
                vis_bounds = (int(low_v), int(high_v))
            except (ValueError, TypeError):
                vis_bounds = None

        for d, d_nodes in enumerate(self.astrocyte_domains):
            if len(d_nodes) == 0:
                continue
            d_label = (self.domain_labels[d] if d < len(self.domain_labels) else "").upper()
            in_vis_part = (vis_bounds is not None and all(vis_bounds[0] <= n <= vis_bounds[1] for n in d_nodes))
            has_vis_type = any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in d_nodes)
            has_vis_name = any(tag in d_label for tag in ("RETINA", "SAC", "VISUAL", "SSC"))
            has_eye_node = (self.idx_eye_l in d_nodes) or (self.idx_eye_r in d_nodes)
            if in_vis_part or has_vis_type or has_vis_name or has_eye_node:
                self.visual_domains_mask[d] = True

        # 6c. Cerebellar (CARD_CB) domain masks: any domain containing UBC/GrC, Purkinje or DCN cells,
        # and the Aldoc+/Zebrin II+ (high EAAT4, LTD-resistant) Purkinje zone.
        id_ubc = PROFILE_MAP.get("UBC_GRANULE_BASIS", 10)
        id_pc = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        id_dcn = PROFILE_MAP.get("DCN_VESTIBULAR_COMPARATOR", 12)
        self.cerebellar_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        self.aldoc_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            if any(self.node_biophysics_type[n] in (id_ubc, id_pc, id_dcn) for n in d_nodes):
                self.cerebellar_domains_mask[d] = True
                d_label = (self.domain_labels[d] if d < len(self.domain_labels) else "").upper()
                if "ALDOC" in d_label or "ZEBRIN" in d_label:
                    self.aldoc_domains_mask[d] = True
        self.has_cerebellum = bool(np.any(self.cerebellar_domains_mask))

        # Heterochronous critical-period mask: post-hatching experience-dependent domains
        # (amygdala, cerebellar card, habenula, IPN) defer synaptic pruning until Stage 2 (p_emb + p_juv).
        self.deferred_harrowing_mask = np.zeros(self.num_neurons, dtype=np.bool_)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            d_label = (self.domain_labels[d] if d < len(self.domain_labels) else "").upper()
            if (d < len(self.cerebellar_domains_mask) and self.cerebellar_domains_mask[d]) or \
               d_label.startswith(("AMYGDALA", "CB_", "HABENULA", "IPN")):
                for n_def in d_nodes:
                    if 0 <= n_def < self.num_neurons:
                        self.deferred_harrowing_mask[n_def] = True
        for dom_k, dom_nodes in self.named_domains.items():
            if str(dom_k).upper().startswith(("AMYGDALA", "CB_", "HABENULA", "IPN")):
                for n_def in dom_nodes:
                    if 0 <= n_def < self.num_neurons:
                        self.deferred_harrowing_mask[n_def] = True

        # Dynamic Dale's Principle
        self.node_signs = np.ones(self.num_neurons, dtype=np.float64)
        for i in range(self.legacy_base_neurons):
            if self.neuron_type[i] == 0 and topology_rng.rand() < 0.30:
                self.node_signs[i] = -1.0
        # Cerebellar cellular identity: Purkinje cells are obligatorily GABAergic (-1);
        # UBC/GrC, DCN/VO, IO and vestibular afferents are glutamatergic (+1).
        # Non-cerebellar extensions above 1024 (e.g. ventral CARD_MIDLINE) draw standard 30% GABAergic GM.
        id_purkinje = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        id_lhb_prof = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
        for i in range(self.legacy_base_neurons, self.num_neurons):
            if i in self._cb_node_set:
                self.node_signs[i] = -1.0 if self.node_biophysics_type[i] == id_purkinje else 1.0
            elif self.neuron_type[i] == 0 and topology_rng.rand() < 0.30:
                self.node_signs[i] = -1.0
            else:
                self.node_signs[i] = 1.0

        # Lateral Habenula lacks local GABAergic interneurons: all LHB_ANTIREWARD_BURST cells are VGLUT2+ (+1.0)
        for i in range(self.num_neurons):
            if self.node_biophysics_type[i] == id_lhb_prof:
                self.node_signs[i] = 1.0

        # Epithalamic Lateral Habenula hubs (unpaired v10 or paired bilateral v11) & IPN are long-range VGLUT2+
        # glutamatergic projection neurons (fasciculus retroflexus / stria medullaris)
        for n_lhb in (
            self.idx_lhb_lateral, self.idx_lhb_medial,
            self.idx_lhb_lateral_l, self.idx_lhb_lateral_r,
            self.idx_lhb_medial_l, self.idx_lhb_medial_r,
            self.idx_ipn_midline,
        ):
            if 0 <= n_lhb < self.num_neurons:
                self.neuron_type[n_lhb] = 1
                self.node_signs[n_lhb] = 1.0

        # Ventral-Horn Perisomatic Stoichiometry, Renshaw Cells, Lamina VIII CINs & Reticulospinal
        # Inhibitory Tracts (gated by spinal_inhibition_architecture so v10 remains 100% bit-identical).
        # Applied post-RNG and BEFORE _apply_bilateral_mirroring so L <-> R remain 100% ambidextrous.
        if self.spinal_inhibition_architecture:
            id_renshaw = PROFILE_MAP.get("RENSHAW_INTERNEURON", 13)
            dist_2d = self.distance_buffer.reshape((self.num_neurons, self.num_neurons))

            # 1) OUT_L (mirrored to OUT_R): 70% local perisomatic inhibition (7/10 within r_max),
            #    with 2 dedicated ipsilateral Renshaw interneurons in the immediate ring (d <= 1.5)
            #    and 2 perisomatic F-type V1/GlyT2 inhibitors; 50% on medial border toward OUT_M.
            out_l_hidden = sorted(n for n in self.named_domains.get("OUT_L", []) if n not in special_nodes)
            if out_l_hidden and len(self.motor_l) > 0:
                imm_ring, sec_ring, med_border = [], [], []
                for n in out_l_hidden:
                    d_m = min(float(dist_2d[n, m]) for m in self.motor_l)
                    if d_m <= 1.5:
                        imm_ring.append(n)
                    elif d_m <= self.r_max:
                        sec_ring.append(n)
                    else:
                        med_border.append(n)
                # Immediate ring (d <= 1.5): 100% inhibitory local; slots 0 and 2 -> Renshaw cells
                for k_imm, n in enumerate(imm_ring):
                    self.node_signs[n] = -1.0
                    self.neuron_type[n] = 0
                    if k_imm in (0, 2):
                        self.node_biophysics_type[n] = id_renshaw
                # Secondary local ring (1.5 < d <= r_max): 50% inhibitory / 50% local excitatory V2a
                for k_sec, n in enumerate(sec_ring):
                    self.neuron_type[n] = 0
                    self.node_signs[n] = -1.0 if (k_sec % 2 == 0) else 1.0
                # Medial border (d > r_max, bridging toward OUT_M): 50/50
                for k_med, n in enumerate(med_border):
                    self.neuron_type[n] = 0
                    self.node_signs[n] = -1.0 if (k_med % 2 == 0) else 1.0

            # 2) OUT_M (masticatory jaw pool around OUT_BITE): ~56% local inhibitory, NO Renshaw cells
            out_m_hidden = sorted(n for n in self.named_domains.get("OUT_M", []) if n not in special_nodes)
            if out_m_hidden and 0 <= self.idx_bite < self.num_neurons:
                out_m_by_dist = sorted(out_m_hidden, key=lambda n: (float(dist_2d[n, self.idx_bite]), n))
                n_inh_m = max(1, int(round(len(out_m_by_dist) * 0.56)))
                for k_m, n in enumerate(out_m_by_dist):
                    self.neuron_type[n] = 0
                    self.node_signs[n] = -1.0 if k_m < n_inh_m else 1.0

            # 3) SPINAL_REFLEX_L (mirrored to SPINAL_REFLEX_R):
            #    - Lateral ipsilateral zone (x <= 4.0): 50% IaIN/V1/V2b inhibitory, 50% V2a excitatory (local GM)
            #    - Medial Lamina VIII Commissural Interneurons (x > 4.0): promoted to projection WM (neuron_type=1)
            #      with 66.7% inhibitory (V0d/dI6) and 33.3% excitatory (V0v/V3) matching 63-65% anatomical census.
            sr_l_hidden = sorted(n for n in self.named_domains.get("SPINAL_REFLEX_L", []) if n not in special_nodes)
            if sr_l_hidden:
                lat_sr = [n for n in sr_l_hidden if float(self.node_coords_3d[n, 0]) <= 4.0]
                med_cin = [n for n in sr_l_hidden if float(self.node_coords_3d[n, 0]) > 4.0]
                for k_lat, n in enumerate(lat_sr):
                    self.neuron_type[n] = 0
                    self.node_signs[n] = -1.0 if (k_lat % 2 == 0) else 1.0
                for k_cin, n in enumerate(med_cin):
                    self.neuron_type[n] = 1
                    self.node_signs[n] = -1.0 if (k_cin % 3 != 1) else 1.0

            # 4) Descending Medullary Reticulospinal Tracts (GEN3_L mirrored to GEN3_R; PULSE):
            #    Promote ~25% of premotor/CPG white-matter projection axons to inhibitory (GiA/LPGi/GiV census: 25 +/- 2%).
            gen3_l_nodes = [n for n in self.named_domains.get("GEN3_L", []) if n not in special_nodes]
            if len(gen3_l_nodes) >= 4:
                half_g = len(gen3_l_nodes) // 2
                for sub_group in (gen3_l_nodes[:half_g], gen3_l_nodes[half_g:]):
                    wm_sub = [n for n in sub_group if self.neuron_type[n] == 1]
                    if len(wm_sub) < 4:
                        gm_sub = [n for n in sub_group if self.neuron_type[n] == 0]
                        step_g = max(1, len(gm_sub) // max(1, (4 - len(wm_sub))))
                        for cand in gm_sub[::step_g]:
                            if len(wm_sub) >= 4:
                                break
                            self.neuron_type[cand] = 1
                            self.node_signs[cand] = 1.0
                            wm_sub.append(cand)
                    wm_sub.sort()
                    n_inh_wm = max(1, int(round(len(wm_sub) * 0.25)))
                    for k_w, n in enumerate(wm_sub):
                        self.node_signs[n] = -1.0 if k_w < n_inh_wm else 1.0

            pulse_hidden = sorted(n for n in self.named_domains.get("PULSE", []) if n not in special_nodes)
            if len(pulse_hidden) >= 4:
                wm_p = [n for n in pulse_hidden if self.neuron_type[n] == 1]
                for cand in pulse_hidden:
                    if len(wm_p) >= 4:
                        break
                    if cand not in wm_p:
                        self.neuron_type[cand] = 1
                        self.node_signs[cand] = 1.0
                        wm_p.append(cand)
                wm_p.sort()
                for k_p, n in enumerate(wm_p):
                    self.node_signs[n] = -1.0 if k_p < max(1, int(round(len(wm_p) * 0.25))) else 1.0

        # Bilateral Genetic Mirroring (Rule 3): When enabled on hemispheric blueprints (v11+/v12),
        # assign deterministic microcircuit subtypes on Left hemisphere first, then mirror neuron_type,
        # Dale's polarity, Renshaw profile, and subtype role IDs across exact L <-> R homologous pairs.
        self.node_subtype_id = np.zeros(self.num_neurons, dtype=np.int16)
        self._assign_v12_microcircuit_subtypes(special_nodes)
        self.mirror_partner = self._build_bilateral_mirror_map()
        if self.bilateral_mirror:
            self._apply_bilateral_mirroring(special_nodes)
        self.bla_rspo2_mask = (self.node_subtype_id == SUBTYPE_BLA_RSPO2)
        self.bla_ppp1r1b_mask = (self.node_subtype_id == SUBTYPE_BLA_PPP1R1B)
        self.bla_vip_mask = (self.node_subtype_id == SUBTYPE_BLA_VIP)
        self.itcdm_mask = (self.node_subtype_id == SUBTYPE_ITCDM)
        self.itcvm_mask = (self.node_subtype_id == SUBTYPE_ITCVM)
        self.sox14_no_mask = (self.node_subtype_id == SUBTYPE_SOX14_NO)

        self.flat_anatomy_mask = self._generate_blood_brain_barrier()
        self.syncytium_adjacency = self._build_syncytium_matrix()
        self.syncytium_init_weights = self._build_syncytium_init_weights()

        # Morphology Geometry Parsing for Sensors
        self.head_radius = morphology.get("head_radius", 12.0)
        food_nodes, food_angles, food_radii = [], [], []
        bird_nodes, bird_angles, bird_radii = [], [], []
        bots_nodes, bots_angles, bots_radii = [], [], []

        sensors = morphology.get("sensors", {})
        for s_name, config in sensors.items():
            if s_name in sensory:
                n_idx = sensory[s_name]
                a_rad = math.radians(config.get("angle_deg", 0.0))
                r_mult = config.get("radius_mult", 1.0)
                if "FOOD" in s_name:
                    food_nodes.append(n_idx)
                    food_angles.append(a_rad)
                    food_radii.append(r_mult)
                elif "BIRD" in s_name:
                    bird_nodes.append(n_idx)
                    bird_angles.append(a_rad)
                    bird_radii.append(r_mult)
                elif "BOTS" in s_name:
                    bots_nodes.append(n_idx)
                    bots_angles.append(a_rad)
                    bots_radii.append(r_mult)

        self.food_sensor_nodes = np.array(food_nodes, dtype=np.int32)
        self.food_sensor_angles = np.array(food_angles, dtype=np.float64)
        self.food_sensor_radii = np.array(food_radii, dtype=np.float64)

        self.bird_sensor_nodes = np.array(bird_nodes, dtype=np.int32)
        self.bird_sensor_angles = np.array(bird_angles, dtype=np.float64)
        self.bird_sensor_radii = np.array(bird_radii, dtype=np.float64)

        self.bots_sensor_nodes = np.array(bots_nodes, dtype=np.int32)
        self.bots_sensor_angles = np.array(bots_angles, dtype=np.float64)
        self.bots_sensor_radii = np.array(bots_radii, dtype=np.float64)

        # Compact Priority 4 sensor morphology metadata: float64[(16, 4)]
        # Rows 0..1: hot sensors [node_idx, angle_rad, radius_mult, 0.0]
        # Rows 2..3: cold sensors [node_idx, angle_rad, radius_mult, 0.0]
        # Rows 4..11: food sensors [node_idx, angle_rad, radius_mult, channel_id (1.0 or 2.0)]
        # Row 15: [num_hot, num_cold, num_food, head_radius]
        self.sensor_meta = np.zeros((16, 4), dtype=np.float64)
        h_idx = 0
        c_idx = 0
        f_idx = 0
        for s_name, config in sensors.items():
            if s_name not in sensory:
                continue
            n_idx = sensory[s_name]
            a_rad = math.radians(config.get("angle_deg", 0.0))
            r_mult = float(config.get("radius_mult", 1.0))
            if "TEMP_HOT" in s_name and h_idx < 2:
                self.sensor_meta[h_idx] = (float(n_idx), a_rad, r_mult, 0.0)
                h_idx += 1
            elif "TEMP_COLD" in s_name and c_idx < 2:
                self.sensor_meta[2 + c_idx] = (float(n_idx), a_rad, r_mult, 0.0)
                c_idx += 1
            elif "FOOD" in s_name and f_idx < 8:
                ch_id = 2.0 if s_name.endswith("_2") else 1.0
                self.sensor_meta[4 + f_idx] = (float(n_idx), a_rad, r_mult, ch_id)
                f_idx += 1
        self.sensor_meta[15] = (float(h_idx), float(c_idx), float(f_idx), float(self.head_radius))

        # Regional Resting Metabolic Weights (rho_r) for compartmental neuroenergetics:
        # 1.00: Motor / CPG / Brainstem / Purkinje / DCN / Renshaw
        # 0.40: Associative / Limbic / Habenula / Dentate Gyrus
        # 0.20: Cerebellar Granule / UBC
        # 0.75: Default (sensory, thalamic, basal, cortical relay)
        self.node_metab_weight = np.full(self.num_neurons, 0.75, dtype=np.float64)
        assoc_prefixes = (
            "CORE1", "CORE2", "CORE3", "POS_HD", "MEC_GRID", "CA3", "CA1", "SUBICULUM",
            "MPFC", "MD_THALAMUS", "LATERAL_SEPTUM", "STRIATUM", "BG_GATING", "INSULA_PBN",
            "GEN1", "GEN4", "SOMA1", "SOMA2", "VISUAL_CORTEX", "AMYGDALA", "HABENULA",
        )
        granule_prefixes = ("CB_GRANULAR", "CB_VERMIS_GRANULAR")
        motor_prefixes = (
            "OUT_", "PULSE", "CORE4", "SPINAL_REFLEX", "TRIGEMINAL_GRIP",
            "CB_NUCLEI", "CB_VERMIS_NUCLEI", "CB_PURKINJE",
            "CB_VERMIS_PLCB4", "CB_VERMIS_ALDOC",
        )
        for dom_name, dom_nodes in self.named_domains.items():
            du = dom_name.upper()
            if du.startswith(assoc_prefixes):
                w_dom = 0.40
            elif du.startswith(granule_prefixes):
                w_dom = 0.20
            elif du.startswith(motor_prefixes):
                w_dom = 1.00
            else:
                continue
            for n_idx in dom_nodes:
                if 0 <= n_idx < self.num_neurons:
                    self.node_metab_weight[n_idx] = w_dom
        for n_idx in range(self.num_neurons):
            b_type = int(self.node_biophysics_type[n_idx])
            if b_type in (3, 4, 9):
                self.node_metab_weight[n_idx] = 0.40
            elif b_type == 10:
                self.node_metab_weight[n_idx] = 0.20
            elif b_type in (5, 11, 12, 13):
                self.node_metab_weight[n_idx] = 1.00
        for n_idx in self.motor_nodes:
            if 0 <= n_idx < self.num_neurons:
                self.node_metab_weight[n_idx] = 1.00

        # Precomputed read-only index tables for zero-drift Numba hot paths (Phases B & D)
        edges_list = []
        n_dom = len(self.astrocyte_domains)
        for d1 in range(n_dom):
            for d2 in range(d1 + 1, n_dom):
                if self.syncytium_adjacency[d1, d2] == 1:
                    edges_list.append((d1, d2))
        if edges_list:
            self.syncytium_edges = np.array(edges_list, dtype=np.int32)
        else:
            self.syncytium_edges = np.zeros((0, 2), dtype=np.int32)

        bt_arr = self.node_biophysics_type
        sgn_arr = self.node_signs
        self.pos_hd_exc_nodes = np.flatnonzero((bt_arr == 14) & (sgn_arr > 0.0)).astype(np.int32)
        self.mec_grid_exc_nodes = np.flatnonzero((bt_arr == 15) & (sgn_arr > 0.0)).astype(np.int32)
        self.hipp_pfc_nodes = np.flatnonzero((bt_arr >= 14) & (bt_arr <= 20)).astype(np.int32)
        self.purkinje_nodes = np.flatnonzero(bt_arr == 11).astype(np.int32)

        self.node_in_domain_pos = np.zeros(self.num_neurons, dtype=np.int32)
        for d_idx_p in range(len(self.domain_offsets) - 1):
            d_st = int(self.domain_offsets[d_idx_p])
            d_en = int(self.domain_offsets[d_idx_p + 1])
            for k_pos in range(d_st, d_en):
                nid = int(self.flat_domains[k_pos])
                if 0 <= nid < self.num_neurons:
                    self.node_in_domain_pos[nid] = k_pos - d_st

        self.pcdh_r_crowd = 3.5
        N_bp = self.num_neurons
        dist_2d_bp = self.distance_buffer.reshape((N_bp, N_bp))
        same_bt_bp = (bt_arr[:, None] == bt_arr[None, :])
        pcdh_mask = (dist_2d_bp <= self.pcdh_r_crowd) & same_bt_bp
        np.fill_diagonal(pcdh_mask, False)
        row_counts_bp = np.sum(pcdh_mask, axis=1, dtype=np.int32)
        self.pcdh_nbr_indptr = np.zeros(N_bp + 1, dtype=np.int32)
        np.cumsum(row_counts_bp, out=self.pcdh_nbr_indptr[1:])
        self.pcdh_nbr_indices = np.nonzero(pcdh_mask)[1].astype(np.int32)

    def resolve_node_id(self, val):
        """Resolves an anatomical node label (e.g. 'OUT_L_1') or integer index to a valid neuron index."""
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, str):
            if hasattr(self, 'anatomy_map') and val in self.anatomy_map:
                return self.anatomy_map[val]
            if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
                return int(val)
        return -1

    def resolve_domain_idx(self, val):
        """Resolves an astrocyte domain label (e.g. 'CORE1') or integer index to its domain index."""
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, str):
            if hasattr(self, 'domain_name_to_idx') and val in self.domain_name_to_idx:
                return self.domain_name_to_idx[val]
            if val.isdigit():
                return int(val)
        return -1

    def get_domain_nodes(self, domain_name):
        """Returns node indices belonging to a named astrocyte domain."""
        idx = self.domain_name_to_idx.get(domain_name)
        if idx is not None:
            return self.astrocyte_domains[idx]
        print(f"⚠️ Warning: Domain '{domain_name}' not found in blueprint.")
        return []

    def _build_genome_bounds(self):
        """
        Defines the 42-gene Unified Genome boundaries.
        Indices 0..41:
          0: Learn Rate      1: Decay Tax       2: CPG Pacemaker   3: Basal Metab     4: Astro Cost
          5: Heal Mult       6: Excitotox Dmg   7: GABA Start      8: GABA Mult       9: Apoptosis
         10: Act Thresh     11: Global Inhib   12: Gasp Fuel      13: Gasp Action    14: Neuro Prob
         15: Neuro Demand   16: GABA Fear      17: Hunger Veto    18: Embryonic Dur  19: Juvenile Dur
         20: 2-AG Synth     21: MAGL Decay     22: LHb Omission   23: RMTg Brake     24: 5-HT1A Gain
         25: 5-HT2A Gain    26: Serine Shuttle 27: DAAO/GlyT1 Gate 28: CB Fwd Gain   29: CF LTD/EAAT4
         30: LC Phasic Gain 31: Alpha2A-GIRK   32: OCT3 CORT Sens 33: Cx43 Ser365    34: iSTDP Target rho_0
         35: Renshaw Gain   36: Homeostatic tau_i  37: Circadian Amp
         38: BTSP & M4 Gain 39: SWR & p_struct Gain 40: mPFC-MD GluN2B WM Gain 41: Aversion & CTA Gain
        """
        self.physio_min = np.array([0.001, 0.001, 4.0, 0.01, 0.001, 1.0, 0.005, 0.5, 0.5, 1.5, 0.2, 0.0, 0.01, 0.0001, 0.0001, 0.5, 0.45, 0.25, 50.0, 100.0, 0.05, 0.05, 0.10, 0.10, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.40, 0.30, 0.20, 0.30, 0.12, 0.30, 1500.0, 0.06, 0.25, 0.25, 0.30, 0.30], dtype=np.float64)
        self.physio_max = np.array([0.050, 1.0, 64.0, 0.50, 0.100, 50.0, 0.02, 3.0, 5.0, 5.0, 0.7, 0.50, 0.20, 0.0100, 0.0500, 5.0, 0.85, 0.75, 500.0, 1500.0, 1.50, 0.60, 2.00, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 0.45, 2.50, 3300.0, 0.16, 2.50, 2.50, 2.50, 2.50], dtype=np.float64)
        self.physio_start = np.array([0.008, 0.99, 16.0, 0.05, 0.01, 15.0, 0.005, 1.5, 1.5, 2.5, 0.5, 0.10, 0.05, 0.001, 0.005, 2.0, 0.62, 0.5, 150.0, 800.0, 0.50, 0.20, 0.75, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.25, 1.00, 2275.0, 0.12, 1.00, 1.00, 1.00, 1.00], dtype=np.float64)

    def _generate_blood_brain_barrier(self):
        """Constructs the Numba-ready 1D anatomy mask (The Reflex Arc & Barriers)."""
        hub_set = set(getattr(self, 'integrative_hub_nodes', []))
        peripheral_sensory_nodes = [n for n in self.sensory_and_cpg_nodes if n not in hub_set]

        mask = np.ones((self.num_neurons, self.num_neurons), dtype=np.float64)
        mask[np.ix_(self.sensory_and_cpg_nodes, self.motor_nodes)] = 0.0
        mask[np.ix_(self.reflex_sensors, self.motor_nodes)] = 1.0
        mask[:, peripheral_sensory_nodes] = 0.0
        np.fill_diagonal(mask, 0.0)

        # Strict Efferent Motor Isolation: Final neuromuscular alpha-motoneurons (OUT_L/R/BITE) are pure output sinks
        # and cannot form retrograde recurrent synapses back into interneurons, sensors, or other motor nodes.
        mask[self.motor_nodes, :] = 0.0

        id_photo = PROFILE_MAP.get("ANALOG_PHOTORECEPTOR", 1)
        id_sac = PROFILE_MAP.get("SAC_DUAL_TRANSMITTER", 2)
        id_dg = PROFILE_MAP.get("DG_GRANULE_CELL", 3)
        id_hilar = PROFILE_MAP.get("HILAR_MOSSY_CELL", 4)
        id_cpg = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)
        id_sc_premotor = PROFILE_MAP.get("SC_PREMOTOR_VECTOR", 7)
        id_sc_opn = PROFILE_MAP.get("SC_FIXATION_OPN", 8)

        # 1. HILAR_MOSSY_CELL (Type 4) connects strictly and exclusively to/from DG_GRANULE_CELL (Type 3)
        hilar_nodes = np.where(self.node_biophysics_type == id_hilar)[0]
        if len(hilar_nodes) > 0:
            non_dg_nodes = np.where(self.node_biophysics_type != id_dg)[0]
            mask[np.ix_(hilar_nodes, non_dg_nodes)] = 0.0
            mask[np.ix_(non_dg_nodes, hilar_nodes)] = 0.0

        # 2. ANALOG_PHOTORECEPTOR (Type 1) strictly projects to visual layers: SAC_DUAL_TRANSMITTER (Type 2) or SC_WFV_LOOMING (Type 6)
        photo_nodes = np.where(self.node_biophysics_type == id_photo)[0]
        if len(photo_nodes) > 0:
            target_types = [id_sac, id_sc_wfv]
            non_visual_nodes = np.where(~np.isin(self.node_biophysics_type, target_types))[0]
            mask[np.ix_(photo_nodes, non_visual_nodes)] = 0.0

        # 3. DG_GRANULE_CELL (Type 3): No direct recurrent excitation (recurrence forced through Hilus)
        dg_nodes = np.where(self.node_biophysics_type == id_dg)[0]
        if len(dg_nodes) > 0:
            mask[np.ix_(dg_nodes, dg_nodes)] = 0.0

        # 4. CPG_BURST_OSCILLATOR (Type 5): No ascending projections to Hippocampus or Retinas
        cpg_nodes = np.where(self.node_biophysics_type == id_cpg)[0]
        if len(cpg_nodes) > 0:
            hippo_and_retina = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar, id_photo]))[0]
            mask[np.ix_(cpg_nodes, hippo_and_retina)] = 0.0

        # 5. Interocular Retinal Insulation: Left/Right retinas connect only to ipsilateral visual cortex
        left_vis_domains = ["RETINA_L", "SAC_L", "VISUAL_CORTEX_L", "SSC_L"]
        right_vis_domains = ["RETINA_R", "SAC_R", "VISUAL_CORTEX_R", "SSC_R"]
        left_nodes = []
        for d in left_vis_domains:
            left_nodes.extend(self.named_domains.get(d, []))
        right_nodes = []
        for d in right_vis_domains:
            right_nodes.extend(self.named_domains.get(d, []))
        ret_l = self.named_domains.get("RETINA_L", [])
        ret_r = self.named_domains.get("RETINA_R", [])
        if len(ret_l) > 0 and len(right_nodes) > 0:
            mask[np.ix_(ret_l, right_nodes)] = 0.0
        if len(ret_r) > 0 and len(left_nodes) > 0:
            mask[np.ix_(ret_r, left_nodes)] = 0.0

        # 5b. Retinotopic Columnar Receptive-Field Mapping (8x8 Visual Field -> 3x3 Local Column):
        # Photoreceptors stay restricted to their ipsilateral daughtercard and project topographically
        # to their local 3x3 receptive field (|dx| <= 1, |dy| <= 1) in downstream retinotopic layers,
        # preserving spatial vision and paired ON/OFF bipolar parity while preventing all-to-all card fan-out.
        for ret_nodes, tgt_domain_names in (
            (ret_l, ["SAC_L", "VISUAL_CORTEX_L", "SSC_L"]),
            (ret_r, ["SAC_R", "VISUAL_CORTEX_R", "SSC_R"]),
        ):
            if len(ret_nodes) == 64:
                for t_dom in tgt_domain_names:
                    tgt_nodes = self.named_domains.get(t_dom, [])
                    if len(tgt_nodes) >= 64 and (len(tgt_nodes) % 64 == 0):
                        for k_src, src_n in enumerate(ret_nodes):
                            px_s = k_src % 8
                            py_s = k_src // 8
                            for idx_dst, dst_n in enumerate(tgt_nodes):
                                k_dst = idx_dst % 64
                                px_d = k_dst % 8
                                py_d = k_dst // 8
                                if abs(px_s - px_d) > 1 or abs(py_s - py_d) > 1:
                                    mask[src_n, dst_n] = 0.0

        # 6. SC_WFV_LOOMING (Type 6): Superficial looming detector
        # - Partitioned into Medial Colliculus (mSC: upper visual field looming defense)
        #   and Lateral Colliculus (lSC: lower visual field Pitx2+ appetitive prey capture)
        # - Masked to 0.0 against direct motor actuators (OUT_L, OUT_R, OUT_M, OUT_BITE)
        #   (Must route via intermediate/deep SC_PREMOTOR_VECTOR or AMYGDALA)
        # - Direct projections to OUT_BITE strictly masked to 0.0 (looming shadow cannot trigger bite)
        # - Ascending noise to Hippocampus (DG Type 3, Hilar Type 4) masked to 0.0
        wfv_nodes = np.where(self.node_biophysics_type == id_sc_wfv)[0]
        if len(wfv_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(wfv_nodes, self.motor_nodes)] = 0.0
            if self.idx_bite != -1:
                mask[wfv_nodes, self.idx_bite] = 0.0
            hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
            if len(hippo_nodes) > 0:
                mask[np.ix_(wfv_nodes, hippo_nodes)] = 0.0

        # 7. SC_PREMOTOR_VECTOR (Type 7): Intermediate/deep burst generator
        # - Medial Premotor (mSC premotor): uncrossed flight/escape burst generator
        # - Lateral Premotor (lSC Pitx2+): crossed orienting via predorsal bundle & jaw strike capture
        # - Drives motor actuators directly (1.0)
        # - Ascending projections to Hippocampus (DG & Hilus) masked to 0.0 (protects DG pattern separation from motor noise)
        # - Ascending projections back to superficial visual/retinal layers: Excitatory (+1) blocked (0.0),
        #   Inhibitory (-1) corollary discharge interneurons permitted (1.0)
        premotor_nodes = np.where(self.node_biophysics_type == id_sc_premotor)[0]
        if len(premotor_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(premotor_nodes, self.motor_nodes)] = 1.0
            hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
            if len(hippo_nodes) > 0:
                mask[np.ix_(premotor_nodes, hippo_nodes)] = 0.0
            visual_nodes = np.where(np.isin(self.node_biophysics_type, [id_photo, id_sac, id_sc_wfv]))[0]
            if len(visual_nodes) > 0:
                for pn in premotor_nodes:
                    if self.node_signs[pn] > 0:
                        mask[pn, visual_nodes] = 0.0

        # 8. SC_FIXATION_OPN (Type 8): Omnipause neurons
        # - Mutually inhibitory with SC_PREMOTOR_VECTOR (Type 7) to hold turning in check during fixation
        # - Direct excitatory access to OUT_BITE, motor thrusters, or AMYGDALA masked to 0.0
        # - Ascending noise to Hippocampus masked to 0.0
        opn_nodes = np.where(self.node_biophysics_type == id_sc_opn)[0]
        if len(opn_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(opn_nodes, self.motor_nodes)] = 0.0
            if self.idx_bite != -1:
                mask[opn_nodes, self.idx_bite] = 0.0
            if self.idx_amygdala_bla != -1:
                mask[opn_nodes, self.idx_amygdala_bla] = 0.0
            if getattr(self, 'idx_amygdala_bla_r', -1) != -1:
                mask[opn_nodes, self.idx_amygdala_bla_r] = 0.0
            if self.idx_amygdala_cea != -1:
                mask[opn_nodes, self.idx_amygdala_cea] = 0.0
            if getattr(self, 'idx_amygdala_cea_r', -1) != -1:
                mask[opn_nodes, self.idx_amygdala_cea_r] = 0.0
            hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
            if len(hippo_nodes) > 0:
                mask[np.ix_(opn_nodes, hippo_nodes)] = 0.0
            if len(premotor_nodes) > 0:
                mask[np.ix_(opn_nodes, premotor_nodes)] = 1.0
                mask[np.ix_(premotor_nodes, opn_nodes)] = 1.0

        # 9. Retinal Shield & SAC Optical Isolation
        # - Raw photoreceptors (RETINA_L, RETINA_R) receive ZERO incoming projections.
        # - Starburst Amacrine Cells (SAC_L, SAC_R) are dedicated retinal direction-selective interneurons.
        #   They strictly receive feedforward input from ipsilateral RETINA and recurrent SAC inhibition.
        #   All non-ipsilateral or non-retinal incoming projections (Motherboard, Cognitive Core, Contralateral) masked to 0.0.
        sac_l = self.named_domains.get("SAC_L", [])
        sac_r = self.named_domains.get("SAC_R", [])
        if len(ret_l) > 0:
            mask[:, ret_l] = 0.0
        if len(ret_r) > 0:
            mask[:, ret_r] = 0.0
        if len(sac_l) > 0:
            allowed_sac_l_src = ret_l + sac_l
            non_sac_l_src = [n for n in range(self.num_neurons) if n not in allowed_sac_l_src]
            mask[np.ix_(non_sac_l_src, sac_l)] = 0.0
        if len(sac_r) > 0:
            allowed_sac_r_src = ret_r + sac_r
            non_sac_r_src = [n for n in range(self.num_neurons) if n not in allowed_sac_r_src]
            mask[np.ix_(non_sac_r_src, sac_r)] = 0.0

        # 10. 2.5D Daughterboard Air-Gap Constraint (Slot-Bus Topology)
        # Daughterboards (CARD_VIS_L, CARD_VIS_R, CARD_COG_DG) are physical PCBs seated into separate
        # Motherboard slots (WEST, EAST, NORTH). No mid-air cables or traces exist between daughtercards.
        # All inter-card communication must route through the Motherboard chassis.
        if hasattr(self, 'node_card_ids') and len(self.node_card_ids) == self.num_neurons:
            # v10+ edge-mounted PCI daughtercards (WEST/EAST/NORTH/SOUTH) are air-gapped from each other;
            # Ventral sub-chassis cards (edge == "VENTRAL", e.g. CARD_MIDLINE) sit flush beneath the
            # Motherboard via vertical through-board vias and route naturally through the central chassis.
            daughtercards = ["CARD_VIS_L", "CARD_VIS_R", "CARD_COG_DG", "CARD_CB"]
            for c_name, c_info in getattr(self, 'daughterboards', {}).items():
                edge_str = str(c_info.get("slot_bus", {}).get("edge", "")).upper()
                if edge_str in ("VENTRAL", "DORSAL"):
                    continue
                if str(c_name).startswith("CARD_") and c_name not in daughtercards:
                    daughtercards.append(c_name)
            for i, c1 in enumerate(daughtercards):
                c1_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid == c1]
                if not c1_nodes:
                    continue
                for c2 in daughtercards[i + 1:]:
                    c2_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid == c2]
                    if not c2_nodes:
                        continue
                    mask[np.ix_(c1_nodes, c2_nodes)] = 0.0
                    mask[np.ix_(c2_nodes, c1_nodes)] = 0.0

        # 11. Somatosensory & Spinal Reflex Shield
        # - SPINAL_REFLEX (L, M, R) and somatic mechanoreceptors/nociceptors (TOUCH, PAIN) are caudal reflex arcs.
        # - Ascending noise to Hippocampus (DG Type 3, Hilar Type 4) masked to 0.0 (protects pattern separation).
        # - Projections to Visual Cards (CARD_VIS_L, CARD_VIS_R) masked to 0.0 (prevents somatosensory pollution of vision).
        spinal_domains = ["SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"]
        spinal_nodes = []
        for d in spinal_domains:
            spinal_nodes.extend(self.named_domains.get(d, []))
        spinal_and_somatic = list(dict.fromkeys(spinal_nodes + self.reflex_sensors + self.motor_nodes))

        hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
        if len(hippo_nodes) > 0 and len(spinal_and_somatic) > 0:
            mask[np.ix_(spinal_and_somatic, hippo_nodes)] = 0.0

        if hasattr(self, 'node_card_ids') and len(self.node_card_ids) == self.num_neurons:
            vis_card_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid in ("CARD_VIS_L", "CARD_VIS_R")]
            if len(vis_card_nodes) > 0:
                if len(spinal_and_somatic) > 0:
                    mask[np.ix_(spinal_and_somatic, vis_card_nodes)] = 0.0
                # Non-visual sensory nodes (olfactory, thermal, interoception, CPG) cannot directly drive visual cards
                non_vis_sensory = [n for n in self.sensory_and_cpg_nodes if n not in vis_card_nodes]
                if len(non_vis_sensory) > 0:
                    mask[np.ix_(non_vis_sensory, vis_card_nodes)] = 0.0

        # 12. Lateral Habenula Epithalamic Hub (Type 9: LHB_ANTIREWARD_BURST)
        # - No direct neuromuscular motor excitation or retrograde motor feedback
        # - Optical isolation from visual daughtercards (CARD_VIS_L, CARD_VIS_R)
        # - Unidirectional intrahabenular microcircuit: LHbM (idx_lhb_medial) -> LHbL (idx_lhb_lateral) permitted (1.0),
        #   reverse LHbL -> LHbM blocked (0.0)
        id_lhb = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
        lhb_nodes = np.where(self.node_biophysics_type == id_lhb)[0]
        if len(lhb_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(lhb_nodes, self.motor_nodes)] = 0.0
                mask[np.ix_(self.motor_nodes, lhb_nodes)] = 0.0
            if self.idx_bite != -1:
                mask[lhb_nodes, self.idx_bite] = 0.0
                mask[self.idx_bite, lhb_nodes] = 0.0
            if hasattr(self, 'node_card_ids') and len(self.node_card_ids) == self.num_neurons:
                vis_card_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid in ("CARD_VIS_L", "CARD_VIS_R")]
                if len(vis_card_nodes) > 0:
                    mask[np.ix_(lhb_nodes, vis_card_nodes)] = 0.0
            if 0 <= self.idx_lhb_medial < self.num_neurons and 0 <= self.idx_lhb_lateral < self.num_neurons:
                mask[self.idx_lhb_medial, self.idx_lhb_lateral] = 1.0
                mask[self.idx_lhb_lateral, self.idx_lhb_medial] = 0.0

        # 13. Cerebellar Corticonuclear Microcomplex & 1-to-1 Ipsilateral Climbing-Fibre Mono-Innervation
        # - UBC/GrC (Type 10): parallel fibres project only to UBC/GrC and Purkinje cells (no CF / motor input)
        # - Purkinje (Type 11): sole output of the cerebellar cortex -> DCN/VO (Type 12) and fastigial->OPN (SOMA1);
        #   inputs restricted to parallel fibres and the ipsilateral Inferior Olive climbing fibre
        # - IO_CLIMBING_L/R: project strictly to ipsilateral (x < 8 / x >= 8) Purkinje + DCN, never to/from motors
        # - DCN/VO (Type 12): no direct neuromuscular access (must route via premotor GEN3 / PULSE / SOMA1 / relays)
        id_ubc = PROFILE_MAP.get("UBC_GRANULE_BASIS", 10)
        id_pc = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        id_dcn = PROFILE_MAP.get("DCN_VESTIBULAR_COMPARATOR", 12)
        ubc_nodes = np.where(self.node_biophysics_type == id_ubc)[0]
        pc_nodes = np.where(self.node_biophysics_type == id_pc)[0]
        dcn_nodes = np.where(self.node_biophysics_type == id_dcn)[0]
        io_nodes = [n for n in (self.idx_io_climbing_l, self.idx_io_climbing_r) if 0 <= n < self.num_neurons]
        if len(ubc_nodes) > 0 or len(pc_nodes) > 0 or len(dcn_nodes) > 0:
            all_nodes = np.arange(self.num_neurons)
            x_col = self.node_coords_3d[:, 0] if hasattr(self, 'node_coords_3d') else np.zeros(self.num_neurons)

            if len(ubc_nodes) > 0:
                pf_targets = np.concatenate([ubc_nodes, pc_nodes]).astype(np.int64)
                non_pf_targets = np.setdiff1d(all_nodes, pf_targets)
                mask[np.ix_(ubc_nodes, non_pf_targets)] = 0.0
                if len(io_nodes) > 0:
                    mask[np.ix_(io_nodes, ubc_nodes)] = 0.0
                if len(self.motor_nodes) > 0:
                    mask[np.ix_(self.motor_nodes, ubc_nodes)] = 0.0

            if len(pc_nodes) > 0:
                soma1_nodes = np.array(self.named_domains.get("SOMA1", []), dtype=np.int64)
                pc_targets = np.concatenate([dcn_nodes, soma1_nodes]).astype(np.int64)
                non_pc_targets = np.setdiff1d(all_nodes, pc_targets)
                mask[np.ix_(pc_nodes, non_pc_targets)] = 0.0
                non_pc_sources = np.setdiff1d(all_nodes, np.concatenate([ubc_nodes, np.array(io_nodes, dtype=np.int64)]))
                mask[np.ix_(non_pc_sources, pc_nodes)] = 0.0

            olivary_targets = np.concatenate([pc_nodes, dcn_nodes]).astype(np.int64)
            for io_n, is_left in ((self.idx_io_climbing_l, True), (self.idx_io_climbing_r, False)):
                if not (0 <= io_n < self.num_neurons):
                    continue
                if hasattr(self, 'node_hemisphere') and len(self.node_hemisphere) == self.num_neurons:
                    hemi_want = -1 if is_left else 1
                    ipsi = olivary_targets[self.node_hemisphere[olivary_targets] == hemi_want] if len(olivary_targets) > 0 else olivary_targets
                elif is_left:
                    ipsi = olivary_targets[x_col[olivary_targets] < 8.0] if len(olivary_targets) > 0 else olivary_targets
                else:
                    ipsi = olivary_targets[x_col[olivary_targets] >= 8.0] if len(olivary_targets) > 0 else olivary_targets
                saved = mask[io_n, ipsi].copy() if len(ipsi) > 0 else None
                mask[io_n, :] = 0.0
                if saved is not None:
                    mask[io_n, ipsi] = saved
                if len(self.motor_nodes) > 0:
                    mask[self.motor_nodes, io_n] = 0.0

            # Rule 13b: VESTIB_PROPRIO_L/R primary mossy-fiber restriction & Sox14+ NO -> IO feedback
            id_pos_hd = PROFILE_MAP.get("POS_HEAD_DIRECTION", 14)
            pos_hd_nodes = np.where(self.node_biophysics_type == id_pos_hd)[0]
            vestib_targets = np.unique(np.concatenate([ubc_nodes, dcn_nodes, pos_hd_nodes])).astype(np.int64)
            for v_n in (self.idx_vestib_proprio_l, self.idx_vestib_proprio_r):
                if 0 <= v_n < self.num_neurons and len(vestib_targets) > 0:
                    saved_v = mask[v_n, vestib_targets].copy()
                    mask[v_n, :] = 0.0
                    mask[v_n, vestib_targets] = saved_v
                    if len(ubc_nodes) > 0:
                        mask[v_n, ubc_nodes] = 1.0
                    if len(dcn_nodes) > 0:
                        mask[v_n, dcn_nodes] = 1.0
                    if len(pos_hd_nodes) > 0:
                        mask[v_n, pos_hd_nodes] = 1.0

            # Sox14+ GABAergic nucleo-olivary neurons -> strictly ipsilateral IO_CLIMBING
            if hasattr(self, 'node_subtype_id'):
                no_nodes = np.where(self.node_subtype_id == SUBTYPE_SOX14_NO)[0]
                for no_n in no_nodes:
                    hemi_n = int(self.node_hemisphere[no_n]) if hasattr(self, 'node_hemisphere') else -1
                    io_tgt = self.idx_io_climbing_l if hemi_n <= 0 else self.idx_io_climbing_r
                    if 0 <= io_tgt < self.num_neurons:
                        mask[no_n, :] = 0.0
                        mask[no_n, io_tgt] = 1.0

            # Efference copy & MesV trigeminal jaw-load mossy fibers -> UBC/GrC & glutamatergic DCN
            dcn_exc = dcn_nodes[self.node_signs[dcn_nodes] > 0] if len(dcn_nodes) > 0 else dcn_nodes
            mf_src_list = list(self.named_domains.get("GEN3_L", [])) + list(self.named_domains.get("GEN3_R", []))
            if hasattr(self, 'node_subtype_id'):
                mf_src_list.extend(np.where(self.node_subtype_id == SUBTYPE_MESV)[0].tolist())
            if mf_src_list and (len(ubc_nodes) > 0 or len(dcn_exc) > 0):
                mf_src_arr = np.array(sorted(set(mf_src_list)), dtype=np.int64)
                if len(ubc_nodes) > 0:
                    mask[np.ix_(mf_src_arr, ubc_nodes)] = 1.0
                if len(dcn_exc) > 0:
                    mask[np.ix_(mf_src_arr, dcn_exc)] = 1.0

            if len(dcn_nodes) > 0 and len(self.motor_nodes) > 0:
                mask[np.ix_(dcn_nodes, self.motor_nodes)] = 0.0
            np.fill_diagonal(mask, 0.0)

        # 14. Hemispheric Split Bottleneck Rules (Rules 3 & 4 — Enforced on hemispheric_split_rules blueprints)
        if self.hemispheric_split_rules:
            # 14a. Rule 4: Superior Colliculus Ecological Crossing Rule (verified against rotation = (motor_l - motor_r) * 0.1):
            #   - mSC (upper visual field predator looming): strictly UNCROSSED ipsilateral defense ->
            #     mSC_L -> mSC_pm_L -> motor_l (turns right, AWAY from left threat; NEVER triggers OUT_BITE).
            #   - lSC (lower visual field prey capture): strictly CROSSED predorsal bundle ->
            #     lSC_L -> lSC_pm_R -> motor_r + OUT_BITE (turns left, TOWARD left food & strikes).
            ssc_l = self.named_domains.get("SSC_L", [])
            ssc_r = self.named_domains.get("SSC_R", [])
            gen3_l = self.named_domains.get("GEN3_L", [])
            gen3_r = self.named_domains.get("GEN3_R", [])
            if len(ssc_l) >= 64 and len(ssc_r) >= 64 and len(gen3_l) >= 2 and len(gen3_r) >= 2:
                msc_l, lsc_l = ssc_l[:32], ssc_l[32:]
                msc_r, lsc_r = ssc_r[:32], ssc_r[32:]
                hl, hr = len(gen3_l) // 2, len(gen3_r) // 2
                msc_pm_l, lsc_pm_l = gen3_l[:hl], gen3_l[hl:]
                msc_pm_r, lsc_pm_r = gen3_r[:hr], gen3_r[hr:]

                # Uncrossed mSC defense: block contralateral GEN3 and ipsilateral prey premotor
                mask[np.ix_(msc_l, gen3_r + lsc_pm_l)] = 0.0
                mask[np.ix_(msc_r, gen3_l + lsc_pm_r)] = 0.0
                # If bilateral amygdalae exist, keep mSC looming threat ipsilateral
                amy_l = self.named_domains.get("AMYGDALA_L", [])
                amy_r = self.named_domains.get("AMYGDALA_R", [])
                if amy_l and amy_r:
                    mask[np.ix_(msc_l, amy_r)] = 0.0
                    mask[np.ix_(msc_r, amy_l)] = 0.0

                # Crossed lSC predorsal prey capture: block ipsilateral GEN3 and contralateral escape premotor
                mask[np.ix_(lsc_l, gen3_l + msc_pm_r)] = 0.0
                mask[np.ix_(lsc_r, gen3_r + msc_pm_l)] = 0.0

                # Premotor descending motor segregation:
                # mSC_pm drives ipsilateral escape thruster ONLY (never contralateral thruster, never OUT_BITE)
                if len(self.motor_l) > 0 and len(self.motor_r) > 0:
                    mask[np.ix_(msc_pm_l, self.motor_r)] = 0.0
                    mask[np.ix_(msc_pm_r, self.motor_l)] = 0.0
                    # lSC_pm (already reached via crossed predorsal bundle) drives its own ipsilateral thruster + OUT_BITE
                    mask[np.ix_(lsc_pm_l, self.motor_r)] = 0.0
                    mask[np.ix_(lsc_pm_r, self.motor_l)] = 0.0
                if self.idx_bite >= 0:
                    mask[msc_pm_l, self.idx_bite] = 0.0
                    mask[msc_pm_r, self.idx_bite] = 0.0

            # 14b. Rule 3: Splenial Visual Vertical-Meridian Binocular Seam
            # Re-open a narrow homologous corridor ONLY across the medial binocular edge
            # (px in {6,7} on L <-> px in {0,1} on R, elevation |py_l - py_r| <= 1) on V1 & SSC.
            for dom_l_name, dom_r_name in (("VISUAL_CORTEX_L", "VISUAL_CORTEX_R"), ("SSC_L", "SSC_R")):
                dl_nodes = self.named_domains.get(dom_l_name, [])
                dr_nodes = self.named_domains.get(dom_r_name, [])
                if len(dl_nodes) == 64 and len(dr_nodes) == 64:
                    for kl, nl in enumerate(dl_nodes):
                        px_l, py_l = kl % 8, kl // 8
                        if px_l not in (6, 7):
                            continue
                        for kr, nr in enumerate(dr_nodes):
                            px_r, py_r = kr % 8, kr // 8
                            if px_r not in (0, 1):
                                continue
                            if abs(py_l - py_r) <= 1:
                                mask[nl, nr] = 1.0
                                mask[nr, nl] = 1.0

            # 14c. Rule 4: Robo3.2 "Cross Once and Never Recross" Ratchet
            # 1) Primary olfactory receptors stay strictly ipsilateral; excitatory-to-excitatory
            #    OLFACTORY_L <-> OLFACTORY_R ping-pong loops are blocked (stereo comparison uses
            #    inhibitory anterior-commissure opponent neurons or downstream GEN3/AMYGDALA).
            olf_l = self.named_domains.get("OLFACTORY_L", [])
            olf_r = self.named_domains.get("OLFACTORY_R", [])
            if olf_l and olf_r:
                olf_l_sens = [n for n in olf_l if self.protected_nodes_mask[n]]
                olf_r_sens = [n for n in olf_r if self.protected_nodes_mask[n]]
                if olf_l_sens:
                    mask[np.ix_(olf_l_sens, olf_r)] = 0.0
                if olf_r_sens:
                    mask[np.ix_(olf_r_sens, olf_l)] = 0.0
                olf_l_exc = [n for n in olf_l if self.node_signs[n] > 0]
                olf_r_exc = [n for n in olf_r if self.node_signs[n] > 0]
                if olf_l_exc and olf_r_exc:
                    mask[np.ix_(olf_l_exc, olf_r_exc)] = 0.0
                    mask[np.ix_(olf_r_exc, olf_l_exc)] = 0.0

            # 2) Hippocampal Commissure (DHC/VHC): when CORE1/2/3 are split into L/R,
            #    DG blades (CORE1_L/R, CORE2_L/R) stay insulated; ONLY CORE3_L <-> CORE3_R
            #    hilar projection cells cross the hippocampal midline.
            for dg_l_name, dg_r_name in (("CORE1_L", "CORE1_R"), ("CORE2_L", "CORE2_R")):
                dgl = self.named_domains.get(dg_l_name, [])
                dgr = self.named_domains.get(dg_r_name, [])
                if dgl and dgr:
                    mask[np.ix_(dgl, dgr)] = 0.0
                    mask[np.ix_(dgr, dgl)] = 0.0
            c3l = self.named_domains.get("CORE3_L", [])
            c3r = self.named_domains.get("CORE3_R", [])
            if c3l and c3r:
                c12_l = self.named_domains.get("CORE1_L", []) + self.named_domains.get("CORE2_L", [])
                c12_r = self.named_domains.get("CORE1_R", []) + self.named_domains.get("CORE2_R", [])
                # Keep CORE1/2_L from crossing directly into CORE3_R (and vice versa)
                if c12_l:
                    mask[np.ix_(c12_l, c3r)] = 0.0
                    mask[np.ix_(c3r, c12_l)] = 0.0
                if c12_r:
                    mask[np.ix_(c12_r, c3l)] = 0.0
                    mask[np.ix_(c3l, c12_r)] = 0.0
                # Ventral/Dorsal Hippocampal Commissure (VHC/DHC): myelinated hilar mossy projection cells
                # in CORE3 bridge Left <-> Right hippocampi across the fissure (re-opened past Rule 1)
                c3l_wm = [n for n in c3l if self.neuron_type[n] == 1]
                c3r_wm = [n for n in c3r if self.neuron_type[n] == 1]
                if c3l_wm:
                    mask[np.ix_(c3l_wm, c3r)] = 1.0
                if c3r_wm:
                    mask[np.ix_(c3r_wm, c3l)] = 1.0
                c3l_gm = [n for n in c3l if self.neuron_type[n] == 0]
                c3r_gm = [n for n in c3r if self.neuron_type[n] == 0]
                if c3l_gm:
                    mask[np.ix_(c3l_gm, c3r)] = 0.0
                if c3r_gm:
                    mask[np.ix_(c3r_gm, c3l)] = 0.0

            # 3) Paired Epithalamic Habenula -> Unpaired Midline IPN Ratchet & Motor Isolation
            id_lhb_bbb = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
            all_lhb_nodes = np.where(self.node_biophysics_type == id_lhb_bbb)[0]
            if len(all_lhb_nodes) > 0 and len(self.motor_nodes) > 0:
                mask[np.ix_(all_lhb_nodes, self.motor_nodes)] = 0.0
            lhb_lat_l = self.resolve_node_id(self.raw_json.get("anatomy", {}).get("interoception", {}).get("LHB_LATERAL_L", -1))
            lhb_med_l = self.resolve_node_id(self.raw_json.get("anatomy", {}).get("interoception", {}).get("LHB_MEDIAL_L", -1))
            lhb_lat_r = self.resolve_node_id(self.raw_json.get("anatomy", {}).get("interoception", {}).get("LHB_LATERAL_R", -1))
            lhb_med_r = self.resolve_node_id(self.raw_json.get("anatomy", {}).get("interoception", {}).get("LHB_MEDIAL_R", -1))
            ipn_mid = self.resolve_node_id(self.raw_json.get("anatomy", {}).get("interoception", {}).get("IPN_MIDLINE", -1))
            for med_n, lat_n in ((lhb_med_l, lhb_lat_l), (lhb_med_r, lhb_lat_r)):
                if 0 <= med_n < self.num_neurons and 0 <= lat_n < self.num_neurons:
                    mask[med_n, lat_n] = 1.0
                    mask[lat_n, med_n] = 0.0
            if 0 <= ipn_mid < self.num_neurons:
                for med_n in (lhb_med_l, lhb_med_r):
                    if 0 <= med_n < self.num_neurons:
                        mask[med_n, ipn_mid] = 1.0
                        mask[ipn_mid, med_n] = 0.0

            # 14d. Rule 14d: Spinal Ventral-Horn Renshaw Loop & Commissural Polarity (v11 Spinal Inhibition)
            if self.spinal_inhibition_architecture:
                id_renshaw_bbb = PROFILE_MAP.get("RENSHAW_INTERNEURON", 13)
                out_l_nodes = self.named_domains.get("OUT_L", [])
                out_r_nodes = self.named_domains.get("OUT_R", [])
                sr_l_nodes = self.named_domains.get("SPINAL_REFLEX_L", [])
                sr_r_nodes = self.named_domains.get("SPINAL_REFLEX_R", [])
                gen3_all = self.named_domains.get("GEN3_L", []) + self.named_domains.get("GEN3_R", [])
                sens_set = set(self.sensory_and_cpg_nodes)

                # 1) Block direct excitatory cross-midline OUT_L <-> OUT_R ping-pong (commissural
                #    motor coordination routes through SPINAL_REFLEX V0d/dI6/V0v/V3 CINs).
                out_l_exc = [n for n in out_l_nodes if self.node_signs[n] > 0 and n not in self.motor_nodes]
                out_r_exc = [n for n in out_r_nodes if self.node_signs[n] > 0 and n not in self.motor_nodes]
                if out_l_exc and out_r_exc:
                    mask[np.ix_(out_l_exc, out_r_exc)] = 0.0
                    mask[np.ix_(out_r_exc, out_l_exc)] = 0.0

                # 2) Ventral Commissure (Lamina VIII V0d/dI6/V0v/V3 CINs): medial projection CINs
                #    cross to contralateral OUT and non-sensory SPINAL_REFLEX targets.
                sr_l_cin = [n for n in sr_l_nodes if self.neuron_type[n] == 1 and n not in sens_set]
                sr_r_cin = [n for n in sr_r_nodes if self.neuron_type[n] == 1 and n not in sens_set]
                sr_l_nonsens = [n for n in sr_l_nodes if n not in sens_set]
                sr_r_nonsens = [n for n in sr_r_nodes if n not in sens_set]
                if sr_l_cin and (out_r_nodes or sr_r_nonsens):
                    mask[np.ix_(sr_l_cin, out_r_nodes + sr_r_nonsens)] = 1.0
                if sr_r_cin and (out_l_nodes or sr_l_nonsens):
                    mask[np.ix_(sr_r_cin, out_l_nodes + sr_l_nonsens)] = 1.0

                # 3) Renshaw Recurrent Collateral Loop (Locomotor Thrusters OUT_L/R ONLY; OUT_BITE omitted):
                #    - Keep motor -> motor and motor -> excitatory strictly 0.0 (zero Rocketship Latch)
                #    - Open strictly ipsilateral motor_l -> renshaw_l and motor_r -> renshaw_r
                #    - Keep OUT_BITE strictly 0.0 outgoing (avoids 30 Hz fine-effector resonance)
                #    - Restrict Renshaw axons strictly ipsilaterally to local OUT + ipsilateral SPINAL_REFLEX
                #    - Block direct monosynaptic reticulospinal (GEN3) synapses onto Renshaw cells
                renshaw_l = [n for n in out_l_nodes if self.node_biophysics_type[n] == id_renshaw_bbb]
                renshaw_r = [n for n in out_r_nodes if self.node_biophysics_type[n] == id_renshaw_bbb]
                if len(self.motor_l) > 0 and renshaw_l:
                    mask[np.ix_(self.motor_l, renshaw_l)] = 1.0
                if len(self.motor_r) > 0 and renshaw_r:
                    mask[np.ix_(self.motor_r, renshaw_r)] = 1.0
                if 0 <= self.idx_bite < self.num_neurons:
                    mask[self.idx_bite, :] = 0.0

                if renshaw_l:
                    ipsi_l_targets = set(out_l_nodes + sr_l_nonsens)
                    non_ipsi_l = [n for n in range(self.num_neurons) if n not in ipsi_l_targets]
                    mask[np.ix_(renshaw_l, non_ipsi_l)] = 0.0
                    mask[np.ix_(renshaw_l, out_l_nodes + sr_l_nonsens)] = 1.0
                if renshaw_r:
                    ipsi_r_targets = set(out_r_nodes + sr_r_nonsens)
                    non_ipsi_r = [n for n in range(self.num_neurons) if n not in ipsi_r_targets]
                    mask[np.ix_(renshaw_r, non_ipsi_r)] = 0.0
                    mask[np.ix_(renshaw_r, out_r_nodes + sr_r_nonsens)] = 1.0
                if gen3_all and (renshaw_l or renshaw_r):
                    mask[np.ix_(gen3_all, renshaw_l + renshaw_r)] = 0.0

                # Re-assert strict peripheral sensory input shield after commissural openings
                mask[:, peripheral_sensory_nodes] = 0.0

        # 15. Biological Limbic & Neuroendocrine Hub Gating (BLA -> CeA Serial Gating & PVN Specificity)
        # - BLA (L/R): Polymodal sensory/contextual convergence (olfactory, ipsilateral mSC/V1/SSC,
        #   hippocampal context, cortex); no motor feedback, direct retina, cerebellar, OPN, or reverse CeA -> BLA.
        # - CeA (L/R): Fear output nucleus gated strictly by ipsilateral BLA + local AMYGDALA / HABENULA /
        #   HYPOTHALAMUS / INTERO / IPN (never direct motor/visual card shortcuts or raw sensory bypass).
        # - OXYTOCIN_PVN: Restricted to olfactory/conspecific smell, somatic tactile, hypothalamic/interoceptive,
        #   neuroendocrine, and limbic/amygdalar/habenular afferents.
        bla_nodes = [n for n in (self.idx_amygdala_bla, getattr(self, 'idx_amygdala_bla_r', -1)) if 0 <= n < self.num_neurons]
        cea_nodes = [n for n in (self.idx_amygdala_cea, getattr(self, 'idx_amygdala_cea_r', -1)) if 0 <= n < self.num_neurons]
        amy_hubs = list(dict.fromkeys(bla_nodes + cea_nodes))

        vis_card_set = set()
        for v_dom in ("RETINA_L", "RETINA_R", "SAC_L", "SAC_R", "VISUAL_CORTEX_L", "VISUAL_CORTEX_R", "SSC_L", "SSC_R"):
            vis_card_set.update(self.named_domains.get(v_dom, []))
        vis_card_list = sorted(n for n in vis_card_set if 0 <= n < self.num_neurons)
        ret_list = sorted(n for n in (self.named_domains.get("RETINA_L", []) + self.named_domains.get("RETINA_R", [])) if 0 <= n < self.num_neurons)
        cb_set = set()
        for d_i, d_nodes in enumerate(self.astrocyte_domains):
            d_lbl = (self.domain_labels[d_i] if d_i < len(self.domain_labels) else "").upper()
            if (hasattr(self, 'cerebellar_domains_mask') and d_i < len(self.cerebellar_domains_mask) and self.cerebellar_domains_mask[d_i]) or d_lbl.startswith("CB_"):
                cb_set.update(d_nodes)
        cb_list = sorted(n for n in cb_set if 0 <= n < self.num_neurons)

        if amy_hubs:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(self.motor_nodes, amy_hubs)] = 0.0
                mask[np.ix_(amy_hubs, self.motor_nodes)] = 0.0
            if 0 <= self.idx_bite < self.num_neurons:
                mask[self.idx_bite, amy_hubs] = 0.0
                mask[amy_hubs, self.idx_bite] = 0.0
            if vis_card_list:
                mask[np.ix_(amy_hubs, vis_card_list)] = 0.0
            if len(opn_nodes) > 0:
                mask[np.ix_(amy_hubs, opn_nodes)] = 0.0
                mask[np.ix_(opn_nodes, amy_hubs)] = 0.0

        if bla_nodes:
            if ret_list:
                mask[np.ix_(ret_list, bla_nodes)] = 0.0
            if cb_list:
                mask[np.ix_(cb_list, bla_nodes)] = 0.0
            if cea_nodes:
                # Strict unidirectional BLA -> CeA flow (no reverse CeA -> BLA loop)
                mask[np.ix_(cea_nodes, bla_nodes)] = 0.0
            # Bilateral lateralization on BLA_L vs BLA_R (ipsilateral mSC looming & ipsilateral predator odor)
            if 0 <= getattr(self, 'idx_amygdala_bla_r', -1) < self.num_neurons and 0 <= self.idx_amygdala_bla < self.num_neurons:
                ssc_l_bla = self.named_domains.get("SSC_L", [])
                ssc_r_bla = self.named_domains.get("SSC_R", [])
                if len(ssc_l_bla) >= 64 and len(ssc_r_bla) >= 64:
                    mask[ssc_l_bla[:32], self.idx_amygdala_bla_r] = 0.0
                    mask[ssc_r_bla[:32], self.idx_amygdala_bla] = 0.0
                smell_bird_l = [n for n in (getattr(self, 'idx_smell_bird_l_1', -1),) if 0 <= n < self.num_neurons]
                smell_bird_r = [n for n in (getattr(self, 'idx_smell_bird_r_1', -1), getattr(self, 'idx_smell_bird_r_2', -1)) if 0 <= n < self.num_neurons and n not in smell_bird_l]
                if smell_bird_l:
                    mask[smell_bird_l, self.idx_amygdala_bla_r] = 0.0
                if smell_bird_r:
                    mask[smell_bird_r, self.idx_amygdala_bla] = 0.0

        # CeA serial gating: incoming plastic synapses restricted to ipsilateral BLA + local limbic/hypothalamic/habenular circuits
        has_bilateral_cea = (0 <= getattr(self, 'idx_amygdala_cea_r', -1) < self.num_neurons)
        cea_side_specs = []
        if 0 <= self.idx_amygdala_cea < self.num_neurons:
            cea_side_specs.append((self.idx_amygdala_cea, self.idx_amygdala_bla, 'L'))
        if has_bilateral_cea:
            cea_side_specs.append((self.idx_amygdala_cea_r, self.idx_amygdala_bla_r, 'R'))

        shared_cea_src = set()
        for dom_key in ("HYPOTHALAMUS", "INTERO", "IPN_HUB"):
            shared_cea_src.update(self.named_domains.get(dom_key, []))
        if not has_bilateral_cea:
            shared_cea_src.update(self.named_domains.get("HABENULA", []))
            shared_cea_src.update(self.named_domains.get("AMYGDALA", []))

        for cea_n, ipsi_bla_n, side_tag in cea_side_specs:
            allowed_cea = set(shared_cea_src)
            if 0 <= ipsi_bla_n < self.num_neurons:
                allowed_cea.add(ipsi_bla_n)
            if has_bilateral_cea:
                allowed_cea.update(self.named_domains.get(f"AMYGDALA_{side_tag}", []))
                allowed_cea.update(self.named_domains.get(f"HABENULA_{side_tag}", []))
            else:
                allowed_cea.update(self.named_domains.get("AMYGDALA_L", []))
                allowed_cea.update(self.named_domains.get("AMYGDALA_R", []))
                allowed_cea.update(self.named_domains.get("HABENULA_L", []))
                allowed_cea.update(self.named_domains.get("HABENULA_R", []))
            # Exclude CeA hub(s), peripheral sensors, and motor nodes from CeA incoming whitelist
            allowed_cea -= set(cea_nodes)
            allowed_cea -= set(peripheral_sensory_nodes)
            allowed_cea -= set(self.motor_nodes)
            allowed_list = sorted(n for n in allowed_cea if 0 <= n < self.num_neurons)
            saved_vals = mask[allowed_list, cea_n].copy() if allowed_list else None
            mask[:, cea_n] = 0.0
            if allowed_list and saved_vals is not None:
                mask[allowed_list, cea_n] = saved_vals
            if 0 <= ipsi_bla_n < self.num_neurons:
                mask[ipsi_bla_n, cea_n] = 1.0

        # OXYTOCIN_PVN afferent specificity: olfactory/conspecific smell, tactile/somatic, hypothalamic, neuroendocrine, limbic
        pvn_n = getattr(self, 'idx_oxytocin_pvn', -1)
        if 0 <= pvn_n < self.num_neurons:
            pvn_allowed = set()
            for dom_key in (
                "OLFACTORY_L", "OLFACTORY_R", "SOMA1", "HYPOTHALAMUS", "INTERO",
                "NEUROENDOCRINE", "AMYGDALA", "AMYGDALA_L", "AMYGDALA_R",
                "HABENULA", "HABENULA_L", "HABENULA_R", "IPN_HUB",
            ):
                pvn_allowed.update(self.named_domains.get(dom_key, []))
            for n_extra in (
                self.idx_touch_l, self.idx_touch_r, self.idx_smell_bots_l, self.idx_smell_bots_r,
                self.idx_hunger_hypothalamus, self.idx_sated, self.idx_pain_int,
            ):
                if 0 <= n_extra < self.num_neurons:
                    pvn_allowed.add(n_extra)
            if hasattr(self, 'tactile_sensor_nodes'):
                for t_n in self.tactile_sensor_nodes:
                    if 0 <= int(t_n) < self.num_neurons:
                        pvn_allowed.add(int(t_n))
            pvn_allowed.discard(pvn_n)
            pvn_allowed -= set(self.motor_nodes)
            pvn_list = sorted(n for n in pvn_allowed if 0 <= n < self.num_neurons)
            saved_pvn = mask[pvn_list, pvn_n].copy() if pvn_list else None
            mask[:, pvn_n] = 0.0
            if pvn_list and saved_pvn is not None:
                mask[pvn_list, pvn_n] = saved_pvn
            for bot_s in (self.idx_smell_bots_l, self.idx_smell_bots_r):
                if 0 <= bot_s < self.num_neurons:
                    mask[bot_s, pvn_n] = 1.0

        # 16-22. v12 Hippocampal Spatial Loop, Prefrontal Working Memory, Striatal Valence & Trigeminal Grip BBB Rules
        id_pos_hd = PROFILE_MAP.get("POS_HEAD_DIRECTION", 14)
        id_mec = PROFILE_MAP.get("MEC_GRID_TORUS", 15)
        id_ca3 = PROFILE_MAP.get("CA3_AUTOASSOC", 16)
        id_ca1 = PROFILE_MAP.get("CA1_COMPARATOR", 17)
        id_sub = PROFILE_MAP.get("SUBICULUM_READOUT", 18)
        id_mpfc = PROFILE_MAP.get("MPFC_PERSISTENT", 19)
        id_md = PROFILE_MAP.get("MD_THALAMIC_RELAY", 20)
        id_d1 = PROFILE_MAP.get("STRIATAL_D1_MSN", 21)
        id_d2 = PROFILE_MAP.get("STRIATAL_D2_MSN", 22)
        id_ts = PROFILE_MAP.get("STRIATAL_TS_MSN", 23)
        id_bg = PROFILE_MAP.get("BG_PALLIDONIGRAL", 24)
        id_ic = PROFILE_MAP.get("INSULA_PBN_CTA", 25)
        id_tg = PROFILE_MAP.get("TRIGEMINAL_GRIP_SERVO", 26)

        hipp_ext_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar, id_pos_hd, id_mec, id_ca3, id_ca1, id_sub]))[0]
        if len(hipp_ext_nodes) > 0:
            ls_nodes = np.array(self.named_domains.get("LATERAL_SEPTUM_L", []) + self.named_domains.get("LATERAL_SEPTUM_R", []), dtype=np.int64)
            mpfc_nodes = np.where(self.node_biophysics_type == id_mpfc)[0]
            md_nodes = np.where(self.node_biophysics_type == id_md)[0]
            d1_nodes = np.where(self.node_biophysics_type == id_d1)[0]
            d2_nodes = np.where(self.node_biophysics_type == id_d2)[0]
            ts_nodes = np.where(self.node_biophysics_type == id_ts)[0]
            bg_nodes = np.where(self.node_biophysics_type == id_bg)[0]
            ic_nodes = np.where(self.node_biophysics_type == id_ic)[0]
            tg_nodes = np.where(self.node_biophysics_type == id_tg)[0]
            pos_hd_nodes = np.where(self.node_biophysics_type == id_pos_hd)[0]
            mec_nodes = np.where(self.node_biophysics_type == id_mec)[0]
            ca3_nodes = np.where(self.node_biophysics_type == id_ca3)[0]
            ca1_nodes = np.where(self.node_biophysics_type == id_ca1)[0]
            sub_nodes = np.where(self.node_biophysics_type == id_sub)[0]
            dcn_all = np.where(self.node_biophysics_type == PROFILE_MAP.get("DCN_VESTIBULAR_COMPARATOR", 12))[0]

            # Rule 15 (Sherrington Cortico-Hippocampal Motor Shield): zero direct cortex/hipp/BG -> OUT_*
            sherrington_blocked = np.unique(np.concatenate([
                hipp_ext_nodes, mpfc_nodes, md_nodes, ls_nodes, d1_nodes, d2_nodes, ts_nodes, ic_nodes
            ])).astype(np.int64)
            if len(sherrington_blocked) > 0 and len(self.motor_nodes) > 0:
                mask[np.ix_(sherrington_blocked, self.motor_nodes)] = 0.0
            if len(sherrington_blocked) > 0 and 0 <= self.idx_bite < self.num_neurons:
                mask[sherrington_blocked, self.idx_bite] = 0.0

            # Rule 16 (Caudal Motor / Spinal / CPG Noise Shield into Hippocampus & mPFC)
            caudal_noise = []
            for d_n in ("SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R", "PULSE"):
                caudal_noise.extend(self.named_domains.get(d_n, []))
            caudal_noise.extend(self.motor_nodes)
            caudal_noise = sorted(set(caudal_noise))
            if caudal_noise:
                shield_dst = np.unique(np.concatenate([hipp_ext_nodes, mpfc_nodes])).astype(np.int64)
                mask[np.ix_(caudal_noise, shield_dst)] = 0.0

            # Rule 17 (Couey E-I MEC_GRID Torus: no direct E -> E within MEC_GRID)
            mec_exc = mec_nodes[self.node_signs[mec_nodes] > 0] if len(mec_nodes) > 0 else mec_nodes
            if len(mec_exc) > 0:
                mask[np.ix_(mec_exc, mec_exc)] = 0.0

            # Rule 18 (Unidirectional Trisynaptic Flow inside CARD_COG_DG)
            if len(ca1_nodes) > 0 and len(ca3_nodes) > 0:
                mask[np.ix_(ca1_nodes, ca3_nodes)] = 0.0
            if len(sub_nodes) > 0 and len(ca1_nodes) > 0:
                mask[np.ix_(sub_nodes, ca1_nodes)] = 0.0
            if len(sub_nodes) > 0 and len(ca3_nodes) > 0:
                mask[np.ix_(sub_nodes, ca3_nodes)] = 0.0

            # Rule 19 (Fornix, Cingulum & Cerebello-Thalamic WM Fascicles — open past Rule 10 air-gap!)
            dg_nodes_v12 = np.where(self.node_biophysics_type == id_dg)[0]
            if len(mec_nodes) > 0:
                mec_wm_e = mec_nodes[(self.neuron_type[mec_nodes] == 1) & (self.node_signs[mec_nodes] > 0)]
                if len(mec_wm_e) > 0:
                    for tgt in (dg_nodes_v12, ca3_nodes, ca1_nodes):
                        if len(tgt) > 0:
                            mask[np.ix_(mec_wm_e, tgt)] = 1.0
            if len(dg_nodes_v12) > 0 and len(ca3_nodes) > 0:
                for n_dg in dg_nodes_v12:
                    h_dg = int(self.node_hemisphere[n_dg])
                    ca3_ipsi = ca3_nodes[self.node_hemisphere[ca3_nodes] == h_dg]
                    if len(ca3_ipsi) > 0:
                        mask[n_dg, ca3_ipsi] = 1.0
            if len(ca3_nodes) > 0:
                ca3_wm_e = ca3_nodes[(self.neuron_type[ca3_nodes] == 1) & (self.node_signs[ca3_nodes] > 0)]
                if len(ca3_wm_e) > 0:
                    if len(ca1_nodes) > 0:
                        mask[np.ix_(ca3_wm_e, ca1_nodes)] = 1.0
                    if len(ls_nodes) > 0:
                        mask[np.ix_(ca3_wm_e, ls_nodes)] = 1.0
            for src_h in (ca1_nodes, sub_nodes):
                wm_h = src_h[(self.neuron_type[src_h] == 1) & (self.node_signs[src_h] > 0)] if len(src_h) > 0 else np.array([], dtype=np.int64)
                for n_h in wm_h:
                    hemi_h = int(self.node_hemisphere[n_h])
                    side_tag = "L" if hemi_h < 0 else "R"
                    for d_tgt in (f"LATERAL_SEPTUM_{side_tag}", f"MPFC_{side_tag}", f"STRIATUM_D1_{side_tag}", f"STRIATUM_D2_{side_tag}", f"AMYGDALA_{side_tag}", "HYPOTHALAMUS"):
                        t_list = self.named_domains.get(d_tgt, [])
                        if t_list:
                            mask[n_h, t_list] = 1.0
                    if src_h is sub_nodes:
                        for d_tgt in (f"POS_HD_{side_tag}", f"MEC_GRID_{side_tag}"):
                            t_list = self.named_domains.get(d_tgt, [])
                            if t_list:
                                mask[n_h, t_list] = 1.0
            # DCN -> POS_HD & MD_THALAMUS fascicle (head-direction & thalamocortical forward model)
            if len(dcn_all) > 0:
                dcn_wm_e = dcn_all[(self.neuron_type[dcn_all] == 1) & (self.node_signs[dcn_all] > 0)]
                for n_dcn in dcn_wm_e:
                    h_d = int(self.node_hemisphere[n_dcn])
                    if h_d != 0:
                        st = "L" if h_d < 0 else "R"
                        for d_tgt in (f"POS_HD_{st}", f"MD_THALAMUS_{st}"):
                            tl = self.named_domains.get(d_tgt, [])
                            if tl:
                                mask[n_dcn, tl] = 1.0

            # Rule 20 (Lateral Septum -> LHb / Hypothalamus / Amygdala CTA veto)
            for side_tag in ("L", "R"):
                ls_s = self.named_domains.get(f"LATERAL_SEPTUM_{side_tag}", [])
                if ls_s:
                    for d_tgt in (f"HABENULA_{side_tag}", "HYPOTHALAMUS", f"AMYGDALA_{side_tag}"):
                        tl = self.named_domains.get(d_tgt, [])
                        if tl:
                            mask[np.ix_(ls_s, tl)] = 1.0

            # Rule 21 (Segregated Basal Ganglia Associative SNr_MD vs Motor/Orofacial SNr_LSC_ORO & VP_VGLUT2)
            if hasattr(self, 'node_subtype_id') and len(bg_nodes) > 0:
                for side_tag, h_val in (("L", -1), ("R", 1)):
                    gen3_s = self.named_domains.get(f"GEN3_{side_tag}", [])
                    hl_g = len(gen3_s) // 2
                    msc_pm_s, lsc_pm_s = gen3_s[:hl_g], gen3_s[hl_g:]
                    md_s = self.named_domains.get(f"MD_THALAMUS_{side_tag}", [])
                    mpfc_s = self.named_domains.get(f"MPFC_{side_tag}", [])
                    d1_s = self.named_domains.get(f"STRIATUM_D1_{side_tag}", [])
                    d2_s = self.named_domains.get(f"STRIATUM_D2_{side_tag}", [])
                    ts_s = self.named_domains.get(f"STRIATUM_TS_{side_tag}", [])
                    bg_s = self.named_domains.get(f"BG_GATING_{side_tag}", [])
                    tg_s = self.named_domains.get(f"TRIGEMINAL_GRIP_{side_tag}", [])

                    snr_md_s = [n for n in bg_s if self.node_subtype_id[n] == SUBTYPE_SNR_MD]
                    snr_lsc_s = [n for n in bg_s if self.node_subtype_id[n] == SUBTYPE_SNR_LSC_ORO]
                    vp_vglut_s = [n for n in bg_s if self.node_subtype_id[n] == SUBTYPE_VP_VGLUT2]
                    stn_s = [n for n in bg_s if self.node_subtype_id[n] == SUBTYPE_STN]
                    sup5_s = [n for n in tg_s if self.node_subtype_id[n] == SUBTYPE_SUP5_PHOX2B]

                    if snr_md_s and md_s:
                        mask[np.ix_(snr_md_s, md_s)] = 1.0
                    if snr_lsc_s:
                        if md_s:
                            mask[np.ix_(snr_lsc_s, md_s)] = 0.0
                        if lsc_pm_s:
                            mask[np.ix_(snr_lsc_s, lsc_pm_s)] = 1.0
                        if 0 <= self.idx_bite < self.num_neurons:
                            mask[snr_lsc_s, self.idx_bite] = 1.0
                        if sup5_s:
                            mask[np.ix_(snr_lsc_s, sup5_s)] = 1.0
                    if vp_vglut_s and msc_pm_s:
                        mask[np.ix_(vp_vglut_s, msc_pm_s)] = 1.0
                    if ts_s and msc_pm_s:
                        mask[np.ix_(ts_s, msc_pm_s)] = 1.0
                    if d1_s and lsc_pm_s:
                        mask[np.ix_(d1_s, lsc_pm_s)] = 0.0
                    if d2_s and snr_lsc_s:
                        mask[np.ix_(d2_s, snr_lsc_s)] = 1.0
                    if mpfc_s and md_s:
                        mask[np.ix_(mpfc_s, md_s)] = 1.0
                        mask[np.ix_(md_s, mpfc_s)] = 1.0
                    if stn_s and snr_lsc_s:
                        mask[np.ix_(stn_s, snr_lsc_s)] = 1.0
                    if sup5_s and 0 <= self.idx_bite < self.num_neurons:
                        mask[sup5_s, self.idx_bite] = 1.0

            # Rule 22 (Trigeminal Grip: Su5 inhibits Sup5Phox2b & OUT_BITE; ZIm_TAC1 drives grab relay)
            if hasattr(self, 'node_subtype_id') and len(tg_nodes) > 0:
                su5_nodes = np.where(self.node_subtype_id == SUBTYPE_SU5)[0]
                if len(su5_nodes) > 0 and 0 <= self.idx_bite < self.num_neurons:
                    mask[su5_nodes, self.idx_bite] = 1.0

        # Re-assert core sensory input & efferent motor isolation invariants
        # (preserving strictly ipsilateral motor_l/r -> Renshaw recurrent collaterals from Rule 14d)
        mask[:, peripheral_sensory_nodes] = 0.0
        if len(self.motor_nodes) > 0:
            renshaw_keep_l = []
            renshaw_keep_r = []
            if getattr(self, "spinal_inhibition_architecture", False):
                id_rc_keep = PROFILE_MAP.get("RENSHAW_INTERNEURON", 13)
                renshaw_keep_l = [n for n in self.named_domains.get("OUT_L", []) if self.node_biophysics_type[n] == id_rc_keep]
                renshaw_keep_r = [n for n in self.named_domains.get("OUT_R", []) if self.node_biophysics_type[n] == id_rc_keep]
            mask[self.motor_nodes, :] = 0.0
            if len(self.motor_l) > 0 and renshaw_keep_l:
                mask[np.ix_(self.motor_l, renshaw_keep_l)] = 1.0
            if len(self.motor_r) > 0 and renshaw_keep_r:
                mask[np.ix_(self.motor_r, renshaw_keep_r)] = 1.0
        np.fill_diagonal(mask, 0.0)

        return mask.flatten()

    def _build_distance_buffer(self, species_data):
        """
        Constructs the N x N pairwise distance buffer.
        Supports slot-routed 2.5D Motherboard + Daughterboard architecture.
        Falls back seamlessly to 2D Euclidean grid if topology_2_5d is omitted or disabled.
        """
        grid_size = int(math.ceil(math.sqrt(self.num_neurons)))
        topo_2_5d = species_data.get("topology_2_5d", {})
        enabled = topo_2_5d.get("enabled", True) if topo_2_5d else False

        self.topology_2_5d_enabled = enabled
        self.daughterboards = topo_2_5d.get("daughterboards", {}) if enabled else {}
        self.node_coords_3d = np.zeros((self.num_neurons, 3), dtype=np.float32)
        self.node_slot_coords = np.zeros((self.num_neurons, 2), dtype=np.float32)
        self.node_card_ids = ["MOTHERBOARD"] * self.num_neurons

        # 1. Initialize default 2D motherboard coordinates for all neurons
        mb_cfg = topo_2_5d.get("motherboard", {}) if topo_2_5d else {}
        mb_grid = mb_cfg.get("grid_size", None)
        mb_nodes = mb_cfg.get("nodes", None)

        if mb_grid is not None and mb_nodes is not None and len(mb_nodes) >= 2:
            mb_w = int(mb_grid[0])
            start_n = int(mb_nodes[0])
            end_n = int(mb_nodes[1])
            for i in range(self.num_neurons):
                if start_n <= i <= end_n:
                    m = i - start_n
                    c = float(m % mb_w)
                    r = float(m // mb_w)
                else:
                    c = float(i // grid_size)
                    r = float(i % grid_size)
                self.node_coords_3d[i] = [c, r, 0.0]
                self.node_slot_coords[i] = [c, r]
        else:
            for i in range(self.num_neurons):
                c = float(i // grid_size)
                r = float(i % grid_size)
                self.node_coords_3d[i] = [c, r, 0.0]
                self.node_slot_coords[i] = [c, r]

        # 2. If 2.5D enabled, map daughterboards, slots, and layer heights
        if enabled and self.daughterboards:
            for card_name, card_info in self.daughterboards.items():
                slot_bus = card_info.get("slot_bus", None)
                card_domains = card_info.get("domains", {})

                if slot_bus is not None:
                    # Multi-pin connector bus architecture (v10)
                    edge = str(slot_bus.get("edge", "WEST")).upper()
                    pins = int(slot_bus.get("pins", 16))
                    for dom_name, dom_cfg in card_domains.items():
                        if dom_name in self.named_domains:
                            nodes = self.named_domains[dom_name]
                            z_base = float(dom_cfg.get("z_base", dom_cfg.get("z", 1.0)))
                            x_offset = float(dom_cfg.get("x_offset", 0.0))
                            y_offset = float(dom_cfg.get("y_offset", 0.0))
                            cols = int(dom_cfg.get("cols", pins))
                            for k, n in enumerate(nodes):
                                if 0 <= n < self.num_neurons:
                                    self.node_card_ids[n] = card_name
                                    c = float(k % cols)
                                    r = float(k // cols)
                                    z_layer = z_base + r
                                    if edge == "WEST":
                                        self.node_coords_3d[n] = [0.0 + x_offset, c + y_offset, z_layer]
                                        self.node_slot_coords[n] = [0.0, c + y_offset]
                                    elif edge == "EAST":
                                        self.node_coords_3d[n] = [float(pins - 1) + x_offset, c + y_offset, z_layer]
                                        self.node_slot_coords[n] = [float(pins - 1), c + y_offset]
                                    elif edge == "NORTH":
                                        self.node_coords_3d[n] = [c + x_offset, 0.0 + y_offset, z_layer]
                                        self.node_slot_coords[n] = [c + x_offset, 0.0]
                                    elif edge == "SOUTH":
                                        self.node_coords_3d[n] = [c + x_offset, float(pins - 1) + y_offset, z_layer]
                                        self.node_slot_coords[n] = [c + x_offset, float(pins - 1)]
                                    elif edge in ("VENTRAL", "DORSAL"):
                                        # Horizontal sub-motherboard plate (CARD_MIDLINE Z=-1.0 / CARD_PFC_BG Z=+1.0)
                                        # with direct vertical through-board vias at (x, y)
                                        vx = c + x_offset
                                        vy = r + y_offset
                                        self.node_coords_3d[n] = [vx, vy, z_base]
                                        self.node_slot_coords[n] = [vx, vy]
                                    else:
                                        self.node_coords_3d[n] = [c + x_offset, r + y_offset, z_layer]
                                        self.node_slot_coords[n] = [c, r]
                else:
                    # Single slot_pin architecture (v9)
                    slot_pin = card_info.get("slot_pin", [16.0, 16.0])
                    slot_x, slot_y = float(slot_pin[0]), float(slot_pin[1])

                    for dom_name, dom_cfg in card_domains.items():
                        if dom_name in self.named_domains:
                            nodes = self.named_domains[dom_name]
                            z_layer = float(dom_cfg.get("z", 1.0))
                            origin = dom_cfg.get("origin", None)
                            if origin is not None:
                                orig_c, orig_r = float(origin[0]), float(origin[1])
                            else:
                                orig_c, orig_r = 0.0, 0.0

                            for n in nodes:
                                if 0 <= n < self.num_neurons:
                                    self.node_card_ids[n] = card_name
                                    c = float(n // grid_size)
                                    r = float(n % grid_size)
                                    local_x = c - orig_c
                                    local_y = r - orig_r
                                    self.node_coords_3d[n] = [local_x, local_y, z_layer]
                                    self.node_slot_coords[n] = [slot_x, slot_y]

        # 2b. Assign Hemispheric Partition IDs (-1=Left, 0=Midline, +1=Right) & Splenial Visual Seam Mask
        self._build_hemispheric_masks(species_data)

        # 3. Vectorized pairwise slot-routed distance calculation
        dist_matrix = np.zeros((self.num_neurons, self.num_neurons), dtype=np.float32)
        coords = self.node_coords_3d
        slots = self.node_slot_coords
        card_array = np.array(self.node_card_ids)

        for i in range(self.num_neurons):
            c_i = card_array[i]
            xi, yi, zi = coords[i]
            si_x, si_y = slots[i]

            j_indices = np.arange(i, self.num_neurons)
            same_card = (card_array[i:] == c_i)
            diff_card = ~same_card

            # Same card / motherboard: 3D Euclidean distance
            if np.any(same_card):
                same_j = j_indices[same_card]
                dx = xi - coords[same_j, 0]
                dy = yi - coords[same_j, 1]
                dz = zi - coords[same_j, 2]
                d_same = np.sqrt(dx*dx + dy*dy + dz*dz)
                dist_matrix[i, same_j] = d_same
                dist_matrix[same_j, i] = d_same

            # Cross card: Slot-routed metric (|zi| + dist_mb(slot_i, slot_j) + |zj|)
            # Using abs(z) ensures ventral sub-motherboard cards (z < 0) incur true positive vertical travel.
            if np.any(diff_card):
                diff_j = j_indices[diff_card]
                ds_x = si_x - slots[diff_j, 0]
                ds_y = si_y - slots[diff_j, 1]
                d_mb = np.sqrt(ds_x*ds_x + ds_y*ds_y)
                d_cross = abs(zi) + d_mb + np.abs(coords[diff_j, 2])
                dist_matrix[i, diff_j] = d_cross
                dist_matrix[diff_j, i] = d_cross

        # Rule 1 (Cajal's Allometric Compression): Virtual commissural fissure detour for
        # cross-hemispheric white matter (+4.0 general callosum, +1.0 fast splenial visual seam).
        if self.hemispheric_split_rules:
            hemi = self.node_hemisphere
            cross_hemi = (hemi[:, None] * hemi[None, :]) == -1
            if np.any(cross_hemi):
                seam = self.splenial_seam_mask
                fast_seam = cross_hemi & (seam[:, None] & seam[None, :])
                general_cross = cross_hemi & (~fast_seam)
                dist_matrix[general_cross] += 4.0
                dist_matrix[fast_seam] += 1.0

        return dist_matrix.flatten()

    def _build_hemispheric_masks(self, species_data):
        """Builds node_hemisphere (-1=L, 0=Midline, +1=R), domain_hemisphere, and splenial_seam_mask."""
        self.node_hemisphere = np.zeros(self.num_neurons, dtype=np.int8)
        self.domain_hemisphere = np.zeros(self.num_domains, dtype=np.int8)
        self.splenial_seam_mask = np.zeros(self.num_neurons, dtype=np.bool_)

        partitions = species_data.get("microservice_partitions", {})
        dom_to_hemi = {}
        for p_name, p_info in partitions.items():
            p_up = str(p_name).upper()
            h_val = None
            if p_up in ("HEMISPHERE_L", "LEFT_HEMISPHERE"):
                h_val = -1
            elif p_up in ("HEMISPHERE_R", "RIGHT_HEMISPHERE"):
                h_val = 1
            elif p_up in ("MIDLINE_HUB", "MIDLINE"):
                h_val = 0
            if h_val is not None:
                for d_name in p_info.get("domains", []):
                    dom_to_hemi[d_name] = h_val

        for d_idx, d_name in enumerate(self.domain_labels):
            d_nodes = self.astrocyte_domains[d_idx]
            if d_name in dom_to_hemi:
                h_d = dom_to_hemi[d_name]
            else:
                du = d_name.upper()
                if du.endswith("_L") or du.startswith("CARD_VIS_L"):
                    h_d = -1
                elif du.endswith("_R") or du.startswith("CARD_VIS_R"):
                    h_d = 1
                elif any(tag in du for tag in ("INTERO", "HYPOTHALAMUS", "NEUROENDOCRINE", "IPN_HUB", "SOMA1", "PULSE", "VERMIS", "_M", "AMYGDALA", "CORE1", "CORE2", "CORE3")):
                    h_d = 0
                elif len(d_nodes) > 0:
                    mean_x = float(np.mean(self.node_coords_3d[d_nodes, 0]))
                    h_d = -1 if mean_x < 6.0 else (1 if mean_x > 9.0 else 0)
                else:
                    h_d = 0
            self.domain_hemisphere[d_idx] = h_d
            for n in d_nodes:
                if 0 <= n < self.num_neurons:
                    self.node_hemisphere[n] = h_d

        # Splenial Visual Vertical-Meridian Seam (Rule 3):
        # Medial columns facing straight ahead: px in {6, 7} on Left eye, px in {0, 1} on Right eye
        for dom_name, seam_cols in (
            ("VISUAL_CORTEX_L", (6, 7)),
            ("SSC_L", (6, 7)),
            ("VISUAL_CORTEX_R", (0, 1)),
            ("SSC_R", (0, 1)),
        ):
            nodes = self.named_domains.get(dom_name, [])
            if len(nodes) == 64:
                for k, n in enumerate(nodes):
                    if (k % 8) in seam_cols:
                        self.splenial_seam_mask[n] = True

    def _build_bilateral_mirror_map(self):
        """Maps every bilateral L/R neuron to its exact contralateral mirror partner (-1 if midline)."""
        mirror = np.full(self.num_neurons, -1, dtype=np.int32)
        vis_pair_prefixes = ("RETINA", "SAC", "VISUAL_CORTEX", "SSC")

        # 1. Visual 8x8 cards: horizontal eye-mirroring (px, py) <-> (7 - px, py)
        for prefix in vis_pair_prefixes:
            nl = self.named_domains.get(f"{prefix}_L", [])
            nr = self.named_domains.get(f"{prefix}_R", [])
            if len(nl) == 64 and len(nr) == 64:
                for k in range(64):
                    px, py = k % 8, k // 8
                    k_mir = py * 8 + (7 - px)
                    mirror[nl[k]] = nr[k_mir]
                    mirror[nr[k_mir]] = nl[k]

        # 2. All other 3D coordinates mirrored across x = 7.5: (x, y, z) <-> (15.0 - x, y, z)
        coord_lookup = {}
        for n in range(self.num_neurons):
            if mirror[n] != -1:
                continue
            key = (
                self.node_card_ids[n],
                round(float(self.node_coords_3d[n, 0]), 2),
                round(float(self.node_coords_3d[n, 1]), 2),
                round(float(self.node_coords_3d[n, 2]), 2),
            )
            coord_lookup[key] = n

        for n in range(self.num_neurons):
            if mirror[n] != -1 or self.node_hemisphere[n] != -1:
                continue
            x, y, z = self.node_coords_3d[n]
            mir_key = (
                self.node_card_ids[n],
                round(float(15.0 - x), 2),
                round(float(y), 2),
                round(float(z), 2),
            )
            partner = coord_lookup.get(mir_key, -1)
            if partner >= 0 and partner != n and self.node_hemisphere[partner] == 1:
                mirror[n] = partner
                mirror[partner] = n

        return mirror

    def _assign_v12_microcircuit_subtypes(self, special_nodes):
        """Assigns deterministic vertebrate cellular subtypes & polarities on Left hemisphere (mirrored to Right)."""
        if not hasattr(self, "node_subtype_id"):
            return
        # 1. Sox14+ GABAergic nucleo-olivary neurons inside CB_NUCLEI_L (k=4, mirrored to R)
        cb_nl = sorted(n for n in self.named_domains.get("CB_NUCLEI_L", []) if n not in special_nodes)
        if len(cb_nl) >= 5:
            no_l = cb_nl[4]
            self.node_subtype_id[no_l] = SUBTYPE_SOX14_NO
            self.neuron_type[no_l] = 1
            self.node_signs[no_l] = -1.0

        # 2. Amygdala BLA Rspo2+/Ppp1r1b+/VIP+, ITCdm/ITCvm, and CeA local output cells (Left side)
        if 0 <= self.idx_amygdala_bla_l < self.num_neurons:
            self.node_subtype_id[self.idx_amygdala_bla_l] = SUBTYPE_BLA_RSPO2
            self.neuron_type[self.idx_amygdala_bla_l] = 1
            self.node_signs[self.idx_amygdala_bla_l] = 1.0
        if 0 <= self.idx_amygdala_bla_r < self.num_neurons:
            self.node_subtype_id[self.idx_amygdala_bla_r] = SUBTYPE_BLA_RSPO2
            self.neuron_type[self.idx_amygdala_bla_r] = 1
            self.node_signs[self.idx_amygdala_bla_r] = 1.0
        if 0 <= self.idx_amygdala_cea_l < self.num_neurons:
            self.neuron_type[self.idx_amygdala_cea_l] = 1
            self.node_signs[self.idx_amygdala_cea_l] = -1.0
        if 0 <= self.idx_amygdala_cea_r < self.num_neurons:
            self.neuron_type[self.idx_amygdala_cea_r] = 1
            self.node_signs[self.idx_amygdala_cea_r] = -1.0

        amy_l_hid = sorted(n for n in self.named_domains.get("AMYGDALA_L", []) if n not in special_nodes)
        if len(amy_l_hid) >= 10:
            role_plan = (
                (SUBTYPE_BLA_RSPO2, 1, 1.0),
                (SUBTYPE_BLA_RSPO2, 1, 1.0),
                (SUBTYPE_BLA_PPP1R1B, 1, 1.0),
                (SUBTYPE_BLA_PPP1R1B, 1, 1.0),
                (SUBTYPE_BLA_PPP1R1B, 1, 1.0),
                (SUBTYPE_BLA_VIP, 0, -1.0),
                (SUBTYPE_ITCDM, 0, -1.0),
                (SUBTYPE_ITCVM, 0, -1.0),
                (SUBTYPE_NONE, 1, -1.0),
                (SUBTYPE_NONE, 1, -1.0),
            )
            for n, (st, nt, sg) in zip(amy_l_hid[:10], role_plan):
                self.node_subtype_id[n] = st
                self.neuron_type[n] = nt
                self.node_signs[n] = sg

        # 3. Hippocampal Loop & PFC/BG/LS/Insula/Trigeminal E:I stoichiometry (Left side; mirrored to R)
        ei_specs = [
            ("POS_HD_L", 6, 4),
            ("MEC_GRID_L", 12, 8),
            ("CA3_L", 12, 8),
            ("CA1_L", 12, 8),
            ("SUBICULUM_L", 6, 6),
        ]
        for dom_l, n_exc, n_wm_e in ei_specs:
            nodes_l = sorted(self.named_domains.get(dom_l, []))
            for k, n in enumerate(nodes_l):
                if k < n_exc:
                    self.node_signs[n] = 1.0
                    self.neuron_type[n] = 1 if k < n_wm_e else 0
                else:
                    self.node_signs[n] = -1.0
                    self.neuron_type[n] = 0

        mpfc_l = sorted(self.named_domains.get("MPFC_L", []))
        for k, n in enumerate(mpfc_l):
            if k < 6:
                self.node_subtype_id[n] = SUBTYPE_MPFC_PL
                self.node_signs[n] = 1.0
                self.neuron_type[n] = 1 if k < 4 else 0
            elif k < 12:
                self.node_subtype_id[n] = SUBTYPE_MPFC_IL
                self.node_signs[n] = 1.0
                self.neuron_type[n] = 1 if k < 10 else 0
            else:
                self.node_signs[n] = -1.0
                self.neuron_type[n] = 0

        md_l = sorted(self.named_domains.get("MD_THALAMUS_L", []))
        for k, n in enumerate(md_l):
            self.node_signs[n] = 1.0 if k < 6 else -1.0
            self.neuron_type[n] = 1 if k < 6 else 0

        for inh_dom in ("LATERAL_SEPTUM_L", "STRIATUM_D1_L", "STRIATUM_D2_L", "STRIATUM_TS_L"):
            nodes_i = sorted(self.named_domains.get(inh_dom, []))
            half_i = len(nodes_i) // 2
            for k, n in enumerate(nodes_i):
                self.node_signs[n] = -1.0
                self.neuron_type[n] = 1 if k < half_i else 0

        bg_l = sorted(self.named_domains.get("BG_GATING_L", []))
        if len(bg_l) >= 8:
            bg_plan = (
                (SUBTYPE_SNR_MD, 1, -1.0),
                (SUBTYPE_SNR_MD, 1, -1.0),
                (SUBTYPE_SNR_LSC_ORO, 1, -1.0),
                (SUBTYPE_SNR_LSC_ORO, 1, -1.0),
                (SUBTYPE_VP_VGLUT2, 1, 1.0),
                (SUBTYPE_VP_VGLUT2, 1, 1.0),
                (SUBTYPE_STN, 1, 1.0),
                (SUBTYPE_STN, 0, 1.0),
            )
            for n, (st, nt, sg) in zip(bg_l[:8], bg_plan):
                self.node_subtype_id[n] = st
                self.neuron_type[n] = nt
                self.node_signs[n] = sg

        ic_l = sorted(self.named_domains.get("INSULA_PBN_L", []))
        if len(ic_l) >= 8:
            ic_plan = (
                (SUBTYPE_AIC_GUST, 1, 1.0),
                (SUBTYPE_AIC_GUST, 1, 1.0),
                (SUBTYPE_AIC_GUST, 0, 1.0),
                (SUBTYPE_AIC_GUST, 0, 1.0),
                (SUBTYPE_ELPBN_CGRP, 1, 1.0),
                (SUBTYPE_ELPBN_CGRP, 1, 1.0),
                (SUBTYPE_NONE, 0, -1.0),
                (SUBTYPE_NONE, 0, -1.0),
            )
            for n, (st, nt, sg) in zip(ic_l[:8], ic_plan):
                self.node_subtype_id[n] = st
                self.neuron_type[n] = nt
                self.node_signs[n] = sg

        tg_l = sorted(self.named_domains.get("TRIGEMINAL_GRIP_L", []))
        if len(tg_l) >= 8:
            tg_plan = (
                (SUBTYPE_MESV, 1, 1.0),
                (SUBTYPE_MESV, 0, 1.0),
                (SUBTYPE_SU5, 1, -1.0),
                (SUBTYPE_SU5, 0, -1.0),
                (SUBTYPE_SUP5_PHOX2B, 1, 1.0),
                (SUBTYPE_SUP5_PHOX2B, 0, 1.0),
                (SUBTYPE_ZIM_TAC1, 1, -1.0),
                (SUBTYPE_ZIM_TAC1, 0, -1.0),
            )
            for n, (st, nt, sg) in zip(tg_l[:8], tg_plan):
                self.node_subtype_id[n] = st
                self.neuron_type[n] = nt
                self.node_signs[n] = sg

    def _apply_bilateral_mirroring(self, special_nodes):
        """Copies neuron_type, node_signs, node_subtype_id, and Renshaw profile from Left hemisphere onto Right mirror partners."""
        id_purkinje = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)
        id_lhb = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
        id_renshaw = PROFILE_MAP.get("RENSHAW_INTERNEURON", 13)
        for n in range(self.num_neurons):
            if self.node_hemisphere[n] != -1:
                continue
            p = int(self.mirror_partner[n])
            if p < 0 or p == n:
                continue
            if n in special_nodes or p in special_nodes:
                continue
            if self.node_biophysics_type[n] in (id_purkinje, id_sc_wfv):
                continue
            if self.node_biophysics_type[p] in (id_purkinje, id_sc_wfv):
                continue
            self.neuron_type[p] = self.neuron_type[n]
            if self.node_biophysics_type[n] != id_lhb and self.node_biophysics_type[p] != id_lhb:
                self.node_signs[p] = self.node_signs[n]
            if self.node_biophysics_type[n] == id_renshaw:
                self.node_biophysics_type[p] = id_renshaw
            if hasattr(self, "node_subtype_id"):
                self.node_subtype_id[p] = self.node_subtype_id[n]

    def get_node_coords_3d(self, node_idx):
        """Returns (x, y, z) 3D coordinate for a given neuron node index."""
        if 0 <= node_idx < self.num_neurons:
            return tuple(self.node_coords_3d[node_idx])
        return (0.0, 0.0, 0.0)

    def get_node_card(self, node_idx):
        """Returns the card identifier (e.g. 'MOTHERBOARD' or 'HIPPOCAMPUS') for a neuron."""
        if 0 <= node_idx < self.num_neurons:
            return self.node_card_ids[node_idx]
        return "UNKNOWN"

    def _build_syncytium_matrix(self):
        """Constructs the gap junction network dynamically based on physical 2D grid adjacency and biophysical partitions."""
        matrix = np.zeros((self.num_domains, self.num_domains), dtype=np.int32)
        grid_size = int(math.ceil(math.sqrt(self.num_neurons)))

        id_photo = PROFILE_MAP.get("ANALOG_PHOTORECEPTOR", 1)
        id_sac = PROFILE_MAP.get("SAC_DUAL_TRANSMITTER", 2)
        id_dg = PROFILE_MAP.get("DG_GRANULE_CELL", 3)
        id_hilar = PROFILE_MAP.get("HILAR_MOSSY_CELL", 4)
        id_cpg = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)

        motor_bounds = self.raw_json.get("microservice_partitions", {}).get("MOTOR_HUB", {}).get("nodes", None)
        if motor_bounds is not None and len(motor_bounds) >= 2:
            try:
                motor_bounds = (int(motor_bounds[0]), int(motor_bounds[1]))
            except (ValueError, TypeError):
                motor_bounds = None

        def is_motor(d, nodes):
            if self.motor_domain_mask[d]:
                return True
            if motor_bounds is not None and len(nodes) > 0:
                return all(motor_bounds[0] <= n <= motor_bounds[1] for n in nodes)
            return False

        cb_mask = getattr(self, 'cerebellar_domains_mask', None)

        hipp_types = (
            id_dg, id_hilar,
            PROFILE_MAP.get("POS_HEAD_DIRECTION", 14),
            PROFILE_MAP.get("MEC_GRID_TORUS", 15),
            PROFILE_MAP.get("CA3_AUTOASSOC", 16),
            PROFILE_MAP.get("CA1_COMPARATOR", 17),
            PROFILE_MAP.get("SUBICULUM_READOUT", 18),
        )
        for d1 in range(self.num_domains):
            nodes1 = self.astrocyte_domains[d1] if d1 < len(self.astrocyte_domains) else []
            is_retina1 = any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in nodes1) if len(nodes1) > 0 else False
            is_hippo1 = any(self.node_biophysics_type[n] in hipp_types for n in nodes1) if len(nodes1) > 0 else False
            is_cpg1 = any(self.node_biophysics_type[n] == id_cpg for n in nodes1) if len(nodes1) > 0 else False
            is_cb1 = bool(cb_mask[d1]) if cb_mask is not None and d1 < len(cb_mask) else False

            for d2 in range(d1 + 1, self.num_domains):
                nodes2 = self.astrocyte_domains[d2] if d2 < len(self.astrocyte_domains) else []
                is_retina2 = any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in nodes2) if len(nodes2) > 0 else False
                is_hippo2 = any(self.node_biophysics_type[n] in hipp_types for n in nodes2) if len(nodes2) > 0 else False
                is_cpg2 = any(self.node_biophysics_type[n] == id_cpg for n in nodes2) if len(nodes2) > 0 else False
                is_cb2 = bool(cb_mask[d2]) if cb_mask is not None and d2 < len(cb_mask) else False

                # 1. Müller Glia: Retinal partition insulated from non-retinal syncytial diffusion
                if is_retina1 != is_retina2:
                    continue

                # 2. Hippocampal Glia Limitans: Hippocampal partition (DG & Hilus) insulated from non-hippocampal diffusion
                if is_hippo1 != is_hippo2:
                    continue

                # 2b. Bergmann Glia: cerebellar (CARD_CB) syncytium insulated from extra-cerebellar diffusion
                if is_cb1 != is_cb2:
                    continue

                # 2c. Hemispheric Hippocampal Fissure (Rule 6): when DG is split into CORE1/2_L/R,
                # prevent direct DG-to-DG Manhattan fusion across x=7.5 (bridge via CORE3 commissure only)
                if self.hemispheric_split_rules and is_hippo1 and is_hippo2:
                    l1 = self.domain_labels[d1].upper() if d1 < len(self.domain_labels) else ""
                    l2 = self.domain_labels[d2].upper() if d2 < len(self.domain_labels) else ""
                    if (l1.startswith(("CORE1_", "CORE2_")) or l2.startswith(("CORE1_", "CORE2_"))):
                        if self.domain_hemisphere[d1] * self.domain_hemisphere[d2] == -1:
                            continue

                # 3. Locomotor Glial Barrier: CPG oscillator insulated from non-motor domains
                if is_cpg1 and not is_cpg2 and not is_motor(d2, nodes2):
                    continue
                if is_cpg2 and not is_cpg1 and not is_motor(d1, nodes1):
                    continue

                connected = False
                for n1 in nodes1:
                    card1 = self.node_card_ids[n1]
                    for n2 in nodes2:
                        card2 = self.node_card_ids[n2]
                        if self.topology_2_5d_enabled:
                            if card1 == card2:
                                dx = abs(self.node_coords_3d[n1, 0] - self.node_coords_3d[n2, 0])
                                dy = abs(self.node_coords_3d[n1, 1] - self.node_coords_3d[n2, 1])
                                dz = abs(self.node_coords_3d[n1, 2] - self.node_coords_3d[n2, 2])
                                if (dx + dy + dz) <= 1.05:
                                    connected = True
                                    break
                            elif (card1 == "MOTHERBOARD" and card2 in ("CARD_MIDLINE", "CARD_PFC_BG")) or (card2 == "MOTHERBOARD" and card1 in ("CARD_MIDLINE", "CARD_PFC_BG")):
                                # Vertical through-board glial coupling across Z=0 <-> Z=-1 / Z=+1 central vias
                                dx = abs(self.node_coords_3d[n1, 0] - self.node_coords_3d[n2, 0])
                                dy = abs(self.node_coords_3d[n1, 1] - self.node_coords_3d[n2, 1])
                                dz = abs(self.node_coords_3d[n1, 2] - self.node_coords_3d[n2, 2])
                                if dx <= 0.55 and dy <= 0.05 and dz <= 1.05:
                                    connected = True
                                    break
                        else:
                            c1, r1 = n1 // grid_size, n1 % grid_size
                            c2, r2 = n2 // grid_size, n2 % grid_size
                            if abs(r1 - r2) + abs(c1 - c2) == 1:
                                connected = True
                                break
                    if connected:
                        break
                if connected:
                    matrix[d1, d2] = 1
                    matrix[d2, d1] = 1

        # Rule 6 (Parallel Astrocytic Syncytium & Transcallosal Fibrous Astrocyte Chains — Cooper et al. 2026):
        # On hemispheric_split_rules blueprints:
        # 1) Connect ipsilateral V1 <-> SSC <-> GEN3 and V1 <-> OLF so visual cortex is never [ISOLATED] from K+/lactate buffering.
        # 2) Add discrete long-range transcallosal fibrous astrocyte bridges bypassing intervening tissue.
        self.syncytium_fibrous_mask = np.zeros((self.num_domains, self.num_domains), dtype=np.bool_)
        if self.hemispheric_split_rules:
            ipsi_vis_bridges = (
                ("VISUAL_CORTEX_L", "SSC_L"),
                ("SSC_L", "GEN3_L"),
                ("VISUAL_CORTEX_L", "OLFACTORY_L"),
                ("VISUAL_CORTEX_R", "SSC_R"),
                ("SSC_R", "GEN3_R"),
                ("VISUAL_CORTEX_R", "OLFACTORY_R"),
                ("PULSE", "OUT_M"),
                ("CORE3_L", "CA3_L"),
                ("CORE3_R", "CA3_R"),
                ("CA3_L", "CA1_L"),
                ("CA3_R", "CA1_R"),
                ("CA1_L", "SUBICULUM_L"),
                ("CA1_R", "SUBICULUM_R"),
                ("POS_HD_L", "MEC_GRID_L"),
                ("POS_HD_R", "MEC_GRID_R"),
            )
            for name_a, name_b in ipsi_vis_bridges:
                da = self.domain_name_to_idx.get(name_a, -1)
                db = self.domain_name_to_idx.get(name_b, -1)
                if da >= 0 and db >= 0:
                    matrix[da, db] = 1
                    matrix[db, da] = 1

            fibrous_bridges = (
                ("VISUAL_CORTEX_L", "VISUAL_CORTEX_R"),
                ("OLFACTORY_L", "OLFACTORY_R"),
                ("CORE3_L", "CORE3_R"),
                ("CA3_L", "CA3_R"),
                ("AMYGDALA_L", "AMYGDALA_R"),
                ("MPFC_L", "MPFC_R"),
            )
            for name_a, name_b in fibrous_bridges:
                da = self.domain_name_to_idx.get(name_a, -1)
                db = self.domain_name_to_idx.get(name_b, -1)
                if da >= 0 and db >= 0:
                    matrix[da, db] = 1
                    matrix[db, da] = 1
                    self.syncytium_fibrous_mask[da, db] = True
                    self.syncytium_fibrous_mask[db, da] = True

        return matrix

    def _build_syncytium_init_weights(self):
        """Constructs initial continuous Cx43 syncytial conductance matrix (1.0 local, 0.60 fibrous bridges)."""
        weights = self.syncytium_adjacency.astype(np.float64).copy()
        if hasattr(self, "syncytium_fibrous_mask") and np.any(self.syncytium_fibrous_mask):
            weights[self.syncytium_fibrous_mask] = 0.60
        return weights

    def get_node_labels(self):
        """Dynamically reverse-maps JSON anatomy for the UI and Graphviz."""
        labels = {}
        anatomy = self.raw_json.get("anatomy", {})
        for category in ["sensory", "interoception", "motors"]:
            for name, idx in anatomy.get(category, {}).items():
                labels[idx] = name
        return labels

    def get_physio_labels(self):
        """Returns descriptive human labels for the 42-gene physiological alleles."""
        gene_names = [
            "Hebbian Learning Rate",
            "Dopamine Decay Tax",
            "CPG Pacemaker",
            "Basal Metabolism",
            "Astrocyte Refill Cost",
            "Heal Multiplier",
            "Excitotox Damage",
            "GABA Start Threshold",
            "GABA Action Multiplier",
            "Apoptosis Threshold",
            "Activation Threshold",
            "Global Inhibition (GABA)",
            "Gasp Fuel Cost",
            "Gasp Action Cost",
            "Neurogenesis Prob",
            "Neurogenesis Demand",
            "GABA Fear Threshold",
            "Hunger Fear Override",
            "Embryonic Duration (Frames)",
            "Juvenile Duration (Frames)",
            "2-AG Synthesis Rate",
            "MAGL Clearance Rate",
            "LHb Omission Gain",
            "RMTg GABA Brake",
            "5-HT1A Impulse Gain",
            "5-HT2A Sensory/Plast Gain",
            "Serine Shuttle Gain",
            "DAAO / GlyT1 Gate",
            "Cerebellar Forward Gain",
            "Climbing Fiber LTD / EAAT4 Gate",
            "LC Phasic Utility Gain",
            "Alpha2A-GIRK Brake",
            "OCT3 CORT Sensitivity",
            "Cx43 Ser365 Shield",
            "iSTDP Target Rate (rho_0)",
            "Renshaw Feedback Gain",
            "Homeostatic Buildup (tau_i)",
            "Circadian Process C Amplitude",
            "BTSP & M4 Retrieval Gain",
            "NREM SWR & p_struct Gain",
            "mPFC-MD GluN2B WM Gain",
            "Aversion & Visceral CTA Gain"
        ]
        return gene_names
