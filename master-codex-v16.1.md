# Neuro-Glial Artificial Life Engine: Master Codex (V16.1)

### ⚠️ THE STRICT PRESERVATION DIRECTIVE ⚠️
**Any AI interacting with this codebase must NEVER simplify, delete, or bypass any biological or physical math without explicit user instruction.** The AI must preserve all complex biological systems (e.g., Dale's Law, Amygdala Vetoes, Apoptosis, Gut-Gating, Proprioception) during refactors. If an architectural change requires omitting complex logic to fit within a code snippet, the AI MUST explicitly flag: *"WARNING: The following snippet omits [Feature X]. You must copy it from your backup."*



## Part 1: Core Technical & Engine Constraints

### 1.1 The Numba Physics Engine (`core/simulator.py`)
* **Zero-Allocation Architecture (CRITICAL):** The C-level Numba engine MUST NOT instantiate NumPy arrays (`np.zeros`, `np.outer`, etc.) inside the fast-loop. All arrays must be pre-allocated in the Python `__init__`, passed as buffers into Numba, and cleared using `.fill(0.0)`. Math must be explicitly unrolled into C-style `for` loops.
* **Componentization (The Builder Pattern):** The Numba loop must remain entirely agnostic to the entities it simulates. Abstract Python objects (`Organism` and `Environment`) must be flattened into 1D Numba-compatible C-arrays by a compiler/builder before execution.
* **Flattened Memory:** Spatial mappings like `ASTROCYTE_DOMAINS` must be flattened into 1D C-arrays (`FLAT_DOMAINS` and `DOMAIN_OFFSETS`).
* **Engine Parameterization (The Genome Bridge):** All physics and metabolic constants must be passed into the Numba fast-loop via a single pre-allocated `engine_params` array. This array is the direct C-level representation of the "18-Gene Unified Genome" defined in Part 2. 

### 1.2 State Management & File Architecture (`state_manager.py`)
* **Phylogenetic Staging (Tiered Saves):** The engine NO LONGER uses monolithic save files. All states, Graphviz lineages, and champion DNA arrays are saved dynamically to the `champions/` directory based on curriculum tier (e.g., `champions/tier_0_state.pkl`, `champions/tier_0_best.npz`, `champions/tier_0_lineage.dot`).
* **Evolution State Unpacking:** `tier_X_state.pkl` unpacks exactly 10 variables (`generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count`).
* **Global vs Local Time:** `generation` is strictly a global monotonic counter used for safe UI plotting and Graphviz node IDs. Local lineage viability must be tracked via decoupled `lineage_age`.
* **Read-Only Visualizer:** The UI (`headed.py`) MUST NOT invoke `state_manager.py` or unpack the 10 variables. It operates in strict read-only mode by directly loading `weights` from `champions/tier_X_best.npz`. The Pygame visualizer is a read-only forensic tool. It MUST pull all rendering limits, colors, arrays, and labels dynamically from OrganismBlueprint and EnvironmentBlueprint. It is strictly forbidden from declaring its own hardcoded physics or anatomy constants.

### 1.3 The Decentralized Parameter Rule ###
* There is NO config.py. Do not create one. Do not reference global constants.
* Biological/Metabolic constants belong in models/organism.py.
* World constraints belong in models/environment.py.
* Execution/Training hyperparameters (Population size, Patience) belong in headless.py

---

## Part 2: Genomic Architecture (The 18-Gene Unified Genome)
* **Biological Truth in Config:** All physiological traits (learning rates, apoptosis thresholds, astrocyte sensitivities, fear vetoes) are defined strictly in `models/organism.py` (formerly `config.py`) using parallel NumPy arrays: `PHYSIO_MIN`, `PHYSIO_MAX`, and `PHYSIO_START`.
* **Global Drift vs. Tiered Locks:** During reproduction (`mutate_dna`), neural weight mutations are strictly locked by the current `TARGET_TIER` (Phylogenetic Curriculum). However, the 18 physiological genes are **never** tier-locked; they undergo continuous global drift.
* **Biological Boundary Enforcement:** Any mutations to physiological genes MUST be instantly bounded using `np.clip(..., PHYSIO_MIN, PHYSIO_MAX)` before the child DNA is passed to the simulation. This prevents NaN explosions in the Numba loop.
* **Legacy Upgrades (Rollback Protection):** The engine natively detects out-of-date genomes (e.g., length < DNA_LENGTH) and automatically pads the tail with `PHYSIO_START` defaults. Do not write external surgery scripts.

---

## Part 3: Neuro-Glial & Homeostatic Logic

### 3.1 Lineage Viability Culling (The Adam Filters)
To ensure the engine does not waste compute cycles on mathematically doomed "Adam" seeds (the starting Genesis DNA), the engine implements strict viability filters during Tier 0.
* **Early Cull (Failure to Thrive):** Triggered at `lineage_age == 25`. If an organism cannot break basic score thresholds, the seed is deemed mathematically brain-dead and is immediately purged and rerolled.
* **Late Cull (The Zoolander Trap):** Triggered at `lineage_age == 1500`. If a lineage fails to achieve bilateral locomotion and is trapped in a local minimum (e.g., spinning in circles), it is purged.

### 3.2 Biological Justifications (DO NOT OPTIMIZE)
This engine intentionally violates standard Machine Learning practices to achieve biological realism. An AI must NEVER "optimize," "clean up," or refactor the following mechanics:
* **Synaptic Overproduction & Astrocyte Capitalism:** Do not initialize organisms with sparse, efficient brains. Organisms MUST spawn with 100% dense, chaotic synapses. It is the explicit job of the Astrocytes to evaluate `eligibility_traces` and simulate "Trophic Starvation" by starving inactive neurons until they undergo apoptosis.
* **The Spinal Reflex Arc (Nociception):** The `ANATOMY_MASK` strictly enforces a 3-tier flow (Sensory ➔ Hidden ➔ Motor) to prevent "cheat" paths. However, there is ONE intentional violation: `ANATOMY_MASK[np.ix_(MOTOR_NODES, REFLEX_SENSORS)] = 1.0`. This bypasses the brain entirely so pain sensors can trigger a 1-frame motor flinch. Do NOT "fix" this mask to make it perfectly uniform.
* **No Backpropagation:** The engine does not use gradients, loss functions, or backpropagation. All learning is achieved locally via Hebbian STDP (Spike-Timing-Dependent Plasticity) and global Dopamine/GABA washes. Do not introduce PyTorch/TensorFlow concepts.
* **Smell Falloff:** smell_falloff (50.0) acts as a Sensory Signal Amplifier, NOT a percentage decay rate. It scales the inverse distance calculation up to a value that can pierce the hidden layer's activation thresholds.

### 3.7 Risk-Sensitive Foraging (The Amygdala Split)
The engine models biologically accurate decision-making by forcing a conflict between interoceptive hunger and exteroceptive fear:
* **The Sensors:** Threat Detection (Basolateral Amygdala - BLA, Node 12) vs. Hunger (Hypothalamus, Node 2).
* **The Physiological Reaction:** Triggering the freeze/flinch response is handled entirely by the Central Nucleus (CeA, Node 20).
* **The Hypothalamic Veto:** Hunger actively suppresses the CeA. A starving organism will suppress its fear response to forage, while a sated organism will cower.
* **Structural Enforcement:** The `ANATOMY_MASK` explicitly zeroes out direct synapses from the BLA (Node 12) to the Motor Nodes. The AI/Evolution must route threats through the CeA (Node 20).

### 3.8 Systemic Inhibition (Ambient GABA)
When the CeA threshold is breached, the engine triggers a systemic fear freeze. 
* **Rule:** Do NOT simulate this by wiping individual synaptic `vesicles`. Wiping vesicles destroys short-term memory. 
* **Correct Implementation:** Spike `ambient_gaba[0] = 1.0`. This suppresses overall network voltage while preserving the delicate chemical traces of short-term memory, allowing the organism to resume its thought process once the threat has passed.

### 3.9 The DRY Anatomy Principle
* **No Magic Numbers:** Node indices are defined exactly once in `models/organism.py` (e.g., `AMYGDALA_BLA = 12`).
* **Forensic Binding:** The `NODE_LABELS` dictionary used by Graphviz and the UI must use these variables as keys (e.g., `{AMYGDALA_BLA: "AMYGDALA_BLA"}`). This ensures the Simulator and the UI can never fall out of sync.

### 3.10 Phylogenetic Neurogenesis (Epigenetic Masking)
When a neuron undergoes apoptosis and later resurrects (neurogenesis) during a simulation, its new synapses are generated dynamically inside the Numba fast-loop.
* **Rule:** These new synapses MUST be guarded by TWO distinct masks. 
* 1. `FLAT_ANATOMY_MASK`: Enforces the structural Blood-Brain Barrier (prevents sensory-to-motor leaks).
* 2. `flat_tier_mask`: Enforces the Phylogenetic Curriculum (prevents early-tier organisms from wiring into future-tier nodes).
* **Implementation:** The Numba loop must accept `flat_tier_mask` as a pre-allocated 1D buffer and apply it mathematically: `new_weight * mask_2d[i, j] * tier_mask_2d[i, j]`.

---

## Part 4: Script Suite & Modular Framework
* `core/curriculum.py`: Encapsulates `PHASE_X_THRESHOLD` staging locks and dynamic mutation multipliers. 
* `models/organism.py`: Defines the `Organism` base class, `NODE_LABELS`, `MOTOR_NODES`, and physiological bounds (`PHYSIO_MAX`).
* `models/environment.py`: A generic Environment class that handles the spatial mapping of resources, hazards, and bounds.
* `core/simulator.py`: (Formerly `worm_engine.py`) The pure, entity-agnostic Numba multi-core physics loop.
* `headless.py`: High-speed multi-core evolutionary trainer.
* `headed.py`: Pygame visualizer and Deep State logger with ground level set at Y=720.
* `state_manager.py`: Handles strictly Tiered `.pkl` and `.npz` champion persistence.

---

## Part 5: The Distributed Ecosystem (MMO Architecture)

### 5.1 The "Fat Client / Thin Server" Rule
To achieve Distributed Lifelong Learning, the architecture strictly separates physical reality from consciousness.
* **The Server (The Universe):** Runs `universe_step`. It knows NOTHING about neurons, dopamine, or matrices. It tracks circles (x, y, radius), calculates raycasts, checks collisions, and broadcasts **Sensory Packets**. It is a dumb, fast physics authority.
* **The Client (The Brain):** Runs `brain_step`. It contains the massive 64x64 matrices, the neurochemistry arrays (vesicles, calcium, GABA), and the dopamine learning loops. It receives Sensory Packets, processes them through the biological brain, updates weights dynamically, and replies with **Motor Intents**.

### 5.2 The Network Protocol (UDP)
* The Server and Client communicate via low-latency UDP sockets.
* **Sensory Packet (Server -> Client):** `[Raycast_Distances, Food_Eaten_Flag, Pain_Flag]`
* **Motor Intent Packet (Client -> Server):** `[Motor_Left_Thrust, Motor_Right_Thrust]`
* **Context Preservation:** If a UDP packet is dropped, the Client's internal brain state remains fully intact. It simply skips a physical update frame.

### 5.3 Localized Plasticity (Saving the Soul)
* While `headless.py` uses Genetic Algorithms (cross-generational evolution), `client.py` relies strictly on **Intra-lifetime Plasticity** (dopamine-driven weight updates).
* When a user terminates `client.py`, the client MUST overwrite its local `.npz` file with the newly adjusted weight matrix. This ensures that an organism "wakes up" the next day remembering the social interactions (fear, tracking, avoidance) it learned from other connected organisms.


---
## Part 6: V16.0/16.1 Architecture Updates
* **Dynamic Anatomy Schema:** All anatomical mappings (Sensory, Motor, Interoception) are now moved from hardcoded logic to `species_quad_worm.json`.
* **[AREA FOR REMOVAL]:** Hardcoded index arrays in `brain.py`/`models/organism.py`.
    * *Reason:* These are now dynamically handled via the `protected_nodes_mask` and `sensory_and_cpg_nodes` lists loaded from JSON at runtime.
* **[AREA FOR REMOVAL]:** Any reliance on 2D lists/matrix objects for storage inside Numba.
    * *Reason:* Replaced by 1D flattened buffers and offset arrays for Numba speed and cache-locality.
* **1D Buffer Strictness:** All neuro-chemical and physical buffers MUST be 1D arrays (`np.float64`). 
    * *Preservation Note:* Any attempt to use 2D indexing inside `@njit` functions will cause a `TypingError` or `ValueError`.
* **Anti-Potato Gating (Failure to Thrive):** The engine mandates a spatial gate at frame 150 (worm must be >20 pixels from spawn). 
* **Fitness Reform:** `life_score = int((frames // 10) + (distance * 2))`.
    * *Reason:* This prevents stationary hibernation strategies and forces the organism to explore.
