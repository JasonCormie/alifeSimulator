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

Here is the architectural update to append to your **Master Codex**. Per your strict instruction, no existing text or constraints have been altered or stripped. The following documentation integrates the multi-layered hypothalamic network, detailing the computational mechanics, biological context, code touchpoints, and the strict technical constraints mandated by the Numba engine.

---

# Master Codex (V16.2 Supplement): The Integrated Hypothalamic & Orexinergic Network

## Part 7: The Orexin Neuromodulatory Architecture & Gut-Brain Axis

### 7.1 Biological Reasoning & Conceptual Framework

To break rigid, deterministic behavioral patterns and resolve the delicate trade-off between energy consumption and defensive behavior, Version 16.2 introduces a systemic **Hypothalamic-Orexinergic Arousal Model**. In biological vertebrates, orexin (hypocretin) neurons project widely throughout the entire neuraxis. Rather than providing standard point-to-point sensory information, orexin functions as a global state regulator and gain controller, shifting the network across four crucial operational domains based on metabolic status.

* **Metabolic State Driver:** Orexin levels serve as an inverse linear reflection of gut volume. An empty stomach upregulates orexin expression to stabilize behavioral drive and wakefulness during high-stakes foraging, while a fully sated stomach downregulates orexin, inducing a systemic "food coma" phase.
* **Signal-to-Noise Ratio (SNR) Control:** Orexin modulates background synaptic chatter. High orexin levels quench random thermal and computational noise across the grid, allowing evolved reflex pathways and learned instincts to execute with flawless deterministic fidelity. Low orexin levels un-gate background synaptic static, driving random drift and exploratory flailing.

---

### 7.2 Core Technical Implementations & Code Touchpoints

#### A. Global Gain Control & Synaptic Noise Modulation (`core/brain.py`)

Orexin acts as a dynamic noise dampener inside the C-level spiking forward pass. It is derived as a pure scalar float directly from the structural array reference of the gut to avoid vector memory allocation.

* **Mathematical Formula:** 
$$\text{Orexin\_Level} = 1.0 - \left(\frac{\text{stomach}[0]}{\text{max\_stomach}}\right)$$


$$\text{Noise\_Multiplier} = 1.0 - \text{Orexin\_Level}$$


* **Implementation Logic:** The hoisted scalar multiplier directly scales a uniform random perturbation added to the accumulated synaptic potentials (`signal_in`) for each neuron.
* **Empty Stomach ($\text{Orexin} = 1.0$):** Noise multiplier collapses to `0.0`. Synapses rely 100% on their evolved base weights and real-time trace activations, producing razor-sharp behavioral pathfinding stability.
* **Full Stomach ($\text{Orexin} = 0.0$):** Noise multiplier expands to `1.0`. The maximum white noise window ($\pm0.2\text{V}$) corrupts synaptic transfer, degrading motor precision into lazy, state-breaking drift.



#### B. Biological Amygdala Fear Override (`core/brain.py`)

To prevent the worm from becoming permanently locked in a fear-induced freezing state when starving, orexin enforces a non-mutable, hard biological veto over threat tracking, acting upstream of any evolved, mutable neural links.

* **Mechanics:** The raw output of the central amygdala node (`activations[idx_fear]`) is dynamically suppressed by the inverse orexin gradient before computing the effective physiological fear value.
* **Mathematical Filter:** 
$$\text{modulated\_fear\_signal} = \text{activations[idx\_fear]} \times (1.0 - \text{orexin\_level})$$


* **Behavioral Outcome:** As starvation deepens, the amygdala's capacity to induce global domain-wide GABA cascades and trigger the `ambient_gaba` freezing reflex is systematically crushed. At total depletion ($\text{orexin\_level} = 1.0$), the worm becomes entirely fearless, prioritizing starvation mitigation above external predation risks.

#### C. Homeostatic Sleep Gating & Circadian Flip-Flop (`core/brain.py`)

The baseline metabolic state actively competes with homeostatic sleep pressure ($\text{adenosine\_pool}[0]$) to rule wakefulness via a dynamic, threshold-shifting flip-flop switch.

* **Mechanics:** Orexin artificially inflates the rigid sleep onset threshold ($\text{p\_sleep\_thresh}$), preventing the transition into an inactive coma when metabolic emergency states demand active foraging.
* **Mathematical Boundary:** 
$$\text{dynamic\_sleep\_threshold} = \text{p\_sleep\_thresh} \times (1.0 + \text{orexin\_level})$$


* **Emergent Feature (Starvation Awakening):** If an organism drifts into sleep with a partially filled stomach, the continuous metabolic cost of baseline cell preservation drains the stomach array over time. This triggers a progressive rise in $\text{orexin\_level}$ mid-sleep, driving the $\text{dynamic\_sleep\_threshold}$ upward. If the threshold crosses the current bounds of the decaying adenosine pool, the condition `if adenosine_pool[0] > dynamic_sleep_threshold` evaluates to `False`, forcing the worm to prematurely wake up early due to starvation alert states.

#### D. Starvation-Driven Plasticity Optimization (`core/simulator.py`)

To optimize Hebbian updates and prioritize learning events that result in literal life-preservation, orexin re-scales the reward salience within the primary environment event-handler.

* **Mechanics:** Intercepted during a `meal_triggered` state inside the simulator step loop, the reward magnitude injected into the `dopamine[0]` pool is modified by a physiological desperation factor.
* **Mathematical Scale:** 
$$\text{desperation\_multiplier} = 1.0 + (\text{orexin\_level} \times 2.0)$$


$$\text{dopamine}[0] += 50.0 \times \text{desperation\_multiplier}$$


* **Plasticity Outcome:** A sated worm grazing leisurely receives a baseline dopamine surge of `50.0`, mildly reinforcing local tracking paths. A worm capturing a resource on the precipice of starvation receives a massive dopamine flood up to `150.0`. This structural surge violently burns the preceding network trajectory and synaptic configuration into structural memory, ensuring highly critical survival strategies are heavily fortified against downstream mutation cycles.

#### E. Metabolic Cost of Intelligence & Focus (`core/brain.py`)

To prevent the population from indefinitely sustaining high-alert hyper-vigilance, focus stability is given a strict cellular energy tax.

* **Mechanics:** The baseline basal metabolic drain applied to the stomach array is scaled by the cognitive load of the arousal network.
* **Mathematical Expense:** 
$$\text{cognitive\_load\_multiplier} = 1.0 + (\text{orexin\_level} \times 0.5)$$


$$\text{stomach}[0] -= \text{base\_drain} \times \text{cognitive\_load\_multiplier}$$


* **Evolutionary Guardrail:** Running a hyper-focused, low-noise, threat-suppressed network redlines the thermodynamic engine, causing ATP to burn $50\%$ faster. This financial penalty incentivizes the rapid evolution of resting behaviors; efficient lineages learn to feed efficiently, drop their orexin levels, lower their metabolic overhead, and enter low-cost digestion states to preserve energy across generations.

---

### 7.3 Strict Numba & Array Memory Typings

* **Array Index Unification (CRITICAL):** Because the engine runs as pure C-level machine code via `@njit(fastmath=True)`, array element extraction must carefully match memory types. `stomach` is passed as a 1D reference array (`np.ndarray`) to support cross-module mutations by reference, whereas constants like `max_stomach` or thresholds are passed as scalar `float64` values.
* **Prevention of Array Broadcasting:** Compiling division statements containing mismatched shapes will generate a fatal `TypingError: Cannot unify array(float64, 1d, C) and float64`. To safely enforce scalar math inside `brain_step` and prevent multi-dimensional broadcasting from leaking down into spiking logic, array indices must be rigorously handled:
```python
# CORRECT: Extracts the raw float value from the array reference
orexin_level = 1.0 - (stomach[0] / max_stomach) 

# WRONG: Will produce a 1D array object, causing downstream max() and boolean comparisons to crash
orexin_level = 1.0 - (stomach / max_stomach) 

```



---

### 🗃️ CODEBASE CLEANUP NOTICE FOR THE USER

* **Anatomy Mask / JSON Schema Verification:** The dedicated `SATED` sensor (Node 10 within your `species_quad_worm.json` layout) **remains completely active and structurally unchanged**. While orexin acts as the *implicit physiological driver* (altering noise filters and metabolic drains outside the grid), Node 10 remains essential as an *explicit data stream*. This allows the hidden layers of the network to explicitly read stomach states, utilize Hebbian mechanics to form associations, and evolve complex, coordinated actions (e.g., coiling, nesting, or taking physical shelter) that global white noise modulation alone could never coordinate.
* **Brain Loop Hoisting:** The calculation of `orexin_level` has been moved to the absolute apex of the forward pass within `core/brain.py`. Ensure that any duplicate, localized inline calculations of `orexin_level` inside your lower matrix multiplication loop are completely cleared out to keep runtime complexity to a minimum.

Here is a comprehensive update for your `master-codex.md`. Based on the massive architectural leaps we've made recently, this effectively bumps your engine to **V17.0**.

You can append this directly to the end of your Codex, or slot these sections into their respective categories (Networking, Physics, and Curriculum).

---

# V17.0 Architecture & Ecosystem Update

## Part 1: The Multiplayer Architecture & Data-Oriented Design (DOD)

### 1.1 The Client-Server "Split-Brain" Topology

The engine has transitioned from a strictly local simulation to a decoupled, high-performance multiplayer architecture.

* **The Server (`server.py`):** Acts as the blind, headless physics referee. It runs at a rock-solid 10Hz, computing collision, differential steering, and global predator AI.
* **The Client (`client.py`):** Acts as the biological host. It runs locally at 60Hz, processing the Spiking Neural Network (SNN), calculating local olfactory gradients, and managing localized cellular decay (Apoptosis).
* **The Spectator (`spectator.py`):** A lightweight UDP listener that renders the global state (worms, food, birds, day/night cycle) without running any heavy biological math.

### 1.2 Data-Oriented Design (DOD) Harmonization

To allow both the single-player `simulator.py` and the multiplayer `server.py` to share the exact same C-compiled Numba physics engine (`core/physics.py`), all macroscopic physical states have been strictly decoupled from microscopic cellular states.

* **Array Upgrades:** Singular macroscopic variables (like `worm_health`, `stomach`, and `worm_speed`) have been upgraded to persistent 1-element NumPy arrays in single-player (e.g., `self.worm_healths = np.array([100.0])`). This allows the Numba `@njit` engine to uniformly process math regardless of whether the `len(array)` is 1 (local testing) or 1000 (MMO server), eliminating memory-allocation bottlenecks and `TypeErrors`.
* **Namespace Separation:** Microscopic cellular health (used in `brain.py` for excitotoxicity) is now strictly named `neuron_health` to prevent catastrophic matrix collisions with the physical body's `worm_healths`.

Yes, absolutely. The last few debugging sessions exposed several critical "traps" that future AI assistants will almost certainly fall into if they aren't explicitly warned.

Because we pushed the engine into a highly optimized hybrid state (Python OOP for the environment + C-compiled Numba for the physics + Binary networking), the rules of standard Python no longer apply everywhere.

Here are **Four Critical Directives** you should paste directly into the **Part 1: Core Technical & Engine Constraints** section of your `master-codex.md`.

---

### 1.3 The Numba Boundary Protocol (Mainland vs. Island)

**Directive:** Future implementations must strictly respect the boundary between Object-Oriented Python (The Mainland) and C-Compiled Numba (The Island).

* **Rule:** An `@njit` function must *never* contain a `self.` reference.
* **Rule:** When passing data from `simulator.py` to `physics.py`, all `self.variable` states must be resolved in the Python scope and passed exclusively as localized arguments through the function signature.
* *Context:* Attempting to use Python class attributes inside Numba triggers a fatal `NameError` or `TypingError` during the bytecode analysis phase.

### 1.4 Universal Array Wrapping (DOD Consistency)

**Directive:** The engine must enforce absolute Data-Oriented Design (DOD) symmetry between single-player and multiplayer environments.

* **Rule:** If a variable represents a physical state shared by the multiplayer server (e.g., health, speed, stomach), it **MUST** be initialized as a 1D NumPy array in `simulator.py`, even if the local simulation only has a population of 1.
* **Example:** Use `self.worm_speeds = np.zeros(1)` and check `self.worm_speeds[0]`. Do NOT use `self.worm_speed = 0.0`.
* *Context:* Passing scalar floats into Numba physics loops built for arrays causes fatal `len()` binding crashes. Never use "pack and unpack" band-aids mid-loop; use native arrays globally.

### 1.5 Strict Biological Namespace Separation

**Directive:** Variables must be explicitly named to differentiate between Macroscopic (Physical) and Microscopic (Cellular) scales.

* **Rule:** Never use ambiguous names like `health`.
* **Rule:** Use `worm_healths` for physical body damage (bird strikes, starvation). Use `neuron_health` for cellular integrity (excitotoxicity, apoptosis).
* *Context:* Namespace collisions previously caused the engine to feed the worm's physical hitpoints into the brain matrix, resulting in mathematical chaos and type-casting crashes.

### 1.6 Network Payload Symmetry

**Directive:** Any changes to the organism's anatomy in `species_quad_worm.json` must be manually synchronized with the UDP Network Protocol hyper-parameters.

* **Rule:** The `MAX_MOTORS_PER_CLIENT` in `server.py` must perfectly match the number of motor nodes defined in the JSON schema.
* *Context:* If the client dynamically packs 4 motors, but the server expects 8, the server's byte-length validation (`len(data) >= 9 + (8 * 4)`) will fail, and it will silently drop all motor intents, paralyzing the worms.

---

### Why add these?

If you feed these rules to an AI in the future, it will instantly know *not* to suggest basic Python solutions (like dynamically creating lists, using `self.`, or passing loose floats) when touching your core engine files. It will save you hours of deciphering cryptic Numba stack traces!

## Part 2: Networked Perception & Kinematics

### 2.1 The Sensory Handshake (Client-Side Olfaction)

To eliminate latency and preserve server bandwidth, olfactory processing is offloaded to the client.

* The server packs a dynamically sized array of raw food coordinates into the `OP_TICK` packet alongside the worm's core 53-byte vitals and its `worm_angle`.
* The client unpacks this absolute positional data and uses Trigonometry (`math.atan2`) against its own `worm_angle` to calculate relative, stereoscopic (Left/Right) gradients.
* *Evolutionary Benefit:* The worm's SNN reacts instantly to food stimulus on the client side, allowing for hyper-responsive, biologically accurate "leaning" and steering.

### 2.2 Temporal Brain Integration (SNN to Analog)

A severe synchronization trap exists between a 60Hz biological brain and a 10Hz physics server. Because motor neurons fire in binary spikes (`1.0` or `0.0`), checking the motor array only at the moment of network transmission results in an 83% chance of missing the action potential (leading to Kinematic Cancellation / Burnouts).

* **The Accumulator Fix:** The client executes the biological `brain_step` 6 times per network tick. It catches and accumulates every discrete motor spike across those 6 sub-frames, then divides them by 6.0 to generate a smooth, fractional analog current (e.g., `0.16` or `0.83`).
* This analog intent is transmitted to the server's `intent_cache`, perfectly translating high-frequency SNN impulses into smooth, differential physics steering.

## Part 3: Advanced Predator AI & Circadian Stealth

### 3.1 Dynamic Predator Optics (T-Rex Vision)

The `step_predators` engine has been vastly upgraded from a static proximity trigger to a highly dynamic optical simulation. A bird's `Aware Radius` is no longer a fixed number; it is mathematically bound to both the environment and the prey's behavior.

* **Daylight Blindness:** Predators are highly visual. As `sun_intensity` increases toward high noon, the bird's optical range is penalized by up to 50% due to glare:
`light_penalty = 1.0 - (sun_intensity * 0.5)`
* **Motion Camouflage:** If a worm is perfectly still (`worm_speeds[w] < 0.1`), the bird's vision algorithm collapses entirely, requiring the predator to practically step on the worm (`p_bird_kill + 10.0`) to detect it.

### 3.2 The Circadian Evolutionary Pressure

This optical overhaul introduces a profound evolutionary incentive. Lineages that learn to link their `VLPO` (Sleep) node to the environmental `sun_intensity` node will naturally freeze during the day. By entering sleep paralysis, their `worm_speed` drops to zero, triggering Motion Camouflage and rendering them nearly invisible to predators. **This perfectly simulates the evolution of nocturnal circadian rhythms.**

## Part 4: Deprecations & Cleanups

* **`phase_2_unlocked` [DEPRECATED]:** Hardcoded phase-transition flags have been entirely purged from the engine. The ecosystem is now governed exclusively by the `Curriculum` and `CurriculumTier` objects, which cleanly pass parameters like `birds_active` and `spawn_radius` directly into the environment initialization. All logic is now natively Data-Oriented.

Here is the comprehensive update for your `master-codex-v17.md`. Based on the latest biological mechanics and Data-Oriented Design (DOD) refinements we just implemented, this acts as the **V17.1 (or V18.0) System Addendum**.

You can append this directly to the bottom of your existing codex, or integrate these sections into their respective categories (Physics, SNN Architecture, and Constraints).

---

# V17.1 Architecture & Ecosystem Update

## Part 1: Somatic Feedback & The Nervous System

### 1.1 The Delta-Trauma Sensor (Nociception)

Previously, the physical body (Numba physics engine) and the SNN brain were disconnected regarding physical damage. A worm could be eaten by a bird or grind against a wall without its neural network registering the damage, preventing the Amygdala and Dopamine systems from "unlearning" the behavior (The "Roomba Exploit" and "Blind-to-Death" loopholes).

* **Engine Implementation:** The engine now executes a **Delta-Trauma calculation** inside the mainland Python `step()` function. It records `previous_hp`, runs the Numba `fast_physics_step()`, and measures `damage_taken = previous_hp - current_hp`.
* **Neural Mapping:** Any positive damage delta is mapped directly to a dedicated internal nociceptor: `idx_pain_int`. A wall scrape (0.5 dmg) yields a tiny voltage sting, while a bird strike (50.0 dmg) violently maxes out the receptor at `1.0V`, triggering immediate Amygdala override and Locus Coeruleus arousal.

### 1.2 Parasympathetic Healing (Rest & Digest)

Worms now possess the biological ability to heal physical tissue damage, but it requires a strict physiological trade-off.

* **Engine Implementation:** If the VLPO Sleep Switch is engaged (`vlpo_state[0] == 1.0`), the worm regenerates `0.05` health per frame (capped at 100.0).
* **Thermodynamic Cost:** Cellular repair requires ATP. Healing directly subtracts `0.1` from the `stomach[0]` array per frame. This prevents the evolutionary algorithm from exploiting infinite free healing, forcing the organism to constantly weigh the risk of bleeding out against the risk of starving to death during recovery.

## Part 2: Predator Kinematics & Fair-Play Mechanics

### 2.1 Perimeter Spawning (Anti-Spawn-Camping)

To prevent RNG (Random Number Generation) from unfairly terminating successful lineages, predators are mathematically restricted from spawning inside the interior of the arena.

* **Engine Implementation:** When `spawn_predators` triggers in a new curriculum tier, birds are algorithmically assigned to the absolute edges of the map (Top, Bottom, Left, or Right boundary). This guarantees the worm has a "warning window" to process the olfactory/visual threat gradient and execute a defensive reflex before a strike occurs.

### 2.2 Post-Strike Digestion (Flee State)

Predators do not instantly chain-kill. Upon successfully dealing damage (stepping within `p_bird_kill` radius), the bird enters a Digest/Flee state (`birds_state = 3`). It violently reverses its velocity vector and ignores all targets for a set timer, simulating the time required to consume the bitten flesh and granting the surviving worm a brief window to escape or hide.

## Part 3: Advanced DOD Constraints (Codex Rules Addition)

*Append these to your existing "Core Technical & Engine Constraints" section:*

### 3.1 Strict Scalar vs. Array Namespace Decoupling

**Directive:** Global Curriculum switches (Scalars) and Physics Trackers (Arrays) must NEVER share the same variable name.

* **Rule:** Python's loose typing allows a boolean scalar (`birds_active = True`) to silently overwrite a Numba memory block (`self.birds_active = np.zeros(...)`), entirely breaking the C-compiler interface and turning UI visualizers "blind."
* **Implementation:** The overarching epoch flag is explicitly named `spawn_predators` (Curriculum), while the Numba tracking memory block is named `birds_active` (Physics).

### 3.2 Implicit Boolean Coercion in Numba

**Directive:** Avoid implicit boolean checks on floating-point values inside `@njit` blocks.

* **Rule:** Numba's `nopython` mode does not always safely coerce floats to booleans like standard Python.
* **Example:** Do not use `if pain_l or pain_r:`. Instead, explicitly evaluate the math: `if pain_l > 0.0 or pain_r > 0.0:`. This guarantees the C-compiler executes the abrasion damage logic identically across all hardware architectures.

---

### Addendum V18.0: The Chemical Compass & Sleep Architecture

**Part 1: The Four-Pillar Neuromodulator System**

The engine has abandoned implicit chemical gating in favor of four explicit, global Numba arrays that mathematically govern the SNN's state of mind.

Dopamine (dopamine[0]): The Reward Vector. Spikes on consumption. Triggers LTP (Synaptic Potentiation) by pushing weights away from zero.

Serotonin (serotonin[0]): The Resilience Vector. Maintains a Tonic baseline tied to daylight to fight Adenosine. Spikes on trauma to dampen Amygdala panic and triggers LTD (Synaptic Depression) by pulling weights toward zero.

Norepinephrine (norepinephrine[0]): The Panic Vector. Spikes violently on trauma and decays very slowly. Multiplies the Amygdala's threat perception to induce lingering paranoia.

Acetylcholine (acetylcholine[0]): The Attention Vector. Inversely proportional to Adenosine (Sleep Pressure). Acts as the ultimate gatekeeper for learning; if ACh is low (Brain Fog), effective learning rates drop to zero.

**Part 2: The Three-State Circadian Cycle**

Sleep is no longer a simple binary coma. It is a biologically accurate three-phase progression regulated by the coma_counter.

Phase 1: Awake (is_asleep = False)

Adenosine slowly accumulates based on energy expenditure.

Neuromodulators respond to environmental stimuli (Food = DA, Trauma = NE/5-HT).

Phase 2: NREM Deep Sleep (coma_counter < 200)

Global Atonia: All domains flooded with 1.0 GABA.

Vasomotion: NE detaches from the pain sensor and becomes an autonomous sine-wave oscillator.

Glymphatic Flush: metabolic_waste is cleared exclusively on the peaks of the NE sine wave.

ACh, DA, and 5-HT are silenced.

Phase 3: REM Sleep (coma_counter > 200)

The REM Split: NE and 5-HT remain at 0.0, but ACh spikes to 1.0 (Hyper-plasticity).

Selective Atonia: GABA is drained from the cognitive/hidden layers but remains maximized in the motor domains.

Dream Hallucinations: Nodes with high short-term node_traces spontaneously fire, triggering offline memory consolidation (LTP) safely inside the paralyzed body.


### 3.3 Dynamic Anatomy Generation (The JSON Source of Truth)###
**Directive: The Numba engine must remain entirely blind to the organism's physical structure.

* **Rule:** Python files (organism.py, brain.py) MUST NEVER hardcode integer indices to specific anatomical functions (e.g., idx_fear = 12).

* **Implementation:** The species.json file is the sole source of anatomical truth. organism.py must use dynamic unpacking (setattr) to map JSON nodes to strict biological variable names (e.g., idx_amygdala_cea), which are then passed positionally over the Numba bridge into fast_physics_step and brain_step.
