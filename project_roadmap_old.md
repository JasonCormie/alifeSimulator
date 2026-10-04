# 🧬 Neuro-Glial Engine: Master Project Roadmap

This document tracks the architectural, biological, and infrastructural evolution of the engine from a generational Genetic Algorithm to a continuous Artificial Life Simulation.

## PHASE 1: Technical Foundation & Cleanup
- [x] **Task 1.1:** Parameterize all hard-coded values in the Numba physics loop.

## PHASE 2: Environmental & Sensory Realism
- [x] **Task 2.1:** Decouple sensors from semantic labels ("Food" / "Bird").
- [x] **Task 2.2:** Multi-Entity Environments.

## PHASE 3: The Biological Leap
- [x] **Task 3.1:** Extended Physiological Genome.
- [x] **Task 3.2:** Nociception & The Amygdala (Pain Mechanism).
      *Notes:* Implemented pain barriers at walls, non-lethal AOE bird strikes with "Hit and Run" behaviors, and automated Amygdala-driven global Short-Term Depression (STD) vesicle overrides.
- [x] **Task 3.3:** Synaptic Overproduction & Trophic Starvation.
      *Notes:* Replaced the hardcoded 1000-frame apoptosis sweep with an emergent biological model. Worms now spawn with 100% dense, chaotic brains (Synaptic Overproduction). Astrocytes continuously evaluate eligibility traces, feeding active hidden neurons neurotrophic factors and starving inactive ones until they undergo natural apoptosis (Astrocyte Capitalism). Split monolithic pain into Touch (Exteroceptive), Pain (Exteroceptive), and Internal Cramps (Interoceptive).
- [x] **Task 3.4:** The Spinal Reflex Arc.
      *Notes:* Punched holes in the Anatomy Stencil to allow Nociceptors direct motor access, allowing the evolution of 1-frame spinal cord flinches.
## PHASE 4: Neuromodulation & Homeostatic Drives
*Transitioning from reactive machines to goal-oriented biological agents capable of delayed gratification and risk-assessment.*

- [X] **Task 4.1: The Hypothalamic Anchor (Homeostasis).**
      *Notes:* Introduce a Hypothalamus node to track internal metabolic states (e.g., stomach emptiness, energy reserves). Implement competitive inhibition between the Hypothalamus (Hunger/Drive) and the Amygdala (Fear/Suppression). This will generate emergent **Risk-Sensitive Foraging**: a starving worm will suppress its Amygdala to push through a pain barrier for food, whereas a sated worm will flee.
- [X] **Task 4.2: 3-Factor Learning & Dopaminergic Broadcasts.**
      *Notes:* Solve the distal reward problem. Introduce a global "Dopamine" neuromodulator that spikes upon consummatory events (eating). Combine this with the existing Astrocyte eligibility traces to retroactively reinforce the exact sequence of motor decisions that led to the reward (Neo-Hebbian 3-Factor Learning: Pre-synaptic + Post-synaptic + Reward).
- [X] **Task 4.3: Lineage Viability Culling (The Adam Filters).**
      *Notes:* Decoupled global training time (`generation`) from local evolutionary time (`lineage_age`) to create strict viability filters. Implemented an Early Cull (Gen 25) to purge brain-dead seeds, and a Late Cull (Gen 1500) to purge lineages stuck in local minima (the "Zoolander" loop), preventing the engine from wasting compute cycles.
- [ ] **Task 4.4: Amygdalar Sub-Division (BLA & CeA).**
      *Notes:* Split the monolithic Amygdala into the Basolateral Amygdala (BLA) for sensory-threat association, and the Central Nucleus (CeA) for the physiological response (the GABA flood). This separates the *detection* of fear from the *reaction* to fear, allowing the worm to learn contextual danger rather than just relying on hardcoded pain receptors.
- [ ] **Task 4.5: Open-Ended Reproduction (The ALife Sandbox).**
      *Notes:* Retire `evaluate_worm()` and the Triathlon. With homeostasis and distal learning active, the engine becomes a continuous sandbox. If a worm eats enough surplus energy, it divides its stomach, mutates its DNA, and spawns a child entity directly into the active environment array.
- [ ] **Task 4.6: Phylogenetic Staging.**
      *Notes:* Implement tier-based champion storage and mutation masking.
## PHASE 5: Architectural Decoupling & Componentization
*Notes:* Transition the codebase from a hardcoded "Worm Simulation" into a generalized "Artificial Life Framework" by decoupling the physical engine from the entity definitions. This requires implementing a "Builder Pattern" to maintain Numba's Zero-Allocation constraints while allowing Object-Oriented modularity in Python.

- [X] **Task 5.1: Curriculum & Staging Extraction.**
      *Notes:* Move all `PHASE_X_THRESHOLD`, mutation multipliers, and tier logic out of `headless.py` and `config.py` into a dedicated `curriculum.py` module. This will allow the loading of distinct JSON or YAML training curriculums (e.g., `predator_evasion_curriculum.json` vs. `maze_navigation_curriculum.json`).
- [X] **Task 5.2: Organism Blueprint Decoupling.**
      *Notes:* Create an `Organism` base class that encapsulates neural anatomy (`NODE_LABELS`, `MOTOR_NODES`, `ANATOMY_MASK`) and physiological genome boundaries (`PHYSIO_MAX`, `PHYSIO_MIN`). This allows the engine to train entirely different creatures (e.g., a multi-jointed spider vs. a chemical-sensing worm) without touching the core evolutionary math.
- [X] **Task 5.3: Environment & Hazard Componentization.**
      *Notes:* Extract the hardcoded "Food" and "Bird" arrays out of the Numba logic. Define a generic `Environment` class that manages arbitrary entities (Hazards, Resources, Walls) and automatically compiles them into flat NumPy spatial buffers for the Numba physics loop.
- [X] **Task 5.4: The Simulator Engine (The Array Compiler).**
      *Notes:* Refactor `worm_engine.py` into a generic `Simulator` class. It will accept an `Organism` object and an `Environment` object, automatically flatten their attributes into 1D Numba-compatible C-arrays, and execute the raw physics fast-loop.

## PHASE 6: Scale & Distribution
- [ ] **Task 6.1:** Distributed Processing Architecture (LAN UDP Server/Client).
      *Notes:* Implement a Server-Authoritative Continuous Simulation. Decouple 60Hz Numba physics from 10Hz Python network brain-ticks to prevent context-switching overhead.
- [ ] **Task 6.2:** Federated Pre-training ("Local Offline Mode").
- [ ] **Task 6.3:** Automated Installer Scripts

## PHASE 5: The 2D World Migration (COMPLETED)
- [X] **Task 5.1: The 2D Spatial Upgrade.**
      *Notes:* Upgraded all 1D arrays (`worm_x`, `foods_x`) to 2D NumPy arrays (`_x` and `_y`). Replaced linear distances with `np.hypot` and implemented full differential drive rotation (`motor_l` vs `motor_r`).
- [X] **Task 5.2: 2D Hazards & Curriculums.**
      *Notes:* Implemented 2D curriculum spawning (360-degree training wheels) and upgraded the avian hazard to the "One Bite" 2D mechanic (30% neuro-trauma and instant fly-away).
- [X] **Task 5.3: Visualizer Sub-stepping.**
      *Notes:* Implemented Temporal Anti-Aliasing (Sub-stepping) in `headed.py` to decouple the 60Hz physics loop from the visual frame rate, ensuring smooth 2D gliding.

## PHASE 6: Distributed Lifelong Learning (The MMO Ecosystem)
- [X] **Task 6.1: Basic MMO Infrastructure (Inference Mode).**
      *Notes:* Built `server.py` and `client.py` using UDP sockets. The server acts as a dumb physics authority, while clients run "frozen" inference on champion `.npz` weights.
- [ ] **Task 6.2: The Numba Brain/Universe Decoupling.**
      *Notes:* Surgically split `fast_physics_step` into two isolated functions: `universe_step` (Runs on Server: physics, raycasts, collisions) and `brain_step` (Runs on Client: neurochemistry, calcium spikes, dopamine learning).
- [ ] **Task 6.3: The Fat Client.**
      *Notes:* Upgrade `client.py` to run the full `brain_step`. The client receives a "Sensory Packet" from the server, triggers local dopamine based on those senses, updates its local weight matrix in real-time, and sends motor outputs back to the server.
- [ ] **Task 6.4: Social Evolution (Saving State).**
      *Notes:* Implement a save-state hook in `client.py` so that when a client disconnects, its dynamically altered `weights` are saved back to disk. Organisms can now learn from other player's organisms and remember it the next day.
