# Neuro-Glial Artificial Life Engine (ALife)

> **A biophysically grounded, high-performance artificial life simulation engine driven by Spiking Neural Networks (SNNs), astrocytic syncytium metabolism, and multi-tier phylogenetic evolution.**

---

## Table of Contents
1. [Project Overview & Purpose](#project-overview--purpose)
2. [Biological & Architectural Principles](#biological--architectural-principles)
3. [Environment Setup & Installation](#environment-setup--installation)
4. [Repository Structure](#repository-structure)
5. [The Evolutionary Curriculum (Tiers 0–5)](#the-evolutionary-curriculum-tiers-05)
6. [Command Manual (Man-Page Reference)](#command-manual-man-page-reference)
   - [runners/headless.py](#runnersheadlesspy1---headless-evolutionary-trainer)
   - [runners/headed.py](#runnersheadedpy1---forensic-graphical-visualizer)
   - [inspect_dna.py](#inspect_dnapy1---dna-forensics--ontogenetic-auditor)
   - [plot_evolution.py](#plot_evolutionpy1---evolutionary-progress-plotter)
   - [server.py](#serverpy1---authoritative-mmo-physics-server)
   - [client.py](#clientpy1---autonomous-mmo-biological-client)
   - [spectator.py](#spectatorpy1---god-mode-lan-spectator)
   - [reset_sim.sh](#reset_simsh1---mass-extinction--purge-utility)
   - [makemd.sh](#makemdsh1---codebase-concatenator)
7. [Verification & Testing](#verification--testing)
8. [Reference Documentation](#reference-documentation)

---

## Project Overview & Purpose

The **Neuro-Glial Artificial Life Engine** departs fundamentally from conventional Machine Learning paradigms. Instead of optimizing loss functions via backward automatic differentiation, backpropagation, or reinforcement learning gradients, it simulates authentic, biologically constrained organisms navigating continuous 2D/3D physics environments.

Organisms possess morphology-driven nervous systems composed of:
* **Heterogeneous Spiking Neurons:** Leaky Integrate-and-Fire (LIF), Exponential Integrate-and-Fire (EIF), Bursting Central Pattern Generators (CPGs), Analog Retinotopic Photoreceptors, and Starburst Amacrine Cells.
* **Astrocytic Syncytium & Glial Capitalism:** A metabolic tripartite glial network that audits synaptic usage, allocates finite ATP from the gut, imposes "trophic starvation" on unused circuits, and clears metabolic waste during sleep.
* **Biophysically Local Plasticity:** Three-factor Neo-Hebbian Spike-Timing-Dependent Plasticity (STDP), Synaptic Tagging and Capture (STC), and Synaptic Homeostasis Hypothesis (SHY) downscaling during NREM sleep.
* **Global Neuromodulation (ARAS):** Volume transmission of Dopamine (reward/LTP), Serotonin (harm aversion/LTD), Norepinephrine (vigilance/panic), Acetylcholine (attention/plasticity), GABA (inhibition/paralysis), and Orexin (starvation-gated focus).
* **Hippocampal Dentate Gyrus Microcircuitry:** Sparse pattern separation via mature granule cells, adult neurogenesis via hyper-excitable adult-born granule cells (abGCs), and biophysically isolated recurrent feedback via Hilar Mossy Cells.
* **Active Biomechanics & Ontogeny:** Evolving ontogenetic lifespans where passive yolk absorption is restricted to embryonic development, and active jaw biting (`OUT_BITE`) is mandatory for juvenile adolescence and adulthood.

Evolution progresses through a structured **Phylogenetic Curriculum** (Tiers 0–5) using an aggressive Branch-and-Bound genetic algorithm that prunes stagnant lineages and selects champions evaluated over three distinct stochastic lives (The Triathlon).

---

## Biological & Architectural Principles

### 1. Data-Oriented Design (DoD) & Numba C-Speed Execution
* **Zero Allocations in the Fast Loop:** Core physics and neural routines in `core/physics_engine.py`, `core/physiology_engine.py`, and `systems/simulator.py` compile via Numba `@njit(fastmath=True, nogil=True)`. Arrays are pre-allocated in Python, passed into C signatures, and re-used via `.fill(0.0)`.
* **1D Contiguous Buffers:** Spatial matrices, synaptic connectivity, and metabolic pools are flattened into 1D NumPy float64 buffers navigated via offset strides.
* **Decoupled Dual Loops:** Fast electrical spiking (60 Hz sub-frames) runs independently from slow metabolic astrocyte diffusion and gap-junction transmission (10 Hz).

### 2. Strict Biological Guardrails
* **Dale's Principle:** Neurons are born strictly Excitatory or Inhibitory and cannot invert their sign across their lifespan.
* **Anatomical Masking & Blood-Brain Barrier:** Direct sensory-to-motor shortcuts are blocked by `flat_anatomy_mask` (with an intentional nociceptive spinal reflex bypass for instantaneous 1-frame flinches).
* **Biophysics Profile Connectivity Isolation:** Strict anatomical masking in `_generate_blood_brain_barrier` enforces biophysical segregation:
  - `HILAR_MOSSY_CELL` (Type 4) connects strictly and bidirectionally *only* to/from `DG_GRANULE_CELL` (Type 3).
  - `ANALOG_PHOTORECEPTOR` (Type 1) strictly projects to ipsilateral `SAC_DUAL_TRANSMITTER` (Type 2), blocking non-retinal mGluR6 ON/OFF cascades.
  - `DG_GRANULE_CELL` (Type 3) direct recurrent excitation is severed ($DG \rightarrow DG = 0$), forcing recurrence through the Hilar loop to preserve sparse pattern separation.
  - `CPG_BURST_OSCILLATOR` (Type 5) cannot project ascending connections into the Hippocampus or Retinas.
  - Interocular retinal insulation: Retinotopic visual layers (`RETINA`, `SAC`, `VISUAL_CORTEX`, `SSC`) are strictly insulated from contralateral visual layers to prevent aberrant interocular cross-talk before tectal integration.
  - Superior Colliculus laminar routing: Midbrain tectal nodes (`SSC_SUPERFICIAL`, `ISC_INTERMEDIATE`, `DSC_DEEP`) enforce strict laminar sensorimotor routing from visual inputs to ballistic motor outputs.
  - Bilateral mechanoreceptive reflexes: Both `TOUCH_L` and `TOUCH_R` whiskers form monosynaptic spinal reflex bypasses to motor actuators for sub-millisecond turning flinches.
  - Motor actuator isolation (Final Common Pathway): Direct recurrent synapses between motor nodes (`OUT_*`, `OUT_L`, `OUT_R`, `OUT_BITE`) are permanently zeroed (`mask[np.ix_(self.motor_nodes, self.motor_nodes)] = 0.0`), preventing positive feedback bistable latching and runaway straight-line thrust.
* **Olfactory Contrast Normalization & Hill Receptor Kinetics:** Physical multi-source chemical concentration sums at bilateral nostrils are pooled into an ambient background baseline $I_{\text{ambient}}$ governed by Hill receptor saturation ($K_d = 0.30$) and amplified by 1.5x periglomerular lateral inhibition. This prevents sensory saturation plateaus in dense resource clusters and provides reliable 5%–9% stereoscopic steering contrast across nostrils.
* **Spike-Frequency Adaptation (SFA) & Motor Refractory Kinetics:** Neurons accumulate `neuron_fatigue` ($+0.05$ per spike up to $0.40$), raising effective threshold ($p_{\text{act\_thresh}} + \text{fatigue}$). Motor actuator neurons are fully subject to biological SFA, have a 1-frame repolarization refractory lockout (`refractory_timers = 1.0`), and consume motor domain ATP (`adenosine_pool += 0.05`), forcing burst-and-glide or rhythmic steering dynamics.
* **Syncytial Partitioning & Glial Barriers:** Astrocytic gap junction networks (`_build_syncytium_matrix`) are partitioned by `node_biophysics_type`:
  - Retinal Müller glia (`ANALOG_PHOTORECEPTOR`, `SAC_DUAL_TRANSMITTER`) form an isolated retinal syncytium.
  - Hippocampal Glia Limitans isolates `DG_GRANULE_CELL` and `HILAR_MOSSY_CELL` (`CORE1/2/3`) into an exclusive hippocampal loop, blocking gap junctions to `SPINAL_REFLEX` and motor domains.
  - Locomotor CPG domains (`CPG_BURST_OSCILLATOR`) are decoupled from cognitive and sensory astrocytes.
* **Amygdala Fear Gating Partitioning:** Amygdala threat-induced ambient GABA pulses are gated via `fear_domains_mask`:
  - Full Cognitive & Limbic Core (`DG_GRANULE_CELL`, `HILAR_MOSSY_CELL`, `SOMATOSENSORY`, associative interneurons) is transiently suppressed during acute predator panic to halt exploratory overthinking.
  - Amygdala fear nodes (`idx_amygdala_bla`, `idx_amygdala_cea`) are protected from ambient GABA shutdown, ensuring life-or-death alarms stay responsive during high background GABA tone.
  - Motor actuators (`OUT_*`), Central Pattern Generators (`OUT_M`), Spinal Reflexes (`SPINAL_REFLEX`), and Retinas are strictly excluded, preserving instantaneous escape locomotion.
* **Nitric Oxide (NO) Retrograde Gas Signaling:** Active postsynaptic sites ($Ca^{2+} > 0.4$) synthesize membrane-permeable Nitric Oxide gas, which diffuses across extracellular volume to stimulate presynaptic cGMP and heterosynaptically potentiate local plasticity tags.
* **2.5D Modular PCI Topology:** Neurons are partitioned across a compacted $16 \times 16$ Subcortical Motherboard and three $16 \times 16$ vertical PCI Daughterboards (`CARD_VIS_L`, `CARD_VIS_R`, `CARD_COG_DG`) linked via 16-pin connector buses with strict anti-tunneling metrics, reducing Euclidean wiring tax by 4x.
* **Genomic Parameter Purity:** No hardcoded trait fallbacks are permitted. Ontogenetic milestones (Embryonic duration `physio_dna[18]`, Juvenile duration `physio_dna[19]`) flow strictly from the individual's genome.

---

## Environment Setup & Installation

### System Requirements
* **Operating System:** Linux (Ubuntu 20.04+, Debian 11+, Arch, Fedora).
* **Python:** Python 3.10 to 3.13 (recommended: Python 3.11 or 3.12 with Numba support).
* **Graphics / Audio:** SDL2 / X11 / Wayland (for PyGame visualization).
* **Compiler / Toolchain:** LLVM toolchain required by Numba / llvmlite.

### 1. Clone the Repository
```bash
git clone https://github.com/JasonCormie/alifeSimulator.git
cd alifeSimulator
```

### 2. Create and Activate a Virtual Environment
```bash
python3 -m venv ~/.venvs/alife
source ~/.venvs/alife/bin/activate
```

### 3. Install Core Dependencies
Install the required packages using `pip`:
```bash
pip install --upgrade pip setuptools wheel
pip install numpy numba pygame matplotlib PyQt6 pytest
```

### 4. Verify Installation
Run the test suite to ensure Numba JIT compilation, NumPy linear algebra, and simulation kernels compile properly:
```bash
python test_juvenile_bite_feeding.py
python test_cognitive_partition.py
```
Expected output:
```
🎉 ALL ONTOGENETIC FEEDING MECHANICS TESTS PASSED!
🎉 ALL COGNITIVE PARTITION SPECIALIZATION TESTS PASSED!
```

---

## Repository Structure

```
├── client.py                 # Autonomous MMO biological client (60Hz SNN)
├── server.py                 # Authoritative MMO UDP physics server (10Hz)
├── spectator.py              # God-mode real-time LAN spectator (PyGame)
├── inspect_dna.py            # Genome forensic auditor & DNA inspector
├── plot_evolution.py         # Evolution progress plotter (CSV -> PNG)
├── reset_sim.sh              # Simulation extinction & cache wipe utility
├── makemd.sh                 # Engine source concatenator (generates combined.md)
├── master-codex-v22.md       # Authoritative biological codex & AI context anchor
├── glossary.md               # Scientific glossary of all biological systems
├── species_org_v10.json      # Full 4-card 2.5D morphological blueprint schema (active)
├── species_org_v7_3.json     # Classic flat 2D 1024-node morphological blueprint schema
├── core/                     # High-performance JIT simulation kernels
│   ├── physics_engine.py     # Kinematics, collisions, predators, raycasts, sensors
│   ├── physiology_engine.py  # Spiking LIF/EIF, STDP, astrocytes, monoamines, sleep
│   ├── cognitive_engine.py   # Continuous Dentate Gyrus & Hilar Mossy cell equations
│   ├── vision_engine.py      # Analytical 3D raycasting & retinal dark current
│   ├── curriculum.py         # Tier definitions, node unlocks & target hurdles
│   └── genetics.py           # DNA generation, mutation, & crossover operators
├── models/                   # Structural blueprints & schemas (Pure data)
│   ├── organism.py           # OrganismBlueprint, Blood-Brain Barrier, anatomical masks
│   └── environment.py        # EnvironmentBlueprint, spatial boundaries, entity caps
├── runners/                  # Primary execution harnesses
│   ├── headless.py           # Multi-threaded evolutionary trainer
│   └── headed.py             # PyGame forensic visualizer & 3-panel monitor
├── systems/                  # Infrastructure & communication services
│   ├── evolution_engine.py   # Universal branch-and-bound evolutionary engine
│   ├── simulator.py          # WormEnvironment wrapper & step orchestrator
│   ├── telemetry.py          # CSV logging & diagnostic monitors
│   ├── state_manager.py      # Pickle & NPZ serialization for champions/ancestry
│   ├── mmo_protocol.py       # UDP packet structs and binary protocols
│   └── ipc_shm.py            # Zero-copy POSIX shared memory ring buffers
├── partitions/               # Microservice architectural processes
│   ├── visual_partition.py   # Retinotopic visual cortex worker
│   ├── cognitive_core.py     # Hippocampal cognitive partition worker
│   └── motor_hub.py          # Motor actuation & spinal reflex worker
├── champions/                # Directory storing saved tier champion genomes (.npz)
└── history/                  # Directory storing evolution CSV logs (git-ignored)
```

---

## The Evolutionary Curriculum (Tiers 0–5)

Lineages evolve through escalating phylogenetic milestones defined in `core/curriculum.py`:

| Tier | Name | Key Hardware Unlocked | Behavioral Challenge | Target Hurdle |
|:---:|:---|:---|:---|:---:|
| **0** | **Primordial Chemotaxis** | Olfactory bulbs (`SMELL_FOOD`), Thrusters (`OUT_L`, `OUT_R`), Active Jaw (`OUT_BITE`), Subcortical Reflex (`SPINAL_REFLEX`) | Forage scattered food; learn active jaw biting; avoid starvation. | 1,000 frames |
| **1** | **Circadian Homeostasis** | Central Pattern Generator (`CPG_PACEMAKER`), SCN Master Clock, Thermal Receptors (`TEMP_HOT/COLD`) | Adapt to day/night cycles; avoid thermal extremes; maintain ATP balance. | 1,500 frames |
| **2** | **Spatial Somatosensation** | Whiskers (`TOUCH_L/R`), Retinotopic Vision Slices (`EYE_L/R`), Early Nociceptors (`PAIN_L/R`) | Tactile obstacle navigation; whisker-guided prey detection; wall flinching. | 2,000 frames |
| **3** | **Predator Evasion** | Amygdala (`AMYGDALA_BLA`, `AMYGDALA_CEA`), Avian Raptor Odor (`SMELL_BIRD`), Delta-Trauma Sensors | Detect raptor scent shadows; freeze or flee; survive perimeter bird strikes. | 3,000 frames |
| **4** | **Metabolic Autonomy** | Hypothalamic Orexin (`HUNGER_HYPOTHALAMUS`), Satiety (`SATED`), Stomach Cramp Sensors | Coordinate NREM/REM sleep cycles; sleep-driven glymphatic waste flush. | 4,000 frames |
| **5** | **Proto-Sociality** | Conspecific Pheromone Sensors (`SMELL_BOTS`), Oxytocin (OXT) Receptors, Oviposition Activation | Conspecific approach; social buffering; egg laying and nest protection. | 5,000 frames |

---

## Command Manual (Man-Page Reference)

---

### `runners/headless.py(1)` - Headless Evolutionary Trainer

#### NAME
`runners/headless.py` — Multi-threaded branch-and-bound evolutionary training engine.

#### SYNOPSIS
```bash
python runners/headless.py [--tier TIER] [--species SPECIES_PATH] [--seed SEED] [--screen-seeds N] [--telemetry]
```

#### DESCRIPTION
`headless.py` executes headless evolutionary training. It instantiates the `UniversalEvolutionEngine` and evaluates candidate genomes in parallel across CPU cores.

Each candidate undergoes **The Triathlon**: it is tested across 3 independent stochastic lifetimes, and its fitness score is the **Median** frames lived. If a candidate lineage stagnates, the engine executes ancestral rollbacks with exponential patience decay. When a lineage clears the tier's target hurdle, the champion genome is saved to `champions/tier_{tier}_best.npz`.

An exclusive file lock (`headless.lock`) prevents multiple simultaneous training sessions from corrupting state.

#### OPTIONS
* `--tier <int>`  
  The curriculum tier to train (0 to 5). Defaults to `0`.
* `--species <path>`  
  Path to the species JSON blueprint schema. Defaults to `species_org_v7_3.json` (supports `species_org_v10.json`).
* `--seed <int>`  
  Deterministic lineage seed for Tier 0 initialization and phylogenetic inheritance across tiers. If omitted, inherits persisted lineage seed or rolls a random seed.
* `--screen-seeds <int>`  
  Pre-flight diagnostic mode: audits $N$ random candidate seeds for structural viability, CPG-to-motor pathways, sensory reachability, and baseline triathlon performance, outputting a ranked leaderboard without starting evolution.
* `--telemetry`  
  Enables verbose diagnostic telemetry logging to `diagnostic_telemetry.csv`.

#### ARTIFACTS READ / WRITTEN
* **Reads:** `evolution_state.pkl` (if resuming previous lineage).
* **Writes:** `champions/tier_{tier}_best.npz` (upon setting a new record or clearing the tier).
* **Writes:** `history/history_tier_{tier}.csv` (generation, batch best, EMA target, lineage average).
* **Locks:** `headless.lock`.

#### EXAMPLES
Train Tier 0 with deterministic lineage seed and v10 species:
```bash
python -m runners.headless --tier 0 --species species_org_v10.json --seed 148047
```
Screen 25 random candidate seeds for Tier 0 viability before committing compute:
```bash
python -m runners.headless --tier 0 --species species_org_v10.json --screen-seeds 25
```
Train Tier 2 using explicit species blueprint and telemetry logging:
```bash
python runners/headless.py --tier 2 --species species_org_v7_3.json --telemetry
```

---

### `runners/headed.py(1)` - Forensic Graphical Visualizer

#### NAME
`runners/headed.py` — Real-time PyGame forensic visualizer and neural debugger.

#### SYNOPSIS
```bash
python runners/headed.py [--tier TIER] [--species SPECIES_PATH] [--three-panel] [--shm-monitor ID]
```

#### DESCRIPTION
`headed.py` loads a saved champion genome or initializes a baseline organism in a graphical PyGame sandbox. It renders physical kinematics (body segments, food items, predators, eggs, scent gradients) alongside real-time neural monitors (synaptic firing, calcium influx, monoamine levels, and retinotopic views).

Supports both the classic 2D flat grid view and the **2.5D Isometric 3D Visualizer with PCI Daughterboards**, rendering upright vertical cards (`CARD_VIS_L`, `CARD_VIS_R`, `CARD_COG_DG`), illuminated 16-pin connector buses, and live "Ghost Slots".

Runs strictly in read-only forensic debug mode—physics constants cannot be overridden in this runner.

#### OPTIONS
* `--tier <int>`  
  The curriculum tier environment to visualize (0 to 5). Defaults to `0`.
* `--species <path>`  
  Path to species JSON blueprint schema. Defaults to `species_org_v7_3.json` (supports `species_org_v10.json` for 2.5D 4-card architecture).
* `--three-panel`  
  Boot directly into Three-Panel Anatomical Display mode (Visual Cortex, Cognitive Core, Motor Hub).
* `--shm-monitor <id>`  
  Attach as a zero-copy observer to an external organism running in POSIX shared memory (`/dev/shm`).

#### INTERACTIVE KEYBINDINGS
| Key | Action | Description |
|:---:|:---|:---|
| **`1`** | **Toggle Left Visual Card:** | Toggles `CARD_VIS_L` between active 3D PCI card and Motherboard Ghost Slot. |
| **`2`** | **Toggle Right Visual Card:** | Toggles `CARD_VIS_R` between active 3D PCI card and Motherboard Ghost Slot. |
| **`3`** | **Toggle Cognitive DG Card:** | In isometric mode, toggles `CARD_COG_DG` (Dentate Gyrus / Hippocampus); in 2D mode, toggles 3-panel display. |
| **`0`** | **Motherboard Only Mode:** | Collapses all 3 daughterboard cards to inspect subcortical chassis & slot traffic. |
| **`Q` / `E`** | **Orbit Camera (90°):** | Rotates the 3D isometric viewpoint by 90° CCW (`Q`) or 90° CW (`E`). |
| **`I`** | **Toggle 2D / 2.5D Projection:** | Switches between 2.5D Isometric 3D View and classic 2D Flat Grid View. |
| **`P`** | **Toggle Panel Layout:** | Toggles between Full Brain Network Diagram and Three-Panel Anatomical Partition Layout. |
| **`V` / `C`** | **Toggle Retinoscopic View:** | Toggles mini Stereoscopic Vision Retinotopic Heatmaps (2x 8x8 grids). |
| **`F`** | **Toggle Fast Mode:** | Switches between real-time frame rate (60 FPS) and uncapped CPU simulation speed. |
| **`ESC` / Window Close** | **Exit:** | Safely closes the visualizer. |

#### EXAMPLES
Visualize species v10 in 2.5D isometric mode:
```bash
python runners/headed.py --species species_org_v10.json
```
Launch directly in 3-panel anatomical mode:
```bash
python runners/headed.py --tier 3 --three-panel
```

---

### `inspect_dna.py(1)` - DNA Forensics & Ontogenetic Auditor

#### NAME
`inspect_dna.py` — Forensic autopsy utility for champion genomes.

#### SYNOPSIS
```bash
python inspect_dna.py [--tier TIER] [--species SPECIES_PATH] [--file PATH.NPZ] [--seed SEED]
```

#### DESCRIPTION
`inspect_dna.py` performs deep structural inspection on saved `.npz` champion genomes. It analyzes:
* Synaptic weight distribution and network sparsity percentage (>80–90%).
* Dale's Principle compliance (zero sign inversions).
* Cajal's wiring economy: Grey Matter radial cutoff vs. White Matter Euclidean distance tax.
* The 20-gene Unified Physiology Genome values (learning rate, metabolism, ontogenetic durations).
* Biophysics profile connectivity isolation (Hilar Mossy Cell $\leftrightarrow$ DG Granule Cell purity).
* Blood-Brain Barrier & Motor Actuator Isolation (zero non-reflex sensory-to-motor leaks and zero motor-to-motor recurrent latch synapses).
* Microservice axonal partition distribution (Visual, Cognitive, Motor).

#### OPTIONS
* `--tier <int>`  
  The curriculum tier champion to inspect (`champions/tier_{tier}_best.npz`). Defaults to `0`.
* `--species <path>`  
  Path to species JSON blueprint schema. Defaults to `species_org_v7_3.json` (auto-detects and switches if schema dimensions mismatch).
* `--file <path>`  
  Explicit path to a `.npz` genome file (overrides `--tier`).
* `--seed <int>`  
  Lineage seed override for blueprint generation and phylogenetic binding.

#### EXAMPLES
Inspect Tier 0 champion bound to lineage seed:
```bash
python inspect_dna.py --tier 0 --species species_org_v10.json --seed 148047
```
Inspect a specific genome file:
```bash
python inspect_dna.py --file champions/tier_2_best.npz --species species_org_v7_3.json
```

---

### `plot_evolution.py(1)` - Evolutionary Progress Plotter

#### NAME
`plot_evolution.py` — Matplotlib charting utility for training telemetry.

#### SYNOPSIS
```bash
python plot_evolution.py [--tier TIER] [--window ROLLING_WINDOW]
```

#### DESCRIPTION
Reads `history/history_tier_{tier}.csv` generated during training and generates a high-resolution graph showing:
1. **Batch Best (Triathlon Minimum):** Raw peak fitness per batch.
2. **Global High Watermark (EMA):** Exponential moving target hurdle.
3. **Lineage Average:** Rolling average across evaluated ancestors.

Saves a static image (`evolution_chart_tier_{tier}.png`) and displays an interactive Matplotlib window.

#### OPTIONS
* `--tier <int>`  
  Curriculum tier to plot. Defaults to `0`.
* `--window <int>`  
  Rolling window size for fallback lineage average calculation. Defaults to `50`.

#### EXAMPLES
Plot progress for Tier 0:
```bash
python plot_evolution.py --tier 0
```

---

### `server.py(1)` - Authoritative MMO Physics Server

#### NAME
`server.py` — Authoritative multi-agent UDP physics and ecosystem server.

#### SYNOPSIS
```bash
python server.py
```

#### DESCRIPTION
The authoritative server hosts multi-agent ecosystems over UDP (port `5555`).
* **Physics Referee:** Runs `multiplayer_physics_step()` at 10 Hz with 6 internal sub-frames (60 Hz kinematics).
* **Blind to Neural Chemistry:** Computes spatial coordinates, boundary collisions, food consumption, predator strikes, and egg incubation without simulating internal SNN brains.
* **Egg Incubation & Adoption:** Manages eggs deposited by adult organisms (`OP_EGG_LAY`), handles incubation timers, predator attacks on eggs, and adoption packets (`OP_ADOPT_EGG`).

#### ENVIRONMENT / CONSTANTS
* Port: `5555` (UDP)
* Max Clients: 16
* Tick Rate: 10 Hz

#### EXAMPLES
Start the server:
```bash
python server.py
```

---

### `client.py(1)` - Autonomous MMO Biological Client

#### NAME
`client.py` — Biological host client running SNN brains and streaming actuator intents.

#### SYNOPSIS
```bash
python client.py [--id ID] [--dna DNA_PATH] [--schema SCHEMA_PATH] [--server IP] [--port PORT] [--tier TIER]
```

#### DESCRIPTION
`client.py` instantiates an autonomous organism connected to an authoritative `server.py` instance.
* Runs internal 60 Hz SNN neural physics and astrocyte syncytium loops locally.
* Gathers sensory telemetry from incoming UDP server state packets (`OP_TICK`).
* Integrates 6 biological sub-frames per network tick, accumulating motor spikes into analog thruster and biting intents transmitted back to the server.
* Supports **Localized Intra-Lifetime Plasticity**: saves updated weights back to the local `.npz` file upon exit, preserving learned behaviors across sessions.

#### OPTIONS
* `--id <int>`: Client entity identifier. Defaults to `1`.
* `--dna <path>`: Path to initial `.npz` champion genome. Defaults to `champions/tier_0_best.npz`.
* `--schema <path>`: Path to species JSON schema. Defaults to `species_org_v1.json`.
* `--server <ip>`: Server IP address. Defaults to `127.0.0.1`.
* `--port <int>`: Server UDP port. Defaults to `5555`.
* `--tier <int>`: Curriculum tier. Defaults to `0`.

#### EXAMPLES
Connect an organism using Tier 0 champion DNA:
```bash
python client.py --id 1 --dna champions/tier_0_best.npz --schema species_org_v7_3.json
```

---

### `spectator.py(1)` - God Mode LAN Spectator

#### NAME
`spectator.py` — Real-time PyGame spectator client for MMO ecosystems.

#### SYNOPSIS
```bash
python spectator.py
```

#### DESCRIPTION
Connects to `server.py` via UDP as a spectator (`OP_SPECTATOR = 5`). Renders a top-down God Mode view of the entire shared arena:
* Worms, headings, velocity vectors, and health status bars.
* Scattered food caches.
* Avian predator trajectories and strike zones.
* Physical eggs and remaining incubation countdowns.
* Real-time HUD showing connected client counts, active entities, and ambient temperatures.

#### INTERACTIVE CONTROLS
* **`H`**: Toggle HUD telemetry overlay.
* **`ESC` / Close Window**: Exit spectator.

#### EXAMPLES
Launch spectator:
```bash
python spectator.py
```

---

### `reset_sim.sh(1)` - Mass Extinction & Purge Utility

#### NAME
`reset_sim.sh` — Interactive script to wipe training ancestry and start fresh.

#### SYNOPSIS
```bash
./reset_sim.sh
```

#### DESCRIPTION
Prompts for user confirmation `(y/N)` before executing a complete reset of the training state:
* Removes `evolution_state.pkl` (ancestry memory and stagnation counters).
* Removes `champions/` directory and saved champion `.npz` files.
* Removes `history/history_tier_*.csv` telemetry logs.
* Removes `headless.lock` and Python `__pycache__` directories.

#### EXAMPLES
```bash
chmod +x reset_sim.sh
./reset_sim.sh
```

---

### `makemd.sh(1)` - Codebase Concatenator

#### NAME
`makemd.sh` — Concatenates engine source files into `combined.md`.

#### SYNOPSIS
```bash
./makemd.sh
```

#### DESCRIPTION
Reads all primary source files across `/core/`, `/models/`, `/runners/`, and `/systems/` and concatenates them with file headers into `combined.md`. Used to synchronize LLM and AI assistant contexts with the live repository state.

#### EXAMPLES
```bash
./makemd.sh
```

---

## Verification & Testing

The repository contains automated unit and integration tests verifying individual biological modules and physics constraints:

```bash
# Run juvenile active bite feeding test (Ontogenetic maturation gate)
python test_juvenile_bite_feeding.py

# Run cognitive core partition specialization test (Dentate Gyrus & Hilar cells)
python test_cognitive_partition.py

# Run all test scripts sequentially via bash
for test_file in test_*.py; do
    echo "Running $test_file..."
    python "$test_file" || exit 1
done
```

### Core Verification Tests:
* `test_species_org_v10.py`: Verifies full 4-card 2.5D architecture, 16-pin slot buses, compacted $16 \times 16$ motherboard, syncytium 3D matrix, and live simulation steps.
* `test_headed_phase_a.py`: Verifies `headed.py` isometric rendering, daughterboard card toggling, ghost slots, and 2D fallback.
* `test_juvenile_bite_feeding.py`: Verifies that passive contact feeding is restricted to Stage 1 Embryos, and active jaw biting (`OUT_BITE > 0.08`) is strictly enforced in Stage 2 Juveniles and Stage 3 Adults.
* `test_cognitive_partition.py`: Verifies DG Granule cell 1–10% population firing ceiling (sparse pattern separation), Hilar Mossy cell EIF dynamics, basket cell lateral inhibition, and Tsodyks-Markram presynaptic detonation.
* `test_phase4_nitric_oxide.py`: Verifies nitric oxide calcium-gated postsynaptic synthesis, isotropic volume diffusion, and retrograde LTP amplification.
* `test_phase3_superior_colliculus.py`: Verifies superior colliculus biophysical profiles (`SSC_SUPERFICIAL`, `ISC_INTERMEDIATE`, `DSC_DEEP`) and laminar routing.
* `test_harrowing_gaba.py`: Verifies embryonic protocadherin pruning and initial astroglial Harrowing.
* `test_sleep_satiety_dynamics.py`: Verifies NREM/REM sleep transitions and glymphatic clearance.
* `test_retinotopic_phototransduction.py`: Verifies 3D raycasting and sign-inverting bipolar retinal pathways.

---

## Reference Documentation

For deep scientific, mathematical, and implementation details:
* **[Master Codex (v22.0)](master-codex-v22.md):** Authoritative biological directives, zero-allocation C-conventions, neurochemistry equations, and architectural guardrails.
* **[Scientific Glossary](glossary.md):** Exhaustive documentation of all neurological, physiological, and metabolic mechanisms implemented across the engine.
