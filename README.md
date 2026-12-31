# Neuro-Glial Artificial Life Engine (ALife)

> **A biophysically grounded, high-performance artificial life simulation engine driven by Spiking Neural Networks (SNNs), astrocytic syncytium metabolism, hemispheric 2.5D connectomes, and 7-tier phylogenetic evolution.**

---

## Table of Contents
1. [Project Overview & Purpose](#project-overview--purpose)
2. [Biological & Architectural Principles](#biological--architectural-principles)
3. [Environment Setup & Installation](#environment-setup--installation)
4. [Repository Structure](#repository-structure)
5. [The Evolutionary Curriculum (Tiers 0–6)](#the-evolutionary-curriculum-tiers-06)
6. [Command Manual (Man-Page Reference)](#command-manual-man-page-reference)
   - [runners/headless.py](#runnersheadlesspy1---headless-evolutionary-trainer)
   - [runners/headed.py](#runnersheadedpy1---forensic-graphical-visualizer)
   - [inspect_dna.py](#inspect_dnapy1---dna-forensics--ontogenetic-auditor)
   - [plot_evolution.py](#plot_evolutionpy1---evolutionary-progress-plotter)
   - [server.py](#serverpy1---authoritative-mmo-physics-server)
   - [client.py](#clientpy1---autonomous-mmo-biological-client)
   - [client_gateway.py](#client_gatewaypy1---bilateral-posix-shm-mmo-gateway)
   - [spectator.py](#spectatorpy1---god-mode-lan-spectator)
   - [reset_sim.sh](#reset_simsh1---mass-extinction--purge-utility)
   - [makemd.sh](#makemdsh1---codebase-concatenator)
7. [Verification & Testing](#verification--testing)
8. [Reference Documentation](#reference-documentation)

---

## Project Overview & Purpose

The **Neuro-Glial Artificial Life Engine** departs fundamentally from conventional Machine Learning paradigms. Instead of optimizing loss functions via backpropagation or reinforcement learning gradients, it simulates biologically constrained organisms navigating continuous 2D/3D physics environments.

Organisms run on **Blueprint `v12`** (`species_org_v12.json` — `1,360` neurons across `75` astrocyte domains and `7` physical 2.5D cards including ventral `CARD_MIDLINE` and dorsal mezzanine `CARD_PFC_BG`) governed by a **42-Gene Unified Physiology Genome** (`physio_dna[0..41]`):
* **27-Type Heterogeneous Biophysics (`PROFILE_MAP` `0–26`):** Canonical LIF, Analog Retinotopic Photoreceptors, Starburst Amacrine Cells (SACs), Dentate Gyrus Granule Cells, Hilar Mossy Cells (EIF), Bursting CPG Pacemakers, Superior Colliculus Looming/Premotor/Omnipause Neurons, Lateral Habenula Anti-Reward Rebound Cells, Cerebellar UBCs, Dual-Spike Purkinje Cells, DCN Forward-Model Comparators, Ventral-Horn Renshaw Interneurons, Hippocampal Spatial Loop (`PoS_HD`/`MEC_GRID`/`CA3`/`CA1`/`SUBICULUM`), `mPFC–MD` WM, `D1/D2/TS` Striatum, `BG_GATING`, `INSULA_PBN` CTA, and `MesV` `TRIGEMINAL_GRIP_SERVO`.
* **Astrocytic Syncytium & Glial Capitalism:** A compartmentalized tripartite glial network that audits synaptic eligibility, allocates finite ATP from the gut, imposes "trophic starvation" on inactive circuits, shuttles D-serine/lactate/GABA, and drives NREM-exclusive glymphatic clearance.
* **Biophysically Local & Retrograde Plasticity:** Neo-Hebbian STDP, Synaptic Tagging & Capture (STC), BCM D-serine metaplasticity, symmetric Vogels/Froemke homeostatic inhibitory STDP (iSTDP), retrograde Nitric Oxide (NO) & 2-AG endocannabinoid signaling (DSI/DSE/eCB-LTD), conjunctive cerebellar PF-CF LTD, and NREM SHY downscaling.
* **Multi-System Neuromodulation (ARAS & Neuroendocrine):** Volume transmission of Dopamine (reward/LTP), bipartite Serotonin ($\text{5-HT}_{1\text{A}}$ impulse control vs. $\text{5-HT}_{2\text{A}}$ crisis gain & REBUS), Locus Coeruleus Norepinephrine (Aston–Jones utility arbitration, NET/OCT3 clearance, biphasic Cx43 phosphoregulation), Acetylcholine, Histamine, GABA, Oxytocin, Epithalamic Lateral Habenula anti-reward bursts, and dual circadian + metabolic Orexin.
* **Borbély–Daan Two-Process Sleep & USWS:** A `3,000`-frame solar cycle (`125 frames/hour`) combining active-domain adenosine homeostasis (Process S), a 5-harmonic skewed circadian alerting wave (Process C), Evening WMZ-gated DLMO, trans-palpebral dawn bleed, hysteretic `vlPAG/LPT ↔ SLD` REM flip-flop, and Phillips–Kedziora facultative Unihemispheric Slow-Wave Sleep (USWS).
* **Active Biomechanics & Evolving Ontogeny:** Evolvable embryonic (`physio_dna[18]`) and juvenile (`physio_dna[19]`) lifespans where passive yolk absorption ends after Stage 1, and active jaw biting (`OUT_BITE > 0.08`) is mandatory in Stage 2 adolescence and Stage 3 adulthood.

Evolution progresses through a **7-Tier Phylogenetic Curriculum** (`Tiers 0–6`) using a Branch-and-Bound genetic engine (`systems/evolution_engine.py`) with 5-life trimmed-mean evaluation, 15-life champion confirmation panels, half-step EMA target progression, earned tier peaks, and `<5ms` pre-flight algebraic seed screening.

---

## Biological & Architectural Principles

### 1. Data-Oriented Design (DoD) & Numba C-Speed Execution
* **Zero Allocations in the Fast Loop:** Core physics, vision, and neural kernels in `core/physics_engine.py`, `core/physiology_engine.py`, `core/vision_engine.py`, and `systems/simulator.py` compile via Numba `@njit(fastmath=True, nogil=True)`. Buffers are pre-allocated in Python, passed across the Mainland/Island boundary as 1D arrays, and reused via `.fill(0.0)`.
* **1D Contiguous Buffers & CSR/CSC Sparse "Treasure Maps":** Connectivity and neurochemical pools use 1D `np.float64` arrays paired with pre-allocated `scipy.sparse` CSR (outgoing: plasticity/pruning/SHY) and CSC (incoming: forward pass) index arrays, with in-place tombstoning (`0.0`) and neurogenesis rebuilds.
* **Decoupled Dual Loops:** Fast electrical spiking (`brain_step`, 6 sub-frames per network tick) is decoupled from slow batched astrocytic diffusion (`syncytium_step`).

### 2. Strict Biological Guardrails
* **Dale's Principle & Zero Autapses:** Neurons retain fixed excitatory (`+1.0`) or inhibitory (`-1.0`) polarity for life (100% bilaterally mirrored in `v12`), and diagonal self-connections are strictly zeroed.
* **Anatomical Masking & Blood-Brain Barrier (`_generate_blood_brain_barrier`):** Enforces 27-type biophysical connectivity isolation (Rules `1–22`):
  - `HILAR_MOSSY_CELL` (Type 4) connects strictly to/from `DG_GRANULE_CELL` (Type 3) plus myelinated `CORE3_L <-> CORE3_R` VHC/DHC commissural relays; direct `DG -> DG` recurrence is severed (`0.0`).
  - `ANALOG_PHOTORECEPTOR` (Type 1) projects strictly to ipsilateral `SAC_DUAL_TRANSMITTER` (Type 2).
  - `CPG_BURST_OSCILLATOR` (Type 5) cannot project into Hippocampus or Retinas, and drives locomotion strictly through evolved connectome pathways.
  - Interocular retinal insulation (`RETINA`/`SAC` strictly ipsilateral) with a narrow myelinated vertical-meridian **splenial seam** (`VISUAL_CORTEX_L <-> R`, `SSC_L <-> R`), plus the **Robo3.2 Olfactory Ratchet** and **Hippocampal Fissure**.
  - **Superior Colliculus Ecological Crossing Rule:** Dorsal `mSC` predator defense routes *uncrossed* (`mSC_L -> mSC_pm_L -> OUT_L`), while ventral `lSC` prey capture routes *crossed* (`lSC_L -> lSC_pm_R -> OUT_R + OUT_BITE`).
  - **Sherrington's Final Common Pathway & Ventral-Horn Stoichiometry:** Motor nodes (`OUT_L/R/BITE`) zero all outgoing efferents except strictly ipsilateral locomotor collaterals onto Renshaw interneurons (`Type 13`, zero `motor -> motor`, zero `OUT_BITE` Renshaw). `OUT_L/R` carry inverted ventral-horn stoichiometry (`70%` inhibitory interneurons), paired with Lamina VIII commissural interneurons (`SPINAL_REFLEX_L/R`), bilateral `TOUCH`/`PAIN` nociceptive reflex bypasses, and symmetric homeostatic iSTDP.
  - **Cerebellar Forward Model (`CARD_CB`):** `DCN_VESTIBULAR_COMPARATOR` (Type 12) cancels self-generated optical slip and vestibular acceleration (`M_prop` decouples cancellation immediately on wall collision) and is prohibited from direct motor projections.
* **Olfactory Divisive Normalization & Domain-Local Inhibition:** Multi-source plume concentrations undergo Hill receptor compression ($K_d = 0.30$) and $1.5\times$ periglomerular lateral contrast shunting, paired with domain-local `domain_inhibition[d]` and dithered rate coding for faint scents.
* **Split TRP Thermodynamics (`10°C–30°C`):** `TRPV1` heat (`>25°C`) and `TRPM8` cold (`<20°C`) bracket a silent `20°C–25°C` Thermoneutral Zone costing zero calcium/ATP, with living-sensor filtering into the VLPO thermal sleep gate.
* **Compartmentalized Glial Syncytia & Local Ambient GABA:** Retinal Müller glia, Hippocampal Glia Limitans, Cerebellar Bergmann glia, and Locomotor CPG glia form insulated compartments linked across hemispheres only by 4 plastic fibrous callosal bridges (`V1`, `OLF`, `CORE3`, `AMYGDALA`). `ambient_gaba` is strictly local (`diff_gaba = 0`, capped at `10.0`), and bilateral Amygdala panic gates via `fear_domains_mask` without paralyzing motor/reflex/retinal circuits.
* **7-Card 2.5D Bilateral Topology (`species_org_v12.json`):** A pure bilateral $16 \times 16$ Motherboard (`8L / 8R`), ventral sub-motherboard `CARD_MIDLINE` ($Z=-1.0$, exact `X=7.5` centerline), dorsal mezzanine `CARD_PFC_BG` ($Z=+1.0$, `18` domains), and 4 vertical dorsal PCI daughterboards (`CARD_VIS_L`, `CARD_VIS_R`, `CARD_COG_DG` `16×7×3`, `CARD_CB`) yielding a `632 / 632 / 96` (`HEMISPHERE_L` / `HEMISPHERE_R` / `MIDLINE_HUB`) microservice split with deterministic `tau_callosum` conduction delays.
* **Strict Genomic Purity:** Zero hardcoded trait fallbacks—ontogenetic durations (`physio_dna[18..19]`) and all 38 physiological genes flow directly from the organism's genome, with automatic legacy tail-upgrading on load.

---

## Environment Setup & Installation

### System Requirements
* **Operating System:** Linux (Ubuntu 20.04+, Debian 11+, Arch, Fedora).
* **Python:** Python 3.10 to 3.13 (recommended: Python 3.11 or 3.12 with Numba support).
* **Graphics / Audio:** SDL2 / X11 / Wayland (for PyGame visualization).
* **Compiler / Toolchain:** LLVM toolchain required by Numba / `llvmlite`.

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
```bash
pip install --upgrade pip setuptools wheel
pip install numpy scipy numba pygame matplotlib PyQt6 pytest
```

### 4. Verify Installation
Run tests sequentially with `python3` (do **not** invoke `pytest` across all files in one process due to shared Numba/module state):
```bash
for f in test_species_org_v12.py test_priority4_environment_enrichment.py test_juvenile_bite_feeding.py test_circadian_sleep_balance.py; do python3 "$f" || exit 1; done
```

---

## Repository Structure

```
├── client.py                  # Standalone autonomous MMO biological client (60Hz SNN)
├── client_gateway.py          # Bilateral 3-worker POSIX SHM MMO client gateway
├── server.py                  # Authoritative MMO UDP physics server (10Hz / 6 sub-frames)
├── spectator.py               # God-mode real-time LAN spectator (PyGame)
├── inspect_dna.py             # Genome forensic auditor & DNA inspector
├── plot_evolution.py          # Evolution progress plotter (CSV -> PNG)
├── reset_sim.sh               # Simulation extinction & cache wipe utility
├── makemd.sh                  # Engine source concatenator (generates combined.md)
├── pytest.ini                 # Pytest discovery configuration
├── master-codex-v22.md        # Single authoritative biological codex & decision log
├── glossary.md                # Scientific glossary of all biological systems
├── bench_cognition.py         # Non-invasive 7-assay cognitive & enrichment benchmark
├── generate_printouts.py      # 7-sheet B&W printable domain maps & PDF compiler
├── species_org_v12.json       # Active 7-card 2.5D bilateral blueprint (1,360 nodes, 75 domains)
├── core/                      # High-performance Numba JIT simulation kernels
│   ├── physics_engine.py      # Kinematics, collisions, predators, TRP thermals, olfaction, Priority 4 ecology
│   ├── physiology_engine.py   # 27-type spiking, STDP/iSTDP, BTSP, SWR, PFC/BG, CTA, grip, astrocytes, sleep
│   ├── vision_engine.py       # Analytical 3D raycasting, shadows, boulders/burrows/nuts & retinal transduction
│   ├── curriculum.py          # 7-tier phylogenetic unlocks, stratified pools, Priority 4 staging & hurdles
│   └── genetics.py            # Sparse DNA generation, Itô log-normal mutation & domain-block crossover
├── models/                    # Structural blueprints & schemas (Pure data)
│   ├── organism.py            # OrganismBlueprint, BBB masking (Rules 1–22), syncytium, 42-gene bounds
│   └── environment.py         # EnvironmentBlueprint, 3,000f solar cycle, 10–30°C thermal cycle
├── runners/                   # Primary execution harnesses
│   ├── headless.py            # Multi-threaded evolutionary trainer & seed screener
│   └── headed.py              # Read-only PyGame 2.5D isometric visualizer & sleep HUD
├── systems/                   # Infrastructure, persistence & IPC services
│   ├── evolution_engine.py    # Universal branch-and-bound evolutionary engine
│   ├── simulator.py           # WormEnvironment wrapper, motility audit & step orchestrator
│   ├── telemetry.py           # CSV logging & diagnostic monitors
│   ├── state_manager.py       # Tiered .pkl/.npz persistence, tail upgrades & seed auditing
│   ├── mmo_protocol.py        # Single source of truth for UDP opcodes & 32-bit structs
│   └── ipc_shm.py             # Zero-copy POSIX shared memory ring buffers (callosal/midline)
├── partitions/                # Multi-core POSIX SHM microservice workers
│   ├── hemisphere_worker.py   # Bilateral L/R hemisphere worker (536 nodes each)
│   ├── midline_hub.py         # Unpaired midline & vermis hub + async syncytium (96 nodes)
│   ├── visual_partition.py    # Legacy functional visual partition worker
│   ├── cognitive_core.py      # Legacy functional hippocampal partition worker
│   └── motor_hub.py           # Legacy functional motor hub worker
├── champions/                 # Tiered champion genomes, state pickles & Graphviz lineages
└── history/                   # Per-tier evolution CSV logs (git-ignored)
```

---

## The Evolutionary Curriculum (Tiers 0–6)

Lineages evolve through 7 escalating phylogenetic milestones defined in [core/curriculum.py](file:///home/jason/projects/alife/core/curriculum.py):

| Tier | Name | Key Hardware Unlocked | Predators | Priority 4 Ecology | Score / Hero Hurdle |
|:---:|:---|:---|:---:|:---|:---:|
| **0** | **PHASE 0: FORAGER** | `SMELL_FOOD_L/R`, `TOUCH_M_L/R`, `OUT_L/R/BITE`, initial 30% slices of olfactory, premotor, reflex & motor interneurons | 0 | Clean baseline | 500 / 20,000 |
| **1** | **PHASE 1: GAIT OPTIMIZATION & Circadian time sense** | `CPG_PACEMAKER`, `SCN_CLOCK`, `TEMP_HOT/COLD_L/R`, `PULSE`, `CORE1/2/3`, `THERMAL_L/R` | 0 | 2 non-overlapping thermal zones (`±14°C`) | 1,000 / 21,000 |
| **2** | **PHASE 2: BUMPER CARS** | `TOUCH_L/R`, `PAIN_L/R`, `SOMA1` OPNs, `CARD_CB` (`VESTIB_PROPRIO`, `IO_CLIMBING`, `CB_*`) | 0 | 2 thermal, 3 rocks, 3 patches (`750f`) | 1,500 / 22,000 |
| **3** | **PHASE 3: SIGHT & SKY** | Both `8×8` compound retinas (`EYE_L/R`), `VISUAL_CORTEX_L/R` (+ `SAC`/`SSC`) | 3 birds | 2 thermal, 4 rock occluders, 4 patches | 1,750 / 23,500 |
| **4** | **PHASE 4: RESOURCE MANAGEMENT** | `HUNGER`, `SATED`, `STOMACH_CRAMP`, `PAIN_INT`, `LHB_LATERAL_L/R` | 4 birds | +`0.24` toxic mimics (`900f` CTA), 2 burrows | 2,000 / 25,000 |
| **5** | **PHASE 5: THE PREY** | `AMYGDALA_BLA/CEA_L/R`, `LHB_MEDIAL_L/R`, `IPN_MIDLINE`, `SMELL_BIRD_L/R` | 10 birds | 3 thermal (+`18°C`), 4 pebbles, `0.16` nuts (`1.75×`) | 3,000 / 30,000 |
| **6** | **PHASE 6: FRIENDS** | `SMELL_BOTS_L/R`, `OXYTOCIN_PVN`, remaining hidden interneurons across all 75 domains | 10 birds | 4 thermal, 5 pebbles, `0.20` nuts, 5 bots | 7,000+ |

---

## Command Manual (Man-Page Reference)

---

### `runners/headless.py(1)` - Headless Evolutionary Trainer

#### NAME
`runners/headless.py` — Multi-threaded branch-and-bound evolutionary training engine.

#### SYNOPSIS
```bash
python -m runners.headless [--tier TIER] [--species SPECIES_PATH] [--seed SEED] [--screen-seeds N] [--telemetry]
```

#### DESCRIPTION
Executes headless evolutionary training via `UniversalEvolutionEngine` using `ThreadPoolExecutor` (exploiting Numba `nogil=True` with thread-isolated deep-copied `EnvironmentBlueprint` instances).

Each candidate is evaluated over **5 independent stochastic lives** using `trimmed_mean_score(scores, trim=1)` (dropping the lowest and highest fluke lives), with a **15-life trimmed-mean confirmation panel** verifying candidate champions and ceiling breakthroughs. Stagnating lineages undergo exponential ancestral fatigue rollbacks, branch severing, and empty-stack 20% hurdle puncturing. An exclusive file lock (`headless.lock`) prevents concurrent training runs from corrupting checkpoints.

#### OPTIONS
* `--tier <int>` — Curriculum tier to train (`0`–`6`). Defaults to `0`.
* `--species <path>` — Path to species JSON blueprint schema. Defaults to `species_org_v12.json`.
* `--seed <int>` — Deterministic lineage seed for Tier 0 initialization and phylogenetic inheritance. If omitted, inherits persisted lineage seed or rolls a random seed.
* `--screen-seeds <int>` — Pre-flight diagnostic mode: runs `<5ms` algebraic graph audits (`audit_tier0_seed`) across `N` random candidate seeds (checking projection bandwidth, GABAergic balance, bilateral sensorimotor paths, and ventral-horn inhibition) and prints a ranked leaderboard without starting evolution.
* `--telemetry` — Enables verbose diagnostic telemetry logging to `diagnostic_telemetry.csv`.

#### ARTIFACTS READ / WRITTEN
* **Reads / Writes:** `champions/tier_{tier}_state.pkl`, `champions/tier_{tier}_best.npz`, `champions/tier_{tier}_lineage.dot`.
* **Writes:** `history/history_tier_{tier}.csv` (generation, batch best, EMA target, lineage average).
* **Locks:** `headless.lock`.

#### EXAMPLES
```bash
# Train Tier 0 with default v12 blueprint and deterministic seed
python -m runners.headless --tier 0 --seed 148047

# Screen 25 random candidate seeds for Tier 0 structural viability
python -m runners.headless --tier 0 --screen-seeds 25

# Train Tier 3 (Vision & Predators) with diagnostic telemetry
python -m runners.headless --tier 3 --telemetry
```

---

### `runners/headed.py(1)` - Forensic Graphical Visualizer

#### NAME
`runners/headed.py` — Read-only real-time PyGame forensic visualizer, 2.5D isometric inspector, and sleep/chemical telemetry HUD.

#### SYNOPSIS
```bash
python -m runners.headed [--tier TIER] [--species SPECIES_PATH] [--seed SEED] [--three-panel] [--shm-monitor ID]
```

#### DESCRIPTION
Loads a saved tier champion (or initializes a baseline organism) in a strictly read-only graphical PyGame sandbox. Renders arena kinematics (including Priority 4 thermal halos, boulders, burrows, pebbles, nuts & toxic mimic berries) alongside the **7-Card 2.5D Isometric & Flat Brain Visualizer** (`CARD_VIS_L`, `CARD_VIS_R`, `CARD_COG_DG`, `CARD_CB`, ventral `CARD_MIDLINE`, dorsal mezzanine `CARD_PFC_BG`, and 16-pin connector Ghost Slots), retinotopic heatmaps, astrocyte syncytium chemical pods, and an active-domain Borbély–Daan Process S/C sleep HUD (`BI-NREM`, `BI-REM`, `USWS:L`, `USWS:R`).

#### OPTIONS
* `--tier <int>` — Curriculum tier environment to visualize (`0`–`6`). Defaults to `0`.
* `--species <path>` — Path to species JSON blueprint. Defaults to `species_org_v12.json`.
* `--seed <int>` — Optional lineage seed override (defaults to persisted tier/ancestor seed).
* `--three-panel` — Boot directly into Three-Panel Anatomical Display mode.
* `--shm-monitor <id>` — Attach as a zero-copy observer to an external organism running in POSIX shared memory (`/dev/shm`).

#### INTERACTIVE KEYBINDINGS
| Key | Action | Description |
|:---:|:---|:---|
| **`1`** | **Toggle `CARD_VIS_L`** | Toggles Left Visual PCI card between active 3D view and Ghost Slot. |
| **`2`** | **Toggle `CARD_VIS_R`** | Toggles Right Visual PCI card between active 3D view and Ghost Slot. |
| **`3`** | **Toggle `CARD_COG_DG`** | Toggles Cognitive Dentate Gyrus card (or 3-panel display in 2D mode). |
| **`4`** | **Toggle `CARD_CB`** | Toggles Cerebellar Forward-Model card (`CARD_CB`) between active 3D view and Ghost Slot. |
| **`5`** | **Toggle `CARD_MIDLINE`** | Toggles ventral sub-motherboard `CARD_MIDLINE` between active view and Ghost Vias. |
| **`6`** | **Toggle `CARD_PFC_BG`** | Toggles dorsal mezzanine `CARD_PFC_BG` (`Z=+1.0`) between active view and Ghost Slot. |
| **`M`** | **Motherboard X-Ray** | Toggles semi-translucent motherboard floor to inspect ventral `CARD_MIDLINE` below. |
| **`0`** | **Motherboard Zoom / Collapse** | Collapses all daughterboards to inspect subcortical chassis & slot traffic. |
| **`Q` / `E`** | **Orbit Camera (90°)** | Rotates the 3D isometric camera 90° CCW (`Q`) or 90° CW (`E`). |
| **`I`** | **Toggle 2D / 2.5D Projection** | Switches between 2.5D Isometric View and classic 2D Flat Grid View. |
| **`P`** | **Toggle Panel Layout** | Switches between Full Brain Network and Three-Panel Anatomical Partition Layout. |
| **`V` / `C`** | **Toggle Retinoscopic View** | Toggles stereoscopic `2 × 8×8` retinotopic vision heatmaps. |
| **`F`** | **Toggle Fast Mode** | Switches between 60 FPS real-time and uncapped CPU speed. |
| **`ESC`** | **Exit** | Safely closes the visualizer. |

#### EXAMPLES
```bash
# Visualize Tier 0 champion in 2.5D isometric mode (default v12 blueprint)
python -m runners.headed --tier 0

# Attach zero-copy monitor to live POSIX SHM organism #1
python -m runners.headed --shm-monitor 1
```

---

### `inspect_dna.py(1)` - DNA Forensics & Ontogenetic Auditor

#### NAME
`inspect_dna.py` — Forensic autopsy utility for saved `.npz` champion genomes.

#### SYNOPSIS
```bash
python inspect_dna.py [--tier TIER] [--species SPECIES_PATH] [--file PATH.NPZ] [--seed SEED]
```

#### DESCRIPTION
Performs structural and biological verification on saved champion genomes:
* Synaptic weight distribution and network sparsity (>80–90%).
* Dale's Principle compliance (zero sign inversions) and zero-diagonal autapse verification.
* Cajal's wiring economy (Grey Matter radial cutoff vs. White Matter Euclidean distance tax).
* All 42 Unified Physiology Genome values (`physio_dna[0..41]`).
* Biophysics profile connectivity isolation, Blood-Brain Barrier integrity, and Motor Actuator Isolation (verifying zero illegal outgoing motor synapses).

#### OPTIONS
* `--tier <int>` — Curriculum tier champion to inspect (`champions/tier_{tier}_best.npz`). Defaults to `0`.
* `--species <path>` — Path to species JSON blueprint (auto-detects dimension mismatches; defaults to `species_org_v12.json`).
* `--file <path>` — Explicit path to a `.npz` genome file (overrides `--tier`).
* `--seed <int>` — Lineage seed override for blueprint generation.

#### EXAMPLES
```bash
python inspect_dna.py --tier 0 --species species_org_v12.json --seed 839149
python inspect_dna.py --file champions/tier_2_best.npz --species species_org_v12.json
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
Reads `history/history_tier_{tier}.csv` and renders `evolution_chart_tier_{tier}.png` plotting Batch Best, Global High Watermark (EMA Target), and rolling Lineage Average.

#### OPTIONS
* `--tier <int>` — Curriculum tier to plot. Defaults to `0`.
* `--window <int>` — Rolling window size for fallback lineage average. Defaults to `50`.

---

### `server.py(1)` - Authoritative Dual-Channel MMO Physics & Evolution Server

#### NAME
`server.py` — Authoritative multi-agent UDP+TCP physics, Priority 4 ecology, oestrous cycle, and sexual reproduction server.

#### SYNOPSIS
```bash
python server.py [--host 0.0.0.0] [--port 5555] [--tier 6] [--seed 839149] [--sex-mode {facultative,obligate}] [--schema species_org_v12.json]
```

#### DESCRIPTION
Hosts multi-agent `v12` ecosystems on dual UDP+TCP port `5555` (`systems/mmo_protocol.py`):
* TCP carries `zlib`-compressed sparse `float64` germline handshakes (`OP_HANDSHAKE`), arena config (`OP_ACK`), and sexual zygote adoptions (`OP_ADOPT_EGG`) with zero UDP `EMSGSIZE` truncation.
* UDP carries single-MTU (`< 1,200 B`) `10 Hz` ticks (6 sub-frames matching 60 Hz kinematics), clamped client `brain_atp_burned`, compact `21`-byte `OP_EGG_LAY` triggers, and `OP_GLOBAL_STATE` spectator snapshots.
* Implements full Priority 4 ecology (non-overlapping thermal zones, boulders, burrows, pebbles/nuts, delayed toxic mimics, nocturnal huddling), infradian **Oestrous Cycle** with Whitten synchrony & hypothalamic amenorrhea, **spermathecal storage** (`30 s`), and **Weismann-isolated** sexual recombination.

---

### `client.py(1)` - Autonomous MMO Biological Client

#### NAME
`client.py` — Standalone single-process biological host client running a 60 Hz SNN brain over UDP.

#### SYNOPSIS
```bash
python client.py [--id ID] [--dna DNA_PATH] [--schema SCHEMA_PATH] [--server IP] [--port PORT] [--tier TIER] [--seed SEED] [--soul-path PATH] [--no-save-soul]
```

#### DESCRIPTION
Connects an autonomous `v12` organism to `server.py` over TCP+UDP port `5555`, runs full Priority 4 sensory pipelines + realized-kinematics cerebellar/`PoS_HD`/`MEC_GRID` anchors across 6 biological sub-frames per tick, sends clamped `brain_atp_burned` back to the server, respects the **Weismann Barrier** (immutable germline cached on server), and atomically persists Dale-signed somatic plasticity to `champions/client_<id>_soul.npz` on exit ("Saving the Soul", refusing to overwrite `tier_*_best.npz`).

#### OPTIONS
* `--id <int>` (default `1`), `--dna <path>` (default `champions/tier_0_best.npz`), `--schema <path>` (default `species_org_v12.json`), `--server <ip>` (default `127.0.0.1`), `--port <int>` (default `5555`), `--tier <int>` (default `6`), `--seed <int>` (default `839149`), `--soul-path <path>`, `--no-save-soul`.

---

### `client_gateway.py(1)` - Bilateral POSIX SHM MMO Gateway

#### NAME
`client_gateway.py` — Multi-core MMO gateway bridging `server.py` to the 3-worker bilateral POSIX Shared Memory brain (`HEMISPHERE_L`, `HEMISPHERE_R`, `MIDLINE_HUB`).

#### SYNOPSIS
```bash
python client_gateway.py [--id ID] [--schema SCHEMA_PATH] [--dna DNA_PATH] [--server IP] [--port PORT] [--tier TIER] [--seed SEED]
```

#### DESCRIPTION
Pairs with `partitions/hemisphere_worker.py` (`--side L|R --seed SEED`) and `partitions/midline_hub.py` (`--seed SEED`) via zero-copy lock-free POSIX shared memory ring buffers (`systems/ipc_shm.py`), adding `shm_arena` and `shm_zygote` for lockstep sexual zygote hot-reload and live `OP_EGG_LAY` dispatch.

#### OPTIONS
* `--id <int>` (default `1`), `--schema <path>` (default `species_org_v12.json`), `--dna <path>`, `--server <ip>` (default `127.0.0.1`), `--port <int>` (default `5555`), `--tier <int>` (default `6`), `--seed <int>` (default `839149`).

---

### `spectator.py(1)` - God Mode LAN Spectator

#### NAME
`spectator.py` — Real-time PyGame spectator client for MMO ecosystems.

#### SYNOPSIS
```bash
python spectator.py [--server IP] [--port PORT]
```

#### DESCRIPTION
Connects to `server.py` (`OP_SPECTATOR = 5`) and renders Priority 4 thermal microclimates, shaded rock boulders, burrows, patches/nuts/mimics, pebbles, oestrous heat halos, courtship fertilization arcs, and bi-parental `[MxS]` vs clonal `[M]` egg lineage labels. Press `H` to toggle the HUD overlay or `ESC` to exit.

---

### `reset_sim.sh(1)` - Mass Extinction & Purge Utility

#### NAME
`reset_sim.sh` — Interactive script to wipe training checkpoints and start fresh.

#### SYNOPSIS
```bash
./reset_sim.sh
```

#### DESCRIPTION
Prompts for confirmation `(y/N)` before deleting `champions/`, `history/history_tier*.csv`, legacy root checkpoints (`evolution_state.pkl`, `best_worm_64.npz`, `lineage.dot`), and `__pycache__/`.

---

### `makemd.sh(1)` - Codebase Concatenator

#### NAME
`makemd.sh` — Concatenates primary engine source files into `combined.md` for external LLM context synchronization.

#### SYNOPSIS
```bash
./makemd.sh
```

---

## Verification & Testing

Run the automated verification suite sequentially using `python3` (avoid running all suites inside a single `pytest` process):

```bash
# Run all test suites sequentially
for f in test_*.py; do echo "=== $f ==="; python3 "$f" || exit 1; done

# Run targeted subsystem suites
python3 test_species_org_v12.py && python3 test_priority4_environment_enrichment.py && python3 test_island_evolution_and_crossover.py
```

### Representative Verification Suites
* `test_species_org_v12.py` & `test_hemispheric_rules.py`: Verify the 7-card 2.5D bilateral blueprint (`N=1,360`, `75` domains, `CARD_MIDLINE`, `CARD_PFC_BG`), flat/iso `CARD_COG_DG` & `CARD_PFC_BG` layouts, `tau_callosum` ring buffers, splenial seam, Robo3.2 ratchet, and SC ecological crossing rules.
* `test_priority4_environment_enrichment.py`: Verifies non-overlapping Hot/Cold thermal zones, boulders, patches, randomized delayed-CTA mimics, burrows, pebbles/nuts, and `bench_cognition.py` Assay 7.
* `test_hemispheric_partitions_parity.py` & `test_hemispheric_syncytium_usws.py`: Verify deterministic tick-for-tick parity between single-process simulation and 3-worker POSIX SHM microservices plus USWS syncytium gating.
* `test_spinal_motor_inhibition.py`: Verifies inverted ventral-horn E:I stoichiometry, Renshaw interneurons (`Type 13`), mammalian `30%` spinal DSI, divisive shunting, and Vogels/Froemke iSTDP.
* `test_circadian_sleep_balance.py`, `test_sleep_satiety_dynamics.py` & `test_vlpo_circadian_relay.py`: Verify the `3,000`-frame Borbély Process S × Daan 5-harmonic Process C model, trans-palpebral dawn bleed, hysteretic REM, NREM-exclusive glymphatics, and Phillips–Kedziora USWS.
* `test_noradrenergic_kinetics.py`: Verifies Locus Coeruleus utility arbitration, NET/OCT3 clearance, DOPEGAL toxicity, and biphasic Cx43 `Ser365`/`Ser368` phosphoregulation.
* `test_cerebellar_forward_model.py`: Verifies `CARD_CB` UBC temporal basis, Purkinje dual-spike PF-CF LTD, DCN reafference cancellation, and wall-collision `M_prop` decoupling.
* `test_astrocytic_d_serine.py`, `test_serotonin_bifurcation.py`, `test_lateral_habenula.py`, `test_oxytocin_system.py` & `test_endocannabinoid_2ag.py`: Verify tripartite D-serine BCM metaplasticity, `5-HT1A`/`5-HT2A` REBUS, LHb omission-RPE bursts, oxytocin social buffering, and 2-AG DSI/DSE/eCB-LTD.
* `test_evolution_doomsday_and_hurdle.py`, `test_legacy_mutation_and_pcdh_survival.py` & `test_juvenile_bite_feeding.py`: Verify earned tier peaks, Doomsday resets, prior-tier mutation attenuation, Pcdh survival floors, and Stage 2 active biting.

---

## Reference Documentation

* **[Master Codex (v22.0)](master-codex-v22.md):** Single authoritative biological blueprint, zero-allocation C-conventions, 42-gene specification, neurochemistry equations, Priority 4 ecology, and the Part 23 Anti-Looping Architectural Decision Log.
* **[Scientific Glossary](glossary.md):** Exhaustive reference of all neurological, physiological, and metabolic mechanisms implemented across the engine.
