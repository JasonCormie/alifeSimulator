# **Neuro-Glial Artificial Life Engine: V22.0 Master Codex**

**Function:** Primary End-User Guide, AI Context Anchor & Biological Blueprint.  
**Rule:** Any AI reading this file MUST strictly adhere to these constraints before modifying or writing code. No existing biological principles or architectural guardrails may be diluted, circumvented, or deleted.

---

## ⚠️ **Foundational Directives & Biological Justifications** ⚠️

### **The Strict Preservation Directive (DO NOT OPTIMIZE)**
This engine intentionally departs from standard Machine Learning conventions to achieve authentic biological realism. The AI must **NEVER** "optimize away", "clean up", or refactor the following foundational mechanics:
1. **Synaptic Overproduction & Astrocyte Capitalism:** Organisms MUST NOT be initialized with lean, optimized brains. They spawn with chaotic, dense synaptic networks. It is the explicit physiological function of the Astrocytes to audit `node_traces` and impose "Trophic Starvation" until inactive synapses undergo apoptosis.
2. **The Spinal Reflex Arc (Nociception Bypass):** While `flat_anatomy_mask` strictly enforces a 3-tier flow (Sensory ➔ Hidden ➔ Motor) to prevent shortcut connections, the engine enforces ONE intentional exception: reflex arcs linking nociceptors directly to motor withdrawals (`flat_anatomy_mask[np.ix_(MOTOR_NODES, REFLEX_SENSORS)] = 1.0`). This bypasses cortical latency so physical abrasions trigger an instantaneous 1-frame motor flinch. Do NOT "fix" this mask to make it uniform.
3. **No Backpropagation:** The engine does not utilize mathematical loss functions, automatic differentiation, or backward gradient propagation. All neuroplasticity is strictly local and biophysically grounded (Neo-Hebbian STDP, Synaptic Tagging & Capture, and global Neuromodulatory Volume Transmission).
4. **Smell Falloff Amplification:** The `smell_falloff` constant ($50.0$) functions as a Sensory Signal Amplifier, NOT a percentage decay rate. It scales inverse-distance gradients up to the voltage range necessary to pierce the hidden layer's activation thresholds.
5. **The Adam Filters (Lineage Viability Culling):**
   * *Early Cull (Failure to Thrive):* Evaluated at `lineage_age == 25`. Lineages unable to clear basal exploration hurdles are purged and rerolled to prevent wasting CPU compute on brain-dead seeds.
   * *Late Cull (The Zoolander Trap):* Evaluated at `lineage_age == 1500`. Lineages trapped in pathological local optima (such as uncoordinated circular spinning) are terminated.

### **The Decentralized Parameter Rule**
* There is **NO `config.py`**. Do not create one.
* Biological and metabolic constants belong exclusively in `models/organism.py`.
* World physics and environmental boundaries belong exclusively in `models/environment.py`.
* Execution hyperparameters (population, patience, thread allocations) belong exclusively in `runners/headless.py`.

### **The Strict Genomic Purity Directive (Zero Hardcoded Trait Defaults)**
* Traits governed by the genome (e.g., embryonic duration `physio_dna[18]`, juvenile duration `physio_dna[19]`) MUST be read directly from the individual organism's `physio_dna` array.
* The codebase MUST NOT employ hardcoded magic constants or fallback defaults (such as `150.0`, `300.0`, `800.0`, or `min_maturation_age=300.0`) in physics kernels, simulator loops, client displays, or telemetry.
* Hardcoded trait fallbacks distort selection pressure and blind evolutionary dynamics to genetic variance.

---

## **Part 1: Core Engine Architecture & Physics**

### **1.1 Data-Oriented Design (DoD) & Numba Constraints**
Because the engine simulates massive neural matrices across tens of thousands of generations, core physics and brain loops (`core/physics_engine.py`, `core/physiology_engine.py`, `systems/simulator.py`) are strictly optimized for Numba's Just-In-Time (JIT) C-compiler.

* **Zero-Allocation Architecture (CRITICAL):** The C-level Numba engine MUST NOT instantiate NumPy arrays (`np.zeros`, `np.empty`, `np.outer`, etc.) inside the fast-loop. All arrays must be pre-allocated in Python `__init__`, passed as buffers into Numba, and dynamically cleared using `.fill(0.0)`. Math must be explicitly unrolled into C-style loops.
* **1D Buffer Strictness:** All physical and neuro-chemical matrices (weights, calcium, distances, signals) MUST be 1D arrays (`np.float64`). Any spatial grid (e.g., $8 \times 8$ retinas or $64 \times 64$ connectivity) must be flattened into 1D arrays and navigated via offset math (`w_idx = i * num_neurons + j`).
* **The Mainland vs. Island Protocol:** An `@njit` function must *never* contain a `self.` reference. All class attributes from the Python scope (The Mainland) must be resolved and passed as raw 1D array arguments into the Numba signature (The Island).
* **Universal Array Wrapping:** To enforce DoD symmetry between single-player and multiplayer environments, any shared variable (e.g., `worm_healths`, `stomach`, `worm_speeds`) MUST be initialized as a 1D NumPy array even if the local population is 1. Never pass loose floats where arrays are expected.
* **Scalar Extraction Rule:** To prevent multidimensional array broadcasting from leaking down into spiking logic, single-element array indices must be explicitly extracted before math is applied:
  ```python
  # CORRECT:
  orexin_level = 1.0 - (stomach[0] / max_stomach)
  # WRONG (causes fatal TypingError or broadcast leak):
  orexin_level = 1.0 - (stomach / max_stomach)
  ```
* **Strict Biological Namespace Separation:** Physical macroscopic states must never share names with microscopic cellular states. Use `worm_healths` for physical body damage (bird bites, starvation); use `neuron_health` for individual cellular viability (calcium excitotoxicity, trophic starvation).

### **1.2 Sensory Physics & Steering**
The organism operates on continuous floating-point kinematics within a boundless 2D coordinate space.
* **Non-Linear Signal Compression & Weber-Fechner Normalization:** Sensory receptors do not scale linearly. To prevent sensory blinding in dense resource clusters while preserving long-range perception, the engine models biological olfactory bulb divisive normalization:
  - *Multi-Source Plume Integration:* Raw chemical concentrations sum physically across all active field emitters at each bilateral nostril.
  - *Ambient Background Pooling & Hill Kinetics:* Local background intensity $I_{\text{ambient}} = \frac{1}{N}\sum \text{raw\_smell}$ binds receptors under Hill equation kinetics ($K_d = 0.30$), yielding an ambient baseline drive $V_{\text{ambient}} = \frac{I_{\text{ambient}}}{I_{\text{ambient}} + 0.30}$ bounded between $0.0$ and $1.0$.
  - *Periglomerular Lateral Inhibition:* Relative stereoscopic contrast $(\text{raw}_s - I_{\text{ambient}}) / (I_{\text{ambient}} + 0.001)$ is enhanced via bulbar lateral inhibition ($\times 1.5$), providing sharp 5%–9% stereoscopic steering contrast across nostrils even within dense 25-food swarms.
* **Directional Scent Shadowing:** To calculate stereoscopic (Left/Right) smell gradients, client physics calculates the exact relative angle using `math.atan2` against `worm_angle`. This simulates a biological "scent shadow," feeding differential values to the left and right olfactory bulbs.
* **Proportional-Derivative (PD) Steering:** The organism does not use binary branching ("If Left, Turn Left"). It balances continuous thrust vectors of its left and right motor outputs against differential sensory inputs, creating smooth, sweeping curves toward targets.

### **1.3 Anatomical Mask & Blood-Brain Barrier**
The brain's structure is governed by dynamic JSON schemas (e.g., `species_org_v7_3.json`, `species_org_v10.json`).
* **Dynamic Loading:** All anatomical mappings (Sensory, Interoception, and Motor node indices) are dynamically parsed at runtime.
* **The Blood-Brain Barrier (Masking):** During neurogenesis and mutation, a 1D `flat_anatomy_mask` is multiplied against the genome. This physically severs direct sensory-to-motor links (forcing computation through the hidden layer) and prevents backward motor-to-sensory feedback loops.
* **Biophysics Profile Connectivity Isolation:** Strict anatomical masking in `_generate_blood_brain_barrier` enforces structural isolation between distinct neuronal biophysical classes, dynamically resolved via `node_biophysics_type` and `PROFILE_MAP`:
  1. *Hilar Mossy Isolation:* `HILAR_MOSSY_CELL` (Type 4) connects strictly and bidirectionally *only* to/from `DG_GRANULE_CELL` (Type 3). All synapses to/from non-DG cells (sensory, motor, general interneurons) are permanently zeroed.
  2. *Photoreceptor Target Restriction:* `ANALOG_PHOTORECEPTOR` (Type 1) projects *strictly* to `SAC_DUAL_TRANSMITTER` (Type 2). Projections from photoreceptors to motor, hippocampal, or general interneurons are permanently masked to `0.0`, preventing aberrant `mGluR6-TRPM1` sign-inverting cascades on non-retinal cells.
  3. *Dentate Gyrus Recurrent Severing ($DG \rightarrow DG = 0$):* `DG_GRANULE_CELL` (Type 3) nodes cannot form direct excitatory synapses onto other granule cells. All recurrent modulation must flow through the Hilar loop (`HILAR_MOSSY_CELL` and basket interneurons), preserving the 1–10% sparse pattern separation ceiling and preventing epileptic runaway synchronization.
  4. *Locomotor CPG Efferent Insulation:* `CPG_BURST_OSCILLATOR` (Type 5) nodes cannot project ascending connections into the Hippocampus (`DG_GRANULE_CELL`, `HILAR_MOSSY_CELL`) or the Retinas (`ANALOG_PHOTORECEPTOR`), protecting delicate cognitive representations from motor burst noise.
  5. *Interocular Retinal Insulation:* `RETINA_L`, `SAC_L`, `VISUAL_CORTEX_L`, and `SSC_L` are strictly isolated from all contralateral visual layers (`RETINA_R`, `SAC_R`, `VISUAL_CORTEX_R`, `SSC_R`), preventing aberrant hemispheric cross-talk while permitting binocular convergence onto intermediate tectal and motor hubs.
  6. *Superior Colliculus Laminar Routing:* `SC_WFV_LOOMING` (Type 6) detects expanding visual loom/predator shadows and is masked to 0.0 against direct motor driving (must route via intermediate premotor or amygdalar circuits). `SC_PREMOTOR_VECTOR` (Type 7) drives motor actuators directly (1.0), blocked from Hippocampus, and sends inhibitory corollary discharge to visual layers. `SC_FIXATION_OPN` (Type 8) provides tonic fixation pacemaking (1.0), mutually inhibiting `SC_PREMOTOR_VECTOR` while blocked from motor actuators, `OUT_BITE`, or Amygdala.
  7. *Amygdala Protective Microenvironment:* Amygdala fear nodes (`idx_amygdala_bla`, `idx_amygdala_cea`) are protected from ambient GABA suppression via localized `fear_domains_mask` gating, ensuring life-or-death alarms stay responsive during high background GABA tone.
  8. *Bilateral Tactile Reflex Arcs:* Both `TOUCH_L` and `TOUCH_R` mechanoreceptors are registered in `REFLEX_SENSORS`, forming monosynaptic bypasses to motor actuators for instantaneous, sub-millisecond obstacle flinches.
  9. *Motor Actuator Isolation (Final Common Pathway):* Direct recurrent synapses between motor nodes (`OUT_*`, `OUT_L`, `OUT_R`, `OUT_BITE`) are permanently zeroed in `_generate_blood_brain_barrier` (`mask[np.ix_(self.motor_nodes, self.motor_nodes)] = 0.0`). As final efferent outputs projecting to muscles, motor pools must be driven by premotor and cognitive interneurons; direct motor-to-motor cross-talk is physically prohibited to prevent epileptic bistable positive feedback loops (runaway rocketship steering lock).
* **Dale's Principle:** The engine strictly enforces Dale's Principle. A neuron is born as either Excitatory or Inhibitory and cannot change its sign throughout its lifespan. This is governed by immutable `node_signs` assigned during neurogenesis.

### **1.4 The 9-Type Biophysics Profile Taxonomy (`PROFILE_MAP`)**
Every neuron in the organism connectome is classified under a discrete biophysical profile (`blueprint.node_biophysics_type`), defining its membrane kinetics, neurotransmitter dynamics, and firing rules:
* **Type 0 (`CANONICAL_LIF`):** Leaky Integrate-and-Fire neuron with standard membrane threshold $V_{\text{thresh}}$, exponential voltage decay, and relative refractory lockout. Default for cortical and general interneurons.
* **Type 1 (`ANALOG_PHOTORECEPTOR`):** Graded analog retinal photoreceptors. Non-spiking transducers with constitutive inward dark current yielding continuous potentials ($0.0\text{--}1.0$). Hyperpolarizes under photon flux without binary action potentials or refractory lockout.
* **Type 2 (`SAC_DUAL_TRANSMITTER`):** Starburst Amacrine Cells (SACs). Dual-transmitter retinal interneurons co-packaging excitatory acetylcholine (ACh) and inhibitory GABA to compute directional optical flow.
* **Type 3 (`DG_GRANULE_CELL`):** Dentate Gyrus Granule Cells. Highly hyperpolarized hippocampal principal neurons maintaining ultra-sparse population coding ($1\text{--}10\%$) for pattern separation. Co-releases vesicular zinc, matures from juvenile NR2B to adult NR2A kinetics, and integrates hyper-excitable adult-born granule cells (abGCs). Direct $DG \rightarrow DG$ recurrence is strictly blocked.
* **Type 4 (`HILAR_MOSSY_CELL`):** Hippocampal Hilar Mossy Cells. Excitatory interneurons in the hilus governed by Exponential Integrate-and-Fire (EIF) dynamics with rapid adaptive spike fatigue, driving wide-field basket-cell lateral inhibition across Dentate Gyrus domains.
* **Type 5 (`CPG_BURST_OSCILLATOR`):** Locomotor Central Pattern Generator Pacemaker Neurons. Endogenous burst oscillators generating undulatory motor rhythms with rapid onset and slow fatigue recovery. Ascending projections into hippocampus and retinas are structurally blocked.
* **Type 6 (`SC_WFV_LOOMING`):** Superior Colliculus Wide-Field Vertical Looming Detectors. Superficial tectal neurons equipped with non-linear dendritic coincidence detection tuned to detect accelerating visual expansion. Direct driving of motors and `OUT_BITE` is blocked.
* **Type 7 (`SC_PREMOTOR_VECTOR`):** Superior Colliculus Intermediate/Deep Premotor Burst Neurons ($d\text{SC}$). Tectal command neurons translating spatial error vectors into ballistic motor bursts. Directly drives motor actuators (`OUT_L`, `OUT_R`, `OUT_M`), while ascending connections to the hippocampus are blocked. Allows inhibitory corollary discharge to visual layers while blocking excitatory feedback.
* **Type 8 (`SC_FIXATION_OPN`):** Superior Colliculus Omnipause Neurons (OPNs). Brainstem/tectal gating interneurons exhibiting spontaneous tonic pacemaking ($1.0$) during quiet visual fixation, clamping motor burst neurons to suppress saccadic jitter. Forms a reciprocal push-pull circuit with `SC_PREMOTOR_VECTOR`; disinhibited when salient targets or looming threats break the fixation clamp.

### **1.4 Generalized Morphology (Data-Oriented Sensors)**
To maintain Numba JIT compatibility while supporting diverse anatomies (from 0 to $N$ sensors of any modality), the engine abandons hardcoded left/right indices:
* **1D Node Arrays:** The blueprint parses specific modalities (e.g., tactile, olfactory, thermal) and flattens their neural target indices into 1D NumPy arrays (`tactile_sensor_nodes`, `hot_sensor_indices`).
* **Numba Broadcast:** The `fast_physics_step` loops over these dynamic arrays. This morphology-agnostic design allows the engine to adapt to blind cave worms, 5-eyed predators, or organisms with zero thermal receptors without breaking the C-compiler.

### **1.5 Functional Connectivity Flow: Subcortical Reflexes vs. Hippocampal Core**
To resolve the evolutionary trade-off between low-latency sensorimotor reflexes and high-dimensional cognitive mapping, the network topology enforces a structural separation between subcortical pathways and the Dentate Gyrus hippocampal core:

```mermaid
graph TD
    subgraph SENSORY_LAYER ["Sensory Systems"]
        S_CHEMO["Chemosensory (SMELL_FOOD, SMELL_BIRD)"]
        S_TACT["Tactile (TOUCH_M_L/R, TOUCH_L/R)"]
        S_VIS["Retinotopic Vision (EYE_L, EYE_R)"]
        S_NOCI["Nociception (PAIN_L/R, PAIN_INT)"]
        S_INTERO["Interoception (HUNGER, SATED, CRAMP)"]
    end

    subgraph SUBCORTICAL_REFLEX ["Subcortical Reflex Hub (Brainstem / Spinal Cord)"]
        SR["SPINAL_REFLEX / CORE4<br/>(Low-latency Canonical LIF Interneurons)"]
    end

    subgraph HIPPOCAMPAL_FORMATION ["Hippocampal Cognitive Core (Dentate Gyrus)"]
        EC["Entorhinal Cortex / Sensory Projections"]
        CORE1["CORE1: Mature DG Granule Cells<br/>(Sparse Pattern Separation, Winner-Take-All)"]
        CORE2["CORE2: Immature Adult-Born Granule Cells (abGCs)<br/>(Hyper-excitable, High Plasticity, NR2B)"]
        CORE3["CORE3: Hilar Mossy Cells<br/>(Recurrent Feedback & Lateral Modulation)"]
    end

    subgraph MOTOR_OUTPUT ["Motor Execution"]
        M_THRUST["Steering Motors (OUT_L, OUT_R)"]
        M_BITE["Active Predation (OUT_BITE)"]
    end

    %% Subcortical Direct Paths
    S_CHEMO --> SR
    S_TACT --> SR
    S_NOCI -->|Nociceptive Reflex Bypass| M_THRUST
    S_NOCI --> SR
    S_INTERO --> SR

    %% Cortical Sensory Inputs
    S_CHEMO --> EC
    S_TACT --> EC
    S_VIS --> EC
    S_INTERO --> EC

    %% Hippocampal Microcircuit
    EC --> CORE1
    EC --> CORE2
    CORE1 <-->|Biophysics Isolated Channel| CORE3
    CORE2 <-->|Biophysics Isolated Channel| CORE3

    %% Motor Projections
    SR --> M_THRUST
    SR --> M_BITE
    CORE1 --> M_THRUST
    CORE1 --> M_BITE
    CORE2 --> M_THRUST
    CORE2 --> M_BITE
```

* **Subcortical Reflex Circuits (`SPINAL_REFLEX` & `CORE4`):** Provide low-latency, feed-forward pathways from chemosensory, tactile, and interoceptive inputs to motor actuators. Unlocking `SPINAL_REFLEX` alongside `CORE4` in Tier 0 and Tier 1 curriculum slices prevents newly spawned organisms from "rocketing away" from food caches or exhausting ATP in uncoordinated spinning. It guarantees that direct chemotactic steering and biting can evolve first.
* **Hippocampal Dentate Gyrus Loop (`CORE1`, `CORE2`, `CORE3`):**
  * `CORE1` (Mature Granule Cells): Exhibits high input thresholds, strong lateral inhibition, and sparse activity suited for decorrelating sensory representations (pattern separation).
  * `CORE2` (Adult-Born Granule Cells / abGCs): Exhibits low thresholds, enhanced LTP, and prolonged coincidence windows (NR2B), acting as an adaptable substrate for novel environmental contexts.
  * `CORE3` (Hilar Mossy Cells): Serves as a recurrent excitatory and lateral feedback coordinator. Critically, Hilar Mossy Cells have **NO external sensory inputs or motor projections**; their connections are strictly restricted to and from Dentate Gyrus Granule Cells (`CORE1` and `CORE2`).

---

## **Part 2: Genomic Architecture & Evolution**

### **2.1 The 24-Gene Unified Physiology Genome**
Instead of evolving discrete threshold variables individually, the engine packs all physiological, metabolic, and ontogenetic constants into a single `physio_dna` array. This array is subjected to mutation pressure alongside the synaptic weights:

1. **Hebbian Learning Rate (`physio_dna[0]`):** Rate at which STDP updates synaptic weights ($dw$).
2. **Dopamine Decay Tax (`physio_dna[1]`):** Astrocyte-mediated synaptic pruning tax on unreinforced weights.
3. **CPG Pacemaker (`physio_dna[2]`):** Basal period/frequency of central pattern generator sinusoidal oscillations.
4. **Basal Metabolism (`physio_dna[3]`):** Baseline somatic ATP drain consumed per frame of life.
5. **Astrocyte Refill Cost (`physio_dna[4]`):** Caloric tax deducted from stomach reserves to synthesize vesicular GABA.
6. **Heal Multiplier (`physio_dna[5]`):** Efficiency of cellular repair and health restoration during rest and sleep.
7. **Excitotox Damage (`physio_dna[6]`):** Damage penalty inflicted when intracellular calcium exceeds the apoptosis threshold.
8. **GABA Start Threshold (`physio_dna[7]`):** Intracellular calcium threshold triggering active astrocytic GABA release.
9. **GABA Action Multiplier (`physio_dna[8]`):** Inhibitory shunting potency of ambient GABA on post-synaptic current.
10. **Apoptosis Threshold (`physio_dna[9]`):** Critical calcium concentration initiating programmed cell death.
11. **Activation Threshold (`physio_dna[10]`):** Universal voltage threshold required for excitatory neurons to spike ($V_{\text{thresh}}$).
12. **Global Inhibition (GABA) (`physio_dna[11]`):** Baseline lateral feedback inhibition from central interneurons.
13. **Gasp Fuel Cost (`physio_dna[12]`):** Minimum vesicle threshold required for emergency gasping locomotion.
14. **Gasp Action Cost (`physio_dna[13]`):** Minimum neural activity threshold required for emergency gasping locomotion.
15. **Neurogenesis Prob (`physio_dna[14]`):** Basal probability of nascent adult neurogenesis sprouting during deep sleep.
16. **Neurogenesis Demand (`physio_dna[15]`):** Trophic astrocytic demand required to trigger cell division.
17. **GABA Fear Threshold (`physio_dna[16]`):** CeA amygdalar sensitivity threshold triggering pan-cortical ambient GABA freezing.
18. **Hunger Fear Override (`physio_dna[17]`):** Starvation/hunger level required to mute the amygdala and force risk-seeking foraging.
19. **Embryonic Stage Duration (`gene_embryonic_duration` = `physio_dna[18]`):** Evolvable frame duration of Stage 1 embryonic development (Pcdh culling & Harrowing audit).
20. **Juvenile Stage Duration (`gene_juvenile_duration` = `physio_dna[19]`):** Evolvable frame duration of Stage 2 juvenile critical period (NR2B $\rightarrow$ NR2A maturation).
21. **2-AG Synthesis Rate (`physio_dna[20]`):** $k_{\text{dagl}}$, rate constant for on-demand postsynaptic 2-Arachidonoylglycerol synthesis catalyzed by $\text{DAGL}\alpha$ upon calcium elevation ($[\text{Ca}^{2+} - 0.12]$). Range $[0.05, 1.50]$, default $0.50$.
22. **MAGL Clearance Rate (`physio_dna[21]`):** $\lambda_{\text{magl}}$, enzymatic hydrolysis decay rate of 2-AG via monoacylglycerol lipase in presynaptic terminals and astrocytes. Range $[0.05, 0.60]$, default $0.20$.
23. **LHb Omission Gain (`physio_dna[22]`):** Gain multiplier for active reward-omission ("disappointment" negative RPE) bursts in `LHB_LATERAL` when expected reward fails to materialize. Range $[0.10, 2.00]$, default $0.75$.
24. **RMTg GABA Brake (`physio_dna[23]`):** Efficacy of the disynaptic $\text{LHbL} \rightarrow \text{RMTg} \rightarrow \text{VTA}$ GABAergic dopamine pause and stressor-controllability gating. Range $[0.10, 2.50]$, default $1.00$.

* **Genomic Purity Enforcement:** Developmental milestones and all other physiological constants must be indexed directly from `physio_dna`. Hardcoded fallbacks (`150.0`, `300.0`, `800.0`, `min_maturation_age=300.0`) are strictly banned across all simulation kernels, visualizers, and analysis scripts.
* **Boundary Enforcement:** Any mutation to `physio_dna` is immediately clamped using `np.clip(..., PHYSIO_MIN, PHYSIO_MAX)` before execution to prevent NaN explosions.

### **2.2 Fetal Development & The Harrowing**
* **Static Initialization:** A newly birthed matrix is initialized with static weights ($-0.25$ to $0.25$).
* **Pcdh$\gamma$ Homophilic Culling (`apply_pcdh_culling`):** Stage 1 embryonic development models density-dependent competition. Clustered Gamma-Protocadherin homophilic binding stimulates survival signaling; crowded neurons lacking homophilic matching contacts undergo Bax-mediated apoptosis prior to behavioral testing.
* **The Harrowing (`apply_the_harrowing`):** Newborns face an immediate Astrocyte eligibility audit at the culmination of Stage 1 (`frames_lived == int(gene_embryonic_dur)`). Astrocytes audit all non-protected synapses. Crucially, the harrowing enforces **Phylogenetic Ancestor Protection** (`phylogenetic_mask` / `protected_nodes_mask`), strictly safeguarding inherited circuits from earlier curriculum tiers and hardwired reflex arcs from apoptotic culling. Non-protected chaotic, uncoordinated connections are stripped away, yielding a lean, highly sparse neural matrix (>80–90% pruned) before evaluation.
* **Embryonic Coma Immunity:** Developing embryos inside incubating eggs (`frames_lived < int(gene_embryonic_dur)`) are strictly exempt from catatonic coma culling (`coma_counter[1] = 0`), permitting necessary embryonic stillness.

### **2.3 Evolutionary Filtering & Branch Pruning**
The `headless.py` trainer utilizes aggressive Branch-and-Bound search mechanics:
* **The Triathlon (Median Filter):** To eliminate lucky RNG, every genome is evaluated across 3 distinct lives. The final fitness score is the **Median** of these 3 runs. Only stable phenotypes survive.
* **Stage 2 Motility Audit ("The Sin of Sloth"):** Evaluated 150 frames post-hatching (`motility_eval_frame = int(gene_embryonic_dur) + 150`). If the newly hatched juvenile has not crawled at least $5.0\text{ px}$ from its egg spawn coordinates (indicating severe locomotor paralysis or unresponsive circuitry), it is executed immediately ("Executed for the sin of sloth").
* **Intrinsic CPG Foraging Undulation:** When awake post-hatching, the Central Pattern Generator (`idx_cpg_pacemaker`) drives alternating sinusoidal left-right thrust, ensuring exploratory motility across the arena.
* **Ancestral Fatigue (Double Rollback):** If a lineage stagnates, it rolls back to the previous save point. Each reversion to the exact same ancestor halves the lineage patience exponentially.
* **Branch Severing:** If a lineage hits the same save point 3 times or patience drops below 100 frames, the branch is permanently severed. The engine pops multiple ancestors off the `ancestry_stack` to explore an alternate genetic pathway.
* **Catastrophic Strike System:** If a mutation causes a child to score <25% of the target, an accelerated stagnation penalty is applied.

### **2.4 The Curriculum & Thermodynamic Squeeze**
Evolution is guided by an escalating `Curriculum`:
* **Phylogenetic Staging:** As `TARGET_TIER` increases, new morphological hardware is unlocked (e.g., Amygdala, Pain Receptors, CPG, Retinotopic Vision).
* **The Thermodynamic Squeeze:** Higher tiers drastically reduce starting ATP (`starting_yolk`), forcing the network to abandon chaotic webs and evolve energy-efficient Small-World networks.
* **Foundation Protection:** When advancing tiers, unlocking new hardware injects static that can crash scores. The engine punctures the target hurdle down by 20%, giving the lineage grace frames to integrate new organs without losing foundational motor circuits.
* **Heroic Instantiation:** If a lineage surpasses the tier's `hero_threshold`, the simulation halts and saves the champion permanently.

---

## **Part 3: The Gut-Brain Axis & Thermodynamics**

### **3.1 Basal Metabolism & Stomach Mechanics**
Energy is bounded by the gut array (`stomach[0]`):
* **Basal Drain:** Every frame, a baseline metabolic cost (`p_basal_metab`) is deducted, scaled by the ratio of living cells:
  $$\text{stomach}[0] -= \text{base\_drain} \times \left(1.0 + (\text{orexin\_level} \times 0.5)\right)$$
* **Cognitive Load Tax:** Thinking, panicking, and high arousal increase caloric burn by up to 50%.
* **Parasympathetic Healing (Rest & Digest):** During NREM sleep (`vlpo_state[0] == 1`), the organism heals $0.05$ health per frame at an explicit thermodynamic cost of $0.1$ ATP deducted from `stomach[0]`.

### **3.2 Astrocyte Capitalism & Trophic Starvation**
* **Eligibility Audit:** On every frame, Astrocytes evaluate `node_traces` across every neuron.
* **Trophic Demand:** If a synapse contributes actively to survival, Astrocytes feed it by drawing ATP from the stomach. Inactive synapses are starved.
* **Apoptosis:** Unfed neurons accumulate trophic damage. When `neuron_health[i]` hits $0.0$, the node is functionally dead (tombstoned), sculpting brain density to fit environmental complexity.

### **3.3 Cajal's Wiring Economy (Small-World Networks)**
To prevent dense $64 \times 64$ or $1024 \times 1024$ matrices from becoming metabolic "gas guzzlers," the engine enforces Cajal's structural laws:
* **Grey Matter (Type 0 - Local Interneurons, ~85%):** Subject to a strict radial cutoff (`r_max`). Any synapse extending beyond this distance is immediately severed, forming cheap localized cortical columns.
* **White Matter (Type 1 - Projection Hubs, ~15%):** Exempt from radial limits but penalized by an exponential **Euclidean Distance Tax**:
  $$\text{distance\_tax} = (\text{p\_astro\_cost} \times 0.005) \times (1.0 + 0.015 \times \text{wire\_len\_sq})$$
* **Axonal Retraction:** Long-range highways require high, synchronous co-activity (`coactivity >= required_demand`). Inactive long-range wires decay and are pruned (`weights[w_idx] = 0.0`).

---

## **Part 4: Neuro-Glial Homeostasis & ARAS**

### **4.1 The Ascending Reticular Activating System (ARAS)**
The brain relies on global neuromodulation broadcast across the grid:
* **Dopamine:** Drives Neo-Hebbian Long-Term Potentiation (LTP).
* **Serotonin:** Mediates behavioral inhibition, resilience, and Long-Term Depression (LTD).
* **Norepinephrine:** Orchestrates emergency panic, vigilance, and sleep resets.
* **Acetylcholine:** Drives attention, sensory transmission, and sleep-state transitions.
* **GABA:** Serves as the global inhibitory brake, noise suppressor, and sleep paralytic.

### **4.2 Orexin & Starvation-Gated Focus**
The Lateral Hypothalamus acts as the master wakefulness and focus orchestrator:
* **Scalar Derivation:** $\text{orexin\_level} = \max(0.0, \min(1.0, 1.0 - (\text{stomach}[0] / \text{max\_stomach})))$.
* **Synaptic Noise Modulation:** Background synaptic noise is scaled by $\text{noise\_multiplier} = 1.0 - \text{orexin\_level}$. Starving organisms experience zero noise (pure instinct), while full organisms experience high noise (exploratory drift).
* **The Hypothalamic Veto & Threat Spiking:** Threat evaluation computes $\text{base\_threat} = \max(\text{cea\_activity}, \text{pain\_signal})$, reading actual action potentials from the Central Amygdala (`activations[idx_amygdala_cea]`) and nociceptive pain signals. Orexin suppresses the Central Amygdala (`effective_threat = max(0.0, base_threat - (hunger * hunger_veto))`). Starving organisms override their fear of predators to forage.
* **Physiological Feeding Suppression:** When effective threat exceeds threshold, panic triggers ambient GABA release in hypothalamic domains and directly inhibits interoceptive feeding neurons (`idx_hunger_hypothalamus`, `idx_sated`). Mutating or zeroing raw sensory `inputs` buffers is strictly forbidden.
* **Sated Sensor:** Node 10 (`SATED`) remains an active explicit sensory channel, allowing associative networks to evolve deliberate behavioral routines (nesting, sleeping) when full.

### **4.3 Sleep Architecture, Circadian Entrainment & Thermoregulation**
Sleep is a dynamic 3-phase cycle governed by the Suprachiasmatic Nucleus (SCN), VLPO, and Adenosine:
* **Adenosine Accumulation:** Wakeful ATP burn accumulates `adenosine_pool`. Crossing `dynamic_sleep_thresh` flips `vlpo_state[0] = 1`.
* **Full Retinotopic Thalamic Blindfold:** During sleep, thalamocortical gating systematically zeroes nociceptive pain inputs (`idx_pain_l`, `idx_pain_r`) and all 64 photoreceptors of both compound retinas (nodes `0..63` for `EYE_L`, nodes `256..319` for `EYE_R`). Blinding all 128 photoreceptors prevents photon flux across the visual field from destabilizing sleep states or corrupting circadian rhythms.
* **Curriculum-Gated Photic SCN Entrainment:** In Section 2.8, photic drive for circadian phase entrainment and tonic serotonin synthesis strictly averages photon flux across living, curriculum-unlocked photoreceptors (`allowed_node_mask[n] and neuron_health[n] > 0.0`), preventing locked or dead visual sensors from driving circadian rhythms.
* **Thermoregulatory Sleep Gating:** Ambient temperature sensors calculate `avg_hot` and `avg_cold`, shifting the VLPO sleep threshold (`dynamic_sleep_thresh += (avg_cold * 100.0) - (avg_hot * 30.0)`). Severe freezing (`avg_cold > 0.75`) triggers an emergency hypothermia wakeup. Thermal drives are strictly gated by curriculum unlocks and cellular viability (`allowed_node_mask[idx]` and `neuron_health[idx] > 0.0`), utilizing continuous graded receptor potentials scaled by `neuron_health[idx]`.
* **Motor Atonia:** During sleep, motor outputs are locked to zero, preventing movement.
* **NREM Sleep:** Deep restorative phase; global GABA flood; glymphatic clearance.
* **REM Sleep:** Norepinephrine and Serotonin drop to 0.0 while Acetylcholine rebounds to 1.0, enabling high-plasticity memory replay without threat interference.

### **4.4 Predator Kinematics, Optics & The Wakeup Reflex**
* **Dynamic Predator Optics (T-Rex Vision):** Birds detect prey within a $400\text{px}$ visual radius. Glare at high noon penalizes range by up to 50%. Stillness (`worm_speed < 0.1`) invokes **Motion Camouflage**, collapsing avian vision and favoring the evolution of nocturnal sleep cycles.
* **Perimeter Spawning:** Predators spawn exclusively on the arena perimeter, providing a warning window for worms to detect threat scents and react.
* **Digest & Flee State:** After striking, birds enter state 3, reversing velocity and ignoring targets to simulate feeding time and allow prey escape.
* **Delta-Trauma Sensor (Nociception):** Damage deltas (`previous_hp - current_hp`) are mapped to `idx_pain_int`.
* **The Subcortical Wakeup Reflex:** High nociceptive pain (`inputs[idx_pain] > 0.5`) while asleep violently shatters sleep: adenosine is purged, ambient GABA cleared, and NE/CeA spiked (`activations[idx_amygdala_cea] = 1.0`). Transient input pulses clear immediately across substeps to prevent permanent latching.

---

## **Part 5: Electrophysiology & Neuroplasticity**

### **5.1 Spike Frequency Adaptation (SFA) & Motor Refractory Kinetics**
To prevent continuous inputs from locking neurons in permanent seizure states, slow-acting potassium channels are modeled via `neuron_fatigue`:
* Each spike increases fatigue ($+0.05$). Fatigue is added directly to the firing threshold ($p_{\text{act\_thresh}} + \text{fatigue}$).
* Fatigue recovers slowly ($-0.005$ per frame) and is bounded between $0.0$ and $0.4$.
* This dynamic naturally breaks steady inputs into rhythmic, oscillatory bursts, forming Central Pattern Generators (CPGs).
* **Neuromuscular Motor Actuator Fatigue:** Motor nodes (`OUT_*`, `OUT_L`, `OUT_R`, `OUT_BITE`) are fully subject to biological SFA. Under sustained drive, threshold elevates dynamically from $0.40 \to 0.80$, preventing permanent motor saturation and forcing biologically realistic burst-and-glide or rhythmic steering patterns.
* **Motor Repolarization Refractory Timer:** Firing sets `refractory_timers[i] = 1.0` on motor neurons, enforcing absolute sodium channel repolarization and preventing intra-step double firing.
* **Motor Adenosine Coupling:** High motor exertion drives local $A_1$ adenosine accumulation (`adenosine_pool[d] += 0.05`), modeling biological muscle/motor unit ATP consumption.

### **5.2 Biochemical Recycling Ecosystem**
* **Astrocyte GABA Shuttle:** When ambient GABA decays, 95% is recycled into `astrocyte_gaba`; the stomach only pays ATP to synthesize the missing 5%.
* **Monoamine Reuptake:** Transporters (DAT, SERT, NET) reabsorb ~80% of released monoamines intact, heavily discounting synthesis costs.
* **Metabolic Waste:** Waste is generated exclusively by Basal Protein Turnover and Excitotoxic Stress ($Ca^{2+} > \text{p\_apoptosis\_calc}$).

### **5.3 Opponent Learning: Dopamine (LTP) vs. Bipartite Serotonin ($\text{5-HT}_{1\text{A}}$ Pruning & $\text{5-HT}_{2\text{A}}$ REBUS)**
* **Dopamine "Wanting" Wave:** Released upon feeding when hungry. Triggers Neo-Hebbian LTP. Decays slowly (~2% per frame), creating an exploratory drive following food ingestion.
* **Bipartite Serotonergic Plasticity:** Calm daylight tonic serotonin spares `synaptic_tags`-marked engrams for reward or REM consolidation. Moderate supra-tonic aversive surges recruit high-affinity $\text{5-HT}_{1\text{A}}$ receptors to selectively prune unrewarded tagged actions, while acute crisis surges recruit low-affinity $\text{5-HT}_{2\text{A}}$ receptors to boost active-coping learning rates, elevate glial $\text{D-serine}$ STDP co-agonism, and trigger **REBUS** relaxation of entrenched priors ($|w| > 0.55$).

### **5.4 Synaptic Tagging and Capture (STC) & SHY Downscaling**
To solve the credit assignment problem and prevent accidental reinforcement of background noise:
* **Dual-Timescale Decay:**
  * *Eligibility Traces (`traces`):* Fast transient markers (`decay = 0.95`, half-life in seconds) capturing immediate neuromodulatory bursts.
  * *Synaptic Tags (`synaptic_tags`):* Semi-permanent protein tags (`retention = 0.9998`, half-life ~2,770 frames) allowing daytime experiences to survive until nighttime NREM consolidation.
* **Trace-Penalty STDP:** Silent feeder synapses on active motor nodes receive penalties, maintaining >90% network sparsity.
* **Synaptic Homeostasis Hypothesis (SHY):** During NREM sleep, a downscaling multiplier ($0.9999 + 0.0001 \times \text{protection}$) erases 0.01% of background noise per frame while preserving tagged daytime engrams.

### **5.5 Endocannabinoid Retrograde Signaling: DSI, DSE, eCB-LTD & Astrocytic Coupling**
To model activity-dependent retrograde feedback across synapses, 2-Arachidonoylglycerol (2-AG) is synthesized on-demand postsynaptically and signals retrogradely to presynaptic $\text{CB}_1$ receptors:
* **On-Demand Postsynaptic Synthesis (Gene 20, $k_{\text{dagl}}$):** Synthesized upon concurrent action potentials and intracellular calcium elevation ($[\text{Ca}^{2+} - 0.12] > 0$) via $\text{DAGL}\alpha$: $\Delta [2\text{-AG}] = k_{\text{dagl}} \cdot V_i \cdot \frac{[\text{Ca}^{2+} - 0.12]}{[\text{Ca}^{2+} + 0.35]}$.
* **Presynaptic & Glial Enzymatic Clearance (Gene 21, $\lambda_{\text{magl}}$):** Cleared each frame by Monoacylglycerol Lipase (MAGL): $[2\text{-AG}] \leftarrow [2\text{-AG}] \cdot (1.0 - \lambda_{\text{magl}})$.
* **DSI vs. DSE Divergence:**
  * **Depolarization-Induced Suppression of Inhibition (DSI):** $\text{CB}_1\text{R}$ on GABAergic terminals suppresses inhibitory currents by up to 85% ($dsi\_mod = \max(0.15, 1.0 - 0.85 \cdot [2\text{-AG}])$), transiently lifting the interneuron brake to enable Dentate Gyrus pattern completion and episodic encoding.
  * **Depolarization-Induced Suppression of Excitation (DSE):** $\text{CB}_1\text{R}$ on glutamatergic terminals suppresses excitatory drive by up to 30% ($dse\_mod = \max(0.70, 1.0 - 0.30 \cdot [2\text{-AG}])$), providing homeostatic negative feedback against runaway excitation.
* **eCB-LTD (Input-Specific Synaptic Depression):** In Section 4 (`SYNAPTIC TAGGING & NEO-HEBBIAN CAPTURE`), for tagged synapses (`synaptic_tags[w_idx] > 0.01`), sustained postsynaptic 2-AG (`ecb_2ag[j] > 0.15`) combined with coincident presynaptic eligibility activity (`node_traces[i] > 0.1`) during low-reward periods (`dopamine[d] < 0.20`) recruits calcineurin ($\text{PP2B}$) and dephosphorylates active-zone scaffolding protein $\text{RIM1}\alpha$, downscaling synaptic weight magnitude toward `0.0` (`ecb_ltd = (ecb_2ag[j] * 0.5) * node_traces[i] * effective_lr * (1.0 - 5.0 * dopamine[d])`) while preserving silent daytime-tagged engrams.
* **Perisynaptic Astrocytic CB1 Signaling & ANLS Lactate Shuttling:** Spillover 2-AG binds astroglial $\text{CB}_1\text{R}$, triggering $G_q$-coupled $\text{PLC}\beta$-$\text{IP}_3$ cascade. Elevated astrocytic $\text{IP}_3$ stimulates glycogenolysis to fuel the Astrocyte-Neuron Lactate Shuttle (ANLS), replenishing neurotransmitter vesicle reserves ($vesicles[i]$) during high metabolic activity.

### **5.6 Epithalamic Lateral Habenula (`LHB_LATERAL` & `LHB_MEDIAL`) Anti-Reward Circuit**
The Lateral Habenula ($\text{LHb}$) serves as the brain's primary anti-reward hub (`Type 9: LHB_ANTIREWARD_BURST`), bridging reward-omission disappointment, monoaminergic suppression, and tripartite glial potassium buffering:
* **Anatomical & Curriculum Split ($\text{LHbM} \rightarrow \text{LHbL}$):**
  * **`LHB_LATERAL` (Unlocked in Tier 3 `PHASE 3: RESOURCE MANAGEMENT`):** Receives value-expectation signals and projects to the GABAergic Rostromedial Tegmental Nucleus ($\text{RMTg}$) to disynaptically pause VTA dopamine.
  * **`LHB_MEDIAL` (Unlocked in Tier 4 `PHASE 4: THE PREY`):** Receives limbic/nociceptive stress and circadian (`SCN_CLOCK`) inputs, projects unidirectionally to `LHB_LATERAL`, and regulates the Dorsal Raphe Nucleus ($\text{DRN}$) serotonin surge.
* **Hyperpolarization-First $\text{T-VSCC} + \text{NMDAR}$ Rebound Bursting & $\text{Kir4.1}$ $[\text{K}^+]_o$ Coupling:**
  * $\text{LHb}$ neurons are $\text{VGLUT2}^+$ glutamatergic cells lacking local GABA interneurons (exempt from local domain `ambient_gaba` shunting).
  * Hyperpolarization or astrocytic $\text{Kir4.1}$-mediated drops in `domain_potassium` ($[\text{K}^+]_o < 4.0\text{ mM}$) de-inactivate low-threshold T-type $\text{Ca}^{2+}$ channels ($h_T$), lowering the firing threshold and driving high-calcium $\text{T-VSCC} + \text{NMDAR}$ bursts.
* **Active Omission Learning $\rightarrow$ $\text{RMTg}$ Dopamine Pause $\rightarrow$ `eCB-LTD`:**
  * When high reward expectation ($V_{\text{expect}} > 0.20$) coupled with an active jaw strike (`OUT_BITE`) or vanished food cue fails to yield a meal, `LHB_LATERAL` fires a phasic negative-RPE burst scaled by **Gene 22 (`LHb Omission Gain`)**.
  * This burst recruits the **Gene 23 (`RMTg GABA Brake`)** to rapidly pause `dopamine[d]` below `0.20`, directly unlocking Section 4 `eCB-LTD` to depress the unrewarded active foraging synapses.
* **Reciprocal $\text{VTA} \rightarrow \text{LHb}$ Suppression & Active Avoidance Relief:**
  * Acute reward ingestion (`SATED` / `CCK`) inhibits `LHB_LATERAL` and `LHB_MEDIAL`.
  * Successful active avoidance of a predicted threat ($T_{\text{expect}} > 0.30$ with zero pain and active motor agency) hyperpolarizes `LHB_LATERAL` below baseline, disinhibiting VTA dopamine to broadcast a positive safety relief pulse.
* **Stressor Controllability Gating & Retinohabenular Daylight Resilience:**
  * High motor agency during stress recruits top-down $\text{vmPFC} \rightarrow \text{DRN}$ GABA inhibition (`controllability_gate`), attenuating the serotonin flood and preventing chronic $\text{Kir4.1}$ potassium hyper-clearance.
  * Inescapable stress drives unchecked $\text{LHbM}$ bursting, lowers `domain_potassium`, and clamps `tonic_serotonin` recovery in Section 8—recoverable through sleep or bright daylight (`SCN_CLOCK` / ipRGC photic inhibition).

### **5.7 Bipartite Serotonergic Coping: $\text{5-HT}_{1\text{A}}$ vs. $\text{5-HT}_{2\text{A}}$ Receptor Bifurcation**
To capture the opposing thermodynamic, subcellular, glial, and computational roles of serotonin across tonic vs. crisis states (`Section 1.95` of [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py)), each astrocyte domain computes receptor occupancy from `serotonin[d]`:
* **Thermodynamic Affinity & Heterodimer Uncoupling (Genes 24 & 25):**
  * **$\text{5-HT}_{1\text{A}}$ ($G_{i/o}$, $K_{1\text{A}} = 0.22$, $n = 1$, Gene 24 `5-HT1A Impulse Gain`):** Saturates early during calm waking and moderate stress to enforce passive patience and impulse control.
  * **$\text{5-HT}_{2\text{A}}$ ($G_{q/11}$, $K_{2\text{A}} = 1.35$, $n = 2$, Gene 25 `5-HT2A Sensory/Plast Gain`):** Remains quiescent at tonic levels ($\sim 4.7\%$ at `5-HT = 0.30`) and surges cooperatively during acute crises (`5-HT > 1.5`).
  * **$\text{5-HT}_{1\text{A}}\text{–5-HT}_{2\text{A}}$ Isoreceptor Allosteric Uncoupling:** High $\text{5-HT}_{2\text{A}}$ $G_q/\text{PKC}$ activation trans-inhibits $\text{5-HT}_{1\text{A}}$ coupling ($O_{1\text{A}} = g_{1\text{A}} \cdot O_{1\text{A,raw}} \cdot \max(0.20, 1.0 - 0.65 O_{2\text{A}})$), releasing locomotor motoneuron shunting during crisis escape.
* **Subcellular Polarity, Regional Gradient & `AMYGDALA_BLA` $\text{5-HT}_{1\text{B}}$ Filter:**
  * **AIS $\text{5-HT}_{1\text{A}}$ Gate:** Suppresses spontaneous thermal noise and raises firing thresholds (`+0.04 * eff_1a`), enriched in hippocampal allocortex (`b_type == 3, 4`).
  * **Apical $\text{5-HT}_{2\text{A}}$ Gain & $I_{\text{sAHP}}$ Relief:** Amplifies incoming excitatory synaptic drive (`1.0 + 0.35 * eff_2a`) and suppresses spike-frequency adaptation (`neuron_fatigue`), enriched in visual and tectal columns (`is_vis_domain`, `b_type == 6, 7, 8`).
  * **Presynaptic `BLA` $\text{5-HT}_{1\text{B}}$ Filter & Corticolimbic Moderation:** Clamps glutamatergic EPSCs onto `AMYGDALA_BLA` by up to $\sim 55\%$ while moderating `perceived_threat` via postsynaptic $\text{5-HT}_{1\text{A}}$ and top-down cortical $\text{5-HT}_{2\text{A}}$ tone.
* **Tripartite Astrocytic Divergence:**
  * **$\text{5-HT}_{1\text{A}}$ Glial Neuroprotection:** Stimulates retrograde $\text{S100B}$ trophic support in Section 5 and accelerates non-retinal `metabolic_waste` clearance ($\text{EAAT2}/\text{Nrf2}$) in Section 6.
  * **$\text{5-HT}_{2\text{A}}$ Glial Excitation:** Triggers `domain_ip3` $\text{Ca}^{2+}$ waves, $\text{ANLS}$ `domain_lactate` glycogenolysis, $\text{PLC}\beta$ `2-AG` synergy, visual GAT modulation, and $\text{D-serine}$ NMDAR STDP co-agonism.
* **REBUS Prior Relaxation & $\text{DRN}$ Feedback Loops:**
  * **REBUS (`eff_2a_j > 0.25`):** Gently relaxes rigid, unrewarded high-magnitude priors ($|w| > 0.55$) toward $\pm 0.55$ during waking crises without erasing moderate or newly formed weights.
  * **$\text{DRN}$ Homeostasis:** Somatodendritic $\text{5-HT}_{1\text{A}}$ autoreceptors pace basal synthesis when `serotonin <= eff_tonic_serotonin`, while cortical $\text{5-HT}_{2\text{A}} \rightarrow \text{DRN GABA}$ feedback accelerates post-surge SERT clearance.

---

## **Part 6: Script Suite, Modular Architecture & MMO Ecosystem**

### **6.1 Data-Oriented Modular Architecture**
* **`/models/` (Blueprints):** `species.json`, `organism.py`, `environment.py`. Contains static layouts, limits, and anatomical indices. Pure data; no runtime simulation math.
* **`/core/` (The Engine Room):** `physics_engine.py`, `physiology_engine.py`, `cognitive_engine.py`, `vision_engine.py`, `genetics.py`. Pure math, pure 1D NumPy arrays, compiled via `@njit(fastmath=True, nogil=True)`. No disk I/O, no printing.
* **`/runners/` (Execution Entry Points):**
  * `headless.py`: ThreadPool training harness utilizing thread-isolated deep copies of `EnvironmentBlueprint` to prevent food/predator cross-thread teleportation.
  * `headed.py`: Read-only PyGame forensic visualizer. Strictly forbidden from declaring local physics constants.
  * `inspect_dna.py`: Forensic autopsy utility detailing white/grey ratios, gene expressions, and Dale's Principle verification.
* **`/history/` (Evolutionary Archives):** Local CSV telemetry logs per curriculum tier (`history_tier_*.csv`). Excluded from Git tracking (`.gitignore`) to maintain repository hygiene while preserving historical training trajectories.

### **6.2 Distributed MMO Framework (UDP)**
* **The Server (`server.py`):** Authoritative physics referee. Runs `multiplayer_physics_step()` at 10Hz, resolving spatial collisions, predator AI, and food respawns. Blind to neural chemistry.
* **The Client (`client.py`):** Biological host running at 60Hz. Holds matrices, computes `brain_step`, and manages local cellular decay.
* **Temporal Integration Accumulator:** To bridge the 60Hz SNN brain and 10Hz network tick, the client runs 6 biological sub-frames per tick, accumulates discrete motor spikes, and divides by 6.0 to transmit smooth analog currents, eliminating kinematic cancelation.
* **Localized Intra-Lifetime Plasticity (Saving the Soul):** When `client.py` shuts down, it overwrites its local `.npz` file with updated weights, ensuring organisms retain intra-lifetime social learning across sessions.

---

## **Part 7: Asynchronous Metabolic Routing & The Dual-Engine**

### **7.1 The Isoelectric Paradox & Decoupling**
While electrical ions in astrocytes spread instantaneously, the physical diffusion of biochemical metabolites across gap junctions is vastly slower. Calculating $O(N^2)$ diffusion inside high-frequency spiking loops bottlenecks compute.

### **7.2 The Dual-Router Microservice Architecture**
* **Router A: Primary Fast Electrical Loop (`brain_step`):**
  * Spiking potentials, voltage, intracellular calcium, vesicle depletion, axonal transmission.
  * Runs 6 sub-frames per tick at pure C-speeds. Never waits for wide-area diffusion matrices.
* **Router B: Secondary Slow Metabolic Loop (`syncytium_step`):**
  * Batched astrocyte diffusion executing asynchronously once per network tick.
  * Compresses multi-frame slow metabolic balancing into single vectorized operations.
  * Houses the **Fire Door Protocol** to quarantine local domains under acute trauma.

### **7.3 Syncytial Compartmentalization & Glial Barriers**
Astrocytic gap junctions do not form a single homogeneous pan-cerebral syncytium. To avoid metabolic cross-contamination and prevent inhibitory shunts, `_build_syncytium_matrix` enforces anatomical glial partitions using `node_biophysics_type` and `PROFILE_MAP`:
* **Müller Glia Compartment:** Retinal domains (`ANALOG_PHOTORECEPTOR`, `SAC_DUAL_TRANSMITTER`) are restricted to an isolated retinal glial syncytium.
* **Hippocampal Glia Limitans:** Dentate Gyrus and Hilar domains (`DG_GRANULE_CELL`, `HILAR_MOSSY_CELL`: `CORE1`, `CORE2`, `CORE3`) couple exclusively to each other in a dedicated hippocampal triangle, insulated from subcortical reflex (`SPINAL_REFLEX`) and motor networks.
* **Locomotor CPG Barrier:** Central Pattern Generator and motor domains (`CPG_BURST_OSCILLATOR`, `OUT_*`) buffer among themselves without leaking lactate or ions into upstream sensory or cognitive centers.
* **Local Ambient GABA Confinement:** Ambient GABA is strictly localized to its home domain and excluded from gap junction diffusion (`diff_gaba = 0`), preventing hippocampal and fear-induced ambient GABA from paralyzing motor steering and spinal reflexes.

---

## **Part 8: The "Treasure Map" Sparse Matrix Architecture**

### **8.1 The Dense Void Elimination**
Evaluating dense $N \times N$ matrices in 90%+ sparse brains wastes hundreds of thousands of CPU cycles on zero-weight calculations.

### **8.2 Dual-Map Architecture (CSR & CSC)**
Using `scipy.sparse` pre-allocated index arrays passed into Numba:
* **CSR (Compressed Sparse Row):** Maps outgoing connections. Used for STC Plasticity, Trophic Pruning, and SHY Downscaling to jump directly to target nodes.
* **CSC (Compressed Sparse Column):** Maps incoming connections. Used exclusively during the Forward Pass to jump directly to active input sources.

### **8.3 Tombstoning & Rebuilds**
* **Synaptic Pruning:** Pruned synapses are zeroed in-place ($w = 0.0$) as tombstones without resizing C-arrays.
* **Adult Neurogenesis:** When new synapses sprout, the Python harness halts physics briefly, executes `compile_sparse_matrices_numba()`, rebuilds the CSR/CSC maps, and purges all dead tombstones.

---

## **Part 9: Active Biomechanics & The Maturation Gate**

### **9.1 Active Ingestion (Bite Mechanics) & The Maturation Gate**
Organisms with an `OUT_BITE` actuator (Type 1) cannot feed via passive contact collisions once past the embryonic phase:
* **Stage 1 (Embryonic Development, $\text{frames\_lived} < \text{physio\_dna}[18]$):** Passive contact absorption / yolk feeding is permitted. Direct physical collisions between the mouth and food within mouth range passively increment calories to sustain initial somatic and neural development.
* **Stage 2 (Juvenile Critical Period, $\text{physio\_dna}[18] \le \text{frames\_lived} < \text{physio\_dna}[18] + \text{physio\_dna}[19]$):** Passive grazing is permanently disabled upon entering Stage 2. Caloric ingestion strictly requires active jaw muscular actuation (`OUT_BITE > 0.08`) while facing food within a frontal $\pm 60^\circ$ mouth arc. This forces adolescent organisms to learn whisker-guided prey alignment and sensorimotor biting under elevated neurosteroid plasticity.
* **Stage 3 (Adulthood, $\text{frames\_lived} \ge \text{physio\_dna}[18] + \text{physio\_dna}[19]$):** Active biting remains mandatory (`OUT_BITE > 0.08`, $\pm 60^\circ$). Passive feeding remains impossible.
* **Sensory-Ingestion Precedence:** Tactile whisker physics (`calculate_tactile_signals`) MUST execute **before** consumption to ensure Hebbian learning associates tactile sensation with feeding rewards.

### **9.2 Oviposition Gating & Egg Incubation**
* Organisms must complete juvenile development before reproductive activation.
* Oviposition requires reaching $\ge 70\%$ stomach capacity, consuming a massive 35% of max ATP.
* Eggs exist as physical, vulnerable entities in the world for 250 frames, susceptible to predation.

---

## **Part 10: Retinotopic Vision & Spatial Senses**

### **10.1 3D Analytical Raycasting (Zero-Allocation & Physical Optics)**
`calculate_retinotopic_vision()` in `core/vision_engine.py` casts 3D analytical rays from the organism's viewpoint to render ground planes, arena walls, food spheres, and predators directly into 1D neural input slices without external graphics engines or GIL lockups:
* **Solar Elevation & Celestial Geometry:** Computes dynamic solar elevation angle ($\theta_{sun}$) and azimuthal sun vectors across diurnal cycles.
* **Lambertian Physical Albedo Shading:** Applies physically grounded diffuse albedo coefficients and surface normals across terrain, boundary boundaries, and food spheres.
* **Analytical Shadow Raycasting:** Employs secondary analytical occlusion raycasts from ray collision hit points back toward the sun, projecting geometrically accurate shadows across the arena floor to drive visual predator detection and phototaxis.

### **10.2 Microservice Anatomical Partitions**
Large brains (1024+ nodes) are partitioned into isolated processes (Visual Cortex, Cognitive Core, Motor Hub) on dedicated CPU cores, communicating across lock-free shared memory ring buffers representing axonal white-matter tracts.

### **10.3 Retinoscopic View Alignment & Binocular Fidelity**
In the multi-pane forensic visualizer (`runners/headed.py`):
* Left and right visual cortex neural slices are mapped to their respective lateral eye fields with correct column orientation matching retinal receptive field geometry.
* Retinoscopic projection prevents left/right sensory duplication or mirrored artifacting, ensuring forensic monitors accurately depict differential visual inputs (e.g., prey or predator approaching from a specific lateral quadrant).

---

## **Part 11: MMO Networking & Telemetry**
* **32-Bit DNA Payloads:** Uses unsigned 32-bit integers (`I` format) for DNA payload lengths, eliminating 16-bit integer overflow crashes on genomes larger than 256 nodes.
* **Exact Actuator Streaming:** Clients stream the exact `NumMotors` float array to support complex multi-motor morphologies.
* **Sub-Frame Kinematic Synchronization:** Server physics steps sub-frames to match client kinematics, ensuring identical movement physics across networked and headless environments.

---

## **Part 12: Headless Evolution Refinements**
* **Empty-Stack Recovery:** If an ancestral stack empties during extensive rollbacks, the engine punctures the hurdle by 20%, resets stagnation, and re-seeds the root ancestor to prevent deadlocks.
* **Harmonic Diminishing Returns:** Egg reproduction awards fitness governed by a harmonic sequence ($\lfloor 20,000 / i \rfloor$), preventing runaway fitness exploits from single-strategy spamming.

---

## **Part 13: Ontogenetic Lifecycle & Evolving Adolescence (Neoteny)**

### **13.1 Geneticization of Developmental Milestones & Genomic Purity**
The engine supersedes static frame constants ($150$ and $300$) by adding evolvable genes to `physio_dna`:
* **Gene 19 (`gene_embryonic_duration` = `physio_dna[18]`):** Sets the duration of Stage 1 (Embryonic/Fetal Development).
* **Gene 20 (`gene_juvenile_duration` = `physio_dna[19]`):** Sets the duration of Stage 2 (Juvenile Critical Period).
* **Strict Genomic Sourcing:** All simulation kernels (`core/physics_engine.py`, `core/physiology_engine.py`, `systems/simulator.py`) and analysis tools (`client.py`, `inspect_dna.py`, `partitions/cognitive_core.py`) MUST query `physio_dna[18]` and `physio_dna[19]` directly. Hardcoded fallbacks (such as `150.0`, `800.0`, or `min_maturation_age=300.0`) are permanently purged from the codebase.

### **13.2 Evolutionary Dynamics of Neoteny vs. Precocity**
Mutation pressure dynamically adjusts the length of adolescence:
* **Neoteny (Prolonged Plasticity):** Extending Stage 2 maintains the prolonged NR2B coincidence window, elevated neurosteroid tone ($5\alpha,3\alpha\text{-THPROG}$), and abGC hyper-excitability, allowing lineages in complex environments to master difficult sensorimotor coordination.
* **Precocious Adulthood:** Compressing Stage 2 accelerates the KCC2 switch, rapidly unlocks active biting, and achieves early oviposition readiness for fast reproductive fitness in simple or high-mortality environments.

### **13.3 Continuous Normalized Developmental Kinetics**
Developmental transitions scale with normalized ontogenetic progress:
* Stage 1 progress: $\tau_1 = \text{frames\_lived} / \text{gene\_embryonic\_duration}$.
* Stage 2 progress: $\tau_2 = (\text{frames\_lived} - \text{gene\_embryonic\_duration}) / \text{gene\_juvenile\_duration}$.
* This dynamically scales the continuous $NKCC1 \rightarrow KCC2$ polarity inversion, neurosteroid decay, and NMDAR subunit maturation regardless of evolving lifespans.

---

## **Part 14: Research Codex Harmonization & Biological Fidelity**

Derived from comparative synthesis against the 59 research documents in the **Alife** NotebookLM repository:

### **14.1 Oxytocin & Pro-Social Neurochemical Circuitry**
* **Oxytocin (OXT) Neuromodulatory Pool:** An extracellular OXT array in `core/physiology_engine.py` triggered by conspecific sensory cues and proto-social bot interactions (`SMELL_BOTS_L`, tactile contacts).
* **Biphasic Prohormone Cleavage:** Model sequential enzymatic degradation of OXT: rapid cyclic parent hormone action followed by lingering bioactive metabolites ($\text{OT}(4\text{--}9)$ for long-term prosocial memory retention and $\text{MIF}-1$ for positive allosteric modulation of $D_2/D_4$ dopamine receptors).
* **Mesolimbic Anandamide Coupling:** OXT release in the Nucleus Accumbens stimulates local synthesis of endocannabinoids (anandamide binding to CB1 receptors), reinforcing prosocial approach behaviors.
* **Amygdalar Fear Extinction:** OXT projects to the BLA and CeA to recruit fast-spiking GABAergic interneurons (+200% local GABA release), extinguishing conditioned fear and blunting predator panic during social buffering.

### **14.2 Astrocytic Syncytium & Gap Junction Realignment**
* **Separation of Volume Transmission and Gap Junctions:** In `syncytium_step`, monoamines (DA, 5-HT, NE, ACh) are removed from gap junction diffusion loops and routed via extracellular volume transmission.
* **Authentic Syncytial Substrates:** Gap junctions (Connexin 43/30) route authentic physiological substrates: Potassium spatial buffering ($K^+$ siphoned by Kir4.1 channels down electrochemical gradients to prevent runaway depolarization and seizures), energy substrates (Astrocyte-Neuron Lactate Shuttle - ANLS), and intracellular $\text{IP}_3$.
* **Local Ambient GABA Confinement:** Ambient GABA is removed from gap junction diffusion loops (`diff_gaba = 0`). Ambient GABA surges from DG/Hilar spiking, amygdalar panic, or sleep atonia are confined locally to their originating domains and cleared via domain-level exponential decay and astrocytic GAT reuptake. This prevents hippocampal and limbic GABA surges from crossing gap junctions into subcortical/spinal reflex domains (`SPINAL_REFLEX`, `CORE4`, `OUT_*`), protecting motor reflex circuits and locomotion from tonic hyperpolarizing paralysis.
* **Amygdala Fear Gating Partitioning:** Decoupled `fear_domains_mask` from `neuro_domains_mask`:
  - `neuro_domains_mask` is preserved purely for adult neurogenesis in the Dentate Gyrus (`CORE1` & `CORE2`).
  - `fear_domains_mask` gates ambient GABA pulses during acute predator terror across the full Cognitive & Limbic Core (`DG_GRANULE_CELL`, `HILAR_MOSSY_CELL`, `SOMATOSENSORY`, and associative interneurons), temporarily arresting exploratory wandering without silencing motor actuators (`OUT_*`), Central Pattern Generators (`OUT_M`), Spinal Reflexes (`SPINAL_REFLEX`), or Retinal photoreceptors.
* **Biophysics Profile Syncytial Partitioning:** The astrocytic network in `models/organism.py:_build_syncytium_matrix` dynamically partitions gap junctions into insulated glial compartments using `node_biophysics_type`:
  - *Müller Glia:* Retinal photoreceptors and starburst amacrine cells form an isolated retinal syncytium, decoupled from cortical and subcortical glia.
  - *Hippocampal Glia Limitans:* `DG_GRANULE_CELL` (Type 3) and `HILAR_MOSSY_CELL` (Type 4) couple strictly to one another (`CORE1` $\leftrightarrow$ `CORE2` $\leftrightarrow$ `CORE3`), eliminating gap junctions to `SPINAL_REFLEX`, `CORE4`, and motor domains.
  - *Locomotor Glial Barrier:* `CPG_BURST_OSCILLATOR` (Type 5) domains couple exclusively with motor and spinal actuators, preventing motor burst metabolic drain from destabilizing cognitive or sensory glial pools.
* **Biophysical Fire Door Protocol:** Gap junctions decouple whenever local domain intracellular calcium exceeds the seizure/toxicity threshold (`p_seiz_thresh`) or Norepinephrine exceeds $0.5$, quarantining local excitotoxicity.

### **14.3 Glymphatic Flush & ARAS Oscillations**
* **Glymphatic Clearance Formula Correction:** The NREM clearance calculation in `brain_step` is aligned with biological reality: noradrenergic bursts actively accelerate waste clearance (`metabolic_waste *= max(0.2, 0.95 - norepinephrine * 0.40)`), eliminating the mathematical suppression inversion.
* **Infraslow Vasomotor Oscillations:** The hardcoded modulo pulse is replaced by smooth sinusoidal infraslow noradrenergic oscillations (~$50\text{ s}$ rhythm) driving coordinated vascular pumping through interstitial space.
* **Histaminergic ARAS Driver:** Histamine (TMN / HDC) is integrated into the waking neuromodulatory matrix to support baseline cognitive arousal and resist premature sleep transitions.

### **14.4 Retinotopic Phototransduction & Sign Conventions**
* **Photoreceptor Dark Current Realignment:** Reconcile `core/vision_engine.py` raycast intensities with biological vertebrate phototransduction: model baseline tonic depolarizing dark current (continuous glutamate release in darkness) and graded hyperpolarization upon photon absorption.
* **mGluR6-TRPM1 ON-Bipolar Sign Harmony:** Synchronize the sign-inverting cascade in `core/physiology_engine.py` so that light produces depolarizing ON-bipolar activation and darkness drives OFF-bipolar activation, resolving the current double-inversion artifact.
* **Retinal $\text{GABA}_C$ Presynaptic Shunt:** Introduce non-desensitizing ionotropic $\text{GABA}_C$ ($\rho$ subunit) receptors on bipolar cell synaptic terminals to provide sustained presynaptic gain control.

### **14.5 Cognitive Core Integration & Emergent Dentate Gyrus Sparsity**
* **Unification of Cognitive Differential Equations:** Bridge the sub-frame continuous integrate-and-fire biophysics in `core/cognitive_engine.py` (explicit millivolt $V_m$, EIF drive, $\theta_{MC}$) with the fast Numba loops in `core/physiology_engine.py` so evolutionary search in `headless.py` exercises the full biophysical model.
* **Emergent Basket-Cell Inhibition:** Replace the artificial iterative $O(k \cdot N)$ while-loop for DG Granule Cell sparsity with dynamic lateral feedback inhibition driven by active Hilar Mossy Cells and abGCs onto local basket interneurons.
* **Biophysics Profile Connectivity Isolation:** Formally enforce the anatomical isolation of `HILAR_MOSSY_CELL` (Type 4) strictly to/from `DG_GRANULE_CELL` (Type 3) via `_generate_blood_brain_barrier()`. By restricting mossy cell axon collaterals to granule cell dendrites and denying direct sensory or motor innervation, the network maintains clean hippocampal recurrent feedback without corrupting pattern separation or triggering runaway seizure loops.

### **14.6 Reciprocal Sleep Flip-Flop & Satiety Decomposition**
* **Divergent Adenosine Receptors:** Disentangle `adenosine_pool` into $A_1$ (presynaptic inhibition of cortical and cholinergic wake centers) vs. $A_{2A}$ (excitatory drive to GABAergic/Galaninergic VLPO neurons).
* **Aminergic-Cholinergic Reciprocal REM Flip-Flop (Hobson-McCarley Coupled Limit Cycle):** Replaces artificial frame modulo with an authentic reciprocal predator-prey interaction between monoaminergic REM-Off neurons (LC noradrenaline, Raphe serotonin) and cholinergic REM-On neurons (PPT/LDT $rem\_ach$):
  - In NREM sleep, monoamines decline, disinhibiting cholinergic cells ($rem\_ach \ge 0.50$, triggering REM).
  - In REM, sustained cholinergic drive excites monoamine replenishment ($\Delta \text{NE} \propto 0.02 \cdot rem\_ach$, $\Delta \text{5HT} \propto 0.015 \cdot rem\_ach$), accumulating monoaminergic tone over 15–25 frames until monoamines re-inhibit $rem\_ach$, naturally terminating the REM bout and cycling back to NREM slow waves.
  - Basal glymphatic metabolic clearance ($0.50\,\mu\text{M}/\text{frame}$) continues across REM, preventing somnogen debt accumulation.
* **Emergency Somnogen Debt Reset on Arousal:** Terminal hunger ($stomach \le 80$ or acute orexin drive) or acute nociception ($pain > 0.60$) triggers emergency awakening that actively flushes the somnogenic debt ($\text{adenosine\_pool} \le 6.0\,\mu\text{M}$), preventing the 1-frame sleep chatter relapse and allowing the organism to navigate and feed.
* **Multi-Scale Satiety Peptide Kinetics:** Decompose the unified stomach scalar into fast-acting gastric distension (CCK), circulating caloric reserves (Leptin), and orexigenic hunger pressure (Ghrelin).

---

## **Part 15: 2.5D Multi-Card Architecture & Retrograde Gas/Lipid Signaling**

### **15.1 Nitric Oxide (NO) Retrograde Gaseous Volume Signaling**
* **Enzymatic nNOS Activation:** Modeled in `core/physiology_engine.py` via `no_step`. When post-synaptic intracellular calcium exceeds `0.4` following active NMDA cascades, neuronal nitric oxide synthase synthesizes the membrane-permeable gas Nitric Oxide (`nitric_oxide` array).
* **Isotropic 3D Volume Diffusion:** Unlike classical vesicular transmitters confined to the synaptic cleft, NO diffuses three-dimensionally across cell membranes and extracellular fluid, creating an isotropic volume signaling sphere centered on active postsynaptic sites.
* **Presynaptic cGMP Cascade & Heterosynaptic LTP:** Diffusing NO acts retrogradely on presynaptic terminals within its volume envelope to stimulate soluble guanylyl cyclase (sGC) and accumulate cyclic GMP (cGMP). This amplifies presynaptic vesicle release probability and potentiates eligibility tags (`synaptic_tags`), enabling heterosynaptic plasticity across local axonal microenvironments.
* **Exponential Clearance:** Cleared by rapid spatial decay and metabolic inactivation, restricting gaseous amplification to localized temporal windows.

### **15.2 2-Arachidonoylglycerol (2-AG) Retrograde Lipid Messenger Signaling**
* **On-Demand Lipid Synthesis:** Synthesized postsynaptically upon strong depolarization and $\text{Ca}^{2+}$ elevation ($[\text{Ca}^{2+} - 0.12] > 0$) via $\text{DAGL}\alpha$, governed by evolvable Gene 20 ($k_{\text{dagl}}$).
* **Presynaptic & Glial MAGL Clearance:** Enzymatically degraded by Monoacylglycerol Lipase (MAGL), governed by evolvable Gene 21 ($\lambda_{\text{magl}}$).
* **DSI & DSE Synaptic Dynamics:** Retrograde 2-AG binds presynaptic $\text{CB}_1$ receptors, producing up to 85% suppression of incoming GABA (DSI) for pattern completion in the Dentate Gyrus and up to 30% suppression of incoming Glutamate (DSE) for homeostatic gain control.
* **eCB-LTD:** Sustained unrewarded activation dephosphorylates active-zone $\text{RIM1}\alpha$, depressing synaptic conductances.
* **Tripartite Synapse & ANLS Shuttling:** Stimulates perisynaptic astrocytic $\text{CB}_1\text{R}$ to mobilize $\text{IP}_3$ and fuel the Astrocyte-Neuron Lactate Shuttle (ANLS), replenishing neurotransmitter vesicle pools.

### **15.3 Full 4-Card 2.5D Brain Topology & 16-Pin Slot Buses (`species_org_v10.json`)**
To eliminate the severe Euclidean wire length penalties inherent in flattening multi-laminar biological structures onto a single flat $32 \times 32$ plane, the architecture transitions to a full 4-card 2.5D topology:
* **Compacted $16 \times 16$ Subcortical Motherboard:** Houses 256 subcortical neurons (nodes [768..1023]) managing somatic motor hubs, central pattern generators, pain nociception, metabolic satiety, and the central tectal switchboard.
  - Motherboard spatial density allows compacting $r_{max}$ to `3.2`, reducing the quadratic Euclidean distance tax by 4x.
* **Three $16 \times 16$ Vertical PCI Daughterboards (256 Nodes Each):**
  - **`CARD_VIS_L` (Left Retino-Tectal & Visual Card, Nodes [0..255]):** Stands vertically on the West board edge ($X=0$), hosting Retina, Starburst Amacrine Cells, Visual Cortex V1, and Superficial SC.
  - **`CARD_VIS_R` (Right Retino-Tectal & Visual Card, Nodes [256..511]):** Stands vertically on the East board edge ($X=15$), hosting contralateral visual processing.
  - **`CARD_COG_DG` (Hippocampal Cognitive Card, Nodes [512..767]):** Stands vertically on the North board edge ($Y=0$), hosting Dentate Gyrus Granule Cells, Adult-Born Granule Cells, and Hilar Mossy Cells.
* **16-Pin Edge Slot Connector Buses:**
  - Card-to-motherboard and card-to-card axonal connectivity is strictly routed through physical 16-pin connector buses along the West, East, and North board perimeters.
  - **Anti-Tunneling Distance Metric:** Axons traversing between boards must travel down the daughterboard to the slot bus, cross the motherboard chassis, and ascend to the target card. Non-physical coordinate "tunneling" through empty 3D space is permanently blocked.
* **Syncytium Matrix 3D Bridge:** In `models/organism.py:_build_syncytium_matrix`, gap junction adjacency evaluates 3D Euclidean distances, seamlessly bridging the locomotor oscillator `PULSE` to `GEN3` on the motherboard while preserving the Locomotor Glial Barrier.

### **15.4 2.5D Isometric 3D Visualizer & Ghost Slots (`runners/headed.py`)**
* **Native Pygame Isometric Projection:** Implements a high-performance 3D-on-2D isometric projection (`draw_network_isometric`) in `runners/headed.py` without external OpenGL or C dependencies:
  - Projected Coordinates: $u = u_{\text{center}} + (rx - ry) \cdot \cos(30^\circ) \cdot \text{scale}_{xy}$, $v = v_{\text{base}} + (rx + ry) \cdot \sin(30^\circ) \cdot \text{scale}_{xy} - z \cdot \text{scale}_z$.
  - Depth-Sorted Rendering: Primitives and nodes sort back-to-front by `depth = (rx + ry) + 0.005 * z`.
* **Individual Daughterboard Toggling & Ghost Slots:**
  - Key-press toggles: `[1]` (`CARD_VIS_L`), `[2]` (`CARD_VIS_R`), `[3]` (`CARD_COG_DG`), and `[0]` (Motherboard Only).
  - When a card is detached, vertical nodes ($Z > 0$) collapse into **Ghost Slots**: the 16 base connector pins illuminate in gold along the motherboard chassis with floating callout badges, providing direct forensic inspection of subcortical slot bus traffic and intracellular calcium dynamics.
* **90° Camera Orbit & Mode Toggling:**
  - Orbit camera smoothly in 90° increments using `[Q]` and `[E]`.
  - Toggle between 2.5D Isometric View and classic 2D Flat Grid View with `[I]`.
  - Toggle between Full Brain Network and Three-Panel Anatomical Display with `[P]`.
* **Preservation of Core Look & Feel:**
  - Preserves exact node color coding, action potential white firing flashes, and cyan calcium working-memory halos.
  - Astrocyte domain slabs feature biological non-overlapping margins (`pad = 0.35`), glowing purple/violet as ambient GABA accumulates.
  - Astrocyte syncytium gap junction conduits and 4-bar chemical telemetry pods (DA, 5-HT, NE, ACh) are projected directly onto 3D domain centroids.

---

## **Part 16: Sensory Contrast Normalization, Motor Isolation & Lineage Seeding**

### **16.1 Olfactory Divisive Normalization & Periglomerular Lateral Inhibition**
* **The Saturation Trap:** In multi-emitter environments (e.g. dense 25-food Tier 0 clusters), fixed arctan multipliers ($\arctan(\text{smell} \times 10)$) push raw chemical totals into the flat plateau of the arctan curve ($d/dx \approx 0.0015$), crushing real 4%–10% physical nostril scent differences down to <0.09% and blinding the organism to directional food gradients.
* **Biophysical Solution (Weber-Fechner Law & Hill Receptor Kinetics):**
  - **Multi-Source Field Sampling:** Chemical concentration $C_s$ sums inverse-distance falloff across all active food sources arrived at nostril coordinates: $C_s = \sum_{f} \frac{1}{1.0 + (\text{dist}_{s, f} / \text{falloff})}$.
  - **Local Background Pooling:** Scent signals are pooled across nostrils to compute local ambient chemical background: $I_{\text{ambient}} = \frac{1}{N_{\text{nostrils}}} \sum_s C_s$.
  - **Hill Receptor Kinetics:** Ambient drive is compressed via saturable receptor-ligand binding kinetics: $V_{\text{ambient}} = \frac{I_{\text{ambient}}}{I_{\text{ambient}} + K_d}$ with dissociation constant $K_d = 0.30$.
  - **Periglomerular Lateral Contrast Shunting:** Relative stereoscopic contrast $\Delta C_s = \frac{C_s - I_{\text{ambient}}}{I_{\text{ambient}} + 0.001}$ is amplified by 1.5x lateral inhibition:
    $$\text{inputs}[\text{node}_s] = \text{clamp}\left(V_{\text{ambient}} \cdot (1.0 + 1.5 \cdot \Delta C_s), 0.0, 1.0\right)$$
  - **Outcome:** Guarantees sharp, non-saturating 5%–9% stereoscopic steering signals regardless of cluster density, preserving long-range detection while eliminating point-blank sensory blindness without altering `smell_falloff`.

### **16.2 Motor Actuator Circuit Isolation & Refractory Dynamics**
* **The "Rocketship" Degenerate Optima:** When motor actuator neurons form mutual excitatory connections (`OUT_L` $\leftrightarrow$ `OUT_R`), a single sensory spike can ignite a bistable epileptic latch where both motors permanently fire at 100% (`motor_l=2.0, motor_r=2.0`). This locks rotation to 0.0, launching the organism into an unguided straight-line dash that sweeps dense clusters by luck, hits the wall, and grinds to death.
* **Dual Biological Resolution:**
  1. **Anatomical Circuit Prohibition (Option 1A):** Motor neurons represent the *Final Common Pathway* (Sherrington's Law) and only project to effector muscles. In `_generate_blood_brain_barrier()`, direct recurrent motor-to-motor connections are strictly zeroed:
     $$\text{mask}[\text{motor\_nodes}, \text{motor\_nodes}] = 0.0$$
  2. **Biophysical Refractory Period & Fatigue (Option 1B):** Motor neurons now respect biological refractory lockout (`refractory_timers[i] = 1.0`), accumulate spike-rate adaptation (`neuron_fatigue += 0.05`), and burn local ATP (`adenosine_pool[d] += 0.05`). Sustained firing raises firing thresholds from $0.40 \to 0.80$, terminating runaway motor storms.
* **DNA Forensics Audit:** `inspect_dna.py` includes Check 3 to continuously monitor and report any motor-to-motor cross-talk in saved `.npz` champion files.

### **16.3 Deterministic Lineage Seeding & Structural Viability Auditing**
* **Phylogenetic Lineage Seeding (`--seed`):** Headless evolution, graphical visualizer, and DNA forensics now bind to a deterministic integer lineage seed (`--seed <INT>`), ensuring reproducible topological neurogenesis across curriculum tiers. The active lineage seed is embedded directly into `.npz` archives and `evolution_state.pkl`.
* **Tier 0 Pre-Flight Seed Screening (`--screen-seeds`):**
  - Run via `python -m runners.headless --tier 0 --screen-seeds <N>`.
  - Instantiates $N$ candidate lineage seeds, generates their initial neuro-anatomy and distance buffers, runs a zero-allocation baseline triathlon, and evaluates structural connectivity metrics (synapse count, sparsity, CPG-to-motor 2-hop pathways, sensory-to-motor reachability).
  - Reports an ranked leaderboard, allowing selection of biologically viable seeds before committing multi-hour evolutionary compute.

---

## **Part 17: Tripartite Astrocytic D-Serine Co-Agonism & BCM Metaplasticity**

### **17.1 Glycolytic `PHGDH` Coupling & Dual-Pool Serine Shuttle**
* **Astrocytic Metabolic Monopoly (`PHGDH`):** De novo L-serine synthesis branches off astrocytic glycolysis (`stomach` glucose + `domain_lactate` ANLS), coupling cerebral energy status directly to NMDAR co-agonist availability (**Gene 26: `Serine Shuttle Gain`**, `physio_dna[26]`).
* **Tonic Neuronal `Asc-1` vs. Phasic Astrocytic `SNARE` Release:** Basal D-serine sustains resting transmission and sculpts juvenile $\text{GluN2B} \rightarrow \text{GluN2A}$ maturation (`dom_nr2a`), while wakefulness neuromodulators ($\text{ACh}$, $\text{NE}$, $\text{DA}$, $\text{5-HT}_{2\text{A}}$, $\text{CB}_1/\text{IP}_3$) gate bell-shaped theta-tuned ($\nu_\theta \approx 0.22$) astrocytic `SNARE` D-serine release (`domain_d_serine`, synced across Connexin 43 gap junctions in `syncytium_step`).

### **17.2 Subcellular `GlyT1` Segregation, Regional `DAAO` & BCM Sliding Threshold**
* **Subcellular Segregation & Inverted-U `GluN2A` Brake:** Perisynaptic $\text{GlyT1}$ (**Gene 27: `DAAO / GlyT1 Gate`**, `physio_dna[27]`) maintains low synaptic glycine (`domain_glycine`), segregating synaptic $\text{GluN1/GluN2A}$ D-serine LTP from extrasynaptic $\text{GluN1/GluN2B}$ glycine-assisted homosynaptic **BCM-LTD**. Supraphysiological D-serine ($> 1.25$) engages competitive antagonism at the mature $\text{GluN2A}$ glutamate pocket.
* **Regional Catabolism & Hypothalamic PAP Withdrawal:** Forebrain/DG/retinal domains maintain low $\text{DAAO}$ for cognitive plasticity and `abGC` spine capture, whereas adult hindbrain/CPG domains express high peroxisomal $\text{DAAO}$ (with spinal D-serine restraining CPG burst frequency without reducing amplitude). Under severe cramp/starvation challenge, hypothalamic `INTERO` astrocytes undergo SON-like reversible PAP retraction (`3.5x` D-serine escape), shifting $\theta_m(d)$ rightward from LTP toward LTD.

## **Part 18: Cerebellar Predictive Forward Model & Motor Reafference Cancellation (`CARD_CB`)**

### **18.1 5-Card 2.5D Laminar Microcomplex (`CARD_CB`) Architecture**
* **Chassis & Slot Bus Topology:** Integrated as a vertical $16 \times 4$ Laminar Daughtercard (`CARD_CB`, 64 nodes: `1024..1087`) seated into the Motherboard **South 16-Pin Connector Bus** ($Y=15.0$). Unlocks starting at **Tier 2** (`PHASE 2: BUMPER CARS`).
* **Laminar Partitioning & Biophysics Profiles:**
  * `CB_NUCLEI_IO` (`1024..1039`): Houses Deep Cerebellar & Vestibular Nuclei comparators (Profile 12: `DCN_VESTIBULAR_COMPARATOR`, $+1.0$ glutamatergic) and primary interoceptive sensory transducers (`VESTIB_PROPRIO_L/R` at 1030/1033 and `IO_CLIMBING_L/R` at 1029/1034, Profile 0 LIF).
  * `CB_GRANULAR_UBC` (`1040..1055`): Granular unipolar brush cell temporal basis (Profile 10: `UBC_GRANULE_BASIS`, $+1.0$ glutamatergic) with high $nNOS$ expression ($1.4\times$).
  * `CB_PURKINJE_PLCB4` (`1056..1071`): Lateralized $PLC\beta4^+$ Purkinje projection neurons (Profile 11: `PURKINJE_DUAL_SPIKE`, strictly $-1.0$ GABAergic) with high heterosynaptic LTD sensitivity.
  * `CB_PURKINJE_ALDOC` (`1072..1087`): Lateralized $Aldoc^+$ / Zebrin II+ Purkinje projection neurons (Profile 11, $-1.0$ GABAergic) with high perisynaptic $EAAT4$ glutamate uptake and LTD resistance.
* **Microservice Partition:** Assigned to `CEREBELLAR_CORTEX` partition (`nodes: [1024, 1087]`, `ipc_port: 5559`).

### **18.2 Kinematic Forward Model, Sensory Prediction Error ($SPE$) & Proprioceptive Match ($M_{\text{prop}}$)**
* **Realized Kinematics vs. Motor Efference Copy:** `fast_physics_step` samples true agent body displacement $(v_{\text{real}}, \omega_{\text{real}})$ vs commanded locomotor drive $(v_{\text{cmd}}, \omega_{\text{cmd}})$.
* **Proprioceptive Match Metric ($M_{\text{prop}}$):**
  $$M_{\text{prop}} = \max\left(0.0, 1.0 - 0.70 \cdot \frac{|v_{\text{cmd}} - v_{\text{real}}|}{\max(1.0, v_{\text{cmd}})} - 0.30 \cdot \frac{|\omega_{\text{cmd}} - \omega_{\text{real}}|}{\max(0.2, |\omega_{\text{cmd}}| + 0.1)}\right)$$
* **Predictive Reafference Cancellation ($C_{\text{cb}}$):** Gated by **Gene 28: `Cerebellar Forward Gain`** (`physio_dna[28]`):
  $$C_{\text{cb}} = \min(0.85, \text{Gain} \cdot \bar{\text{DCN}}_{\text{pred}} \cdot M_{\text{prop}})$$
  Cancels self-generated optical slip on superficial looming detectors (`SC_WFV_LOOMING`, Profile 6) and cancels expected vestibular acceleration on deep cerebellar nuclei (`DCN_VESTIBULAR_COMPARATOR`, Profile 12) while preserving external retinal threats and collision forces.
* **Immediate Decoupling on Obstacle / Wall Collision:** When pinned against a wall or barrier ($v_{\text{cmd}} > 0, v_{\text{real}} \approx 0$), $M_{\text{prop}} \to 0$, causing $C_{\text{cb}} \to 0$ instantly. Forward cancellation is withheld, immediately restoring full sensitivity to looming predators and physical obstacles.
* **Controllability-Gated Agency Update:** Agency accumulation in `lhb_state[2]` is scaled by $(0.15 + 0.85 \cdot M_{\text{prop}})$, preventing false saturation of perceived control when motors stall against obstacles.

### **18.3 Unipolar Brush Cell Temporal Basis & Purkinje Dual-Spike Plasticity**
* **Distributed Temporal Basis (UBCs):** Alternating ON-UBC ($mGluR1$ slow depolarizing tail decaying across $\sim 20$ frames) and OFF-UBC ($mGluR2 \to GIRK$ hyperpolarizing pause under ambient GABA) transform transient motor inputs into a prolonged spatiotemporal pattern across parallel fibers.
* **Purkinje Dual-Spike Gating:** Intrinsic high-frequency Simple-Spike pacemaking modulated by PF excitation and MLI GABA vs. all-or-none Climbing Fiber Complex Spikes (CS) triggered by `IO_CLIMBING`. Each CS enforces a $6$-tick refractory lockout (clamping CS rate to $1\text{--}2\text{ Hz}$) and triggers retrograde $2\text{-AG}$ endocannabinoid synthesis (DSE).
* **Inverted Cerebellar Plasticity (Conjunctive LTD vs. Restorative LTP):**
  * Conjunctive $PF + CF + nNOS$ activation triggers heterosynaptic LTD:
    $$\Delta w = -\eta_{\text{CF}} \cdot x_{\text{PF}} \cdot G_{\text{Zebrin}} \cdot \text{NO}$$
    where $\eta_{\text{CF}} = (\eta_{\text{base}} \cdot 0.15) \cdot \text{Gate}_{\text{CF}}$ (**Gene 29: `Climbing Fiber LTD Gate`**, `physio_dna[29]`).
  * $PLC\beta4^+$ zones feature $G_{\text{Zebrin}} = 1.35$ (high LTD sensitivity), whereas $Aldoc^+$ / Zebrin II+ zones feature $G_{\text{Zebrin}} = 0.30 / \text{Gate}_{\text{CF}}$ (LTD resistance with rapid $EAAT4$ glutamate clearance).
  * Solitary PF activation without CS drive produces slow restorative LTP back toward operational baseline ($\sim 0.35$).
* **Bergmann Glia Syncytium Isolation & Starvation Cross-talk:** Cerebellar Bergmann Glia form an isolated syncytial sub-network. Under normal nutrition ($W_{\text{BG}} = 1.0$), climbing fibers maintain 1-to-1 ipsilateral innervation. Under extreme starvation/metabolic challenge ($W_{\text{BG}} < 0.60$), glial process retraction induces glutamate spillover, allowing climbing fibers to cross-talk to contralateral Purkinje microzones.


