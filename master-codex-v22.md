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
5. **Pre-Flight Viability Auditing & Motility Culling:**
   * *Pre-Flight Algebraic Seed Screening (`--screen-seeds`):* Before committing multi-hour evolutionary compute, `audit_tier0_seed` verifies structural steering viability (projection bandwidth, GABAergic ratio, 2/3-hop bilateral sensorimotor paths, and ventral-horn inhibition balance) in <5ms, replacing earlier blind `lineage_age == 25 / 1500` Adam culls (see Part 23).
   * *Stage 2 Motility Audit ("The Sin of Sloth"):* Evaluated at `motility_eval_frame = int(gene_embryonic_dur) + 150`. Juveniles that fail to crawl $\ge 5.0\text{ px}$ from spawn are terminated (`death_reason_code = 3`). Incubating Stage 1 embryos (`frames_lived < int(gene_embryonic_dur)`) are strictly exempt from catatonic coma culling.
6. **Strict Darwinian Evolution (`headless.py`) vs. Localized Intra-Lifetime Plasticity (`client.py`):** During evolutionary training (`headless.py`), intra-lifetime Hebbian weight changes and adult neurogenesis are NEVER written back to `best_dna` (no Lamarckian inheritance). Conversely, in the persistent MMO client (`client.py`), exiting overwrites the local `.npz` weights ("Saving the Soul") so organisms retain lifelong social learning across sessions.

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

* **Zero-Allocation Architecture & Bit-Exact Fast Paths (CRITICAL):** The C-level Numba engine MUST NOT instantiate NumPy arrays (`np.zeros`, `np.empty`, `np.outer`, etc.) inside the fast-loop. All arrays must be pre-allocated in Python `__init__` (e.g., `brain_scratch_nf/nb/df/di/db`, `active_mask_one`, `dom_active_sync`, `combined_tier_anatomy_mask` on `WormEnvironment`, `HemisphereWorker`, and `MidlineHubWorker`), passed as buffers into Numba, and dynamically cleared using `.fill(0.0)`. All `@njit` kernels across `core/`, `systems/simulator.py`, and `server.py` MUST set `cache=True` so cold-process startup stays `<1 s`. `OrganismBlueprint` precomputes static read-only index tables (`syncytium_edges`, `pos_hd_exc_nodes`, `mec_grid_exc_nodes`, `hipp_pfc_nodes`, `purkinje_nodes`, `node_in_domain_pos`, `pcdh_nbr_indices/indptr`) passed as optional `=None` trailing arguments so partitioned workers and standalone unit tests keep backward compatibility; `_plasticity_capture_step` fast-skips quiet synapses and guards `flat_anatomy_mask` reads behind `w != w_orig`; Section 5 skips redundant grey-matter `distance_buffer` reads once `r_max` is verified; `core/genetics.py` caches immutable per-`(blueprint, target_tier)` masks (`_get_tier_genetics_cache`); `calculate_olfactory_signals` accumulates into stack scalars (`rs0..rs7`) with squared-distance pre-culling (`dist_sq < 160000.0`); `WormEnvironment.reset()` fuses DNA copy and masking via `_reset_masked_weights_numba` and uses sparse CSR `init_p_struct_pnn` + `apply_pcdh_culling`; `_dg_sparse_shunt_step` scans only `is_dg_domain` entries without `local_excess` allocation; and `calculate_retinotopic_vision` uses eye-space `uint64` frustum bitmasks with branchless `_ctz64` and analytical shadow-ray height-reach culling. Math must be explicitly unrolled into C-style loops.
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
* **Strict Biological Namespace Separation:** Physical macroscopic states must never share names with microscopic cellular states. Use `worm_healths` for physical body damage (bird bites, starvation); use `neuron_health` for individual cellular viability (calcium excitotoxicity, trophic starvation). Always pass `worm_health`—never `neuron_health`—to `step_predators` to prevent the **"T-Rex Stutter"** (where pruning Node 0 renders the worm invisible to predators).
* **Strict Scalar vs. Array Namespace Decoupling:** Global Curriculum switches (scalars) and Numba Physics Trackers (arrays) must NEVER share variable names (e.g., `spawn_predators` is the curriculum boolean; `birds_active` is the Numba tracking array). Python's dynamic typing allows a scalar boolean to silently overwrite a NumPy memory block, breaking the C-interface and blinding visualizers.
* **Explicit Numeric Comparisons in Numba (No Implicit Float-to-Bool Coercion):** Inside `@njit` kernels, never rely on implicit truthiness of floats (`if pain_l or pain_r:`). Always write explicit comparisons (`if pain_l > 0.0 or pain_r > 0.0:`) to guarantee identical C-compiled execution across platforms.
* **Phylogenetic Neurogenesis Epigenetic Dual-Masking:** Whenever adult neurogenesis sprouts nascent synapses inside the Numba fast-loop, every new weight MUST be guarded by TWO distinct 1D $N \times N$ masks—`flat_anatomy_mask` (Blood-Brain Barrier) and `flat_tier_mask` (Phylogenetic Curriculum): `new_weight * flat_anatomy_mask[idx] * flat_tier_mask[idx]`. Note that `flat_tier_mask` is a 2D synapse mask flattened to $N^2$, NOT an $N$-element neuron vector.

### **1.2 Sensory Physics & Steering**
The organism operates on continuous floating-point kinematics within a boundless 2D coordinate space.
* **Non-Linear Signal Compression & Weber-Fechner Normalization:** Sensory receptors do not scale linearly. To prevent sensory blinding in dense resource clusters while preserving long-range perception, the engine models biological olfactory bulb divisive normalization:
  - *Multi-Source Plume Integration:* Raw chemical concentrations sum physically across all active field emitters at each bilateral nostril.
  - *Ambient Background Pooling & Hill Kinetics:* Local background intensity $I_{\text{ambient}} = \frac{1}{N}\sum \text{raw\_smell}$ binds receptors under Hill equation kinetics ($K_d = 0.30$), yielding an ambient baseline drive $V_{\text{ambient}} = \frac{I_{\text{ambient}}}{I_{\text{ambient}} + 0.30}$ bounded between $0.0$ and $1.0$.
  - *Periglomerular Lateral Inhibition:* Relative stereoscopic contrast $(\text{raw}_s - I_{\text{ambient}}) / (I_{\text{ambient}} + 0.001)$ is enhanced via bulbar lateral inhibition ($\times 1.5$), providing sharp 5%–9% stereoscopic steering contrast across nostrils even within dense 25-food swarms.
* **Directional Scent Shadowing:** To calculate stereoscopic (Left/Right) smell gradients, client physics calculates the exact relative angle using `math.atan2` against `worm_angle`. This simulates a biological "scent shadow," feeding differential values to the left and right olfactory bulbs.
* **Proportional-Derivative (PD) Steering:** The organism does not use binary branching ("If Left, Turn Left"). It balances continuous thrust vectors of its left and right motor outputs against differential sensory inputs, creating smooth, sweeping curves toward targets.

### **1.3 Anatomical Mask & Blood-Brain Barrier**
The brain's structure is governed exclusively by `species_org_v12.json` (`1,360` neurons across `75` astrocyte domains, `7` physical 2.5D cards including ventral `CARD_MIDLINE` and dorsal mezzanine `CARD_PFC_BG`, and `42` physiological genes; all pre-`v12` blueprints including `v1..v11`, legacy 3-way `v9` partitions, and obsolete root surgery scripts have been permanently retired). `headless_wordle.py` is preserved at the repository root as the canonical domain-agnostic 4-island + sexual-crossover verification harness for `UniversalEvolutionEngine`.
* **Strict JSON Source of Truth & DRY Anatomy Principle:** All anatomical mappings (Sensory, Interoception, Motor, and Hub node indices) are dynamically parsed from JSON at runtime (`OrganismBlueprint`). Python modules MUST NEVER hardcode integer node indices (e.g., `idx_fear = 12`). Forensic labels (`NODE_LABELS`) and simulation buffers bind to the same dynamically unpacked indices so the simulator, Graphviz, and visualizer can never drift out of sync.
* **The Blood-Brain Barrier & Zero-Diagonal Autapse Prohibition:** During initialization, mutation, and neurogenesis, a 1D `flat_anatomy_mask` is multiplied against the genome. This physically severs direct sensory-to-motor links (except `REFLEX_SENSORS`), prevents backward motor-to-sensory feedback loops, and zeroes the diagonal (`np.fill_diagonal(mask, 0.0)`) so autapses are strictly pruned.
* **Biophysics Profile Connectivity Isolation:** Strict anatomical masking in `_generate_blood_brain_barrier` enforces structural isolation between distinct neuronal biophysical classes, dynamically resolved via `node_biophysics_type` and `PROFILE_MAP`:
  1. *Hilar Mossy Isolation:* `HILAR_MOSSY_CELL` (Type 4) connects strictly and bidirectionally *only* to/from `DG_GRANULE_CELL` (Type 3), plus contralateral myelinated hilar mossy fibers across the Ventral/Dorsal Hippocampal Commissure (`CORE3_L <-> CORE3_R`) under v11 hemispheric split rules. All synapses to/from non-DG cells (sensory, motor, general interneurons) are permanently zeroed.
  2. *Photoreceptor Target Restriction:* `ANALOG_PHOTORECEPTOR` (Type 1) projects *strictly* to `SAC_DUAL_TRANSMITTER` (Type 2). Projections from photoreceptors to motor, hippocampal, or general interneurons are permanently masked to `0.0`, preventing aberrant `mGluR6-TRPM1` sign-inverting cascades on non-retinal cells.
  3. *Dentate Gyrus Recurrent Severing ($DG \rightarrow DG = 0$):* `DG_GRANULE_CELL` (Type 3) nodes cannot form direct excitatory synapses onto other granule cells. All recurrent modulation must flow through the Hilar loop (`HILAR_MOSSY_CELL` and basket interneurons), preserving the 1–10% sparse pattern separation ceiling and preventing epileptic runaway synchronization.
  4. *Locomotor CPG Efferent Insulation:* `CPG_BURST_OSCILLATOR` (Type 5) nodes cannot project ascending connections into the Hippocampus (`DG_GRANULE_CELL`, `HILAR_MOSSY_CELL`) or the Retinas (`ANALOG_PHOTORECEPTOR`), protecting delicate cognitive representations from motor burst noise.
  5. *Interocular Retinal Insulation & Vertical-Meridian Splenial Seam:* `RETINA_L` and `SAC_L` are strictly isolated from all contralateral visual layers (`RETINA_R`, `SAC_R`). Under v11 hemispheric split rules (`hemispheric_split_rules: true`), `VISUAL_CORTEX_L <-> VISUAL_CORTEX_R` and `SSC_L <-> SSC_R` are zeroed everywhere *except* along the narrow vertical-meridian **splenial seam** (`px ∈ {6,7}` Left ↔ `px ∈ {0,1}` Right with vertical alignment `|dpy| <= 1`), preventing aberrant visual hemifield cross-talk while stitching stereo continuity across the midline.
  6. *Superior Colliculus Laminar & Mediolateral Routing:* `SC_WFV_LOOMING` (Type 6) detects expanding visual loom/predator shadows (`mSC` upper visual field, `py < 4`) vs. prey targets (`lSC` lower visual field, `py >= 4`) and is masked to `0.0` against direct motor driving. `SC_PREMOTOR_VECTOR` (Type 7) drives motor actuators (`OUT_L`, `OUT_R`, `OUT_M`), blocked from Hippocampus, and obeys the vertebrate **SC Ecological Crossing Rule** (Rule 14a): `mSC` defense routes *uncrossed* (`mSC_L -> mSC_pm_L -> OUT_L`, no `OUT_BITE`) to pivot away from threats, while `lSC` prey capture routes *crossed* via the predorsal bundle (`lSC_L -> lSC_pm_R -> OUT_R + OUT_BITE`) to orient toward prey. `SC_FIXATION_OPN` (Type 8) provides tonic fixation pacemaking (`1.0`), mutually inhibiting `SC_PREMOTOR_VECTOR` while blocked from motor actuators, `OUT_BITE`, or Amygdala.
  7. *Amygdala Protective Microenvironment & Bilateral Pairing:* Paired bilateral amygdala fear hubs (`AMYGDALA_BLA_L/R`, `AMYGDALA_CEA_L/R`) are protected from ambient GABA suppression via localized `fear_domains_mask` gating and receive ipsilateral spinothalamic pain (`PAIN_L -> AMY_L`, `PAIN_R -> AMY_R`), ensuring life-or-death alarms stay responsive during high background GABA tone.
  8. *Bilateral Tactile Reflex Arcs:* Both `TOUCH_L/R`, `TOUCH_M_L/R`, and `PAIN_L/R` mechanoreceptors/nociceptors are registered in `REFLEX_SENSORS`, forming monosynaptic bypasses to motor actuators for instantaneous, sub-millisecond obstacle flinches.
  9. *Strict Final Common Pathway (Motor Efferent Isolation):* Following Sherrington's Law, motor actuator nodes (`OUT_*`, `OUT_L`, `OUT_R`, `OUT_BITE`) are terminal muscle efferents: **all** outgoing synapses from motor nodes to any neuron (`mask[self.motor_nodes, :] = 0.0`) are zeroed in `_generate_blood_brain_barrier`, with the sole ventral-horn exception of strictly ipsilateral locomotor collaterals onto Renshaw interneurons (`OUT_L_1/2 -> Renshaw_L`, `OUT_R_1/2 -> Renshaw_R`; see Part 21.2). Direct `motor -> motor`, `motor -> excitatory`, and `OUT_BITE -> *` outputs remain strictly `0.0`, eliminating both motor-to-motor bistable positive feedback ("rocketship latch") and aberrant ascending motor-to-hidden feedback.
  10. *Cerebellar & Hemispheric Commissural Gates (Rules 13–14):* Deep Cerebellar Nuclei (`DCN_VESTIBULAR_COMPARATOR`) are prohibited from direct motor projections (Rule 13). Under Rule 14c (`hemispheric_split_rules`), the **Robo3.2 Olfactory Ratchet** blocks excitatory-to-excitatory anterior commissure crossing (`OLF_L_exc ↛ OLF_R_exc`) while permitting cross-midline inhibitory IHI; the **Hippocampal Fissure** severs direct `CORE1_L <-> CORE1_R` and `CORE2_L <-> CORE2_R` granule crossing while opening myelinated `CORE3_L <-> CORE3_R` VHC/DHC pathways; and paired `HABENULA_L/R` enforce unidirectional `LHB_MEDIAL_L/R -> LHB_LATERAL_L/R` and bilateral convergence onto unpaired `IPN_MIDLINE`.
* **Dale's Principle:** The engine strictly enforces Dale's Principle. A neuron is born as either Excitatory or Inhibitory and cannot change its sign throughout its lifespan. This is governed by immutable `node_signs` assigned during neurogenesis (with exact bilateral symmetry when `bilateral_mirror: true`).

### **1.4 The 27-Type Biophysics Profile Taxonomy (`PROFILE_MAP` `0..26`)**
Every neuron in the organism connectome is classified under a discrete biophysical profile (`blueprint.node_biophysics_type`), defining its membrane kinetics, neurotransmitter dynamics, and firing rules (`Types 0..13` core/sensory/limbic/cerebellar/spinal + `Types 14..26` `v12` hippocampal/PFC/BG/CTA/grip):
* **Type 0 (`CANONICAL_LIF`):** Leaky Integrate-and-Fire neuron with standard membrane threshold $V_{\text{thresh}}$, exponential voltage decay, and relative refractory lockout. Default for cortical and general interneurons.
* **Type 1 (`ANALOG_PHOTORECEPTOR`):** Graded analog retinal photoreceptors. Non-spiking transducers with constitutive inward dark current yielding continuous potentials ($0.0\text{--}1.0$). Hyperpolarizes under photon flux without binary action potentials or refractory lockout.
* **Type 2 (`SAC_DUAL_TRANSMITTER`):** Starburst Amacrine Cells (SACs). Dual-transmitter retinal interneurons co-packaging excitatory acetylcholine (ACh) and inhibitory GABA to compute directional optical flow.
* **Type 3 (`DG_GRANULE_CELL`):** Dentate Gyrus Granule Cells. Highly hyperpolarized hippocampal principal neurons maintaining ultra-sparse population coding ($1\text{--}10\%$) for pattern separation. Co-releases vesicular zinc (allosteric `GluN2A` burst brake), matures from juvenile NR2B to adult NR2A kinetics, drives target-specific mossy fiber plasticity (pyramidal cAMP/PKA LTP vs. interneuron mGluR7 LTD), and integrates hyper-excitable adult-born granule cells (abGCs). Direct $DG \rightarrow DG$ recurrence is strictly blocked.
* **Type 4 (`HILAR_MOSSY_CELL`):** Hippocampal Hilar Mossy Cells. Excitatory interneurons in the hilus governed by Exponential Integrate-and-Fire (EIF) dynamics with rapid adaptive spike fatigue, driving wide-field basket-cell lateral inhibition across Dentate Gyrus domains and Ventral/Dorsal Hippocampal Commissure cross-hemisphere relays (`CORE3_L <-> CORE3_R`).
* **Type 5 (`CPG_BURST_OSCILLATOR`):** Locomotor Central Pattern Generator Pacemaker Neurons. Endogenous burst oscillators generating undulatory motor rhythms with rapid onset and slow fatigue recovery. Ascending projections into hippocampus and retinas are structurally blocked.
* **Type 6 (`SC_WFV_LOOMING`):** Superior Colliculus Wide-Field Vertical Looming Detectors (`SSC_L/R`, projection-class white matter). Superficial tectal neurons partitioned mediolaterally into `mSC` (upper field, predator looming defense) and `lSC` (lower field, prey capture), with cerebellar reafference cancellation of self-motion optical slip. Direct driving of motors and `OUT_BITE` is blocked.
* **Type 7 (`SC_PREMOTOR_VECTOR`):** Superior Colliculus Intermediate/Deep Premotor Burst Neurons ($d\text{SC}$, `GEN3_L/R`). Tectal command neurons combining multisensory integration (Law of Inverse Effectiveness) with `mSC` uncrossed defense vs. `lSC` crossed `Pitx2+` prey-orienting vectors, `Tac1+` Zona Incerta mid-bite analgesia, and fast transcallosal premotor IHI (`tau_callosum_fast = 1`).
* **Type 8 (`SC_FIXATION_OPN`):** Superior Colliculus Omnipause Neurons (`SOMA1`). Unpaired midline brainstem/tectal gating interneurons exhibiting spontaneous tonic pacemaking ($1.0$) during quiet visual fixation, clamping motor burst neurons to suppress saccadic jitter.
* **Type 9 (`LHB_ANTIREWARD_BURST`):** Lateral Habenula (`HABENULA_L/R`: `LHB_LATERAL_L/R` & `LHB_MEDIAL_L/R`) Anti-Reward Rebound Burst Neurons. Excitatory $\text{VGLUT2}^+$ epithalamic cells with intrinsic $\text{HCN}$ tonic pacemaking, hyperpolarization-first $\text{T-VSCC} + \text{NMDAR}$ rebound bursting gated by astrocytic $\text{Kir4.1}$ $[\text{K}^+]_o$ buffering, exempt from local `ambient_gaba` shunting, projecting unidirectionally $\text{LHbM} \to \text{LHbL}$ and bilaterally to unpaired `IPN_MIDLINE`.
* **Type 10 (`UBC_GRANULE_BASIS`):** Cerebellar Unipolar Brush Cells & Granule Cell Temporal Basis (`CB_GRANULAR_L/R`, `CB_VERMIS_GRANULAR`). Alternating ON-UBCs ($mGluR1$ slow depolarizing tails across $\sim 20$ frames) and OFF-UBCs ($mGluR2 \to \text{GIRK}$ pauses) with elevated $nNOS$ ($1.4\times$).
* **Type 11 (`PURKINJE_DUAL_SPIKE`):** Cerebellar Purkinje Projection Neurons (`CB_PURKINJE_PLCB4_*`, `CB_PURKINJE_ALDOC_*`). Strictly GABAergic ($-1.0$) dual-spike neurons with intrinsic Simple-Spike pacemaking and climbing-fiber-evoked Complex Spikes (6-tick refractory clamp, retrograde `2-AG` DSE, conjunctive PF-CF LTD).
* **Type 12 (`DCN_VESTIBULAR_COMPARATOR`):** Deep Cerebellar & Vestibular Nuclei Comparators (`CB_NUCLEI_L/R`). Glutamatergic ($+1.0$) forward-model comparators subtracting Purkinje negative images from vestibular/proprioceptive reafference; prohibited from direct motor connections (Rule 13).
* **Type 13 (`RENSHAW_INTERNEURON`):** Ventral-Horn Ipsilateral Renshaw Recurrent Interneurons (`OUT_L`: `993, 1009`; `OUT_R`: `1006, 1022`). Strictly GABAergic/glycinergic ($-1.0$) recurrent brakes driven solely by ipsilateral locomotor motor collaterals (`OUT_L/R`), projecting ipsilaterally to local `OUT` motoneurons, `SPINAL_REFLEX` `IaIN`s, and mutual `RC <-> RC`, with zero direct `GEN3` or `OUT_BITE` coupling (see Part 21.2).
* **Type 14 (`POS_HEAD_DIRECTION`):** Postsubicular Head-Direction ring attractor (`POS_HD_L/R`, `8+8`) tracking allocentric cosine heading.
* **Type 15 (`MEC_GRID_TORUS`):** Medial Entorhinal Cortex Couey E–I grid torus (`MEC_GRID_L/R`, `16+16`, zero direct `E -> E` recurrence).
* **Type 16 (`CA3_AUTOASSOC`):** Hippocampal `CA3` autoassociative recurrent attractor (`CA3_L/R`, `16+16`) driving VHC/DHC bilateral bridging and NREM SWR replay.
* **Type 17 (`CA1_COMPARATOR`):** Hippocampal `CA1` novelty/prediction comparator (`CA1_L/R`, `16+16`) executing `2.5 s` `BTSP` plasticity (Gene 38).
* **Type 18 (`SUBICULUM_READOUT`):** Subicular readout relay (`SUBICULUM_L/R`, `8+8`) projecting to `mPFC`, `LATERAL_SEPTUM`, and `NAc`.
* **Type 19 (`MPFC_PERSISTENT`):** Medial prefrontal cortex persistent working-memory units (`MPFC_L/R`, `16+16`: `PL/IL/PV`) with `GluN2B/STSP` delay activity (Gene 40).
* **Type 20 (`MD_THALAMIC_RELAY`):** Mediodorsal thalamic relay (`MD_THALAMUS_L/R`, `8+8`) forming reciprocal `mPFC ↔ MD` persistent loops.
* **Type 21 (`STRIATAL_D1_MSN`):** Direct-pathway `D1` medium spiny neurons (`STRIATUM_D1_L/R`, `16+16`, GABAergic Go / reward & `eCB-LTD`).
* **Type 22 (`STRIATAL_D2_MSN`):** Indirect-pathway `D2` medium spiny neurons (`STRIATUM_D2_L/R`, `16+16`, GABAergic No-Go / aversion LTP).
* **Type 23 (`STRIATAL_TS_MSN`):** Tail-of-Striatum MSNs (`STRIATUM_TS_L/R`, `8+8`, GABAergic threat novelty & avoidance).
* **Type 24 (`BG_PALLIDONIGRAL`):** Basal-ganglia action-gating output nuclei (`BG_GATING_L/R`, `8+8`: `SNr_MD`/`SNr_LSC_ORO`/`VP_VGLUT2`/`STN`).
* **Type 25 (`INSULA_PBN_CTA`):** Anterior insular gustatory & `elPBN-CGRP` visceral malaise hubs (`INSULA_PBN_L/R`, `8+8`) driving delayed CTA (Gene 41).
* **Type 26 (`TRIGEMINAL_GRIP_SERVO`):** `MesV/Su5/Sup5Phox2b/ZIm_TAC1` jaw grip servo (`TRIGEMINAL_GRIP_L/R`, `8+8`) controlling `cb_state[14]` pebble carry latch with `Su5` overload braking & Zone 3 drop.

### **1.5 Generalized Morphology (Data-Oriented Sensors)**
To maintain Numba JIT compatibility while supporting diverse anatomies (from 0 to $N$ sensors of any modality), the engine abandons hardcoded left/right indices:
* **1D Node Arrays:** The blueprint parses specific modalities (e.g., tactile, olfactory, thermal) and flattens their neural target indices into 1D NumPy arrays (`tactile_sensor_nodes`, `hot_sensor_indices`).
* **Numba Broadcast:** The `fast_physics_step` loops over these dynamic arrays. This morphology-agnostic design allows the engine to adapt to blind cave worms, 5-eyed predators, or organisms with zero thermal receptors without breaking the C-compiler.

### **1.6 Functional Connectivity Flow: Subcortical Reflexes vs. Hippocampal Core**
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

### **2.1 The 42-Gene Unified Physiology Genome**
Instead of evolving discrete threshold variables individually, the engine packs all physiological, metabolic, neuromodulatory, circadian, cognitive, and ontogenetic constants into a single 42-element `physio_dna` array (`0..41`). Legacy 30-, 34-, 36-, and 38-gene champion archives are automatically tail-upgraded with canonical blueprint defaults on load (`systems/state_manager.py:_upgrade_physio_tail_if_compatible`). This array is subjected to mutation pressure alongside synaptic weights (with attenuated drift at `tier > 0`):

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
12. **Global Inhibition (GABA) (`physio_dna[11]`):** Scaling coefficient for **domain-local** inhibitory lateral feedback (`domain_inhibition[d]`).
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
23. **LHb Omission Gain (`physio_dna[22]`):** Gain multiplier for active reward-omission ("disappointment" negative RPE) bursts in `LHB_LATERAL_L/R` when expected reward fails to materialize. Range $[0.10, 2.00]$, default $0.75$.
24. **RMTg GABA Brake (`physio_dna[23]`):** Efficacy of the disynaptic $\text{LHbL} \rightarrow \text{RMTg} \rightarrow \text{VTA}$ GABAergic dopamine pause and stressor-controllability gating. Range $[0.10, 2.50]$, default $1.00$.
25. **5-HT1A Impulse Gain (`physio_dna[24]`):** Sensitivity multiplier for high-affinity $G_{i/o}$-coupled $\text{5-HT}_{1\text{A}}$ passive coping, AIS restraint, locomotor shunting, supra-tonic pruning, and astrocytic $\text{S100B}/\text{EAAT2}$ neuroprotection. Range $[0.20, 2.50]$, default $1.00$.
26. **5-HT2A Sensory/Plast Gain (`physio_dna[25]`):** Sensitivity multiplier for low-affinity $G_{q/11}$-coupled $\text{5-HT}_{2\text{A}}$ crisis coping, apical sensory gain, $I_{\text{sAHP}}$ fatigue relief, glial $\text{IP}_3/\text{D-serine/ANLS}$, heterodimer uncoupling, and REBUS relaxation. Range $[0.20, 2.50]$, default $1.00$.
27. **Serine Shuttle Gain (`physio_dna[26]`):** Scaling gain for astrocytic glycolytic $\text{PHGDH}$ L-serine synthesis and wakefulness/theta-gated $\text{SNARE}$ ($\text{VAMP2/3}$) D-serine gliotransmission. Range $[0.20, 2.50]$, default $1.00$.
28. **DAAO / GlyT1 Gate (`physio_dna[27]`):** Efficacy multiplier for regional peroxisomal $\text{DAAO}$ D-serine clearance and perisynaptic $\text{GlyT1}$ ($\text{SLC6A9}$) glycine sink transport. Range $[0.20, 2.50]$, default $1.00$.
29. **Cerebellar Forward Gain (`physio_dna[28]`):** Scaling gain for Purkinje / DCN predictive forward reafference cancellation ($C_{\text{cb}}$) of optical slip and vestibular acceleration on `CARD_CB`. Range $[0.00, 2.00]$, default $1.00$.
30. **Climbing Fiber LTD Gate (`physio_dna[29]`):** Efficacy multiplier for Inferior Olive climbing-fiber driven heterosynaptic PF-PC LTD and $Aldoc^+$ / $EAAT4$ perisynaptic glutamate uptake. Range $[0.00, 2.00]$, default $1.00$.
31. **LC Phasic Utility Gain (`physio_dna[30]`):** Multiplier on $\text{OFC}$ expected-utility gain driving Locus Coeruleus phasic exploitation readiness ($P_{\text{phasic}}$) and adaptive cortical contrast ($g$). Range $[0.40, 2.50]$, default $1.00$.
32. **Alpha2A-GIRK Brake (`physio_dna[31]`):** Efficacy multiplier on somatodendritic $\alpha_{2\text{A}}\text{-AR} \to \text{GIRK}$ post-burst hyperpolarizing pauses and presynaptic $\alpha_{2\text{A}}$ $P_{\text{rel}}$ clamping. Range $[0.30, 2.50]$, default $1.00$.
33. **OCT3 CORT Sensitivity (`physio_dna[32]`):** Sensitivity multiplier for stress-glucocorticoid ($I_{\text{CORT}}$) non-genomic inhibition of astrocytic extraneuronal $\text{OCT3}$ norepinephrine clearance. Range $[0.20, 2.50]$, default $1.00$.
34. **Cx43 Ser365 Shield (`physio_dna[33]`):** Resilience multiplier protecting astrocytic Connexin 43 $\text{Ser365}$ phosphorylation against sustained overload $\text{Ser368}/\text{Tyr247}$ Fire Door closure. Range $[0.30, 2.50]$, default $1.00$.
35. **iSTDP Target Rate $\rho_0$ (`physio_dna[34]`):** Homeostatic target postsynaptic firing rate for symmetric Vogels/D'amour–Froemke inhibitory STDP (`0.25` on motors, `0.72 * rho_0` on central neurons). Range $[0.12, 0.45]$, default $0.25$.
36. **Renshaw Feedback Gain (`physio_dna[35]`):** Synaptic gain multiplier scaling ipsilateral ventral-horn Renshaw recurrent inhibitory feedback (`b_type == 13`). Range $[0.30, 2.50]$, default $1.00$.
37. **Homeostatic Buildup $\tau_i$ (`physio_dna[36]`):** Borbély Process S waking adenosine accumulation time constant at `125.0 frames/hour` (`3,000f` solar day), enabling evolution of short- vs. long-sleep chronotypes (default `2275.0f = 18.2h`). Range $[1500.0, 3300.0]$, default $2275.0$.
38. **Circadian Process C Amplitude (`physio_dna[37]`):** Amplitude scaling for the Daan–Beersma–Borbély 5-harmonic skewed circadian alerting wave ($C_{\text{alert}}$, modulating $H^+$ evening WMZ boost and $H^-$ nocturnal trough). Range $[0.06, 0.16]$, default $0.12$.
39. **BTSP & M4 Retrieval Gain (`physio_dna[38]`):** Gain multiplier for `CA1/CA3` `2.5 s` Behavioral Timescale Synaptic Plasticity (`BTSP`) and Hasselmo `ACh M4` retrieval clamping (`cog_state[0]`). Range $[0.25, 2.50]$, default $1.00$.
40. **NREM SWR & `p_struct` Gain (`physio_dna[39]`):** Consolidation scaling for endogenous NREM `SO–Spindle–SWR` replay (`cb_state[15]`) and structural engram trace `p_struct` formation shielding against retraction & SHY. Range $[0.25, 2.50]$, default $1.00$.
41. **`mPFC-MD GluN2B` WM Gain (`physio_dna[40]`):** Scaling gain for persistent `mPFC ↔ MD` `GluN2B/STSP` working-memory recurrence (`cog_state[3..4]`). Range $[0.30, 2.50]$, default $1.00$.
42. **Aversion & Visceral CTA Gain (`physio_dna[41]`):** Scaling gain for rebound-gated `LHb → BLA_RSPO2/D2/TS` aversive LTP and delayed `elPBN-CGRP` visceral Conditioned Taste Aversion (`flavor_tag`, `cog_state[5]`). Range $[0.30, 2.50]$, default $1.00$.

* **Genomic Purity Enforcement:** Developmental milestones and all other physiological constants must be indexed directly from `physio_dna`. Hardcoded fallbacks (`150.0`, `300.0`, `800.0`, `min_maturation_age=300.0`) are strictly banned across all simulation kernels, visualizers, and analysis scripts.
* **Boundary Enforcement:** Any mutation to `physio_dna` is immediately clamped using `np.clip(..., PHYSIO_MIN, PHYSIO_MAX)` before execution to prevent NaN explosions.
* **Prior-Tier Mutation Impact Attenuation (`core/genetics.py`):** At `target_tier > 0`, legacy synapses from earlier tiers retain a low `0.05` mutation gate with tightly bounded perturbations (`<= 0.03` active drift, `<= 0.018` dormant sprouting), skip destructive harrowing, and attenuate `physio_dna` drift so newly unlocked tiers can integrate without shattering evolved reflexes.

### **2.2 Fetal Development & The Harrowing**
* **Static Initialization:** A newly birthed matrix is initialized with static weights ($-0.25$ to $0.25$).
* **Pcdh$\gamma$ Homophilic Culling (`apply_pcdh_culling`):** Stage 1 embryonic development models density-dependent competition with tiered survival support: crowded neurons lacking homophilic matching contacts undergo selective Bax-mediated apoptosis prior to behavioral testing, while BBB-restricted cohorts (`CORE1/2/3`, `CB_PURKINJE_*`, newly unlocked tiers) maintain guaranteed non-extinction survival floors ($\ge 70\%$ cohort survival).
* **The Harrowing (`apply_the_harrowing`):** Newborns face an immediate Astrocyte eligibility audit at the culmination of Stage 1 (`frames_lived == int(gene_embryonic_dur)`). Astrocytes audit all non-protected synapses. Crucially, the harrowing enforces **Phylogenetic Ancestor Protection** (`phylogenetic_mask` / `protected_nodes_mask`), strictly safeguarding inherited circuits from earlier curriculum tiers and hardwired reflex arcs from apoptotic culling. Non-protected chaotic, uncoordinated connections are stripped away, yielding a lean, highly sparse neural matrix (>80–90% pruned) before evaluation.
* **Embryonic Coma Immunity:** Developing embryos inside incubating eggs (`frames_lived < int(gene_embryonic_dur)`) are strictly exempt from catatonic coma culling (`coma_counter[1] = 0`), permitting necessary embryonic stillness.

### **2.3 Evolutionary Filtering, Earned Peaks & Branch Pruning**
The `headless.py` trainer (`systems/evolution_engine.py`, `systems/state_manager.py`) utilizes aggressive Branch-and-Bound search mechanics:
* **Flattened All-Core Paired-Difference CRN, 8-Core Multi-Fidelity Racing, Checkpointed Anchor Audits & Fixed 60-Seed Unseen Validation (`runners/headless.py`, `systems/evolution_engine.py`, `systems/state_manager.py`, `plot_evolution.py`):** Every multi-life CRN evaluation flattens `(genome, seed)` tasks across all CPU worker threads (`evaluate_panel_raw_wrapper`) and evaluates exact per-seed paired differences $D_k = Y_{c,k} - Y_{p,k}$ (`_paired_diff_stats`), eliminating `+26%` independent-trimming variance inflation. In live multi-fidelity mode (`use_multifidelity_racing=True`), persistent scalar EMA hurdles are replaced by memoryless cumulative Successive Halving backed by 60-life fresh CRN `anchor_dna` audits: **`I0:ELITE`** runs 3-stage Champ-C (`λ=15`, `[3→3, +6→1, +16→1]` = `25L`, $t \ge 2.28$, 60L anchor audit every 12 accepts / 100g); **`I1:NEUTRAL DRIFT` (`branch_a`)** runs 2-stage paired non-inferiority (`λ=7`, `[4→2, +8→1]` = `12L`, $( \bar{D} + 200 ) / \text{SE}_D \ge 1.50$, pre-eval plastic $L_1 \le 1.35\times$ anchor, Turrigiano E/I scaling every 10 accepts, 60L viability audit vs `I0` anchor every 25 accepts / 100g); **`I2:HILL CLIMBER` (`branch_b`)** runs 3-stage Champ-A (`λ=7`, `[3→3, +6→1, +12→1]` = `21L`, $t \ge 2.24$, 60L anchor audit every 15 accepts / 100g); and **`I3:WASTELAND`** runs 2-stage viability-floored mutation (`λ=7`, `[4→2, +8→1]` = `12L`, `>= 65%` `core_ref`, Turrigiano scaling every 10 accepts) feeding `wasteland_graft` innovations into `I0`/`I1`/`I2` alongside a 12-niche synapse-only cosine Quality-Diversity `hof_archive`. **Gold Vault Ratchet Rule (Part 23 #24):** The Gold Vault must never lock behind a single-draw winner's-curse scalar ceiling *nor* accept single-stage $t \ge 2.0$ challenges from permissive 12L `I1`/`I3` waves; mid-era Vault promotions must be source-gated to verified hill-climbers (`I0`/`I2` or 60L anchor promotions) and pass **two disjoint 60-life paired confirmations** (`Gate A 60L: t >= 2.50 & Δ >= +3%` + `Gate B independent 60L: t >= 2.00`), with `anchor_dna` strictly synchronized on Watchdog and Doomsday re-anchors. Independently of selection, `runners/headless.py` logs fixed 60-seed unseen validation trajectories to `history/benchmark_tier_{tier}.csv` for `plot_evolution.py`.
* **EMA Target Progression, Dynamic Patience & Stack Deduplication:** New champions advance `local_target_score` by half-step EMA (`Target_old + (Best - Target_old) / 2.0`), patience scales dynamically with score (`min(max_doom_patience, base_patience + target // 100)`, doubled above `score_threshold`), and `ancestry_stack` deduplicates micro-step plateau clones (`min_stack_step = max(25, 0.5% * last_target)`).
* **Epigenetic Silencing (Curriculum Immunity):** Locked curriculum nodes (`allowed_node_mask[i] == False`) cannot fire, cannot release neuromodulators, consume zero ATP, and are strictly immune to Astrocyte pruning and Pcdh culling.
* **Separation of Earned Tier Peaks vs. Inherited Hurdles & Doomsday Resets:** When seeding Tier $N > 0$ from Tier $N-1$, the inherited `75%` hurdle lives strictly in `local_target_score` while `tier_N_best.npz` initializes at earned score `0` (preventing inherited ceilings from masking true Tier $N$ progress or corrupting Doomsday rollback resets).
* **Stage 2 Motility Audit ("The Sin of Sloth"):** Evaluated 150 frames post-hatching (`motility_eval_frame = int(gene_embryonic_dur) + 150`). If the newly hatched juvenile has not crawled at least $5.0\text{ px}$ from its egg spawn coordinates (indicating severe locomotor paralysis or unresponsive circuitry), it is executed immediately ("Executed for the sin of sloth").
* **Connectome-Only CPG Oscillatory Drive:** When awake post-hatching, the Central Pattern Generator (`idx_cpg_pacemaker`) oscillates rhythmically via `inputs[idx_cpg_pacemaker]` and drives locomotion **strictly through evolved connectome pathways** (`PULSE -> SPINAL_REFLEX / OUT / GEN3`), never bypassing the connectome with forced direct motor injection.
* **Ancestral Fatigue (Double Rollback):** If a lineage stagnates, it rolls back to the previous save point. Each reversion to the exact same ancestor halves the lineage patience exponentially.
* **Branch Severing:** If a lineage hits the same save point 3 times or patience drops below 100 frames, the branch is permanently severed. The engine pops multiple ancestors off the `ancestry_stack` to explore an alternate genetic pathway.
* **Catastrophic Strike System:** If a mutation causes a child to score <25% of the target, an accelerated stagnation penalty is applied.

### **2.4 The 7-Tier Phylogenetic Curriculum & Thermodynamic Squeeze**
Evolution is guided by an escalating 7-tier `Curriculum` (`core/curriculum.py`, Tiers `0..6`):
* **Tier 0 (`PHASE 0: FORAGER`):** Stereoscopic food olfaction (`SMELL_FOOD_L/R`), frontal collision whiskers (`TOUCH_M_L/R`), motor pools (`OUT_L/R/BITE`), and initial 30% slices of olfactory, premotor, reflex, and motor interneurons.
* **Tier 1 (`PHASE 1: GAIT OPTIMIZATION & Circadian time sense`):** Unlocks `CPG_PACEMAKER`, `SCN_CLOCK`, bilateral thermal sensors (`TEMP_HOT/COLD_L/R`), and initial 30% slices of `PULSE`, `CORE1/2/3_L/R`, and `THERMAL_L/R`.
* **Tier 2 (`PHASE 2: BUMPER CARS`):** Unlocks lateral tactile/pain sensors (`TOUCH_L/R`, `PAIN_L/R`), `SOMA1` OPNs, and the Cerebellar Forward Model (`CARD_CB`: `VESTIB_PROPRIO_L/R`, `IO_CLIMBING_L/R`, 40% of `CB_*` lateral & vermis cohorts).
* **Tier 3 (`PHASE 3: SIGHT & SKY`):** Dedicated visual-predation stage unlocking both `8×8` compound retinas (`EYE_L`, `EYE_R`), 40% of `VISUAL_CORTEX_L/R` (+ `SAC`/`SSC` aliases), and 3 aerial bird predators (`spawn_predators=True`).
* **Tier 4 (`PHASE 4: RESOURCE MANAGEMENT`):** Unlocks internal homeostasis (`HUNGER_HYPOTHALAMUS`, `SATED`, `STOMACH_CRAMP`, `PAIN_INT`) and paired `LHB_LATERAL_L/R` anti-reward omission hubs (4 birds).
* **Tier 5 (`PHASE 5: THE PREY`):** Unlocks paired `AMYGDALA_BLA_L/R`, `AMYGDALA_CEA_L/R`, paired `LHB_MEDIAL_L/R` + unpaired `IPN_MIDLINE`, and avian predator olfaction (`SMELL_BIRD_L/R`, 10 birds).
* **Tier 6 (`PHASE 6: FRIENDS`):** Proto-social ecosystem unlocking conspecific olfaction (`SMELL_BOTS_L/R`), `OXYTOCIN_PVN`, and remaining hidden interneurons across all 75 domains.
* **Heroic Instantiation:** If a lineage surpasses the tier's `hero_threshold`, the simulation halts and saves the champion permanently.
* **Topology-Aware Dynamic Tier Scaling (`_compute_scaled_tier_parameters`):** After node sanitization, `Curriculum` derives four scale-invariant search parameters from each tier's actual valid anatomical synapse count (`flat_anatomy_mask` + Grey-Matter `r_max` cutoff) while leaving ecological/mastery dials (`score_threshold`, `hero_threshold`, `spawn_radius`, `num_birds`, `unlocked_nodes`) manually curated (and preserving any explicit manual `CurriculumTier` overrides):
  - **`mutation_multiplier` (Mammalian Quarter-Power Germline Load Scaling):** Grounded in Bergeron et al. (2023 *Nature*) and Lynch's Drift-Barrier Hypothesis, expected mutated new synapses per child grows sublinearly with the newly plastic synapse ratio $R_t = \max(1.0, |\mathcal{S}_{\text{new}, t}| / |\mathcal{S}_{\text{new}, 0}|)$ as $R_t^{0.25}$, yielding `mutation_multiplier = clamp(R_t**-0.75, 0.03, 1.50)` (`1.000` at Tier 0 → `0.051` at Tier 6 on `v11`, keeping load at ~2.7× rather than a 17× mutational meltdown). In `core/genetics.py`, `base_physio_chance` is strictly decoupled (`base_mutation_rate * 2.0`) so the fixed 38-gene `physio_dna` retains full debut-tier plasticity at high tiers.
  - **`base_patience` & `stagnation_patience`:** Scale sublinearly via $\log_2(R_t)$ (`1200 * (1 + 0.15 * log2(R_t))` and `min(max_stagnation_cap, 14000 * (1 + 0.16 * log2(R_t)))`).
  - **`starting_yolk` (Kleiber $3/4$ Active-Brain Scaling):** Scales smoothly with active neuron fraction and `spawn_radius` (`(800 + 900 * active_frac**0.75 + 0.45 * eff_rad) * yolk_squeeze`), hard-capped at `<= 45%` of base `max_stomach` so newborns can never bypass active foraging to lay eggs (`>= 70%`).
  - **Allometric Bioenergetic & Reproductive Scaling ($S_{\max}, E_{\text{food}}, E_{\text{egg}}$):** Using active-connectome ratio $u = \max(1.0, N_{\text{active}} / N_0)$ and arena foraging-radius ratio $r = \max(1.0, R_{\text{spawn}} / 225.0)$, each tier scales gut capacity $S_{\max} = S_0 \cdot u^{0.18} r^{0.15}$ (Tier 5: `11,094.1`), pellet caloric yield $E_{\text{food}} = 500 \cdot u^{0.15} r^{0.65}$ (Tier 5: `1,396.5`), and oviposition cost $E_{\text{egg}} = 0.30 S_0 \cdot u^{0.20}$ (Tier 5: `3,026.1`), resolving the large-brain foraging-horizon starvation deadlock without inflating `starting_yolk` (see Part 24.1).

---

## **Part 3: The Gut-Brain Axis & Thermodynamics**

### **3.1 Basal Metabolism & Stomach Mechanics**
Energy is bounded by the gut array (`stomach[0]`):
* **Compartmental Neuroenergetics & Synaptic Maturity Discount (`models/organism.py`, `core/physiology_engine.py`, `systems/simulator.py`):** When `node_metab_weight` ($\rho_r$) is provided (`1.00` motor/CPG/Purkinje/DCN/Renshaw, `0.75` default sensory/thalamic/tectal, `0.40` associative/limbic/habenula/DG, `0.20` cerebellar granule/UBC), active living neurons draw resting ATP $P_{\text{rest}, i} = 0.00125 \cdot \rho_{r,i} \cdot u^{-0.15} \cdot M_i$ (where $M_i = 0.20 + 0.80 \min(1.0, \sum |w_{\text{inc}}| / 12.0)$ discounts newly unlocked unwired laminae by $80\%$, refreshed every 60 frames) plus non-protected action-potential cost $P_{\text{spike}} = 0.0045\text{ ATP/spike}$, somatic basal maintenance $P_{\text{soma}} = (0.64 \cdot p_{\text{basal}}) u^{0.15} (1 + 0.08 P_{\text{LC,phasic}})$, and locomotor tension cost `MUSCLE_ATP_COST = 0.35` (legacy fallback retained when `node_metab_weight is None`).
* **Three Endogenous Domain Metabolic Brakes (Motor & Photoreceptor Exempt):** Runaway hyper-excitable mutants are clamped locally via (1) fast divisive $\text{PV}^+$ normalization above sparse target $p_{\text{act}} > 0.035$ ($\gamma = 5.5, K = 0.06$), (2) cooperative Hill ($n=2, K=0.35$) presynaptic $\text{A}_{1}\text{R}$ release suppression driven by separate metabolic flux accumulator `domain_metab_state[d]` (isolated from Borbély sleep `adenosine_pool[d]`), and (3) astrocyte-lactate $K_{\text{ATP}}$ hyperpolarizing threshold shift as `domain_lactate[d]` depletes below its `1.5 mM` baseline toward `0.075` (see Part 24.1).
* **Parasympathetic Healing (Rest & Digest):** During NREM sleep (`vlpo_state[0] == 1`), the organism heals $0.05$ health per frame at an explicit thermodynamic cost of $0.1$ ATP deducted from `stomach[0]`.
* **The "Last Gasp" Starvation Mechanic (`systems/simulator.py`):** When `stomach[0] <= 0.0`, the organism is NOT instantly killed. It survives as long as residual motor vesicles (`motor_fuel >= physio_dna[12]`) and motor exertion (`motor_activity >= physio_dna[13]`) remain above threshold, granting a final lunge toward nearby food before starvation death (`death_reason_code = 2`).
* **Canonical Death Diagnostics (`death_reason_code` `0..7`):** `0` Immortality Achieved; `1` Paralyzed (motor apoptosis); `2` Starved (empty stomach + exhausted last-gasp fuel/activity); `3` Executed for the sin of sloth (Stage 2 Motility Audit `< 5.0 px`); `4` Brain Dead; `5` Body HP Depleted (`worm_health <= 0`); `6` Catatonic Stupor (awake motionless & cognitively silent `> 2 * p_coma_thresh`, Stage 1 exempt); `7` Heavily Brain Damaged.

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

### **3.4 Environmental Thermodynamics, Split TRP Channels & Thermoneutral Zone**
The environment drives a continuous diurnal temperature cycle (`models/environment.py`, `core/physics_engine.py:calculate_ambient_temp`, `calculate_thermal_sensors`):
* **Diurnal Thermal Physics:** Nighttime ambient temperature rests at `base_temp = 10.0°C`, while solar elevation adds up to `temp_amplitude = 20.0°C` (peaking at `30.0°C` at high noon).
* **Split TRP Channels (Avoiding the Zero-Voltage Paradox):** Rather than encoding temperature as a single continuous scalar (which burns continuous calcium/ATP at neutral temperatures or suffers a zero-voltage paradox in freezing cold), sensory transduction mirrors vertebrate Transient Receptor Potential (TRP) channels:
  * **`TRPV1` (Heat — `TEMP_HOT_L/R`):** Fires only when `ambient_temp > 25.0°C` (`min(1.0, (ambient_temp - 25.0) / 25.0)`).
  * **`TRPM8` (Cold — `TEMP_COLD_L/R`):** Fires only when `ambient_temp < 20.0°C` (`min(1.0, (20.0 - ambient_temp) / 20.0)`).
  * **The Thermoneutral Zone (TNZ, `20.0°C–25.0°C`):** Both channels output exact `0.0`, drawing zero working-memory calcium and zero astrocytic ATP.
* **VLPO Thermal Gate & Living-Sensor Integrity:** In `core/physiology_engine.py`, `avg_hot` and `avg_cold` strictly aggregate living, curriculum-unlocked sensors (`allowed_node_mask[idx] and neuron_health[idx] > 0.0`). Extreme cold (`eff_cold`, moderated by daytime POA `OPN5` short-wavelength light) elevates the VLPO sleep threshold $H^+$ via `hypothermic_stress`, keeping organisms awake to avoid freezing during sleep (and triggering emergency wakeups above `avg_cold > 0.75`).

---

## **Part 4: Neuro-Glial Homeostasis & ARAS**

### **4.1 The Ascending Reticular Activating System (ARAS)**
The brain relies on global neuromodulation broadcast across the grid:
* **Dopamine:** Drives Neo-Hebbian Long-Term Potentiation (LTP).
* **Serotonin:** Mediates behavioral inhibition, resilience, and Long-Term Depression (LTD).
* **Norepinephrine:** Orchestrates emergency panic, vigilance, and sleep resets.
* **Acetylcholine:** Drives attention, sensory transmission, and sleep-state transitions.
* **GABA:** Serves as the global inhibitory brake, noise suppressor, and sleep paralytic.

### **4.2 Dual Circadian (`SCN → SPZ → DMH`) & Metabolic Orexin**
The Lateral Hypothalamus (LH) acts as the master wakefulness and focus orchestrator, integrating circadian arousal and interoceptive metabolic pressure without raw stomach telepathy:
* **Dual Circadian + Metabolic Derivation:** Combines an ontogenetically matured circadian wake drive (`circ_orexin = (0.25 + 0.75 * M_circ) * 0.55 * max(0, 0.5 + 0.5 * C_alert) * (1 - 0.80 * melatonin)`) via the multisynaptic `SCN → SPZ → DMH → LH` pathway with metabolic satiety peptides (`metab_orexin = 0.65 * ghrelin + 0.35 * (1 - leptin) - 0.25 * cck + 0.30 * cramp`) and transient emergency arousal surges (`emg_orexin_surge = iprgc_melanopsin[1]`, decaying `0.96/f`), taking `max(circ_orexin, 0.35 * circ_orexin + metab_orexin) + emg_orexin_surge`. This sustains daytime alertness across both pre-interoceptive tiers (Tiers 0–3) and postprandial satiation in Tiers 4–6 while dropping cleanly at nocturnal DLMO.
* **Synaptic Noise Modulation:** Background synaptic noise is scaled by $\text{noise\_multiplier} = 1.0 - \text{orexin\_level}$. Starving or alert organisms exhibit sharp low-noise focus, while satiated/relaxed states permit higher exploratory drift.
* **The Hypothalamic Veto & Threat Spiking:** Threat evaluation computes $\text{base\_threat} = \max(\text{cea\_activity}, \text{pain\_signal})$, reading actual action potentials from the bilateral Central Amygdala (`AMYGDALA_CEA_L/R`) and nociceptive pain signals. Hunger drive suppresses the Central Amygdala (`effective_threat = max(0.0, base_threat - (hunger * hunger_veto))`). Starving organisms override their fear of predators to forage.
* **Physiological Feeding Suppression:** When effective threat exceeds threshold, panic triggers ambient GABA release in hypothalamic domains and directly inhibits interoceptive feeding neurons (`idx_hunger_hypothalamus`, `idx_sated`). Mutating or zeroing raw sensory `inputs` buffers is strictly forbidden.
* **Sated Sensor:** `SATED` remains an active explicit sensory channel, allowing associative networks to evolve deliberate behavioral routines (nesting, sleeping) when full.

### **4.3 Sleep Architecture: Borbély Process S × Daan 5-Harmonic Process C, Pre-Visual/Trans-Palpebral Photoreception, Hysteretic REM & Phillips–Kedziora USWS**
Sleep is a consolidated diurnal cycle calibrated to a **`3,000`-frame solar day (`125.0 frames/hour`, `cycle_speed = 2π / 3000.0`)** governed by intensive active-domain adenosine homeostasis (Process S), a 5-harmonic skewed circadian wave (Process C), a two-stage VLPO relay (`vlpo_state[0..4]`), a hysteretic brainstem REM flip-flop (`rem_ach[0..5]`), and Phillips–Kedziora contralateral preoptic USWS gating:
* **Pre-Visual Extra-Ocular Opsins, Trans-Palpebral Dawn Bleed (`OD = 2.1`) & Biological PRC:**
  * Non-image-forming irradiance is sampled *before* Section 2.7 thalamic visual blindfolding and low-pass filtered via `iprgc_melanopsin[0]` (`tau = 20f`) to reject brief predator shadows.
  * In pre-visual tiers (`valid_eyes == 0`, Tiers 0–2), conserved extra-ocular dermal/pineal opsins transmit attenuated solar flux (`0.65 * sun_intensity`).
  * During sleep, closed eyelids transmit **trans-palpebral optical bleed** (`OD = 2.1`, `0.28 * eff_sun_sleep`) onto high-sensitivity M1 ipRGCs; once dawn bleed crosses `0.028`, it acutely suppresses pineal AANAT/melatonin prior to sunrise awakening.
  * **Section 2.7 Full Retinotopic Blindfold & Living-Sensor Integrity:** Immediately *after* non-image-forming M1 ipRGC irradiance sampling, thalamic sensory gating zeroes all 64 nodes of both compound retinas (`EYE_L`, `EYE_R`) during sleep so conscious visual cortex (`VISUAL_CORTEX_L/R`) remains completely blindfolded. All photic SCN and thermoregulatory reads strictly require living, curriculum-unlocked sensors (`allowed_node_mask[idx] and neuron_health[idx] > 0.0`).
  * Photic entrainment follows a **biological Phase-Response Curve (PRC)**: morning/late-night light (`cos >= 0, sin < 0.65`) advances phase and early-night light (`cos < 0, sin < -0.05`) delays phase (`0.024 * rht_gain`), while midday and dusk form a strict **photic dead zone** (eliminating backward sunset phase-pull).
* **Daan 5-Harmonic Process C, Ontogenetic Maturation $M_{\text{circ}}(t)$ & Evening WMZ-Gated DLMO:**
  * The circadian alerting wave uses the Daan–Beersma–Borbély 5-harmonic skewed series $C_{\text{alert}}(\phi) = -\sum_{k=1}^5 a_k \sin(k(\phi + 1.8305))$ (peaking at the **Evening Wake Maintenance Zone**, `+1.004` ~19:00, and troughing at **`CBTmin`**, `-1.004` ~03:00), scaled by **Gene 37 (`Circadian Process C Amplitude`)** and logistic ontogenetic maturation $M_{\text{circ}}(t)$ anchored to **Genes 18–19** (`p_embryonic_dur`, `p_juvenile_dur`).
  * The SCN's active Evening WMZ (`c_alert >= 0.42`, ~17:00–21:00) inhibits PVN→SCG→pineal AANAT so **Dim Light Melatonin Onset (DLMO)** ignites post-WMZ (~21:05), preventing premature dusk collapse and consolidating sleep across ~22:00–06:30.
* **Intensive Active-Domain Process S, Astrocytic `ENT1–ADK` Haldane Sink & Late-Wake `iNOS` Switch:**
  * Spike-evoked adenosine releases across all neuron types are normalized by active domain census (`1 / dom_active_n[d]`) and **Gene 36 (`Homeostatic Buildup tau_i`)**, yielding identical sleep-pressure kinetics across 10-domain Tier 0 and 47-domain Tier 6 while strictly isolating locked domains across both `brain_step` and `syncytium_step`.
  * Waking active domains balance saturating basal ATP turnover against an **astrocytic `ENT1–ADK` Haldane substrate-inhibition clearance sink** (`Km = 10`, `Ki = 45`, `~75×` dominant over `ADA1`). Past ~15h continuous wakefulness (`rem_ach[5]`), basal-forebrain **`iNOS/NO` (`rem_ach[3]`)** ignites, dropping ATP-dependent ADK clearance to `0.70×` and accelerating homeostatic drive.
  * **Bifurcated `A1R` vs. `A2AR` Receptors:** Presynaptic cortical `A1R` uses native synaptic Hill kinetics (`n_H = 1.52`) with slow waking PET density upregulation (`rem_ach[4]`, `0 → +15.3%`, shifting apparent `EC50` leftward); somnogenic `A2AR` uses a superlinear `8×` VLPO/NAc microdomain curve (`Kd = 42.0`).
* **Two-Stage VLPO Relay & Process C Thresholds ($H^+$, $H^-$):**
  * *Upper Threshold ($H^+$):* Integrates `p_sleep_thresh`, Daan WMZ boost (`16 * circ_scale * eff_c_alert`), `orexin`, `histamine`, and **POA `OPN5/OPN3` photothermal cold moderation** minus `melatonin` relief.
  * *Type-2 Permissive (`vlpo_state[1]`) → Type-1 Executive (`vlpo_state[2]`):* Type-2 primes from `A2AR` + `5-HT2C`, while Type-1 stays clamped by daytime `5-HT`, `NE`, `histamine`, and direct `DMH → VLPO` inhibition until post-WMZ melatonin unclamps global bilateral NREM (`vlpo_state[0] = 1`).
  * *Lower Threshold ($H^-$):* `h_lower = max(7.5, 18.0 + 12.0 * circ_scale * c_alert - 6.0 * melatonin)` drops below the Rusterholz non-zero asymptote (`LA = 10.7`) across `CBTmin`, locking consolidated nocturnal sleep across 4–5 ultradian cycles until rising dawn Process C + trans-palpebral melatonin suppression lifts $H^-$ above `mean_adenosine` for natural sunrise awakening.
* **Phillips–Kedziora Contralateral VLPO Coupling ($\eta$) USWS Gate (`vlpo_state[3..4]`):**
  * Rather than blindly triggering on tiny noise asymmetries, contralateral VLPO coupling scales with ecological vigilance (`eta_vlpo = 0.25 * (1 + 2.40 * vigilance_load)` from daylight, predator `CeA`, cold, and unilateral adenosine skew). Safe calm darkness (`melatonin > 0.65`, low `CeA`/cold/asymmetry) or high symmetric bilateral debt (`min_hemi_ado > 0.85 * H+`) defers to consolidated bilateral NREM+REM.
  * Under vigilance + strong hemispheric asymmetry (`eta_vlpo >= 0.45`), facultative USWS (`USWS:L` / `USWS:R`) engages with strictly lateralized cortical ACh suppression, bilaterally symmetric NE/5-HT, `0.60×` Homer1a SHY downscaling efficiency, `0.55×` glymphatic clearance rate (Ungurean 2023), and structural prohibition of REM.
* **Hysteretic `vlPAG/LPT ↔ SLD` REM Flip-Flop (`rem_ach[0..5]`):**
  * Replaces boundary-chattering single-variable REM transitions with mutually inhibitory `vlPAG/LPT` REM-off (`rem_ach[1]`) and `SLD` REM-on (`rem_ach[0]`) nuclei with slow adaptation (`rem_ach[2]`) and `[0.45, 0.55]` Schmitt hysteresis.
  * High early-night homeostatic SWA (`swa_inhib`) suppresses early REM, while late-night SWA depletion plus the `circ_rem` circadian crest (~05:00) progressively expands REM bouts across Cycles 1–4. Immature organisms express Cao et al. (2020) neonatal active-sleep bias (`neo_rem_bias = 0.35 * (1 - M_circ)`). LC remains strictly silenced at `0.0 Hz` (`REM-off`) while `acetylcholine` rebounds for offline memory replay.
* **NREM-Exclusive Exponential Glymphatic Clearance & Motor Atonia:**
  * During global bilateral sleep, motor outputs are locked to zero; during USWS, contralateral waking premotor drive retains steering and escape capability.
  * Bilateral **NREM (`vlpo_state[0] == 1`)** drives infraslow LC vasomotion and exponential Process S clearance toward Rusterholz `LA = 10.7` (`tau_d = 318.75f` = 2.55h @ `125 f/h`), whereas **REM (`vlpo_state[0] == 2`)** pauses convective glymphatic wash (`wash = 0.995`) and gently nudges active-domain adenosine (`+0.002`, Peng `GRAB_Ado` 2020; Ungurean 2023).

### **4.4 Predator Kinematics, Optics & The Wakeup Reflex**
* **Dynamic Predator Optics (T-Rex Motion Vision & Nocturnal Degradation):** Avian predators hunt via `step_predators` (`core/physics_engine.py`) with detection range `p_bird_aware` (`100.0 px` in `models/environment.py`, uncoupled from the `20.0 px` kill radius and `400.0 px` olfactory threat horizon). Diurnal avian vision degrades at night (`night_penalty = 0.5 + (sun_intensity * 0.5)`: 100% range at noon, 50% at midnight). Stillness (`worm_speed < 0.1`) invokes **Motion Camouflage**, collapsing avian detection radius down to `p_bird_kill + 10.0` (`30.0 px`) and favoring circadian stillness/stealth.
* **Perimeter Spawning:** Predators spawn exclusively on the arena perimeter, providing a warning window for worms to detect threat scents and react.
* **Digest & Flee State:** After striking, birds enter state 3, reversing velocity and ignoring targets to simulate feeding time and allow prey escape.
* **Delta-Trauma Sensor (Nociception):** Damage deltas (`previous_hp - current_hp`) are mapped to `idx_pain_int`.
* **The Subcortical Wakeup Reflex:** High nociceptive pain (`inputs[idx_pain] > 0.5`), terminal starvation (`STOMACH_CRAMP`), or severe hypothermia (`avg_cold > 0.75`) while asleep violently shatters sleep via an acute **emergency orexin/LC-NE arousal surge** (`iprgc_melanopsin[1] = 1.0`, lifting $H^+$ above current sleep debt while preserving authentic `adenosine_pool` and `metabolic_waste` so sleep debt carries forward truthfully), clearing ambient GABA and spiking bilateral CeA/NE. Transient input pulses clear immediately across substeps to prevent permanent latching.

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
* **Decoupled GABA Pools, 2-Tier Calcium Brake & Ceiling Cap:** The engine separates `astrocyte_gaba[d]` (seizure-prevention inventory, refilled 95% via the Astrocyte GABA Shuttle and 5% via ATP synthesis from `stomach`) from `ambient_gaba[d]` (strictly local tonic inhibition fluid, capped at `10.0` so extreme panic always retains a mathematical path to recovery). Under calcium overload, Tier 1 draws from `astrocyte_gaba[d]` when `calcium[i] > p_gaba_start` (`physio_dna[7]`); if the tank drains and `calcium[i] > p_apoptosis_calc` (`physio_dna[9]`), Tier 2 inflicts excitotoxic damage and metabolic waste.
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

### **5.6 Epithalamic Lateral Habenula (`LHB_LATERAL_L/R` & `LHB_MEDIAL_L/R`) Anti-Reward Circuit**
The Lateral Habenula ($\text{LHb}$) serves as the brain's primary anti-reward hub (`Type 9: LHB_ANTIREWARD_BURST`), bridging reward-omission disappointment, monoaminergic suppression, and tripartite glial potassium buffering across bilaterally symmetric left and right epithalamic divisions:
* **Anatomical & Curriculum Split ($\text{LHbM}_{L/R} \rightarrow \text{LHbL}_{L/R}$):**
  * **`LHB_LATERAL_L/R` (Unlocked in Tier 4 `PHASE 4: RESOURCE MANAGEMENT`):** Receive value-expectation signals and project via `max(L, R)` parity to the GABAergic Rostromedial Tegmental Nucleus ($\text{RMTg}$) to disynaptically pause VTA dopamine without bilateral double-counting.
  * **`LHB_MEDIAL_L/R` (Unlocked in Tier 5 `PHASE 5: THE PREY`):** Receive limbic/nociceptive stress and circadian (`SCN_CLOCK`) inputs, project unidirectionally to ipsilateral `LHB_LATERAL_L/R` and bilaterally to unpaired `IPN_MIDLINE`, and regulate the Dorsal Raphe Nucleus ($\text{DRN}$) serotonin surge.
* **Hyperpolarization-First $\text{T-VSCC} + \text{NMDAR}$ Rebound Bursting & $\text{Kir4.1}$ $[\text{K}^+]_o$ Coupling:**
  * $\text{LHb}$ neurons are $\text{VGLUT2}^+$ glutamatergic cells lacking local GABA interneurons (exempt from local domain `ambient_gaba` shunting).
  * Pathological astrocytic $\text{Kir4.1}$-mediated drops in `domain_potassium` ($[\text{K}^+]_o < 4.0\text{ mM}$) or deep non-reward hyperpolarization de-inactivate low-threshold T-type $\text{Ca}^{2+}$ channels ($h_T$), lowering the firing threshold and driving high-calcium $\text{T-VSCC} + \text{NMDAR}$ bursts (with T-VSCC inactivation upon normokalemic discharge).
* **Active Omission Learning $\rightarrow$ $\text{RMTg}$ Dopamine Pause $\rightarrow$ `eCB-LTD`:**
  * When high reward expectation ($V_{\text{expect}} > 0.30$) coupled with an active jaw strike (`OUT_BITE`) or vanished food cue fails to yield a meal, `LHB_LATERAL_L/R` fire a phasic negative-RPE burst scaled by **Gene 22 (`LHb Omission Gain`)**.
  * This burst recruits **Gene 23 (`RMTg GABA Brake`)** to rapidly pause `dopamine[d]` below `0.20`, directly unlocking Section 4 `eCB-LTD` to depress the unrewarded active foraging synapses.
* **Reciprocal $\text{VTA} \rightarrow \text{LHb}$ Suppression & Active Avoidance Relief:**
  * Acute reward ingestion (`SATED` / `CCK`) and active avoidance safety relief ($T_{\text{expect}} > 0.30$ with zero pain and active motor agency) inhibit `LHB_LATERAL_L/R` below baseline while **smoothly relaxing $h_T$** so neither physiological reward nor safety disinhibition triggers a delayed post-meal rebound burst or erases post-meal dopamine STDP.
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
  * `headless.py`: ThreadPool training harness utilizing **Thread-Isolated Physics** (every worker thread MUST instantiate its own deep-copied `EnvironmentBlueprint` inside the evaluation loop; sharing a single blueprint across threads lets workers simultaneously overwrite `foods_x`/`foods_y`, causing cross-thread "food teleportation" and corrupted fitness scores — the *Multithreading Mirage*).
  * `headed.py`: Strictly read-only PyGame forensic visualizer. Must pull all limits, colors, arrays, and labels dynamically from `OrganismBlueprint` and `EnvironmentBlueprint`; strictly forbidden from declaring local physics/anatomy constants or mutating `.pkl` evolutionary state.
  * `inspect_dna.py`: Forensic autopsy utility detailing white/grey ratios, gene expressions, illegal motor efferents, and Dale's Principle verification.
* **`/systems/` (Orchestration & Tiered Persistence):**
  * `state_manager.py`: Strictly **Tiered Saves** (`champions/tier_X_state.pkl`, `champions/tier_X_best.npz`, `champions/tier_X_lineage.dot` — no monolithic save files), lossless sparse `(int32 idx, float64 val)` DNA compression inside `tier_X_state.pkl` (eliminating `islands[0]` ancestry duplication and shrinking `~888 MB` dense checkpoints to `~1–15 MB` with bit-exact round-trip and transparent legacy dense `.pkl` loading while keeping `tier_X_best.npz` unchanged), automatic legacy `physio_dna` tail-upgrading, and `<5ms` algebraic Tier 0 seed auditing (`audit_tier0_seed`).
  * **Global vs. Local Time:** `generation` is a strictly monotonic global counter for safe UI plotting and Graphviz node IDs; local lineage viability is tracked via decoupled `lineage_age`.
* **`/history/` (Evolutionary Archives):** Local CSV telemetry logs per curriculum tier (`history_tier_*.csv`). Excluded from Git tracking (`.gitignore`) to maintain repository hygiene while preserving historical training trajectories.

### **6.2 Distributed MMO Framework (Dual-Channel UDP + TCP Port `5555`)**
* **The Server (`server.py`):** Authoritative headless physics, Priority 4 ecological arena, oestrous cycle, spermatheca, and sexual fertilization referee (`MMOServer`). Binds both UDP (`10Hz` single-MTU `< 1,200 B` real-time ticks with 6 internal sub-frames matching 60Hz kinematics) and TCP (`zlib`-compressed sparse `float64` germline handshakes & zygote adoptions) on port `5555`. Caches immutable `client_germline[wid]` (**Weismann Barrier**).
* **The Client (`client.py` & `client_gateway.py`):** Biological host running full `v12` + Priority 4 ecology at 60Hz (`6` sub-frames per tick), reporting clamped `brain_atp_burned` back to the server, syncing realized `v_real`/`omega_real` cerebellar SPE & `PoS_HD`/`MEC_GRID` anchors, and transmitting compact `21`-byte `OP_EGG_LAY` triggers.
* **The Spectator (`spectator.py`):** Lightweight UDP observer rendering Priority 4 thermal zones, rock shadows, safe burrows, food patches/nuts/mimics, carried/free pebbles, oestrous halos, courtship fertilization arcs, and bi-parental `[MxS]` vs clonal `[M]` egg lineage labels.
* **Temporal Integration Accumulator:** To bridge the 60Hz SNN brain and 10Hz network tick (preventing 83% binary spike loss / Kinematic Cancellation), the client runs 6 biological sub-frames per tick, accumulates discrete motor spikes, and divides by 6.0 to transmit smooth analog currents.
* **Latency Immunity:** If a UDP packet is dropped, the client simply skips a physical visual frame while its internal continuous chemistry (ACh decay, digestion, sleep cycles) remains fully intact.
* **Localized Intra-Lifetime Plasticity (Saving the Soul):** When `client.py` shuts down, it restores Dale's Principle signs (`np.abs(weights) * node_signs[:, None]`) and atomically saves somatic weights to `champions/client_<id>_soul.npz` (`--soul-path`, opt-out `--no-save-soul`), strictly refusing to overwrite `champions/tier_*_best.npz` vaults.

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

### **9.2 Oviposition Gating & Egg Incubation (Headless / GUI Parity)**
* Organisms must complete juvenile development (`frames_lived >= int(p_embryo + p_juvenile)`) before reproductive activation.
* **Unified Hybrid Capital–Income Oviposition Gate:** Both `run_amortized_headless_kernel` and `WormEnvironment.step()` track rolling metabolic burn $P_{\text{ema}}$ (`0.995/0.005`) and net foraging flux $F_{\text{net}}$ (`0.9978/0.0022`) and permit oviposition (deducting allometric `egg_cost`, `250f` cooldown) whenever `stomach[0] >= egg_cost` and **either**:
  - *Capital Mode:* `stomach[0] >= 0.70 * max_stomach` and (in Tier 4+) `satiety_leptin[0] >= 0.60`, **or**
  - *Income Mode:* `stomach[0] >= min(0.75 * max_stomach, egg_cost + 560.0 * radius_ratio_r * P_ema)`, `satiety_leptin[0] >= 0.45` (Tier 4+), and positive net energy balance `F_net >= 0.05 * P_ema`.
* Eggs incubate for **250 frames** (`health = 50.0`, avian predation `-2.0 HP/frame`) identically in both headless and GUI execution.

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

## **Part 11: MMO Networking, Oestrous Cycle & In-Situ Sexual Reproduction**
* **Dual-Channel Protocol on Port `5555` (`systems/mmo_protocol.py`):** Single source of truth for opcodes `OP_HANDSHAKE (0)` through `OP_EGG_ACK (11)`. Reliable TCP (`<B I>` framing + `zlib` sparse `float64` genomes, `~203 KB` vs `14.8 MB` raw `v12`) carries `OP_HANDSHAKE`, `OP_ACK`, `OP_REBIRTH`, and `OP_ADOPT_EGG` with zero UDP `EMSGSIZE` overflow. Single-MTU UDP (`< 1,200 B`) carries `OP_TICK`, `OP_EGG_LAY` (`21 B`), `OP_EGG_ACK` (`18 B`), `OP_EGG_HATCH` (`14 B`), and `OP_GLOBAL_STATE`.
* **Network Payload Symmetry & Line-Seed Alignment:** `MAX_MOTORS_PER_CLIENT = 16` (`server.py`) matches `MAX_MOTORS = 16` (`systems/ipc_shm.py`), and `lhb_state` (`7`) / `lc_state` (`14`) match `v12` across `client.py`, `hemisphere_worker.py`, and `midline_hub.py`. All processes propagate `--seed` into `OrganismBlueprint(schema, seed=seed)` so Dale's Principle signs and `distance_buffer` stay 100% aligned.
* **Backward-Compatible SHM Extensions (`systems/ipc_shm.py`):** `sensory_ring` preserves legacy indices `0..211` identically while appending extended Priority 4/5 telemetry at `>= 212` (`SENSORY_BUFFER_STRIDE = 372`), plus `shm_arena` (`32×6`) and `shm_zygote` (`512 KB`) for lockstep multi-core zygote hot-reload across `HEMISPHERE_L`, `HEMISPHERE_R`, and `MIDLINE_HUB`.
* **Infradian Neuroendocrine Oestrous Cycle (`3,600` frames):** Adults cycle through `DIOESTRUS` (`0–50%`), `PRO-OESTRUS` (`50–68%`, eligible to sire), `OESTRUS` (`68–88%`, fertile heat required to ovulate & oviposit), and `METOESTRUS` (`88–100%`, entered immediately post-ovulation). Incorporates **golden-angle phase dispersion**, **hypothalamic amenorrhea** (`0.20×` slowdown in late `PRO-OESTRUS` under starvation/low leptin/trauma), and **Whitten pheromonal synchrony** (`<= 90 px` adult phase coupling).
* **Spermathecal Gamete Storage & Sexual Fertilization (`--sex-mode {facultative,obligate}`):** Close courtship (`<= 32 px` for `>= 3` ticks) stores the partner's germline for `1,800` frames (`30 s`) so fertilized mothers can lay sexually recombined eggs inside safe burrows away from mates. Zygotes execute `crossover_dna(mode="domain_block", polygenic_blend=0.10) -> apply_turrigiano_homeostasis -> mutate_dna` strictly on server-cached immutable germlines (**Weismann Barrier**). `facultative` mode permits clonal fallback *only* when `num_active_clients <= 1` and spermatheca is empty.
* **Exact Actuator Streaming & ATP Conservation:** Clients stream `num_motors` intents plus clamped `brain_atp_burned` (`[0, 50]` per tick) so authoritative server stomach deducts neural, astrocyte, and white-matter ATP alongside `MUSCLE_ATP_COST = 0.35`.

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
* **Strict Genomic Sourcing:** All simulation kernels (`core/physics_engine.py`, `core/physiology_engine.py`, `systems/simulator.py`) and analysis tools (`client.py`, `inspect_dna.py`, `partitions/hemisphere_worker.py`, `partitions/midline_hub.py`) MUST query `physio_dna[18]` and `physio_dna[19]` directly. Hardcoded fallbacks (such as `150.0`, `800.0`, or `min_maturation_age=300.0`) are permanently purged from the codebase.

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
* **NREM-Exclusive Glymphatic Clearance Correction:** In `brain_step` Section 9, noradrenergic infraslow bursts actively accelerate convective waste clearance *exclusively during NREM* (`wash_multiplier = max(0.2, 0.95 - norepinephrine[d] * 0.40)`), eliminating the legacy mathematical suppression inversion, while REM pauses convective clearance (`wash_multiplier = 0.995`) and USWS runs at `0.55×` efficiency (see Parts 4.3 & 22.3).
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

### **14.6 Reciprocal Sleep Flip-Flop, NREM-Exclusive Glymphatics & Satiety Decomposition**
* **Bifurcated Adenosine Receptors (`A1R` vs. `A2AR`):** Disentangles `adenosine_pool` into presynaptic cortical $A_1$ inhibition (native synaptic Hill $n_H = 1.52$ with waking PET receptor upregulation `rem_ach[4]` shifting apparent $EC_{50}$ leftward by up to ~13%) vs. superlinear $8\times$ microdomain $A_{2A}$ excitatory drive to GABAergic/Galaninergic VLPO Type-2 neurons ($K_d = 42.0$).
* **Hysteretic `vlPAG/LPT ↔ SLD` REM Flip-Flop (`rem_ach[0..5]`):** Replaces artificial frame modulo and chattering single-variable switches with mutually inhibitory brainstem `vlPAG/LPT` REM-off and `SLD` REM-on populations with slow adaptation (`rem_ach[2]`) and `[0.45, 0.55]` Schmitt hysteresis:
  - Early-night high homeostatic SWA (`swa_inhib`) suppresses premature REM; as NREM depletes adenosine and the circadian `circ_rem` propensity crests (~05:00), REM bouts progressively expand across Cycles 1–4.
  - Strict `0.0 Hz` Locus Coeruleus `REM-off` quiescence is enforced throughout REM while `acetylcholine` rebounds for dream replay and `DRN 5-HT` + `rem_fat` terminate each bout cleanly back to NREM.
  - **NREM-Exclusive Glymphatic Clearance (Corrected per Peng 2020 & Ungurean 2023):** Exponential adenosine clearance toward the Rusterholz lower asymptote (`LA = 10.7`, $\tau_d = 318.75\text{f}$) and convective CSF waste wash occur exclusively during **NREM** (and at `0.55×` efficiency in unilateral USWS); **REM pauses glymphatic clearance** (`wash = 0.995`) and gently nudges active-domain adenosine (`+0.002`, `GRAB_Ado` REM surge).
* **Emergency Orexin Arousal (Preserving Metabolic Debt):** Terminal hunger (`STOMACH_CRAMP` / sustained starvation), extreme hypothermia (`avg_cold > 0.75`), or acute nociception (`pain > 0.60`) triggers emergency awakening by spiking `iprgc_melanopsin[1] = 1.0` (acute orexin/LC-NE surge lifting $H^+$ above current Process S without artificially wiping `adenosine_pool` or `metabolic_waste`), preventing 1-frame sleep chatter while preserving true sleep debt for subsequent recovery.
* **Multi-Scale Satiety Peptide Kinetics:** Decomposes the unified stomach scalar into fast-acting gastric distension (CCK), circulating caloric reserves (Leptin), and orexigenic hunger pressure (Ghrelin).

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

### **15.3 Full 7-Card 2.5D Brain Topology, Ventral Midline Sub-Board, Dorsal Mezzanine & Slot Buses (`species_org_v12.json`)**
To eliminate severe Euclidean wire length penalties while preserving full vertical visual resolution and eliminating midline/limbic crowding, the architecture uses a **7-card 2.5D topology (`1,360` neurons across `75` astrocyte domains, `632 L / 96 Midline / 632 R`)** — adding the dorsal mezzanine `CARD_PFC_BG` (`1168..1359`, `192` nodes, `18` domains at `Z = +1.0`) above the `v11` 6-card base (`species_org_v12.json` retains exact `CARD_COG_DG` `node_coords_3d` with `card_size: [16, 7]`):
* **Compacted $16 \times 16$ Pure Bilateral Subcortical Motherboard (`768..1023`, 256 nodes, $Z = 0.0$):** 100% bilaterally split across `X = 7.5` (`8-West HEMISPHERE_L C0..C7`: 128 nodes | `8-East HEMISPHERE_R C8..C15`: 128 nodes) with 14 spacious rectangular domains (`THERMAL_L/R` 8 ea, `AMYGDALA_L/R` 12 ea, `OLFACTORY_L/R` 16 ea, `HABENULA_L/R` 12 ea, `GEN3_L/R` 48 ea, `SPINAL_REFLEX_L/R` 16 ea, `OUT_L/R` 16 ea) and $r_{max} = 3.2$.
* **Ventral Sub-Motherboard Midline Hub (`CARD_MIDLINE`, Nodes `1088..1167`, 80 nodes, $Z = -1.0$):** Horizontal $5 \times 16$ plate seated directly beneath `X ∈ {5.5, 6.5, 7.5, 8.5, 9.5}, Y = 0..15` with direct vertical through-board vias (`edge: "VENTRAL"`, exact centerline `X = 7.5` guaranteeing mathematically equidistant L/R paths). Houses all 7 unpaired subcortical midline domains: `HYPOTHALAMUS` (10), `NEUROENDOCRINE` (10), `IPN_HUB` (10), `SOMA1` (25 OPNs), `PULSE` (10 incl. colocated `CPG_PACEMAKER`), `SPINAL_REFLEX_M` (5), and `OUT_M` (10 incl. `OUT_BITE`).
* **Four Vertical Dorsal PCI Daughterboards:**
  - **`CARD_VIS_L` (West Edge, Nodes `0..255`):** 4-layer `8×8×4` parallel laminar sandwich (`RETINA_L` at $X=-3$, `SAC_L` at $X=-2$, `VISUAL_CORTEX_L` at $X=-1$, projection-class `SSC_L` at $X=0$; $Y=4..11, Z=1..8$).
  - **`CARD_VIS_R` (East Edge, Nodes `256..511`):** Bilateral mirror `8×8×4` laminar sandwich (`SSC_R` at $X=15$, `VISUAL_CORTEX_R` at $X=16$, `SAC_R` at $X=17$, `RETINA_R` at $X=18$).
  - **`CARD_COG_DG` (North Edge, Nodes `512..767`):** Bilateral 3-layer hippocampal laminar sandwich split down the midline fissure (`L: X=0..7 | R: X=8..15`): `CORE1_L/R` ($Y=0$), `CORE3_L/R` ($Y=-1$, VHC/DHC commissure), `CORE2_L/R` ($Y=-2$).
  - **`CARD_CB` (South Edge, Nodes `1024..1087`):** $16 \times 4$ Cerebellar Predictive Forward-Model card split into lateral hemispheres (`X=0..5`, `X=10..15`) and unpaired midline vermis (`X=6..9`) across `Z=1..4`.
* **16-Pin Edge Buses, Ventral Through-Board Vias & `|z|` Metric:** Dorsal edge cards route through West, East, North, and South 16-pin edge buses (air-gapped from one another); `CARD_MIDLINE` connects via direct vertical vias (`d_cross = |z_i| + d_mb + |z_j|`), plus the Rule 1 virtual commissural detour (`+4.0` general L↔R, `+1.0` splenial seam).
* **Syncytium Matrix 3D Bridge:** In `models/organism.py:_build_syncytium_matrix`, gap junction adjacency connects ipsilateral `V1 ↔ SSC ↔ GEN3`, `V1 ↔ OLF`, `PULSE ↔ OUT_M`, vertical `MOTHERBOARD ↔ CARD_MIDLINE` and `MOTHERBOARD ↔ CARD_PFC_BG` vias, isolates `CORE1/2_L` from `CORE1/2_R`, and bridges hemispheres across discrete plastic fibrous astrocyte callosal conduits (`V1`, `OLF`, `CORE3`, `CA3`, `AMYGDALA`, `MPFC`), leaving zero isolated domains across all 75 domains.

### **15.4 2.5D Isometric 3D Visualizer & Ghost Slots (`runners/headed.py`)**
* **Native Pygame Isometric Projection:** Implements a high-performance 3D-on-2D isometric projection (`draw_network_isometric`) in `runners/headed.py` without external OpenGL or C dependencies:
  - Projected Coordinates: $u = u_{\text{center}} + (rx - ry) \cdot \cos(30^\circ) \cdot \text{scale}_{xy}$, $v = v_{\text{base}} + (rx + ry) \cdot \sin(30^\circ) \cdot \text{scale}_{xy} - z \cdot \text{scale}_z$.
  - Depth-Sorted Rendering: Primitives and nodes sort back-to-front by `depth = (rx + ry) + 0.005 * z`.
* **Individual Daughterboard Toggling & Ghost Slots:**
  - Key-press toggles: `[1]` (`CARD_VIS_L`), `[2]` (`CARD_VIS_R`), `[3]` (`CARD_COG_DG`), `[4]` (`CARD_CB`), `[5]` (`CARD_MIDLINE`), `[M]` (Motherboard X-Ray transparency), and `[0]` (Collapse all daughterboards / Motherboard Zoom).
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

### **16.1 Olfactory Divisive Normalization, Domain-Local Lateral Inhibition & Dithered Rate Coding**
* **The Saturation Trap:** In multi-emitter environments (e.g. dense 25-food Tier 0 clusters), fixed arctan multipliers ($\arctan(\text{smell} \times 10)$) push raw chemical totals into the flat plateau of the arctan curve ($d/dx \approx 0.0015$), crushing real 4%–10% physical nostril scent differences down to <0.09% and blinding the organism to directional food gradients.
* **Biophysical Solution (Weber-Fechner Law & Hill Receptor Kinetics):**
  - **Multi-Source Field Sampling:** Chemical concentration $C_s$ sums inverse-distance falloff (`smell_falloff = 50.0` paired with `head_radius = 12.0 px` stereoscopic inter-nostril baseline) across all active food sources: $C_s = \sum_{f} \frac{1}{1.0 + (\text{dist}_{s, f} / \text{falloff})}$.
  - **Local Background Pooling:** Scent signals are pooled across nostrils to compute local ambient chemical background: $I_{\text{ambient}} = \frac{1}{N_{\text{nostrils}}} \sum_s C_s$.
  - **Hill Receptor Kinetics:** Ambient drive is compressed via saturable receptor-ligand binding kinetics: $V_{\text{ambient}} = \frac{I_{\text{ambient}}}{I_{\text{ambient}} + K_d}$ with dissociation constant $K_d = 0.30$.
  - **Periglomerular Lateral Contrast Shunting:** Relative stereoscopic contrast $\Delta C_s = \frac{C_s - I_{\text{ambient}}}{I_{\text{ambient}} + 0.001}$ is amplified by 1.5x lateral inhibition:
    $$\text{inputs}[\text{node}_s] = \text{clamp}\left(V_{\text{ambient}} \cdot (1.0 + 1.5 \cdot \Delta C_s), 0.0, 1.0\right)$$
* **Domain-Local Lateral Inhibition (`core/physiology_engine.py`):** Global inhibitory subtraction across all 1,088 neurons was replaced with anatomically localized `domain_inhibition[d]` computed per astrocyte domain, preventing high-activity visual or cerebellar domains from silencing delicate olfactory or premotor signals in distant domains.
* **Dithered Sensory Rate Coding:** Sub-threshold continuous sensory currents (e.g., weak distant food scents `0.15–0.39` below hard `V_thresh`) undergo deterministic stochastic/dithered rate-coding conversion into proportional spike trains rather than being clipped to flat `0.0`, enabling long-range chemotactic tracking without altering `smell_falloff`.

### **16.2 Strict Final Common Pathway (Motor Isolation) & Refractory Dynamics**
* **The "Rocketship" Degenerate Optima:** When motor actuator neurons form mutual excitatory connections (`OUT_L` $\leftrightarrow$ `OUT_R`) or ascending feedback loops, a single sensory spike can ignite a bistable epileptic latch where both motors permanently fire at 100% (`motor_l=2.0, motor_r=2.0`), launching the organism into an unguided straight-line dash.
* **Dual Biological Resolution:**
  1. **Strict Efferent Prohibition (Sherrington's Law):** Motor neurons represent the *Final Common Pathway* and project exclusively to muscles. In `_generate_blood_brain_barrier()`, **all** outgoing synapses from motor nodes to any target neuron are permanently zeroed:
     $$\text{mask}[\text{motor\_nodes}, :] = 0.0$$
  2. **Biophysical Refractory Period & Fatigue:** Motor neurons respect biological refractory lockout (`refractory_timers[i] = 1.0`), accumulate spike-rate adaptation (`neuron_fatigue += 0.05`), and burn local ATP (`adenosine_pool[d] += 0.05`). Sustained firing raises firing thresholds from $0.40 \to 0.80$, terminating runaway motor storms.
* **DNA Forensics Audit:** `inspect_dna.py` includes Check 3 to continuously monitor and report any illegal outgoing motor synapses in saved `.npz` champion files.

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
* **Bilateral Hemisphere & Midline Vermis Partitioning (`species_org_v11.json`):** Each laminar elevation ($Z=1..4$) is split across Left Lateral Cerebellar Hemisphere (`C0..C5`, `HEMISPHERE_L`, 24 nodes), Unpaired Midline Vermis (`C6..C9`, `MIDLINE_HUB`, 16 nodes), and Right Lateral Cerebellar Hemisphere (`C10..C15`, `HEMISPHERE_R`, 24 nodes):
  * `Z=1` (`CB_NUCLEI_L` `1024..1029`, `CB_VERMIS_NUCLEI` `1030..1033`, `CB_NUCLEI_R` `1034..1039`): Deep Cerebellar & Vestibular Nuclei comparators (`DCN_VESTIBULAR_COMPARATOR`, Profile 12, $+1.0$) plus interoceptive transducers (`IO_CLIMBING_L` #1029, `VESTIB_PROPRIO_L` #1030, `VESTIB_PROPRIO_R` #1033, `IO_CLIMBING_R` #1034).
  * `Z=2` (`CB_GRANULAR_L` `1040..1045`, `CB_VERMIS_GRANULAR` `1046..1049`, `CB_GRANULAR_R` `1050..1055`): Granular Unipolar Brush Cell temporal basis (`UBC_GRANULE_BASIS`, Profile 10, $+1.0$) with high $nNOS$ ($1.4\times$).
  * `Z=3` (`CB_PURKINJE_PLCB4_L` `1056..1061`, `CB_VERMIS_PLCB4` `1062..1065`, `CB_PURKINJE_PLCB4_R` `1066..1071`): $PLC\beta4^+$ Purkinje projection neurons (`PURKINJE_DUAL_SPIKE`, Profile 11, $-1.0$) with high heterosynaptic LTD sensitivity.
  * `Z=4` (`CB_PURKINJE_ALDOC_L` `1072..1077`, `CB_VERMIS_ALDOC` `1078..1081`, `CB_PURKINJE_ALDOC_R` `1082..1087`): $Aldoc^+$ / Zebrin II+ Purkinje projection neurons (Profile 11, $-1.0$) with elevated perisynaptic $EAAT4$ glutamate clearance and LTD resistance.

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

---

## **Part 19: Superior Colliculus Partitioning, Mossy Fiber Detonators, Oxytocin & LC–Cx43 Integration**

### **19.1 Superior Colliculus Mediolateral Partition, `Tac1+` Analgesia & Inverse Effectiveness**
* **Mediolateral Functional Split (`mSC` vs. `lSC`):** Superficial (`SSC_L/R`) and premotor (`GEN3_L/R`) tectal arrays split into medial/upper-field **`mSC`** (predator looming defense elevating NE) and lateral/lower-field **`lSC`** (`Pitx2+` prey-capture orienting recruiting dopaminergic reward circuits).
* **`Tac1+` Zona Incerta Analgesia Gate:** During active jaw engagement (`OUT_BITE`), `Tac1+` inhibitory projections transiently attenuate somatic nociceptive pain ingress, preventing minor whisker/contact abrasions from aborting prey capture mid-bite.
* **Multisensory Integration (Law of Inverse Effectiveness):** Deep tectal premotor nodes (`GEN3_L/R`) super-additively amplify weak concordant multisensory inputs (e.g., faint visual + olfactory cues) while sub-additively compressing already-saturating stimuli.

### **19.2 Dentate Gyrus Mossy Fiber Detonators & Vesicular Zinc Allosteric Brake**
* **Vesicular Zinc ($\text{Zn}^{2+}$ / `ZnT1`) Mature `GluN2A` Brake:** High-frequency mossy fiber bursts from mature `DG_GRANULE_CELL` nodes co-release vesicular zinc, allosterically braking mature `GluN2A` NMDAR currents by up to $\sim 64\%$ (`1 / (1 + |sig| * zn * 1.8 * dom_nr2a)`) to guard against excitotoxicity while leaving low-frequency basal signaling and immature `GluN2B`-dominant `abGCs` completely uninhibited.
* **Target-Specific Mossy Fiber Plasticity:** Mossy fiber terminals diverge by postsynaptic phenotype: excitatory pyramidal/mossy targets (`node_signs > 0`, CI-AMPAR) undergo presynaptic cAMP/PKA Long-Term Potentiation (LTP), whereas inhibitory interneuron targets (`node_signs < 0`, CP-AMPAR) undergo presynaptic $\text{mGluR7}$ Long-Term Depression (LTD), creating conditional feedforward disinhibition during salient bursts.

### **19.3 Oxytocinergic Neuroendocrine Transduction (`OXYTOCIN_PVN`) & Tier 6 Prosocial Ecology**
* **Epigenetically Silenced, Un-Latched Proximal Triggering & Balanced Cleavage:** Conspecific olfactory cues (`SMELL_BOTS_L/R`, strictly gated by `allowed_node_mask` with cubic Hill proximal cooperativity so distant `400 px` Weber-Fechner background bots do not saturate `PVN`), gentle non-noxious tactile contacts (including bot whiskers `dist < 9.0 px`), and mild satiety drive transient un-latched `OXYTOCIN_PVN` (#1105 on `v11`) release (`inputs[idx_oxytocin_pvn]` cleared every tick alongside `BLA/CeA/IO/VESTIB/OUT_BITE`). Enzymatic clearance (`14%/tick` parent oxytocin, `8%/tick` $\text{MIF}-1$ `oxt_metabolite` at `0.35 * oxt_decay`) keeps live steady-state social tone calming without chemically lobotomizing `BLA` threat detection or pegging $\text{MIF}-1$ dopamine plasticity at `4.6x`.
* **Anandamide, Fear Buffering & Prosocial Ecological Niche:** Concurrent oxytocin and dopamine recruit mesolimbic anandamide to reinforce social approach while gently buffering amygdalar fear during prosocial schooling. In Tier 6 (`PHASE 6: FRIENDS`), conspecific NPCs provide authentic vertebrate ecological benefits: fair local foraging (`165 px` detection, `550–950f` postprandial rest), gentle tactile contact (`0.85` non-noxious), nocturnal thermoregulatory social huddling (`< 20°C`, `<= 60 px`), and Hamilton selfish-herd predator-confusion dilution (`<= 85 px` shrinking bird detection radius for moving groups), paired with `eff_forage_rad = 720 px` for `spawn_radius = None`.

### **19.4 Locus Coeruleus Utility Arbiter, Dual Clearance & Biphasic `Cx43` Phosphoregulation**
* **Persistent `lc_state[0..9]` & Tectal Threat Relay:** Replaces raw pain overwrites with a facilitating midbrain relay ($d\text{mSC} \to d\text{PAG} \to \text{PGi} \to \text{LC}$, $20.3\%$ basal failure overcome by short-term facilitation) and Aston–Jones/Cohen `OFC/ACC` utility arbitration (`Gene 30: LC Phasic Utility Gain`), autoregulated by non-desensitizing somatodendritic $\alpha_{2\text{A}}\text{-AR} \to \text{GIRK}$ pauses (`Gene 31`) and strict $0.0\text{ Hz}$ REM-off quiescence.
* **Biphasic NET / OCT3 Clearance & Mitochondrial `DOPEGAL`:** Norepinephrine clears via high-affinity neuronal `NET` ($K_{m1} = 0.219$) vesicular recycling and stress-glucocorticoid ($I_{\text{CORT}}$)-inhibited astrocytic `OCT3` ($K_{m2} = 2.52$, `Gene 32`) before `MAO-A` oxidation to `dopegal[d]` (oxidative damage above $6.0\ \mu\text{M}$, washed back to basal $1.4\ \mu\text{M}$ during NREM glymphatic flushing).
* **Biphasic Connexin 43 (`cx43_state[d, 0..3]`) Phospho-Switch:** Healthy acute NE bursts phosphorylate `Cx43` at `Ser365` via PKA/Ezrin (`Gene 33: Cx43 Ser365 Shield`), keeping gap junctions open for $\text{Kir4.1}$ $\text{K}^+$ spatial buffering and $\text{ANLS}$ lactate shuttling. Only sustained metabolic trauma, hypoxia, or $\alpha_1\text{-AR}/\text{PKC}$ overload dephosphorylates `Ser365`, unmasking `Ser368`/`Tyr247` Fire Door plaque closure and leaky unopposed hemichannels.

---

## **Part 20: Neurobiology of the Hemispheric Split, Blueprint `v11` (Option A) & Bilateral POSIX SHM Microservices**

Derived from the six biophysical bottleneck rules of vertebrate brain lateralization, **Blueprint `v11` (Option A)** ([species_org_v11.json](file:///home/jason/projects/alife/species_org_v11.json)) is the canonical engine default (`N = 1,168` neurons, 47 astrocyte domains, 6 physical 2.5D cards):

### **20.1 Blueprint `v11` Bilateral Architecture, Ventral `CARD_MIDLINE` & Exact `536 / 536 / 96` Split**
* **Exact Domain-Based Microservice Partitions:**
  * **`HEMISPHERE_L` (Core 1 — 18 domains, 536 neurons):** `CARD_VIS_L` (`RETINA_L`, `SAC_L`, `VISUAL_CORTEX_L`, `SSC_L`: 256); `CARD_COG_DG` Left (`CORE1_L`, `CORE2_L`, `CORE3_L`: 128); pure West Motherboard `C0..C7` (`THERMAL_L` 8, `AMYGDALA_L` 12, `OLFACTORY_L` 16, `HABENULA_L` 12, `GEN3_L` 48, `SPINAL_REFLEX_L` 16, `OUT_L` 16: 128); `CARD_CB` Left (`CB_*_L`: 24).
  * **`HEMISPHERE_R` (Core 2 — 18 domains, 536 neurons):** Exact bilateral mirror across all 18 paired domains (`bilateral_mirror: true`, 100% deterministic mirror parity of `neuron_type`, `node_signs`, and `node_biophysics_type`).
  * **`MIDLINE_HUB` (Core 3 — 11 domains, 96 neurons):** Unpaired ventral sub-motherboard **`CARD_MIDLINE`** (`1088..1167`, 80 nodes at $Z = -1.0$, $X \in \{5.5, 6.5, 7.5, 8.5, 9.5\}$, $Y = 0..15$: `HYPOTHALAMUS` 10, `NEUROENDOCRINE` 10, `IPN_HUB` 10, `SOMA1` 25 OPNs, `PULSE` 10 incl. colocated `CPG_PACEMAKER`, `SPINAL_REFLEX_M` 5, `OUT_M` 10 incl. `OUT_BITE`) plus `CARD_CB` midline vermis (`CB_VERMIS_*`: 16).
* **Dual `8×8×4` 3D Parallel Laminar Visual Sandwiches:** `CARD_VIS_L` (`X = -3..0`) and `CARD_VIS_R` (`X = 15..18`) stack `RETINA`, `SAC`, `VISUAL_CORTEX`, and projection-class `SSC` as four parallel `8×8` vertical planes (`Y = 4..11, Z = 1..8`), preserving full vertical visual resolution while keeping intra-column laminar paths well within `r_max`.
* **Spacious Paired Limbic/Epithalamic Hubs & Equidistant Ventral Midline:** Moving unpaired midline domains onto `CARD_MIDLINE` (`Z = -1.0`) makes the Motherboard a pure `8L / 8R` bilateral sheet with 12-node `AMYGDALA_L/R` (`BLA_L #789`, `CeA_L #790` | `CeA_R #793`, `BLA_R #794`, 10 hidden each) and 12-node VGLUT2+ `HABENULA_L/R` (`LHbL_L #837`, `LHbM_L #838` | `LHbM_R #841`, `LHbL_R #842`, 10 hidden each). Centering `IPN_MIDLINE` (#1110), `HUNGER` (#1090), `SATED` (#1095), `SCN_CLOCK` (#1100), `OXYTOCIN_PVN` (#1105), `CPG_PACEMAKER` (#1145), and `OUT_BITE` (#1160) on `X = 7.5` guarantees exact Left/Right distance equality (e.g., `dist(LHB_MEDIAL_L/R -> IPN_MIDLINE) = 2.500` on both sides) while isolating hypothalamic SON-like PAP retraction strictly inside `HYPOTHALAMUS`.

### **20.2 The Six Hemispheric Split Biophysical Rules**
1. **Allometric Wiring Detour (`_build_distance_buffer`):** Cross-hemisphere white-matter axons incur a virtual corpus callosum detour penalty (`+4.0` general L↔R commissure; `+1.0` myelinated splenial vertical-meridian visual seam), enforcing Ringo's local-clustering allometry against cheap cross-midline sprawl.
2. **Deterministic Callosal Conduction Delay (`tau_callosum` Ring Buffer):** `brain_step` maintains a zero-allocation `(4, N)` `signal_history` ring buffer with **`tau_callosum = 2`** (3 frames ≈ 50 ms total for general cross-midline WM) and **`tau_callosum_fast = 1`** (2 frames ≈ 33 ms total for myelinated splenial seam & premotor `GEN3_L <-> GEN3_R` IHI), while intra-hemispheric and midline-hub pathways transmit at `delay = 0` (1 frame).
3. **Vertebrate SC Ecological Crossing Rule (Rule 14a):** Matched to differential-drive kinematics (`rotation = (motor_l - motor_r) * 0.1`): dorsal `mSC` predator defense stays **uncrossed** (`mSC_L -> mSC_pm_L -> OUT_L`, no `OUT_BITE`) to pivot immediately away from lateral threat, while ventral `lSC` prey capture **crosses** via the predorsal bundle (`lSC_L -> lSC_pm_R -> OUT_R + OUT_BITE`) to orient toward and strike prey.
4. **Splenial Vertical-Meridian Seam & `Robo3.2` Olfactory Ratchet (Rules 14b–14c):** Medial columns of `VISUAL_CORTEX_L` (`px=7`) and `VISUAL_CORTEX_R` (`px=0`) are deterministically myelinated (`White Matter`) to stitch stereo vision exclusively across the narrow vertical meridian (`px ∈ {6,7} ↔ {0,1}`, `|dpy| <= 1`). In olfaction, the `Robo3.2` crossing ratchet severs `OLF_L_exc <-> OLF_R_exc` excitatory cross-talk while retaining anterior-commissure inhibitory contrast. In the hippocampus, the midline fissure isolates `CORE1/2_L` from `CORE1/2_R`, routing bilateral memory exchange strictly through myelinated `CORE3_L <-> CORE3_R` (VHC/DHC).
5. **Slow Metabotropic `GABA-B` Transcallosal Interhemispheric Inhibition (IHI):** Contralateral `CC-Parv` GABAergic spikes and contralateral `GEN3` premotor bursts recruit a slow `gaba_b_clamp[N]` (`decay × 0.85`), attenuating postsynaptic apical drive and dendritic `calcium` to suppress bilateral mirror-movement interference without wiping vesicular memory traces.
6. **Plastic Parallel Astrocytic Syncytium, Fibrous Callosal Bridges & USWS:** Ipsilateral `V1 ↔ SSC ↔ GEN3` and `V1 ↔ OLF` glial syncytia are coupled (fixing visual domain isolation while keeping retinal Müller glia insulated), `CORE1/2` are separated across the fissure, and 4 discrete transcallosal fibrous astrocyte bridges (`V1`, `OLF`, `CORE3`, `AMYGDALA`, initial weight `0.60` vs. local `1.0`) undergo continuous activity-dependent conductance plasticity (`syncytium_weights`, `domain_activity`) and fire-door attenuation during asymmetric Unihemispheric Slow-Wave Sleep (USWS).

### **20.3 Bilateral 3-Worker POSIX SHM Microservice Parity (`systems/ipc_shm.py`)**
To maintain 100% deterministic tick-for-tick parity between single-process headless evolution (`runners/headless.py`) and multi-core MMO deployment (`client_gateway.py`), `OrganismSharedMemory` allocates zero-copy lock-free ring buffers (`RING_BUFFER_DEPTH = 16`, `MAX_HEMI_NODES = 1280`): `callosum_l2r_ring`, `callosum_r2l_ring`, `midline_signals_ring`, `hemi_meta_ring`, and `syncytium_meta_ring`.
* **[partitions/hemisphere_worker.py](file:///home/jason/projects/alife/partitions/hemisphere_worker.py) (`--side L|R`):** Executes ipsilateral `8×8` retinotopic raycasting, `50.0 px` olfaction, ipsilateral pain→amygdala, hydrates contralateral callosal spikes from `(tick - tau_callosum) % 16` and `(tick - tau_fast) % 16` into `signal_history`, ingests midline relay spikes, steps `brain_step`, and publishes local hemisphere signals & metabolites.
* **[partitions/midline_hub.py](file:///home/jason/projects/alife/partitions/midline_hub.py):** Owns unpaired midline domains (`CARD_MIDLINE`: `HYPOTHALAMUS`, `NEUROENDOCRINE`, `IPN_HUB`, `SOMA1`, `PULSE`, `SPINAL_REFLEX_M`, `OUT_M`, plus `CB_VERMIS_*`), runs the plastic fibrous `syncytium_step` every 6 ticks across SHM, arbitrates global bilateral sleep/REM alongside hemispheric USWS flags, and synthesizes final `egress_ring` motor commands with `tau = 0` emergency spinal withdrawal.





---

## **Part 21: Spinal Ventral-Horn Motor Inhibition, Renshaw Loops & Homeostatic iSTDP (Genes 34–35)**

Grounded in comparative vertebrate motor neuroscience (`Alife` NotebookLM Deep Research reports `72715b00`, `8b951cef`, `c5da7fa0`, `d1ef8496`), Blueprint `v11` (`"spinal_inhibition_architecture": true`) replaces cortical-ratio motor assumptions with authentic ventral-horn stoichiometry, ipsilateral Renshaw negative feedback, mammalian spinal endocannabinoid signaling, and Vogels/Froemke symmetric homeostatic inhibitory plasticity (introducing Genes 34–35, later extended to the **38-Gene Unified Genome** in Part 22):

### **21.1 Ventral-Horn Perisomatic Stoichiometry, Lamina VIII CINs & Reticulospinal Braking**
* **Inverted Ventral-Horn E:I Ratio (`models/organism.py`, `core/curriculum.py`):** Because descending monoamines activate dendritic `CaV1.3` persistent inward currents (PICs) on $\alpha$-motoneurons, intact lumbar $\alpha$-MN somata carry 73.5%–90.5% inhibitory F-type boutons rather than neocortical `~20%–30%` ratios. In `OUT_L` and `OUT_R`, `7/10` (`70%`) of local hidden interneurons within `r_max = 3.2` of `OUT_L_1/2` and `OUT_R_1/2` are inhibitory (including all 4 immediate perisomatic-ring cells at `d <= 1.5`, 100% mirrored L↔R), while `OUT_M` carries `5/9` (`55.6%`) local inhibitory cells around `OUT_BITE`. Stratified functional-class unlock ordering guarantees ≥2 local motor inhibitors (including ≥1 Renshaw cell) per side in Tier 0 on 100% of seeds, paired with an upgraded physiological `audit_tier0_seed` target band (`[0.18, 0.65]`, optimal `0.38`).
* **Spinal Commissural Interneurons (`SPINAL_REFLEX_L/R`, Rule 14d):** Medial Lamina VIII cells (`x > 4.0` L, mirrored R) are myelinated commissural projection neurons (`neuron_type = 1`, `tau_callosum_fast = 1`) with **`4/6 = 66.7%` inhibitory (`V0d`/`dI6`)** and **`2/6 = 33.3%` excitatory (`V0v`/`V3`)** polarity (matching the 63%–65% vertebrate anatomical census and yielding ~80%–85% net functional contralateral motor inhibition), while direct excitatory cross-midline `OUT_L_exc <-> OUT_R_exc` ping-pong is blocked.
* **Descending Medullary Reticulospinal Inhibition (`GEN3_L/R` & `PULSE`):** `~25%` of white-matter projection axons in `GEN3_L/R` and `PULSE` carry inhibitory polarity (`node_signs = -1.0`), matching the `25 ± 2%` lumbar-projecting VMM census (`GiA`/`LPGi` tone-preserving CPG arrest & unilateral yaw braking vs. `GiV` direct $\alpha$-MN REM atonia shunting).

### **21.2 Ipsilateral Renshaw Recurrent Interneurons (`PROFILE_MAP["RENSHAW_INTERNEURON"] = 13`)**
* **Strict Locomotor Scope & Safety (Rule 14d):** Two perisomatic ring cells per side (`OUT_L`: `993, 1009`; `OUT_R`: `1006, 1022`) express `RENSHAW_INTERNEURON` (`b_type == 13`). Motor axon collaterals open strictly ipsilaterally (`OUT_L_1/2 -> Renshaw_L`, `OUT_R_1/2 -> Renshaw_R`) while keeping `motor -> motor`, `motor -> excitatory`, and **`OUT_BITE -> *` strictly `0.0`** (zero Rocketship Latch; fine jaw effectors omit Renshaw feedback to prevent 30 Hz loop resonance). Renshaw axons project strictly ipsilaterally (`OUT` + ipsilateral `SPINAL_REFLEX` `IaIN`s + mutual `RC <-> RC`) and receive **zero direct monosynaptic `GEN3` reticulospinal synapses**.
* **Asymmetric Kinetics & Opposing `5-HT` / `LC-NE` / `REM` Switch (`core/physiology_engine.py`, Gene 35):** `MN -> RC` collaterals exhibit high-`Pr` (`~0.62`) short-term depression (`>50%` STD) with slow `3a:2b nAChR`/`NMDAR` calcium spillover (`decay + 0.06`), whereas `RC -> targets` undergo low-`Pr` (`U0 = 0.25`) Ca²⁺-driven facilitation (`~2×`) scaled by **Gene 35 (`Renshaw Feedback Gain`, `[0.30, 2.50]`, start `1.00`)**. Serotonin (`5-HT2A`) **enhances** Renshaw stabilization (`+55%`) during graded turning/foraging, Noradrenaline (`LC/NE`) **suppresses** Renshaw braking (`-60%`) to unleash peak fight-or-flight escape thrust, and REM sleep suppresses `85%` of Renshaw excitability.

### **21.3 Mammalian Ventral-Horn `2-AG` Calibration & Divisive Perisomatic Shunting**
* **Region-Calibrated Spinal `CB1R` DSI & Astroglial `A1R` DSE (Option A — Pure Mammalian Ventral Horn):** Because ventral-horn `CB1R` density is `5.3×–6.8×` lower than hippocampal CA1/DG and presynaptic MAGL is sparse, spinal/motor domains (`motor_domain_mask | spinal_domain_mask`) cap presynaptic inhibitory DSI at **`30%`** (retaining `85%` CCK+ DSI in hippocampus/cortex), clear `2-AG` at `0.40 * p_magl_decay`, apply mild high-rate `α1 GlyR` desensitization (`<= 20%`), and route motor excitatory DSE (`<= 35%`) via **ventral astroglial `CB1R -> domain_ip3 -> presynaptic A1R`** (Carlsen et al. 2021) without inflating global VLPO sleep adenosine.
* **Conductance-Based Divisive Shunting & Spinal `5-HT2A -> KCC2 Ser940`:** Somatic F-type inhibition on `is_motor` acts via divisive conductance shunting plus hyperpolarization (`(exc - 0.45 * inh_eff) / (1 + 0.65 * inh_eff + 0.65 * o_5ht1a + g_rem)`), with spinal `5-HT2A` reinforcing `KCC2` inhibitory driving force (`+35%`, Cl⁻-load floor `>= 0.70`) and `g_rem = 0.80` reproducing `-44.4% R_in` `GiV` atonia shunting.

### **21.4 Symmetric Homeostatic iSTDP (Vogels / D'amour–Froemke) & Divergent Inhibitory Neuromodulation**
* **Dedicated Inhibitory Plasticity Branch (`node_signs[i] < 0`, Gene 34):** Replaces excitatory BCM/STDP and dopamine-amplified silent-post erasure on inhibitory synapses with self-limiting homeostatic iSTDP governed by **Gene 34 (`iSTDP Target Rate rho_0`, `[0.12, 0.45]`, start `0.25` on motors, `0.72 * rho_0 = 0.18` on central neurons)**. Coincident pre–post firing above `rho_0` drives postsynaptic `Ca²⁺`-gated self-limiting **iLTP**, while active pre with `y_post < rho_0` applies a gentle **unconditional (non-DA)** Vogels depression offset (`-alpha`), making permanent motor silencing mathematically unstable.
* **Divergent Inhibitory Neuromodulation:** Low tonic DA (`D1`, `<= 0.35`) consolidates perisomatic iLTP whereas high phasic DA (`> 0.50`) + `2-AG` recruits presynaptic `D2/CB1R` **`eCB-iLTD`** disinhibition during learning windows; retrograde **`NO` (`sGC-cGMP-PKG`)** drives heterosynaptic `LTP_GABA`/glycinergic balance capped by short-range `S`-nitrosylation saturation (`|w| <= 1.40`); and spinal/motor inhibition is shielded from excitatory `5-HT1A`/REBUS erasure.

---

## **Part 22: Research-Grounded Circadian Rhythm, Borbély–Daan Two-Process Sleep & 38-Gene Unified Genome**

Grounded in three comparative sleep-neurobiology Deep Research syntheses in the `Alife` NotebookLM repository (`5bfeca09` *Diurnal Two-Process Sleep Kinetics*, `002a9883` *Circadian Photoreception and Sleep Ontogeny*, `b8fba634` *Gating Unihemispheric Versus Bilateral Sleep*), the engine harmonizes solar timescale, active-domain adenosine homeostasis, circadian Process C gating, brainstem REM architecture, USWS arbitration, and `headed.py` live telemetry across a **`3,000`-frame solar day (`125.0 frames/hour`)** and **38-Gene Unified Genome**:

### **22.1 `3,000`-Frame Solar Cycle & Intensive Active-Domain Homeostasis (Genes 36–37)**
* **Diurnal Timescale (`models/environment.py`):** Extending `cycle_speed = 2π / 3000.0` (`125.0 f/h`) aligns the first post-juvenile nocturnal sleep bout cleanly past evolutionary culling windows while providing enough resolution for 4–5 authentic ~90-minute ultradian NREM–REM cycles per night.
* **Curriculum-Invariant Adenosine & Syncytial Isolation (`core/physiology_engine.py`, `systems/simulator.py`, `partitions/`):** Spike-evoked adenosine influx is normalized by active domain cell count (`1 / dom_active_n[d]`) and **Gene 36 (`Homeostatic Buildup tau_i`, `[1500..3300f]`, default `2275.0f` = 18.2h)**, while locked curriculum domains are skipped in both `brain_step` basal accumulation and `syncytium_step` gap-junction diffusion (`domain_active_mask`), ensuring identical Process S kinetics from Tier 0 (10 active domains) through Tier 6 (47 domains).
* **Astrocytic `ENT1–ADK` Haldane Clearance Sink & Late-Wake `iNOS` Switch:** Active waking domains run a Haldane substrate-inhibition clearance sink (`Km=10`, `Ki=45`) scaled by developmental maturation and ATP availability (`f_atp_adk`); past ~15h continuous wakefulness (`rem_ach[5]`), basal-forebrain `iNOS/NO` (`rem_ach[3]`) ignites, dropping ADK clearance to `0.70×` and accelerating evening sleep pressure alongside slow waking `A1R` PET density upregulation (`rem_ach[4]`, `0 → +15.3%`).

### **22.2 Daan 5-Harmonic Process C, Pre-Visual / Trans-Palpebral Photoreception & WMZ-Gated DLMO**
* **Skewed 5-Harmonic Alerting Wave (`Gene 37: Circadian Process C Amplitude`):** $C_{\text{alert}}(\phi)$ peaks at the Evening Wake Maintenance Zone (`+1.004`, ~19:00), troughs at `CBTmin` (`-1.004`, ~03:00), and matures logistically via $M_{\text{circ}}(t)$ anchored to Genes 18–19 (preserving genomic purity with zero hardcoded age constants).
* **SCN WMZ-Gated DLMO & Trans-Palpebral Dawn Bleed (`OD = 2.1`):** Evening WMZ (`c_alert >= 0.42`) holds pineal AANAT off until ~21:05 (preventing premature sunset collapse), after which rising melatonin unclamps bilateral NREM (~22:00). Across `CBTmin`, $H^-$ drops below Rusterholz `LA = 10.7` to consolidate sleep all night until closed-eyelid trans-palpebral dawn bleed (`0.28 * sun_intensity`, `current_light > 0.028`) suppresses melatonin for natural sunrise awakening (~06:30).
* **Biological PRC & Pre-Visual Photoreception:** Tiers 0–2 retain attenuated extra-ocular non-visual opsin input (`0.65 * sun_intensity`), and photic entrainment enforces a midday/dusk dead zone so decaying sunset melanopsin never pulls `circadian_phase` backward.

### **22.3 Hysteretic REM Architecture, Phillips–Kedziora USWS & Active-Domain `headed.py` Telemetry**
* **Hysteretic `vlPAG/LPT ↔ SLD` REM Flip-Flop & NREM-Exclusive Clearance:** Mutually inhibitory brainstem REM-off (`rem_ach[1]`) and REM-on (`rem_ach[0]`) nuclei with `[0.45, 0.55]` Schmitt hysteresis eliminate state chatter, suppress early-night REM under high SWA, and expand late-night REM across the ~05:00 circadian crest while pausing convective glymphatic clearance during REM (`Peng 2020`, `Ungurean 2023`).
* **Phillips–Kedziora Contralateral VLPO Coupling ($\eta$):** Calm safe darkness (`melatonin > 0.65`, low threat/cold/asymmetry) defers to consolidated bilateral NREM+REM; heightened ecological vigilance or strong unilateral load elevates $\eta$ (~`2.4×`), gating facultative USWS with `0.55×` glymphatic clearance and `0.60×` Homer1a SHY downscaling efficiency.
* **Active-Domain Sleep Pressure HUD (`runners/headed.py`):** `_compute_active_sleep_telemetry()` mirrors `brain_step`'s exact active-domain Process S/C math, replacing the old 47-domain diluted `/ 200` denominator (which showed `11–13%` at Tier 0 sleep onset) with truthful `SLEEP: XX% (act/H+)`, Process C phase tags (`DAWN`, `DAY`, `WMZ`, `DUSK`, `NIGHT`, `CBTmin`), `A1R`/`iNOS`/`H-` telemetry, and live `BI-NREM`/`BI-REM`/`USWS:L`/`USWS:R` state pills.

---

## **Part 23: Architectural Decision Log & Design Evolution (Anti-Looping Guardrails)**

> **Purpose:** Consolidated institutional memory from legacy codices (`V8`–`V21`) and `V22` milestones. Before proposing any refactor, optimization, or biological change, check this log to verify we are not reverting to a pattern that was already tried and broke the engine.

| # | Area | Superseded Approach (DO NOT REVERT TO) | Current Standard | Why We Changed It (Failure Mode / Lesson Learned) |
|---|---|---|---|---|
| **1** | **Config & Anatomy Truth** | Monolithic `config.py`; hardcoded integer node indices (`AMYGDALA_BLA = 12`, `idx_fear = 12`) in Python files (`V8`–`V16`). | Decentralized blueprints (`models/organism.py`, `models/environment.py`, `runners/headless.py`) + JSON single source of truth (`species_org_v12.json`) unpacked dynamically. | Hardcoded indices drifted out of sync between simulator, Graphviz, and visualizer whenever brain topology scaled ($64 \to 256 \to 1,024 \to 1,168 \to 1,360$ nodes). |
| **2** | **Sparse C-Arrays & Tombstoning** | 2D Python lists/matrices and dense $N \times N$ synaptic loops checking `if weights[w_idx] != 0.0` (`V15`–`V20`). | Strict 1D `np.float64` buffers + pre-allocated `scipy.sparse` CSR (outgoing: plasticity/pruning/SHY) & CSC (incoming: forward pass) maps; pruned synapses tombstoned (`0.0`) in-place and rebuilt only on neurogenesis. | Dense loops wasted 390,000+ cycles/frame at 256 nodes checking >90% zeros and could not scale to 1,168 nodes; `@njit` cannot resize C-arrays mid-loop. |
| **3** | **Numba Types & Namespace Safety** | Scalar single-player vars (`worm_health = 100.0`), ambiguous `health` / `birds_active` names, implicit float truthiness (`if pain_l:`), and unindexed 1-element array division (`stomach / max_stomach`) (`V16`–`V17.1`). | Universal 1D NumPy array wrapping (`N=1` matches MMO `N=1000`), explicit scalar extraction (`stomach[0] / max_stomach`), strict `worm_healths` vs. `neuron_health` and `spawn_predators` (bool) vs. `birds_active` (array), and explicit `> 0.0` checks. | Passing `neuron_health` into `step_predators` caused the **"T-Rex Stutter"** (worm vanished from birds when Node 0 pruned); sharing `birds_active` let a Python bool overwrite a NumPy block; unindexed array math triggered fatal Numba `TypingError`s. |
| **4** | **Syncytium Decoupling & Glial Barriers** | Running $O(N^2)$ gap-junction diffusion inside the 60Hz `brain_step` fast-loop; diffusing monoamines and `ambient_gaba` through one pan-cerebral syncytium (`V18`–`V20`). | Dual-router decoupling (`brain_step` fast electrical vs. `syncytium_step` batched slow diffusion); monoamines use volume transmission; `diff_gaba = 0` (strictly local); compartmentalized glia (Müller, Hippocampal limitans, Bergmann, Locomotor, 4 plastic fibrous callosal bridges). | Synchronous diffusion bottlenecked CPU; diffusing `ambient_gaba` across gap junctions let limbic/DG surges paralyze spinal motor reflexes; monoamine gap-junction diffusion contradicted neurobiology. |
| **5** | **Evolutionary Filtering & Tier Transitions** | Monolithic `evolution_state.pkl`; single-life scoring ("lucky idiots"), `min()` of 3 lives, or raw 3-life median; hardcoded `lineage_age == 25 / 1500` Adam culls; deleting DNA ("Nuclear Option") on tier advance; seeding `tier_N_best.npz` with inherited Tier $N-1$ scores (`V8`–`V21`). | Tiered `champions/tier_X_*` saves; **5-life trimmed-mean evaluation** (`trim=1`) + **15-life confirmation panel** (middle 13 lives); half-step EMA targets & dynamic patience scaling; `<5ms` algebraic seed auditing (`--screen-seeds` / `audit_tier0_seed`); Stage 2 Motility Audit (`int(p_embryo) + 150`, `<5px`); Branch Severing + Empty-Stack 20% Hurdle Puncture; earned `tier_N_best.npz` initialized at `0` (separate from inherited 75% `local_target_score`); `0.05` prior-tier mutation gate. | Single-life scoring rewarded lucky RNG; `min()` was overly punitive while raw 3-life median gave zero gradient for rare high-value milestones (e.g., oviposition rising 7% → 20% → 40%); inherited ceilings masked real Tier $N$ progress and corrupted Doomsday rollbacks; deleting DNA discarded evolved locomotion. |
| **6** | **Genomic Purity & Tail Auto-Upgrades** | External DNA surgery scripts (`deep_surgery.py`, `surgery.py`) and hardcoded developmental/trait fallbacks (`150.0`, `300.0`, `800.0`, `min_maturation_age=300.0`) (`V8`–`V21`). | 42-Gene Unified Physiology Genome (`physio_dna[0..41]`) read directly by all kernels, visualizers, and telemetry; automatic tail-padding on legacy loads (`_upgrade_physio_tail_if_compatible`). | Hardcoded fallbacks blinded evolution to neoteny/precocity selection pressure and caused silent behavioral mismatches across `headless.py`, `headed.py`, and `client.py`. |
| **7** | **Active Biting, Connectome CPG & Motor Isolation** | Passive bumper-car ingestion for adults; direct sinusoidal motor injection from `CPG_PACEMAKER`; mutual `OUT_L <-> OUT_R` excitatory links; ingesting food before tactile whisker physics (`V16`–`V21`). | Stage 1 passive yolk only; Stage 2+ mandatory active `OUT_BITE > 0.08` within $\pm 60^\circ$ (tactile physics strictly *before* consumption); `CPG_PACEMAKER` drives motors *only* through evolved connectome paths; Sherrington Final Common Pathway (`mask[motor_nodes, :] = 0.0` except strictly ipsilateral locomotor `MN -> Renshaw`, zero `OUT_BITE` Renshaw). | `OUT <-> OUT` caused the **"Rocketship Latch"** bistable straight-line dash; direct CPG injection bypassed connectome learning; swallowing food before whisker calculation broke tactile-reward Hebbian credit assignment. |
| **8** | **Sensory Normalization & Local Inhibition** | Fixed `atan(smell * 10)` compression; brain-wide global inhibitory subtraction; hard sub-threshold sensory clipping (`V19`–`V21`). | Weber-Fechner Hill receptor kinetics ($K_d = 0.30$) + 1.5× periglomerular lateral contrast; domain-local `domain_inhibition[d]`; dithered rate coding for sub-threshold scents. | Fixed arctan hit its flat plateau in 25-food clusters (**"Saturation Trap"**), crushing 4–10% physical nostril gradients to <0.09%; global inhibition let high-activity visual/CB domains mute distant olfactory steering. |
| **9** | **Memory Preservation, Orexin & Two-Process Sleep** | Wiping vesicles or zeroing raw sensory `inputs` on fear; single-scalar `1 - stomach[0]/max_stomach` orexin ("stomach telepathy"); binary `coma_counter` / modulo REM; wiping `adenosine_pool = 0` on wakeup; 47-domain diluted sleep HUD; inverted glymphatic wash running in REM (`V15`–`V21`). | Localized `ambient_gaba` fear freeze + physiological hypothalamic inhibition; dual-timescale `traces` (`0.95`) vs. `synaptic_tags` (`0.9998`) fixing the **"Amnesic Synapse"**; dual circadian (`SCN→SPZ→DMH`) + peptide orexin; 3,000f Borbély Process S × Daan 5-harmonic Process C with active-domain normalization, hysteretic `vlPAG/LPT ↔ SLD` REM, NREM-exclusive glymphatics (paused in REM), Phillips–Kedziora USWS, and non-destructive emergency orexin surges (`iprgc_melanopsin[1] = 1.0`). | Vesicle wiping destroyed short-term memory; erasing `adenosine_pool` let stressed worms erase real sleep debt; diluting adenosine across locked domains caused an `11–13%` Tier 0 HUD illusion; REM glymphatic wash contradicted Peng (2020) & Ungurean (2023). |
| **10** | **Thermodynamics, Pain & Opponent Plasticity** | Single temperature variable; disconnected body HP damage ("Roomba Exploit" / "Blind-to-Death"); undifferentiated serotonin eroding calm daytime tags (`V16`–`V20`). | Split `TRPV1` (>25°C) / `TRPM8` (<20°C) with zero-ATP 20–25°C Thermoneutral Zone; Delta-Trauma (`previous_hp - current_hp -> idx_pain_int`); bipartite `5-HT1A` (tonic impulse control/protection) vs. `5-HT2A` (crisis gain/REBUS) + epithalamic `LHbL/LHbM` omission-RPE burst circuit. | Single temperature burned continuous calcium/ATP and caused a cold zero-voltage paradox; missing delta-trauma let worms grind walls forever; linear serotonin destroyed valid engrams during calm daylight. |
| **11** | **Concurrency, MMO Sync & 32-Bit Payloads** | `multiprocessing.Pool` / `ProcessPoolExecutor` workers (`V8`); shared `EnvironmentBlueprint` across `ThreadPoolExecutor` workers; sampling binary 60Hz motor spikes once at 10Hz; 16-bit (`H`) DNA payload lengths; single-step 10Hz server physics (`V8`–`V20`). | `ThreadPoolExecutor` with Numba `nogil=True` + clean `KeyboardInterrupt` shutdown + per-thread deep-copied `EnvironmentBlueprint` (fixing the **"Multithreading Mirage"** / food teleportation); 6-subframe client spike accumulator + 6-subframe server physics integration; 32-bit (`I`) DNA headers in `systems/mmo_protocol.py`. | `ProcessPoolExecutor` / `mp.Pool` triggered LLVM fork conflicts, `BrokenProcessPool` crashes, and Ctrl+C zombie workers corrupting `.npz` saves; shared blueprints corrupted coordinates mid-flight; 10Hz sampling missed 83% of spikes (**"Kinematic Cancellation"**); 16-bit lengths overflowed at 65,535 floats (>256 nodes). |
| **12** | **2.5D Bilateral Topology & Ventral-Horn Stoichiometry** | Flat 2D monolithic grid; crowded unpaired midline domains on Motherboard; neocortical ~20–30% motor inhibitory ratio; excitatory BCM/DA rules applied to inhibitory synapses (`V20`–`V22 early`). | 7-card 2.5D `species_org_v12.json` (`N=1,360`, `75` domains, `632/632/96` bilateral + ventral `CARD_MIDLINE` + dorsal mezzanine `CARD_PFC_BG`, `tau_callosum` ring buffers, POSIX SHM parity); inverted ventral-horn E:I (`70%` inhibitory in `OUT_L/R`), ipsilateral Renshaw cells (`b_type == 13`), `30%` spinal DSI, and Vogels/Froemke symmetric homeostatic iSTDP. | Flat 2D grids suffered extreme wire-length ATP penalties ("Gas Guzzlers"); cortical motor E:I ratios allowed motor hyper-excitation; excitatory DA silent-post erasure permanently silenced motor inhibitors. |
| **13** | **Predator Optics & Fair-Play Spawning** | Static proximity kills; interior arena RNG spawns; instant chain-kills or despawn-on-bite ("One-Bite" `V14.6`); early inverted "noon glare" formula (`V14.6`–`V17`). | Perimeter-only spawning; State 3 Digest & Flee reversal cooldown (25 HP bite); Motion Camouflage (`worm_speed < 0.1` $\to$ `p_bird_kill + 10.0`); nocturnal avian vision degradation (`night_penalty = 0.5 + 0.5 * sun_intensity`). | Interior spawns unfairly terminated viable lineages without warning; chain-kills prevented avoidance learning; despawning removed persistent spatial threat gradients; diurnal birds see *better* at noon and *worse* at night, creating authentic nocturnal foraging & daytime stillness stealth pressure. |
| **14** | **Synaptic Overproduction & Subnormal Underflow Guards** | Artificial 70% birth sparsity ("Spark Plug Initialization" `V14.6`); unfloored IEEE 754 subnormal floating-point traces/updates (`V8`). | Dense chaotic synaptic initialization sculpted by Stage 1 Pcdh culling, The Harrowing, and Astrocyte Capitalism; explicit plasticity/trace deadband floors (`1e-7` weight update cutoffs, `0.02` trace floors). | Pre-sparsifying brains bypassed biological developmental pruning and starved early exploration; unfloored subnormal floats enabled the **"Immortality Glitch"** where lineages extracted free energy/activity from IEEE 754 math underflows. |
| **15** | **Topology-Aware Tier Parameter Scaling** | Hand-tuned linear `mutation_multiplier` (`1.0 → 0.325`), static `base_patience = 1200`, flat `starting_yolk = 1000` across Tiers 0–4, and coupling `base_physio_chance` to synaptic `mutation_rate` (`V20`–`V22 early`). | Automatic post-sanitization scaling in `core/curriculum.py:_compute_scaled_tier_parameters()`: mammalian quarter-power `mutation_multiplier = R_t**-0.75` (2.7× load growth across 52× synapse growth), $\log_2(R_t)$ patience scaling, Kleiber $3/4$ `starting_yolk` capped at `<= 0.45 * max_stomach`, and decoupled `base_physio_chance = base_mutation_rate * 2.0` in `core/genetics.py`. | Valid newly plastic synapses expand 52× (`1,505 → 78,722`) across `v11`/`v12` tiers; a linear `0.325` multiplier still caused ~17× more simultaneous mutations per child in Tier 6 (~2,558 hits, triggering mutational meltdown), while flat `1000` yolk starved 10×-larger Tier 3–4 brains; keeping `physio_dna` tied to scaled synaptic rates would have frozen the 42 physiological genes at high tiers. |
| **16** | **Retinotopic Pre-Wiring, Stage 1 Retinal Waves & Myelinated Visual Fascicles** | Uniform random Tier 3 visual seeding with `0.002–0.010` `new -> old` footholds, quadratic `d²` sprouting/maintenance/retraction penalties on `CARD_VIS -> GEN3` tracts (`d² ≈ 493` crossed `lSC -> GEN3_R`), and un-gated resting `-0.45 * c_cb` cerebellar suppression on `SSC` (`V21`–`V22 early`). | Ephrin/Wnt `(y, z)` retinotopic column seeding (`core/genetics.py:seed_visual_topographic_tracts`), deterministic Stage 1 embryonic retinal waves (`frames_lived < emb_dur` in `core/physiology_engine.py`), linear length scaling (`d` vs `d²`) for myelinated visual fascicles (`SSC -> GEN3`, `CARD_VIS -> GEN3`) in `mutate_dna` & `brain_step`, and motion-gated `c_cb` reafference cancellation (`cb_state[11] / 1.5`). | Random seeding + quadratic `d²` tax suppressed crossed `lSC -> GEN3_R` sprouting to `0.12%` and amputated nascent visual axons while resting `-0.38` cerebellar suppression silenced `SSC` to `0.001` spikes/neuron/f; topographic pre-wiring + linear fascicle economics + motion gating raised adult `SSC` activity ~58× and preserved functional `SSC -> GEN3` tracts through Stage 1 Harrowing. |
| **17** | **Light-Gated Photoreceptor Dark-Current Metabolism** | Binary `if activations[i] > 0: node_traces[i] = 1.0` charging full spiking-soma ATP demand on all 128 continuous-potential photoreceptors every waking frame (`V21`–`V22 early`). | Decoupled photoreceptor metabolic demand in `core/physiology_engine.py` (`cell_demand = 0.22 * (0.20 + 0.80 * activations[i])`, `0.50×` during sleep) scaling with inward dark current per Okawa et al. (2008) while keeping `node_traces[i]` active for daylight retinal STDP and SHY protection. | Analog dark current (`1.0 - eff_photons > 0`) pinned all 128 photoreceptors to peak `1.0` metabolic burn (`0.0358` ATP/f, >50% of entire brain ATP), making vision a severe starvation drag; dark-current scaling cuts daylight retinal ATP burn ~15× (and 3.6× below pitch darkness) with zero STDP regression. |
| **18** | **Full-Determinism CRN, Strict Monotonic AND Hurdle & Stack Cap** | Unpaired random maps (`V1`–`V22 early`), half-seeded CRN leaving `brain_step()` thermal noise unseeded (`±1,644` clone-vs-clone 15L noise), or letting a small paired CRN margin bypass `local_target_score` and push unbounded clones onto `ancestry_stack`. | End-to-end thread-safe `life_seed` determinism across `WormEnvironment.reset()` (`PCG64`), `core/physics_engine.py` (`_xorshift64_uniform`), AND `core/physiology_engine.py:brain_step()` (`_physio_rand`/`_physio_uniform`, achieving `15/15` bit-for-bit clone parity across threads); strict monotonic `AND` promotion gate in `systems/evolution_engine.py` (child must clear `local_target_score` AND beat parent on matched CRN seeds) with a gentle `25%` monotonic EMA step, paired `parent + (P-1)` batches when `P > 3`, matched Doomsday Re-Anchor comparison, and a hard `<= 40` `ancestry_stack` depth cap. | Bypassing `local_target_score` with a `+3%` paired margin while `brain_step()` was unseeded caused 507 noise-walk promotions in 11.7k gens (`0` rollbacks, `5.2 GB` pickle bloat); keeping CRN as a strict `AND` filter alongside full `brain_step` seeding, `25%` monotonic EMA, and a 40-milestone stack cap restores genuine selection pressure, failure/rollback pruning, and compact checkpoints. |
| **19** | **Sensory Parity: Receptive-Field Cone Vision, OPL Center-Surround & Dual-Regime Wind Olfaction** | Infinitesimal 0-width point rays on `8×8` retinas (missing `5 px` food past `66 px` and `8 px` birds past `107 px`), unamplified raw luminance ribbon transmission (`<= 0.14` nascent weights failing to reach `SSC` threshold without white-out), omniscient wind-free 360° olfaction out to `400 px`, and `p_bird_aware = 100 px` (`V21`–`V22 early`). | Circumscribed Voronoi solid-angle receptive-field cone integration with DeVries-Rose square-root salience (`core/vision_engine.py`, `wall_t` occlusion), Outer Plexiform Layer (OPL) 4-neighbor Horizontal-Cell center-surround feedback + Sampath & Rieke nonlinear `mGluR6` dark-glutamate saturation knee + `2.4×` ribbon / `3.5×` contrast / `3.0×` SAC `nAChR` onset gain (`core/physiology_engine.py`), dual-regime mammalian olfaction (`core/physics_engine.py`: smooth isotropic stereo halo `<= 110 px` + advective downwind odor filaments / sheared upwind scent beyond `110 px`, `wind_strength = 0.5` Tier 2 and `1.0` Tier 3+), `p_bird_aware = 150 px`, and live arena wind compass (`runners/headed.py:draw_wind_indicator`). | Without anti-aliased receptive fields and OPL horizontal-cell center-surround filtering, an `8×8` retina was either blind past `66 px` or saturated by empty blue sky / matte floor; combining cone integration, OPL contrast amplification, and wind-advected plumes gives vision clean sparse firing (`~0.019` spikes/n/f) exclusively on real food/predator contrast and a genuine Darwinian niche without artificial fitness shaping. |
| **20** | **4-Island Multi-Scale Mutation, Domain-Block Recombination & Radioactive Wasteland Source–Sink Dynamics** | Single-lineage `(1 + λ)` hill-climbing with a single fixed `standard` mutation scale (~27 visual synapses at `±0.15`), causing a 21.5k-gen sawtooth plateau where Doomsday wiped `ancestry_stack` and ping-ponged between `vault` and `active` without fine-tuning working visual tracts or permitting multi-generation stepping stones (`V22`). | 4-scale stratified mutation (`micro`/`standard`/`macro`/`wasteland` in `core/genetics.py`), biologically grounded `domain_block` crossover across all `75` astrocyte domains (cohesive sprouting topology + `0.25` polygenic additive blend on shared active synapses + unlocked-only Mendelian/polygenic `physio_dna` recombination) plus `wasteland_graft` (grafting 1–3 plastic current-tier domains from Wasteland onto a healthy Core parent), and a 4-island round-robin `UniversalEvolutionEngine` (`I0:ELITE`, `I1:BR_A`, `I2:BR_B`, `I3:WASTE`; `--islands 4` default in `runners/headless.py`, persisted in `systems/state_manager.py` with per-island `ancestry_stack <= 10`) backed by a 12-niche synapse-only cosine Quality-Diversity `hof_archive`. | Replacing a single lineage with parallel multi-scale core islands + a high-mutation peripheral wasteland sink solves both fine-tuning (`micro`) and ridge-jumping (`macro`/`wasteland`/`domain_block`/`wasteland_graft`) at identical 1-wave CRN wall-clock cost, while preventing dead-end rollbacks on one lineage from destroying independent sister lineages or bloating checkpoints. |
| **21** | **Encephalization Allometry, Endogenous Metabolic Brakes & Hybrid Oviposition** | Flat `max_stomach = 6000`, static `+500 ATP` pellets, capital-only `>= 70%` oviposition (`4,200 ATP`), tonic `+50%` hunger/orexin cognitive drain, and full resting ATP burn on unwired newly unlocked neurons (`V21`–`V22`). | Allometric tier scaling (`max_stomach ∝ u^0.18 r^0.15`, `food_yield ∝ u^0.15 r^0.65`, `egg_cost ∝ u^0.20`, preserving `starting_yolk <= 0.45 * S_0`), regional `node_metab_weight` (`0.20..1.00`) × synaptic maturity discount `M_i ∈ [0.20, 1.00]`, `MUSCLE_ATP_COST = 0.35`, 3 endogenous domain metabolic brakes (PV+ divisive norm, separate `domain_metab_state` A1R Hill $n=2$, normalized lactate $K_{\text{ATP}}$ shift; motor & photoreceptor exempt), and unified Hybrid Capital–Income oviposition (`F_net >= 0.05 * P_ema`). | On Tier 5 (`846` active nodes, `R = 600 px`), static `500 ATP` pellets and `4,200 ATP` capital-only thresholds caused `0/30` eggs even with `0` birds (`peak_stomach = 1,800`), while hyper-excitable mutants burned `3.46 ATP/f`; allometric energetics + maturity discounts + hybrid income gating lifted Gen 1 Tier 5 eggs from `0%` to `43%+` of lives without inflating newborn yolk. |
| **22** | **Pre-Hill Kairomone Habituation, Energy-Urgency Veto & Threat-Recession Freeze Release** | Post-Hill ($K_d = 0.30$) bird-odor differentiation, linear tonic hunger veto, fixed `75f` freeze bouts, and blind `120f` global freeze refractory lockout vs. `60f` bird abort pause (`V22`). | Pre-Hill `raw_bird_odor` capture (`core/physics_engine.py`) feeding `mGluRIII` presynaptic depression + dual-EMA band-pass + unadapted close-range surge bypass onto `AMYGDALA_BLA_L/R` (with connectome-only bilateral adapted odor on `SMELL_BIRD_L/R`, **strictly zero hardcoded steering angles**), Hill $n=4$ energy-urgency veto $V_E$, early freeze quench (`*0.65`) after `t_rec >= 12` threat-recession ticks, and `9f` hard + `45f` decaying threshold bump resettable immediately on surge or contralateral azimuth shift (legacy `75f/120f` preserved when `bird_odor_state is None`). | In 10-bird arenas, 9 ambient patrolling birds (`~0.55` plume) saturated Hill $K_d = 0.30$ *before* `brain_step`, crushing diving-bird $dC/dt$ by `5.2×–8.7×`, while a `120f` blind lockout after a `60f` bird pause left a `60f` vulnerability gap to a second diving bird. |
| **23** | **Zero-Drift Itô Log-Normal Synaptic Genetics & Two-Sided E/I Turrigiano Homeostasis** | Reflected additive `Uniform(-A, +A)` synaptic mutations clipped at Dale's `0.0` wall, OR multiplying de-novo `expected_births` by live `n_act` instead of target sparsity (`V22`). | Zero-drift Itô-corrected multiplicative log-normal active mutation (`cajal_decay * exp(σ Z - 0.5 σ²)`, absorbing harrowing `< 0.005`, cap `2.0`), target-density-anchored Wiener–Hopf sprouting (`expected_births = eff_rate * (0.069 * n_valid) / tau_exit`, exact Gentle-Decay `sprout_init`: `0.0739 / 0.0439 / 0.0381 / 0.0353`), and separate excitatory/inhibitory postsynaptic-column `apply_turrigiano_homeostasis` (`(target/cur)**0.25` clipped `[0.90, 1.11]`) every 10 accepts on `I1`/`I3` (ancestral `old -> old` synapses strictly untouched). | Reflected additive clipping at `0.0` generated positive drift `10.4×–155×` stronger than `0.988` decay, bloating Tier 5 plastic $L_1$ from `167` to `4,215.5`; multiplying sprouting by live `n_act` created a zero-restoring-force supercritical branching process (`99%` density in 10k neutral steps). Target-anchored Itô NESS holds 50,000-gen neutral sparsity at `91.5%–93.2%` and $L_1$ within `0.99×–1.19×` (`pL1 ≈ 56` at Gen 206k). |
| **24** | **Paired-Difference CRN, Multi-Fidelity Racing & Pooled-120L Sequential Two-Stage Vault Ratchet** | (a) Independent genome trimming `trimmed_mean(c) - trimmed_mean(p)`; (b) locking Gold Vault promotions behind a single-draw scalar `v_cand_tm > absolute_ceiling_score`; (c) open-island single-stage `t >= 2.0` paired Vault replacement; (d) unpaired `i0_tm < 0.94 * v_tm` Watchdog wipes (`34%` false-alarm rate); OR (e) over-strict `tA >= 2.50 AND tB >= 2.00` gates (`1%–6%` power on `CV ~ 0.9`). | Exact per-seed paired differences $D_k = Y_{c,k} - Y_{p,k}$ (`_paired_diff_stats`), 8-core-aligned multi-fidelity cumulative racing (`I0` Champ-C `[3→3, +6→1, +16→1]` $t \ge 2.05$; `I2` Champ-A `[3→3, +6→1, +12→1]` $t \ge 2.00$; `I1` 2-stage non-inferiority `[4→2, +8→1]` + $1.35\times$ anchor $L_1$ cap; `I3` 2-stage viability-floored `[4→2, +8→1]`), 60L checkpointed `anchor_dna` audits, **Paired-SE Watchdog** (`i0_tm < 0.94 * v_tm` AND paired `t <= -2.0`), and a **Pooled-120L Sequential Two-Stage Disjoint Gold Vault Ratchet**: mid-era Vault challenges remain strictly source-gated (`I0`/`I2` or 60L anchor promotions — never noisy 12L `I1`/`I3` waves) and require `Gate A 60L: t >= 1.75 & Δ >= +3%` + `Gate B independent 60L: t >= 1.25 AND pooled 120L t_120 >= 2.45` (`α ≈ 0.002`, non-collapsing 120L ceiling). | Independent trimming inflated 5L CRN variance by `+26%`. Failure (b) deadlocked Vault for `84k` gens; Failure (c) caused `28` `I1`-driven Vault overwrites in `45.8k` gens; Failure (e) dropped statistical power to `1%–6%` (`0` Vault promotions across `75k` T5 + `28.8k` T6 gens) while unpaired Watchdog (d) falsely wiped `I0` back to Gen 1 Vault. |
| **25** | **Transient Input Buffer Hygiene, Tier 6 Prosocial Ecology & Smooth Incubation Fitness** | Leaving `max(inputs[...], drive)` latches un-cleared on `OXYTOCIN_PVN`, `OUT_BITE`, `IO_CLIMBING_L/R`, or `VESTIB_PROPRIO_L/R`; running Tier 6 bots as pure food-stealing competitors (`300 px`) with zero social benefit; scoring eggs as a binary `+20,000` cliff at frame `250`; or seeding large Tier 5/6 expansions at `11.3%` density with `3×` Wasteland legacy drift (`V22`). | Clear all transient hub/afferent `inputs[...]` channels every tick in `brain_step` (`BLA/CeA/IO/VESTIB/PVN` at Section 10; `OUT_BITE` snapshotted/cleared before Section 3); enforce cubic Hill proximal bot-odor cooperativity + `14%/8%` OXT/MIF-1 clearance; give Tier 6 bots fair foraging (`165 px`, `550–950f` rest), gentle tactile contact (`0.85`), nocturnal huddling (`< 20°C`), and Hamilton selfish-herd predator dilution (`<= 85 px`); smooth egg credit into `20%` (`4,000/i`) valid oviposition + `80%` (`16,000/i`) pro-rata incubation × nest-health credit (0 hatch credit for bird-destroyed nests); seed large T5/T6 expansions near Itô NESS (`p_hidden_base=0.16`, `0.55×` late visual slice mags); cap `wasteland` legacy drift at `1×/0.03`. | An un-cleared `inputs[idx_oxytocin_pvn]` high-water-mark latch + `0.5%` MIF-1 decay caused steady-state `Oxt_Amy = 1.91` (`28×` BLA collapse, `0.00%` freeze) and `MIF-1 = 4.48` (`4.6×` DA plasticity runaway, `+25%` ATP burn) on Tier 6 debut; `300 px` bots stole `13–14` pellets/life with zero positive niche; the binary `+20,000` egg cliff created `CV = 0.90–1.07` (`SE_60 ≈ 2,500`) blinding CRN selection. |

---

## **Part 24: Three-Pillar Tier 5 Neuroenergetics, Prey Risk Allocation & Zero-Drift Multi-Fidelity Evolution**

Grounded in three Deep Research syntheses in the `Alife` NotebookLM repository (`16c12eb9` *Encephalization Neuroenergetics and Scaling*, `c6ffbbbc` *Prey Risk Allocation Neural Circuits*, `d9105f16` *Noisy Neuroevolution Selection and Regularization*), the engine resolves large-connectome metabolic scaling, chronic multi-predator habituation, and high-noise Dale-constrained neuroevolution without hardcoded behavioral heuristics:

### **24.1 Encephalization Allometry, Endogenous Metabolic Brakes & Hybrid Capital–Income Oviposition**
* **Allometric Arena & Connectome Scaling (`core/curriculum.py`):** Scales `max_stomach`, `food_yield`, and `egg_cost` sublinearly with active connectome ratio $u = N_{\text{active}} / N_0$ and foraging radius ratio $r = R_{\text{spawn}} / 225.0$ while keeping `starting_yolk` unchanged (`<= 0.45 * base_max_stomach`).
* **Regional Resting Weights, Synaptic Maturity & Three-Loop Seizure Clamping (`models/organism.py`, `core/physiology_engine.py`, `systems/simulator.py`):** Newly awakened unwired neurons pay only `20%` basal resting cost ($M_i = 0.20 \to 1.00$ as incident $|w|$ matures to `12.0`), somatic arousal tax couples strictly to acute phasic LC utility bursts rather than chronic hunger, and non-motor/non-photoreceptor domains self-stabilize via fast divisive $\text{PV}^+$ shunting ($p_{\text{act}} > 0.035$), cooperative $\text{A}_1\text{R}$ presynaptic braking (`domain_metab_state[d]`), and lactate-depletion $K_{\text{ATP}}$ hyperpolarization (`domain_lactate[d] / 1.5`).
* **Hybrid Capital–Income Reproduction (`systems/simulator.py`):** Allows mature foraging adults with positive net energy flux ($F_{\text{net}} \ge 0.05 P_{\text{ema}}$, `leptin >= 0.45`) and sufficient survival buffer above `egg_cost` to reproduce in large arenas alongside traditional `>= 70%` capital breeders.

### **24.2 Lima–Bednekoff Prey Risk Allocation, Pre-Hill `mGluRIII` Habituation & Resettable Freeze Refractory**
* **Pre-Hill Kairomone Habituation & Phasic Coincidence (`core/physics_engine.py`, `core/physiology_engine.py`):** `calculate_olfactory_signals` exports unattenuated bilateral `raw_bird_odor` prior to Hill $K_d = 0.30$ compression. `brain_step` (`bird_odor_state[0..15]`) applies piriform-like `mGluRIII` homosynaptic depression ($\tau_{\text{rec}} = 2400, k_{\text{dep}} = 0.001, x \in [0.20, 1.0]$) and slow baseline normalization onto `inputs[bird_sensor_nodes]` (preserving strictly connectome-evolved steering — **zero thaumaturgic steering angles injected into `worm_angle`**) while driving `AMYGDALA_BLA_L/R` exclusively on positive-rectified fast-minus-slow odor transients, tectal looming coincidence, or close-range boundary-layer surges.
* **Cooperative Energy-Urgency Veto & Threat-Recession Quench:** Starvation urgency $h = 1 - \text{stomach}/S_{\max}$ gates freezing via a normalized Hill $n=4$ switch $V_E(h)$, shortening maximum freeze bouts (`75f → 12f`) as reserves drop. Confirmed threat recession (`t_rec >= 12` ticks) switches `Crhbp`-like peptidergic sustainment from slow hold (`*0.9835`) to rapid quench (`*0.65`) and replaces the old blind `120f` lockout with a `9f` hard motor-restart refractory plus a `45f` decaying threshold bump (`+0.25`, `*0.9780`) that resets to `0.0` instantaneously on a close surge or contralateral threat shift.

### **24.3 Zero-Drift Itô Log-Normal Genetics, Paired-Difference CRN & Monotonic Two-Stage Vault Ratchet**
* **Zero-Drift Multiplicative Genetics (`core/genetics.py`):** Active current-tier plastic synapses mutate in log-space with exact Itô drift correction (`-0.5 * sigma_ln**2`), gentle Cajal decay (`0.996..0.988`), absorbing harrowing (`< 0.005`), and target-density-anchored Wiener–Hopf sprouting (`target_density = 0.069`), backed by postsynaptic-column excitatory/inhibitory `apply_turrigiano_homeostasis` every 10 accepts on `I1`/`I3` (`0%` ancestral `old -> old` modification).
* **8-Core Multi-Fidelity Paired CRN Racing & Checkpointed Anchors (`systems/evolution_engine.py`, `runners/headless.py`):** Eliminates independent-trimming variance inflation via per-seed paired differences $D_k$, runs 100%-utilized 8-core successive-halving schedules across all 4 islands without persistent scalar EMA hurdles, audits drift every `12–25` accepts (or `100` gens) on `60` fresh CRN seeds against per-island `anchor_dna` (always synchronized on Watchdog and Doomsday re-anchors), and protects the Gold Vault as a strict **Two-Stage Disjoint Paired Ratchet** (`Gate A 60L + Gate B independent 60L`, source-gated away from noisy 12L `I1`/`I3` waves).

---

## **Part 25: Cognitive & Memory Diagnostic Assay Protocol (`bench_cognition.py`)**

To verify whether evolved `v11` connectomes use **intra-life memory and cognition** versus **reactive evolved reflexes**—without modifying `champions/*`, `history/*`, or production simulation kernels—`bench_cognition.py` implements four non-invasive, falsifiable diagnostic assays (verified by `test_cognition_assays.py`):

1. **Assay 1 — Virtual Lesion & Plasticity Ablation (Paired CRN Panel):** Evaluates `INTACT` against five matched controls on identical `900×800`, 25-food `runners/headless.py` arenas:
   * `HIPP_OUTPUT_SEVERED`: Iso-metabolic causal lesion severing `CORE1/2/3 -> external` efferents while keeping all 256 hippocampal neurons alive and paying full somatic ATP.
   * `HIPP_SILENCED`: Full silencing of `CORE1/2/3` (`allowed_node_mask=False`, `neuron_health=0`) to separate causal loss from ATP savings.
   * `FREEZE_STDP_LR0`: Sets `worm_lr = 0`, `p_cb_ltd_gate = 0`, and clears `synaptic_tags` post-maturation, while reporting `adult_weight_drift_l1` to distinguish Hebbian plasticity from non-Hebbian retraction/SHY/REBUS drift.
   * `DAMP_SHORT_TERM_TRACES`: Preserves Stage 1–2 `apply_the_harrowing` intact, then applies accelerated post-adult `trace_decay = 0.25` and `calcium_decay` (`3×`).
   * `CEREBELLUM_ABLATED`: Zeros `p_cb_forward_gain`/`p_cb_ltd_gate` and severs `CB_NUCLEI_* -> external` efferents.
2. **Assay 2 — Counterbalanced Sensory Occlusion Persistence (`40f / 80f / 120f`):** `24` trials (`4` cardinal headings × `6` symmetric relative target bearings) cancel motor chirality and solar phototaxis, comparing `CUE_ON`, `OCCLUDED_INTACT`, `OCCLUDED_NO_HIPP`, and `OCCLUDED_TRACE_WIPED` on radial VMG, signed lateral target-vs-mirror-ghost discrimination (`px`), heading alignment, and arrival rate.
3. **Assay 3 — One-Shot Delay Conditioned Aversion (`+1,000f` Wake & `+300f` NREM SHY):** Compares `PAIRED` (CS+US coincidence), `UNPAIRED` (matched US then delayed CS), and `NAIVE` (CS only) across `NATIVE_LR` and counterfactual `UNLOCKED_LR_005` (`lr=0.05`) regimes, verifying associative divergence (`||ΔW||1`), behavioral avoidance turn (`Δavoid_deg`), `CeA+GABA` recall, and physiological NREM/Homer1a SHY engram retention (`vlpo_state[0] == 1`).
4. **Assay 4 — Threat-Interruption Goal Recovery (`4A` Occluded WM vs. `4B` Cue-On Reactive):** Measures freeze frequency (`lc_state[10]`), speed suppression, hippocampal GABA, re-movement latency, and post-threat goal re-alignment across `CTRL_NO_BIRD_OCCLUDED`, `4A_BIRD_FREEZE_OCCLUDED`, and `4B_BIRD_FREEZE_CUE_ON`.

### **25.1 Baseline Findings (Tier 5 Vault, Tier 6 Vault & Tier 6 `I1`)**
* **No Memory Pressure in Current Arena:** Across all three `v11` lineages (`60` paired CRN seeds, `3,600f`), `HIPP_OUTPUT_SEVERED` trended positive (`+7.8%` to `+17.2%`), `OCCLUDED_INTACT` matched `OCCLUDED_NO_HIPP` identically at `+40f` (`+1.1`, `+4.9`, `+2.5 px`), and `FREEZE_STDP_LR0` showed little-to-no loss (`-9.6%` to `+0.3%`) with evolved `worm_lr` compressed to `0.00081–0.00092` (non-Hebbian retraction/SHY drives ~`98%+` of adult `DriftL1`).
* **Plasticity Hardware Works But Lacks Readout Routing:** At `lr = 0.05`, all three lineages wrote substantial `PAIRED` vs. `UNPAIRED` associative divergence (`||ΔW||1 = 55.5–60.3`) and retained **`91.0%–93.6%`** across `300f` of NREM SHY (`NREM=300f`), yet produced `~0°` avoidance steering and `~0.00` `ΔCeA+GABA`.
* **Key Priority 3 Investigation Target (`CARD_CB`):** `CEREBELLUM_ABLATED` improved fitness across all three lineages (`+18.7%` Tier 5, **`+34.2%`, `t = +2.12` Tier 6 Vault**, `+6.7%` Tier 6 `I1`), making cerebellar forward-model suppression/reafference calibration an immediate Priority 3 audit target alongside `CA3` attractor memory, SWR sleep replay, and Priority 4 enriched memory-demanding environments.

---

## **Part 26: `v12` Neuro-Glial Cognition Architecture (`species_org_v12.json`, `1,360` Neurons, `75` Domains, `42` Genes)**

Synthesizing four NotebookLM Deep Research reports (*Cerebellar Homeostasis and Trigeminal Grip*, *Hippocampal Spatial Memory Loop Synthesis*, *Prefrontal Gating and Aversive Readout*, and *SWR Replay and Sleep Consolidation*), `species_org_v12.json` expands the connectome to **`1,360` neurons (`632 L / 96 Midline / 632 R`), `75` astrocyte domains (`32 L + 11 Midline + 32 R`), and `42` `physio_dna` genes** while retiring `species_org_v11.json` across active code and tests.

### **26.1 Deterministic Split-RNG CRN Invariance (`systems/simulator.py`, `bench_cognition.py`)**
* `WormEnvironment` separates arena physics stochasticity (`self.rng_state`, driving `step_predators`, `step_bots`, `physics_step`) from neural stochasticity (`self.brain_rng_state`, driving `brain_step` thermal noise and synaptic failure draws), both seeded deterministically inside `reset(life_seed=...)`.
* Ensures counterfactual brain ablations and cognitive assays experience identical arena physics and RNG alignment (`0.000e+00` bit-parity between pre-allocated `brain_scratch_nf/nb` buffers and `None` fallback).

### **26.2 `CARD_CB` Homeostasis, `Sox14+` Nucleo-Olivary Loop & ON-UBC Tail (`core/physiology_engine.py`, `core/genetics.py`)**
* Replaced legacy hardcoded `< 1032 / 1048 / 1064` index checks with explicit `node_hemisphere[i]` polarity routing.
* **Constitutive `NALCN` & `Syt7` Balance:** Deep Cerebellar Nuclei (`b_type 12`) carry tonic `NALCN` inward drive (`+0.42` premotor / `+0.32` `Sox14+ NO` GABAergic projection cells) against `Syt7`-depressed steady-state `PC -> DCN` inhibition (`0.28` premotor / `0.55` `Sox14+ NO`). `seed_cerebellar_tracts` calibrates initial `PC -> DCN` connectivity to `(0.45, 0.06, 0.12)` so Purkinje convergence modulates rather than silences baseline DCN firing (`~25–30 Hz`).
* **Perineuronal Net (`p_struct`) Shield & Forward-Model Error:** `init_p_struct_pnn` initializes `p_struct = 0.35` on `Purkinje -> DCN` synapses (`p_struct >= 0.20` confers axonal retraction immunity). Climbing-fiber teaching error compares forward-predicted `[v_cmd, omega_cmd]` minus `Sox14+ NO -> IO` GABAergic feedback (`cb_state[12..13]`), eliminating false IO error during unobstructed voluntary turns. Juvenile Bergmann-glia `D-serine -> GluD2` boosts early PF-PC LTD calibration.
* **ON-UBC `mGluR1` Slow Tail:** `cb_state[0..1]` decays once per hemisphere per tick (`* 0.95`, `τ ≈ 19.5` frames) rather than once per neuron, preserving the true `~20f` temporal basis.
* **Motor → Renshaw Isolation Preservation (`models/organism.py`):** Final motor-isolation re-assertion preserves Rule 14d's strictly ipsilateral `motor_l/r -> Renshaw` recurrent collaterals while keeping `OUT_BITE`, `motor -> motor`, `motor -> exc`, and contralateral `motor -> Renshaw` strictly `0.0`.

### **26.3 `CARD_COG_DG` Hippocampal Spatial Loop (`512..767`, `256` Nodes, `16` Domains) & Sparse Initialization**
* Allocates `CORE1_L/R` (24+24), `CORE2_L/R` (24+24), `CORE3_L/R` (16+16), `POS_HD_L/R` (8+8), `MEC_GRID_L/R` (16+16), `CA3_L/R` (16+16), `CA1_L/R` (16+16), and `SUBICULUM_L/R` (8+8) under `b_type 14..18` and BBB Rules `15–18` (unidirectional trisynaptic flow, Couey E–I `MEC_GRID` torus, Sherrington cortico-hippocampal motor shield).
* **`4×` Zero-Alloc Exponential Micro-Substepping:** `_hipp_pfc_fast_substep` gathers CSC column drives once outside the 4-substep register loop (`dt_sub = 4.167 ms`, `0.000e+00` scratch parity), applying Hasselmo `ACh M4` clamp (`1 - 0.70 * m_m4`), `PV+` divisive normalization `1 / (1 + 8.4 * f_ca3^2)`, and `2.5 s` `CA1/CA3 BTSP` (`cog_state[0]`, **Gene 38**).
* **Domain-Size-Scaled `p_target_d` & Developmental Sparse `generate_dna`:** Replaces the fixed `0.60 / num_domains` seizure threshold with per-domain neuron-count scaling `max(0.010, (0.00130 * u_scale_rest + 0.00035) * dom_n_mb)` plus motor/photoreceptor exemption. `generate_dna(..., target_tier > 0)` recurses through `target_tier=0 -> randomize_new_tier_nodes(1..T)` (`T0: 1,364 nnz / 12,677 FPS`; `T6: 22,614 -> 8,098 nnz / 1,740 FPS single-core, 5,606 FPS 8-thread agg`).

### **26.4 Endogenous NREM `SO–Spindle–SWR` Replay, `p_struct` & Zero-Monoamine REM**
* **NREM Consolidation (`Gene 39`):** At `50f` infraslow `LC-NE` troughs (`acetylcholine < 0.35`, `domain_lactate > 0.28`), `CA3` triggers endogenous SWR events (`cb_state[15]` refractory) that build structural trace `p_struct` across active synapses, gently hand off recurrent `CA3 -> CA3` weights (`* 0.9997`), and softly consolidate downstream projections (`* max(0, 1 - |w|/1.20)`).
* **`p_struct`-Protected `Homer1a` SHY & Corrected Tag Half-Life:** Both Section 5 axonal retraction (`p_struct >= 0.20` shield) and Section 6 NREM SHY (`protection = min(1.0, 0.95 * p_struct + 0.80 * synaptic_tags)`) spare consolidated engrams. Note the exact half-life of the `0.9998` PF-PC tag decay factor is **`3,465.4` frames (`57.8 s` at 60 FPS)**.
* **Authentic REM Monoamine Silence:** During `is_rem`, `LC-NE = 0.0` and `DRN 5-HT -> 0.0` (`serotonin[d] *= 0.92`) with elevated `SLD -> ACh`, driving `b_ne`-gated depotentiation of unanchored (`p_struct < 0.20`) `AMYGDALA` and `CA3` weights while restless `NE = 0.4` leaks suppress depotentiation.

### **26.5 Dorsal Mezzanine `CARD_PFC_BG` (`1168..1359`, `192` Nodes, `18` Domains, `Z = +1.0`)**
* Houses `MPFC_L/R` (16+16), `MD_THALAMUS_L/R` (8+8), `LATERAL_SEPTUM_L/R` (8+8), `STRIATUM_D1_L/R` (16+16), `STRIATUM_D2_L/R` (16+16), `STRIATUM_TS_L/R` (8+8), `BG_GATING_L/R` (8+8), `INSULA_PBN_L/R` (8+8), and `TRIGEMINAL_GRIP_L/R` (8+8) with vertical through-board vias and BBB Rules `19–22`.
* **`mPFC ↔ MD` Working Memory (`Gene 40`):** `GluN2B/STSP` recurrent state (`cog_state[3..4]`) persists through Zone 2 freezing (gated by associative `D2` No-Go) and flushes immediately on Zone 3 crisis (`pain_signal > 0.05` or `lc_state[0] > 3.0`).
* **Opponent Valence, Delayed Visceral CTA (`Gene 41`) & `MesV` Grip Servo:** Rebound-gated `lhb_burst_now` (`refractory_timers <= 1.5` & `dopamine < 0.22`, excluding `10 Hz` tonic pacemaking) drives soft-bounded (`1.25`) one-shot aversive LTP onto `BLA_RSPO2 / STRIATUM_D2 / STRIATUM_TS` paired with `STRIATUM_D1` eCB-LTD. Novel ingestive bouts stamp `flavor_tag` (`cog_state[5]`, decay `0.99963`, scaled by `0.85 * ACh`) for `20 s` delayed `STOMACH_CRAMP` `elPBN-CGRP` CTA (`novel >> familiar`). `TRIGEMINAL_GRIP` (`b_type 26`, `MesV/Su5/Sup5Phox2b`) maintains moderate jaw-load latch (`cb_state[14]`) with `Su5` overload braking and immediate Zone 3 emergency drop.

---

## **Part 27: Priority 4 Progressive Ecological Enrichment (`core/curriculum.py`, `core/physics_engine.py`, `core/vision_engine.py`, `systems/simulator.py`)**

To place genuine evolutionary selection pressure on `v12`'s spatial memory, stereo thermoreception, delayed visceral CTA, cerebellar forward model, and `MesV` trigeminal grip circuits without breaking `v12`'s zero-allocation `@njit` design or MMO backward compatibility (deferred to Priority 5), all ecological features live in compact fixed-size arrays (`OrganismBlueprint.sensor_meta` `float64[(16,4)]`, `WormEnvironment.env_objects` `float64[(32,6)]`, `WormEnvironment.foods_meta` `float64[(N_food,5)]`) with optional `=None` kernel parameters.

### **27.1 Progressive Curriculum Staging (`T0 → T6`)**
* **Tier 0:** Clean chemotaxis baseline (`0` zones, rocks, patches, toxins, burrows, pebbles).
* **Tier 1 (`TEMP_HOT/COLD`, `SCN`):** `2` spatial thermal microclimates (`+14°C` geothermal vent, `-14°C` frost pocket) + bilateral stereo thermoreception.
* **Tier 2 (`TOUCH/PAIN`, `CARD_CB`, `TRIGEMINAL_GRIP`):** `2` thermal zones, `3` solid rock obstacles (sliding collision, whisker touch, ramming pain, `0.22×` olfactory wake attenuation), `3` depleting/regenerating food patches (`750f` cooldown).
* **Tier 3 (`EYE_L/R`, `V1`, `PFC_BG`, `3` birds):** `2` thermal zones, `4` rocks (3D raycast occluders `hit_type 6`, `0.25` shadow rays, `-5.5°C * sun_intensity` midday shade cooling), `4` patches.
* **Tier 4 (`STOMACH_CRAMP`, `LHB_LATERAL`, `INSULA_PBN`, `4` birds):** Adds `0.24` delayed toxic mimic berries with **per-life randomized flavor morphs** (`life_toxic_morph ∈ {1, 2}`) and `2` safe burrows (bird-strike immunity, egg shelter, `22.5°C` thermal buffering).
* **Tier 5 (`AMYGDALA`, `SMELL_BIRD`, `STRIATUM_TS`, `10` birds):** `3` thermal zones (adding `+18°C` hydrothermal spring: warm oasis at night, scalding midday hazard), `4` rocks, `4` patches, `0.28` toxic mimics, `2` burrows, `4` carryable pebbles, `0.16` hard-shelled nuts (`1.75× food_yield`).
* **Tier 6 (`SMELL_BOTS`, `OXYTOCIN_PVN`, `5` bots, `10` birds):** `4` thermal zones (`2` warm/hot + `2` cold), `4` rocks, `4` patches, `0.28` toxic mimics, `2` burrows, `5` carryable pebbles, `0.20` hard-shelled nuts, plus conspecific bot boulder sliding.

### **27.2 Randomized Delayed-CTA Mimics & Dual-Channel Olfaction**
* Each life draws `life_toxic_morph ∈ {1, 2}` (`Chemotype A`: `OR1`-rich, `Chemotype B`: `OR2`-rich). `calculate_olfactory_signals` applies morph affinities (`1.0` vs `0.12`) and Hill + Weber-Fechner lateral contrast **separately** inside `OR1` and `OR2` channels.
* `core/physiology_engine.py` stamps `flavor_tag` proportionally (`0.85 * ACh * inputs[i_ol]`) so ingestion selectively tags the active receptor channel.
* Toxic mimics yield only `0.15 × food_yield` with **no** `meal_triggered` DA burst and enqueue a **`900`-frame (`15.0 s`) delayed enterotoxin timer** (`env_objects[26..29]`). Expiry triggers a `45`-frame visceral malaise bout driving `STOMACH_CRAMP = 0.92`, `idx_lhb_lateral = 0.85`, DA suppression, `-0.85 * food_yield` stomach drain, and `-12.0` HP loss.

### **27.3 Dual-Use Carryable Pebbles (`MesV` Grip Servo `cb_state[14]`)**
* Biting (`bite_power > 0.12`) a free pebble in the frontal mouth arc latches it (`carried_pebble_idx`, `cb_state[14] = 0.55`, `10%` carry drag). Zone 3 pain/predator crisis, sleep onset, or jaw relaxation (`bite_power < 0.04`) immediately drops the pebble.
* **Nut Cracking (`1.75×` yield):** Carrying a pebble within `18 px` of an uncracked nut (`kind == 2.0`), OR biting/nudging an uncracked nut within `obs_r + 16.0` of a rock boulder anvil, cracks it into an edible kernel (`kind -> 0.0, yield_mult = 1.75`).
* **Stone-Cairn Egg Armor:** Eggs inside a burrow take `0.0` bird damage; eggs outside burrows take **`0.50×`** damage with `1` nearby free pebble (`<= 32 px`) and **`0.15×`** damage with `2+` pebbles.

### **27.4 Vision, Rendering & Psychophysics Isolation**
* `core/vision_engine.py` adds rock domes (`hit_type 6`, albedo `0.38`, `0.25` shadow factor), free pebbles (`hit_type 7`, albedo `0.72`, skipping carried pebble), burrow ground contrast (rim `0.52` / pit `0.12`), and nut/morph albedos (`0.80` amber nut, `0.95` / `0.88` morph berries).
* `runners/headed.py` renders translucent non-overlapping thermal halos, mineral-rimmed burrows, shaded boulders, pebbles, amber nuts, and morph-tinted berries.
* `bench_cognition.py` isolates single-cue Assays 2–6 by clearing `env_objects`/`foods_meta`, evaluates the full enriched ecosystem in Assay 1 (bit-identical `evaluate_life_configurable`), and adds **Assay 7** (ecological enrichment probe).

---

## **Part 28: Non-Overlapping Thermal Zones, `v12` 7-Card Layouts, 7-Sheet Printouts & Heroic Lineage Winner**

### **28.1 Non-Overlapping Hot & Cold Thermal Microclimates (`systems/simulator.py`)**
* `_init_enriched_arena` tracks `placed_thermals` and samples `zr` prior to `(zx, zy)`:
  - **Phase A (Spawn-local rejection):** `120` attempts around spawn with wall clearance `max(70.0, zr + 12.0)` and inter-zone gap `16.0 px`.
  - **Phase B (Full-arena fallback):** `160` full-arena candidates picking maximum minimum clearance and clamping `zr` down to `min(zr, max(20.0, min_dist - other_r - 4.0))`, guaranteeing `hypot(dx, dy) >= zr_i + zr_j + 4.0` across all seeds, tiers, and corner spawns.

### **28.2 `CARD_COG_DG` & `CARD_PFC_BG` Physical Layouts (`runners/headed.py`, `species_org_v12.json`)**
* `species_org_v12.json` updates `CARD_COG_DG` metadata `card_size` `[16, 6] -> [16, 7]` without altering any domain's `node_coords_3d` or `distance_buffer` (preserving 100% compatibility with existing `v12` `.npz`/`.pkl` checkpoints).
* **Isometric View (`draw_network_isometric`):** `project_iso_point(x, y, z, card="")` spreads the 3 North `CARD_COG_DG` blades (`y_eff = y * 2.8`) with vertical midline fissures and `c_h_eff = 7.5`; elevates dorsal mezzanine `CARD_PFC_BG` (`z_vis = 14.5 + (z - 1.0)`) with 4 teal corner via posts, `[6]` ghost-slot badge, and `ISO_SHOW_CARD_PFC_BG` toggle (`pygame.K_6`, `[6]PFC` HUD badge).
* **Flat Multi-Board View (`draw_network_multiboard_flat`):** Replaces legacy `v10` `672/592/512` row math with a dynamic 16-domain `CARD_COG_DG` mapping (`SUBICULUM`, `CA1`, `CA3`, `MEC_GRID`, `POS_HD`, `CORE3`, `CORE2`, `CORE1` L/R across `16×16`, zero overlap) and adds a dedicated 7th board `[6] CARD_PFC_BG` (`16×12`, `18` domains).

### **28.3 7-Sheet `v12` Printable Maps (`generate_printouts.py`)**
* Upgraded to render all 7 cards (`1,360` N, `75` D, `42` Genes) including the 16-domain `CARD_COG_DG` loop (`card_cog_dg_domain_map.png`) and new `CARD_PFC_BG` (`card_pfc_bg_domain_map.png`) into `printouts/astrocyte_domain_maps_all_cards.pdf` and `printouts/printable_domain_maps.html`.

### **28.4 Heroic Winner in `lineage.dot` & Immediate Vault Closure (`systems/evolution_engine.py`, `systems/state_manager.py`, `runners/headless.py`, `plot_evolution.py`)**
* Tracks and persists `vault_node_id` across waves and restarts, passes immediate Vault overrides out of `_run_multifidelity_island_wave` into `persist_island_state`, emits `PEAK` Vault Rescue nodes, colors `I3:WASTE` nodes `"plum"`, and emits a gold `doubleoctagon` `HEROIC WINNER` node (`hero_{generation}`) with a bold gold edge upon `hero_threshold` completion.
* `state_manager._dot_execution_phase` assigns phase `3` to `hero_` nodes with a legend entry, and `plot_evolution._parse_lineage_dot` extracts `hero_winner: (gen, score)`.


