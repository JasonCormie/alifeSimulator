# Neuro-Glial Artificial Life Engine: Distributed Architecture & Ontogenetic Roadmap

## 1. System Topology & Communication

                      ┌────────────────────────────┐
                      │    Authoritative Server    │
                      │        (server.py)         │
                      └─────────────┬──────────────┘
                                    │ UDP Port 5555
                                    ▼
         ┌────────────────────────────────────────────────────┐
         │            CLIENT MASTER INGRESS GATEWAY           │
         │   • Unpacks FMT_SERVER_TICK_HDR                    │
         │   • Slices arrays into Shared Ingress Ring (SHM)   │
         │   • Assembles dynamic client intent return packets │
         └───────┬───────────────────┬───────────────────┬────┘
                 │                   │                   │
  Direct Ingress │    Zero-Copy      │ Axonal Circular   │ Direct Ingress
  Sensory Slice  │    Shared Memory  │ Delay Buffers (K) │ Reflex Slice
                 ▼                   ▼                   ▼
   ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
   │   VISUAL PARTITION   │ │    COGNITIVE CORE    │ │      MOTOR HUB       │
   │ • Analog Graded Pots │ │ • Dentate Gyrus GCs  │ │ • CPG Pacemaker      │
   │ • SAC Dual ACh/GABA  │ │ • Hilar Mossy Cells  │ │ • Grey Matter Local  │
   │ • Sign-Inverting     │ │ • Vesicular Zinc     │ │   Reflex Loops       │
   │   mGluR6/EAAT5       │ │ • Amygdala/Hypo Gate │ │ • Bifurcated Pain    │
   │ • Müller Glia Wave   │ │ • SCN / VLPO States  │ │   Motor Withdrawal   │
   └──────────┬───────────┘ └──────────┬───────────┘ └──────────┬───────────┘
              │ Axon_Vis               │ Axon_Cog               │ Motor Intent
              └───────────────────────▶│                        │ Vector
                                       └───────────────────────▶│
                                                                └─────┐
                                                                      ▼
                                                     To Gateway Dispatch Buffer


---

## 2. Phase 1: Ingress Gateway & Inter-Process Axonal Buffers

*   **Dedicated Master Gateway Process (`client_gateway.py`):**
    *   Maintain single-socket UDP communication with `server.py` using existing operational protocol codes (`OP_HANDSHAKE`, `OP_TICK`, `OP_DISCONNECT`)[cite: 1].
    *   Deserialize `FMT_SERVER_TICK_HDR` and unpack dynamic array payloads (food, predator, and peer positions) once per tick[cite: 1].
    *   Route parsed sensory slices directly into pre-allocated POSIX shared memory blocks (`multiprocessing.shared_memory`)[cite: 1].
    *   Aggregate motor actuator intents from the Motor Hub and active behaviors (`OUT_BITE`, `OP_EGG_LAY`) from the Cognitive Core into a single return packet matching `FMT_CLIENT_TICK_HDR`[cite: 1, 2].
*   **Zero-Copy Circular Axonal Delay Buffers:**
    *   Establish lock-free, circular delay buffers of fixed frame depth $K$ within POSIX shared memory connecting the microservices[cite: 1].
    *   Eliminate IPC blocking barriers: each partition processes frame $t$ asynchronously by reading axonal projection inputs from frame $(t - \tau_{\text{delay}}) \pmod K$[cite: 1].
    *   Preserve the Dual-Router model: Router A runs high-frequency Numba SNN loops (`brain_step`) continuously, while Router B manages batched astrocytic metabolic diffusion (`syncytium_step`) asynchronously in the background[cite: 1, 2].

---

## 3. Phase 2: Microservice Partition Specialization

### Visual Partition (Retinal & Early Sensory Processing)
*   **Analog Graded Potentials:** Discard discrete Leaky Integrate-and-Fire (LIF) threshold operations in the outer retina; calculate continuous, graded membrane potentials for photoreceptors and horizontal/bipolar cells[cite: 6].
*   **Starburst Amacrine Cells (SACs):** Implement dual-transmitter release nodes pairing rapid excitatory Acetylcholine ($\tau \approx 5.5\text{ ms}$) with delayed inhibitory GABA ($\tau \approx 54.2\text{ ms}$) to compute directional motion selectivity without algorithmic shortcuts[cite: 1, 6].
*   **Non-Canonical Sign-Inverting Synapses:** Implement specialized transfer functions representing the mGluR6-TRPM1 cascade (ON-bipolar inversion) and EAAT5 presynaptic chloride current shunts[cite: 6].
*   **Müller Glia Support:** Replace syncytial nutrient diffusion in this partition with a specialized Müller glia module that manages direct photon routing and accelerated retinal glutamate/taurine clearance[cite: 2, 6].

### Cognitive Partition (Hippocampal, Limbic, and Homeostatic Processing)
*   **Dentate Gyrus (DG) Sparse Principal Coding:** Enforce a strict 1% to 10% population firing ceiling on Granule Cells (GCs) via hyperpolarized resting thresholds and extended membrane time constants ($\tau_m \approx 15.1\text{ ms}$) to ensure pattern separation[cite: 7].
*   **Hilar Mossy Cells (MCs):** Implement MCs using Exponential Integrate-and-Fire (EIF) dynamics with dynamic adaptive spike thresholds, preventing depolarization block during sensory cascades and driving wide-field basket-cell feedback inhibition[cite: 7].
*   **Mossy Fiber Presynaptic Detonation:** Configure GC-to-CA3 projections with presynaptic Tsodyks-Markram short-term facilitation rules governed by internal calcium $[Ca^{2+}]_d$ rather than standard postsynaptic STDP[cite: 2, 4, 7].
*   **Vesicular Zinc ($Zn^{2+}$) Gating:** Model localized vesicular zinc co-release at mossy fiber boutons to non-competitively antagonize local NMDA receptors, preventing excitotoxic runaway[cite: 2, 5, 7].
*   **Limbic & Interoceptive Gating:** Integrate hypothalamic interoceptive nodes (hunger, sated, stomach cramp) with the basolateral amygdala (Node 12) to compute risk-sensitive foraging trade-offs[cite: 1, 2, 8].
*   **Circadian Integration:** Entrain the Suprachiasmatic Nucleus (`idx_scn`) to environmental sun vectors and route the ventrolateral preoptic nucleus (`vlpo_state`) to accumulate adenosine for homeostatic sleep control[cite: 1, 2, 9].

### Motor Hub (CPG & Reflex Circuits)
*   **Central Pattern Generator (CPG):** Place the rhythmic pacemaker oscillator (`idx_cpg_pacemaker`) directly inside the Motor Hub to drive locomotion thrusters without central brain latency[cite: 1, 2, 3].
*   **Grey Matter Reflex Interneurons:** Ingest tactile afferents (`idx_touch_l`, `idx_touch_r`) into the Motor Hub via a localized pool of Grey Matter (Type 0) interneurons, executing instantaneous obstacle avoidance while preserving the Blood-Brain Barrier[cite: 1, 2].
*   **Bifurcated Nociceptive Routing:** Split pain inputs into an immediate withdrawal reflex arc within the Motor Hub and an ascending spinothalamic tract targeting the Cognitive Core for amygdala trauma encoding[cite: 1, 2, 8].

---

## 4. Phase 3: Ontogenetic "Stages of Life" Framework

Frame 0               Frame 150              Frame 300+
│                       │                       │
▼                       ▼                       ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ STAGE 1:         │    │ STAGE 2:         │    │ STAGE 3:         │
│ Embryonic/Fetal  │───▶│ Juvenile         │───▶│ Mature Adult     │
│ Development      │    │ Critical Period  │    │ Lifecycle        │
└──────────────────┘    └──────────────────┘    └──────────────────┘
• Pcdhγ Culling         • NR2B -> NR2A Switch   • Active Bite Mandatory
• Depol. GABA Switch    • Neurosteroid Decay    • Oviposition Unlocked
• The Harrowing         • abGC Integration      • STC Consolidation


*   **Stage 1: Embryonic & Fetal Development (Frames 0 to 150):**
    *   *Genome Instantiation:* Initialize neural matrices with static weights ($-0.25$ to $0.25$)[cite: 2].
    *   *Pcdhγ Homophilic Culling:* Induce apoptosis across dense neuronal clusters lacking functional innervation, pruning spatial overcrowding before behavioral evaluation[cite: 2, 10].
    *   *Depolarizing GABA Switch:* Invert GABAergic polarity ($\text{NKCC1} > \text{KCC2}$) so early ambient GABA acts as an excitatory, trophic growth signal[cite: 2, 7].
    *   *The Harrowing:* Apply astrocyte eligibility audits to prune >80–90% of uncoordinated initial connections[cite: 2].
*   **Stage 2: Juvenile "Critical Period" (Frames 150 to 300):**
    *   *NMDA Subunit Transition:* Shift synaptic kinetics from NR2B (slow decay, wide coincidence window) to NR2A (fast decay, high precision), solidifying foundational sensorimotor pathways[cite: 4, 6, 7].
    *   *Inhibitory Maturation:* Scale down endogenous neurosteroids ($5\alpha,3\alpha\text{-THPROG}$), converting miniature inhibitory postsynaptic currents (mIPSCs) to fast kinetics[cite: 2].
    *   *Adult-Born Granule Cell (abGC) Integration:* Seed hyper-excitable immature GCs into the cognitive core to encode novel environmental features without catastrophic forgetting[cite: 7].
*   **Stage 3: Mature Adult Lifecycle (Frames 300+):**
    *   *Active Biomechanics Activation:* Enforce active jaw actuation (`OUT_BITE > 0.08` within a $\pm 60^\circ$ frontal arc) for caloric intake, disabling passive contact feeding[cite: 1, 2].
    *   *Reproductive Gating:* Unlock oviposition upon reaching $\ge 70\%$ stomach capacity, taxing $35\%$ of total ATP to produce incubating eggs[cite: 1, 2].
    *   *Synaptic Tagging and Capture (STC):* Consolidate transient eligibility tags into permanent synaptic weights only upon somatic capture of Plasticity-Related Proteins (PRPs) triggered by monoaminergic bursts[cite: 2, 4].

---

## 5. Phase 4: Diagnostic Telemetry, Tooling & Benchmarks

*   **Diagnostic Telemetry Suite:**
    *   Extend `TelemetryLogger` to record domain-specific Excitation-to-Inhibition (E/I) ratios, ambient GABA saturation, and local $[Ca^{2+}]_d$ transients to catch runaway excitotoxicity early[cite: 1, 2, 5].
    *   Monitor synaptic weight delta gradients ($\Delta W$) across hidden layers to diagnose exploding weights or NaN array states[cite: 2, 5].
    *   Log localized ATP depletion per node to verify that Astrocyte Capitalism balances metabolic burn against survival rewards[cite: 2, 5].
*   **Runner Modernization:**
    *   *`headless.py`:* Maintain in-process sequential evaluation (`step_visual()`, `step_cognitive()`, `step_motor()`) to avoid multi-process OS scheduling bottlenecks during evolutionary training[cite: 1, 2].
    *   *`headed.py`:* Upgrade GUI to render a three-panel anatomical display (Visual, Cognitive, Motor) and support attaching as a zero-copy shared-memory monitor[cite: 1, 2].
*   **Performance Benchmarking:**
    *   Profile the shared-memory circular buffer under Numba `@njit(fastmath=True, nogil=True)` to confirm zero dynamic allocations inside the fast electrical loop[cite: 1, 2].
    *   Profile inter-partition latency to ensure cross-domain data exchange completes within the sub-millisecond execution budget[cite: 1, 2].


