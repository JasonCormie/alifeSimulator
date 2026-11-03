# Neuro-Glial Artificial Life Engine: Biological & Neurological Glossary

This glossary documents the biological and neurological systems that have been actively modeled within the Neuro-Glial Worm Engine, translating complex organic functions into high-performance, C-compiled Numba arrays and data-oriented simulation loops.

---

### Part 1: Neurotransmitters & Neuromodulators

**Acetylcholine (ACh) (The Cognitive Conductor & REM Oscillator)**
* **Biological Function:** An excitatory and neuromodulatory transmitter essential for sustained attention, sensory gain modulation, synaptic plasticity, and memory encoding. Paradoxically, ACh levels surge during REM sleep to drive vivid dream consolidation while somatic motor commands are silenced.
* **Engine Implementation:** Modeled as `acetylcholine[0]` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). It acts as an active multiplier on sensory arrays and the global learning rate (`worm_lr`). High adenosine physically suppresses ACh, simulating fatigue-induced "brain fog." During REM sleep, ACh spikes to `1.0` while aminergic drivers are clamped to zero to enable offline memory consolidation.

**Adenosine (The Sleep Pressure Accumulator)**
* **Biological Function:** A purine nucleoside produced by the hydrolysis of ATP during neural metabolism. It accumulates in extracellular space throughout wakefulness, binding to inhibitory $A_1$ receptors (suppressing cortical and cholinergic wake centers) and excitatory $A_{2A}$ receptors (stimulating the sleep-active VLPO), progressively enforcing homeostatic sleep drive.
* **Engine Implementation:** Modeled as `adenosine_pool[0]` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). It increments by `0.2` each frame of wakefulness. Once it exceeds the DNA-defined threshold (`act_thresh`), it flips the `vlpo_state` switch to engage sleep coma. During sleep, it decays rapidly as metabolic waste is cleared.

**Allopregnanolone / $5\alpha,3\alpha\text{-THPROG}$ (The Juvenile Neurosteroid Plasticity Shield)**
* **Biological Function:** A potent endogenous neurosteroid synthesized from progesterone that acts as a positive allosteric modulator of $\text{GABA}_A$ receptors. Prolongs miniature inhibitory postsynaptic current (mIPSC) decay kinetics ($\tau_{\text{decay}} \approx 25\text{ ms}$) during early development, maintaining a broad temporal coincidence-detection window that protects juvenile circuits against premature synaptic freezing.
* **Engine Implementation:** Modeled as `thprog_level` in [core/physiology_engine.py:L324](file:///home/jason/projects/alife/core/physiology_engine.py#L324). Across the Stage 2 Juvenile Critical Period, it linearly scales down from $1.0$ to $0.0$ based on normalized developmental progress $\tau_2$, accelerating mIPSC decay toward crisp adult kinetics ($\tau_{\text{decay}} \approx 5\text{ ms}$) to tighten the temporal window for precise adult learning.

**ATP (Adenosine Triphosphate - Cellular Energy Currency)**
* **Biological Function:** The universal chemical energy currency of cellular metabolism. In the brain, the majority of ATP is expended to maintain electrochemical gradients via the $\text{Na}^+/\text{K}^+$-ATPase pump following action potentials, as well as for neurotransmitter synthesis and glial reuptake.
* **Engine Implementation:** Modeled implicitly through the organism's `stomach` and metabolic budget. Every action potential, synaptic transmission, and long-range axon incurs an energetic deduction. Astrocytes also pay an explicit ATP tax (`gaba_atp_tax`) to clear glutamate and synthesize GABA brakes in the synaptic cleft.

**Calcium ($Ca^{2+}$) (Action Potentials & Excitotoxicity)**
* **Biological Function:** An intracellular secondary messenger that rushes through voltage-gated calcium channels during action potentials to trigger vesicle fusion and transmitter exocytosis. Prolonged intracellular accumulation causes mitochondrial failure, protease activation, and necrotic excitotoxicity.
* **Engine Implementation:** Modeled via the `calcium` array in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). It spikes on somatic firing (`calcium_spike`) and decays linearly (`calcium_decay`). If local domain concentration crosses the lethal threshold of `2.0`, the neuron suffers physical necrosis (`neuron_health -= damage`).

**Dopamine (DA) (The Reward Prediction & Plasticity Gate)**
* **Biological Function:** A monoaminergic neuromodulator synthesized by the Ventral Tegmental Area (VTA) and Substantia Nigra. Signals reward prediction errors, confers incentive salience, and gates Long-Term Potentiation (LTP) by opening the molecular window for synaptic tagging.
* **Engine Implementation:** Modeled as `dopamine[0]` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Triggered as a global burst upon caloric ingestion (eating food). Acts as the essential "third factor" in the Neo-Hebbian STDP learning rule, converting transient eligibility tags (`node_traces`) into permanent synaptic weight modifications (`weights += dw`).

**Endocannabinoids / Anandamide (AEA) (The Retrograde Social Reinforcer)**
* **Biological Function:** Lipid neuromodulators synthesized on demand in postsynaptic membranes that travel retrogradely across the synapse to activate presynaptic CB1 receptors, modulating synaptic strength and reinforcing prosocial contact in mesolimbic circuits.
* **Engine Implementation:** Synthesized in response to concurrent oxytocinergic and dopaminergic activation during conspecific bot interactions. Depresses avoidance reflexes and reinforces approach steering toward social targets.

**GABA ($\gamma$-Aminobutyric Acid) (The Primary Inhibitory Brake)**
* **Biological Function:** The chief inhibitory neurotransmitter of the vertebrate central nervous system. Binds to ionotropic $\text{GABA}_A$ and metabotropic $\text{GABA}_B$ receptors to hyperpolarize the post-synaptic membrane, regulating network oscillation and preventing runaway excitation.
* **Engine Implementation:** Modeled as localized `ambient_gaba` across each domain in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Astrocytes dynamically release GABA into hyperactive domains to mathematically attenuate outgoing activations (`activation * (1.0 - gaba)`), functioning as an emergency metabolic brake against excitotoxic runaway.

**Glutamate (Glu) (The Primary Excitatory Driver & Plasticity Substrate)**
* **Biological Function:** The primary excitatory neurotransmitter of the central nervous system. Mediates fast point-to-point synaptic transmission via ionotropic AMPA receptors, gates associative Long-Term Potentiation through voltage-dependent NMDA receptors, and mediates complex sensory cascades via metabotropic receptors ($\text{mGluR}$).
* **Engine Implementation:** Governs the core forward-propagation loop in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Positive synaptic weights transmit glutamate excitation. In the retina, tonic dark glutamate release is inverted by specialized $\text{mGluR6-TRPM1}$ cascades to activate ON-bipolar pathways upon light exposure.

**Histamine (HA) (The Vigilance & Wake-Drive Aminergic Pillar)**
* **Biological Function:** Synthesized by histidine decarboxylase (HDC) in the tuberomammillary nucleus (TMN) of the hypothalamus. Projects broadly across the neuraxis to sustain wakefulness, increase cortical vigilance, and resist sleep pressure.
* **Engine Implementation:** Modeled within the Ascending Reticular Activating System (ARAS) as an aminergic wake driver that resists premature VLPO flip-flop transitions when metabolic hunger demands extended foraging.

**Lactate (The Astrocyte-Neuron Lactate Shuttle / ANLS)**
* **Biological Function:** An essential metabolic fuel produced by astrocytic aerobic glycolysis in response to glutamate uptake. Exported via monocarboxylate transporters (MCT1/4) and absorbed by neurons (MCT2) to sustain mitochondrial oxidative phosphorylation during intense cognitive activity.
* **Engine Implementation:** Modeled within the astrocytic syncytium (`syncytium_step`). Astrocytes shuttle lactate across Connexin 43/30 gap junctions from reserve-rich domains into energy-depleted, hyperactive neuronal neighborhoods to prevent cellular ATP exhaustion.

**Norepinephrine (NE) (The Alarm System & Glymphatic Pumping Engine)**
* **Biological Function:** Synthesized by the Locus Coeruleus (LC). During wakefulness, it acts as the primary fight-or-flight alarm, sensitizing the amygdala to threats and suppressing vegetative behavior. During slow-wave (NREM) sleep, it fires in synchronized infraslow pulses (~50 s rhythm) that drive vasomotor contractions, mechanically pumping cerebrospinal fluid to clear metabolic debris.
* **Engine Implementation:** Modeled as `norepinephrine[0]` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Spikes violently upon taking damage and decays slowly (`* 0.99`), decoupling panic from instantaneous pain. During NREM sleep, it transitions into a smooth infraslow sine wave that modulates the glymphatic clearance multiplier (`metabolic_waste *= max(0.2, 0.95 - (ne * 0.40))`).

**Nitric Oxide (NO) (The Gaseous Retrograde Volume Messenger)**
* **Biological Function:** A highly diffusible, membrane-permeable gaseous neurotransmitter synthesized on demand by neuronal nitric oxide synthase (nNOS) following calcium influx through active NMDA receptors. Bypassing standard vesicular exocytosis, it diffuses three-dimensionally through extracellular fluid and cell membranes to stimulate soluble guanylyl cyclase (sGC) in neighboring presynaptic boutons, accumulating cyclic GMP (cGMP) and driving heterosynaptic retrograde Long-Term Potentiation (LTP) across local volume microenvironments.
* **Engine Implementation:** Modeled via the `nitric_oxide` array and `no_step` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Triggered when postsynaptic calcium exceeds `0.4`, undergoing multi-domain isotropic spatial volume diffusion and exponential decay. Retrogradely amplifies presynaptic eligibility traces and LTP weight updates.

**Orexin / Hypocretin (The Homeostatic Wake Stabilizer & Hunger Driver)**
* **Biological Function:** Neuropeptides synthesized in the lateral hypothalamus that stabilize the wake state of the sleep-wake flip-flop switch, preventing sudden transitions into sleep while coordinating appetite and energetic expenditure.
* **Engine Implementation:** Modeled as `orexin_level` in [core/physiology_engine.py:L295](file:///home/jason/projects/alife/core/physiology_engine.py#L295). Calculated dynamically as the inverse of stomach fullness (`1.0 - (stomach[0] / max_stomach)`). High orexin acts as an arousal multiplier: it lowers firing thresholds, widens sensory detection envelopes, and prevents sleep onset during starvation.

**Oxytocin (OXT) (The Pro-Social Bonding & Fear Extinction Neuropeptide)**
* **Biological Function:** A nine-amino-acid peptide synthesized in the paraventricular and supraoptic hypothalamic nuclei. Stimulates mesolimbic anandamide synthesis to reinforce prosocial affiliation, recruits fast-spiking GABAergic interneurons in the amygdala (+200% local GABA release) to extinguish fear, and undergoes sequential enzymatic cleavage into long-lasting bioactive fragments ($\text{OT}(4\text{--}9)$ and $\text{MIF}-1$) that support multi-day social memory and modulate dopamine $D_2/D_4$ receptors.
* **Engine Implementation:** Allocated in organism cellular neurochemical buffers (`self.oxytocin` and `self.oxt_metabolite`). Triggered by conspecific sensory cues (`SMELL_BOTS_L`) and tactile bot collisions from [core/physics_engine.py](file:///home/jason/projects/alife/core/physics_engine.py). Directly suppresses amygdala-mediated panic (`idx_fear`), promoting collective schooling and social buffering.

**Potassium ($K^+$) (The Electrochemical Gradient & Spatial Buffering Ion)**
* **Biological Function:** The major intracellular cation responsible for maintaining negative resting membrane potential and repolarizing neurons following action potentials. Unchecked extracellular accumulation ($[K^+]_o$) depolarizes surrounding neurons, precipitating depolarization block and epileptic seizures.
* **Engine Implementation:** Governed by astrocytic spatial buffering in `syncytium_step`. Astrocytes siphon excess extracellular potassium via Kir4.1 channels and distribute it down electrochemical gradients across the syncytial Connexin 43/30 network to prevent localized seizure cascades.

**Satiety Peptides: CCK, Leptin, and Ghrelin (The Multi-Scale Energy Continuum)**
* **Biological Function:** Endocrine messengers coordinating energy balance across distinct timescales: Cholecystokinin (CCK) signals rapid postprandial gastric distension; Leptin provides long-term tonic information regarding total lipid reserves; Ghrelin acts as an episodic orexigenic peptide signaling gastric emptiness.
* **Engine Implementation:** Decomposes the unified scalar `stomach` into three operational layers: fast-decaying CCK (swallowing and meal termination), tonic Leptin (systemic caloric surplus gating oviposition), and pulsatile Ghrelin driving `orexin_level` surges to stimulate risky foraging.

**Serotonin (5-HT) (The Resilience, Patience & Pruning Modulator)**
* **Biological Function:** Synthesized by the brainstem Raphe Nuclei. Promotes behavioral inhibition, emotional resilience, and circadian entrainment. Phasic serotonergic signals drive Long-Term Depression (LTD) to weaken synaptic pathways associated with negative outcomes.
* **Engine Implementation:** Modeled as `serotonin[0]` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py) using a dual Tonic/Phasic architecture. Tonic baseline tracks solar illumination (`sun_intensity`) to resist sleep pressure. Upon taking physical trauma, Phasic serotonin surges, suppressing panic in the amygdala and subtracting synaptic weights (`w -= ltd`) to unlearn disadvantageous behaviors.

**Vesicular Zinc ($Zn^{2+}$) (The Activity-Dependent Antagonist)**
* **Biological Function:** Co-packaged with glutamate inside synaptic vesicles by the ZnT3 transporter, notably at hippocampal mossy fiber boutons. Co-released during intense high-frequency firing to non-competitively antagonize local NMDA receptors and voltage-gated calcium channels, acting as a homeostatic brake against excitotoxic runaway.
* **Engine Implementation:** Modeled in [core/cognitive_engine.py](file:///home/jason/projects/alife/core/cognitive_engine.py) as `zinc_pool` at mossy fiber boutons. Scaled dynamically with burst frequency, acting as a non-competitive attenuator on local NMDA receptor conductances during high-frequency hippocampal cascades.

---

### Part 2: Neural Structures & Organs

**Adult-Born Granule Cells (abGCs) (The Neurogenic Plasticity Reservoirs)**
* **Biological Function:** Immature neurons continuously generated within the adult subgranular zone of the dentate gyrus. During their critical integration window, abGCs display lower activation thresholds, enhanced LTP expression, and delayed GABAergic inhibition, enabling the encoding of novel sensory associations without catastrophic interference with older memories.
* **Engine Implementation:** Allocated to dedicated neurogenesis domains (Domains 6 and 9 / CORE2). During Stage 2 and adult life, abGCs maintain heightened excitability curves and elevated plasticity rates (`abgc_boost`), seamlessly assimilating novel environmental features.

**Ascending Reticular Activating System (ARAS)**
* **Biological Function:** A network of interconnected brainstem and hypothalamic nuclei (locus coeruleus, raphe nuclei, tuberomammillary nucleus, and cholinergic pedunculopontine nuclei) projecting to the thalamus and cortex to modulate global arousal, alertness, and sleep-wake transitions.
* **Engine Implementation:** An emergent multi-system circuit in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py) driven by the dynamic interactions among the Stomach (Orexin), the Amygdala (Threats/Norepinephrine), the Solar Vector (Tonic Serotonin), and the VLPO (Adenosine).

**Astrocytes (The Glial Capitalists & Syncytial Network)**
* **Biological Function:** Star-shaped glial cells that envelop synapses, regulate blood flow, clear neurotransmitters, provide lactate fuel, and physically prune idle connections. Astrocytes form a continuous cytoplasmic syncytium via Connexin 43/30 gap junctions.
* **Engine Implementation:** Modeled as spatial domain managers (`ASTROCYTE_DOMAINS`) executing the dual-router architecture. They monitor synaptic eligibility traces, enforce metabolic taxation ("Astrocyte Capitalism" where inactive nodes are starved into apoptosis), deploy ambient GABA brakes against hyperactive nodes, and diffuse spatial ions across `syncytium_step`.

**Dentate Gyrus (DG) & Granule Cells (The Pattern Separation Sieve)**
* **Biological Function:** The primary input station of the hippocampal formation. Granule cells exhibit hyperpolarized resting potentials ($\approx -75\text{ mV}$), slow membrane time constants, and powerful feedback inhibition, enforcing extreme firing sparsity (1%–10% active cells) to perform pattern separation—transforming overlapping sensory cues into orthogonal neural representations.
* **Engine Implementation:** Implemented as biophysics type `b_type == 3` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py) and continuous integrate-and-fire equations in [core/cognitive_engine.py](file:///home/jason/projects/alife/core/cognitive_engine.py). Enforces hyperpolarized baseline $V_m$, membrane time constant $\tau_m \approx 15.1\text{ ms}$, and lateral feedback inhibition to ensure high-fidelity pattern separation.

**Grey Matter Reflex Interneurons (The Instantaneous Survival Shunts)**
* **Biological Function:** Short-axon local interneurons (Golgi Type II) situated in the spinal cord and peripheral ganglia that form direct monosynaptic and disynaptic reflex arcs, bypassing cerebral cognition to execute instant somatic withdrawal from noxious stimuli.
* **Engine Implementation:** Modeled as Type 0 neurons (`blueprint.neuron_type == 0`) strictly bounded by Cajal's spatial wiring limits ($r_{max} \le 18.0$). Directly wire tactile afferents (`idx_touch_l`, `idx_touch_r`) into motor actuator pools, executing sub-millisecond obstacle and predator avoidance while respecting Blood-Brain Barrier isolation.

**Hilar Mossy Cells (The Adaptive-Threshold Excitatory Hubs)**
* **Biological Function:** Large multipolar excitatory neurons located in the hilus of the dentate gyrus that receive input from granule cells and project broadly back to both ipsilateral and contralateral GCs and inhibitory basket cells. Crucial for modulating the dynamic balance of dentate gyrus excitability.
* **Engine Implementation:** Modeled as biophysics type `b_type == 4` using Exponential Integrate-and-Fire (EIF) dynamics in [core/cognitive_engine.py](file:///home/jason/projects/alife/core/cognitive_engine.py). Implements dynamic adaptive spike thresholds ($\theta_{MC}$) that elevate during sustained bursts, preventing depolarization block while driving wide-field basket-cell feedback inhibition.

**Müller Glia (The Retinal Light Guides & Metabolic Custodians)**
* **Biological Function:** The predominant radial glial cells of the retina, spanning from the inner limiting membrane to the photoreceptor layer. They act as living optical fiber cables that funnel light through the retinal layers with minimal scattering, while rapidly clearing extracellular glutamate and recycling taurine.
* **Engine Implementation:** Embedded within the Visual Partition. Bypasses standard multi-layer syncytial diffusion to provide accelerated, localized glutamate and metabolic waste clearance for the analog retinal array, preserving high-speed visual processing.

**Retinal Photoreceptors & Outer Plexiform Layer (The Analog Sensory Transducers)**
* **Biological Function:** Vertebrate photoreceptors (rods and cones) and horizontal cells that do not fire discrete all-or-nothing action potentials, but instead generate continuous, analog graded membrane potentials proportional to absorbed photon flux.
* **Engine Implementation:** Modeled as biophysics type `b_type == 1` (`ANALOG_RETINA`) in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Replaces discrete LIF spike clipping with continuous membrane voltages driven directly by 3D analytical raycasts from [core/vision_engine.py](file:///home/jason/projects/alife/core/vision_engine.py).

**Starburst Amacrine Cells (SACs) (The Directional Motion Selectivity Computron)**
* **Biological Function:** Retinal interneurons with radially symmetric dendrites that corelease two neurotransmitters with drastically different kinetics: rapid excitatory Acetylcholine ($\tau \approx 5.5\text{ ms}$) and delayed inhibitory GABA ($\tau \approx 54.2\text{ ms}$). This kinetic disparity computes the directional selectivity of moving visual stimuli directly on the retina.
* **Engine Implementation:** Modeled as biophysics type `b_type == 2` (`SAC_AMACRINE`) in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Evaluates dual-transmitter kinetics across neighboring retinotopic nodes, calculating motion vectors (predator looming vs. food trajectory) without requiring algorithmic shortcuts or central cortical delay lines.

**Superior Colliculus (SC) / Optic Tectum (Superficial, Intermediate & Deep Layers)**
* **Biological Function:** A multi-layered midbrain sensorimotor structure that transforms visual and multisensory space into coordinates for orienting and escape movements:
  * *Superficial SC (sSC):* Exclusively retinorecipient visual sensory layer specialized for rapid motion detection and looming shadow discrimination.
  * *Intermediate SC (iSC):* Multisensory integration switchboard that merges visual, acoustic, and somatosensory inputs, gating attentional priority.
  * *Deep SC (dSC):* Motor output and premotor command layer driving ballistic orienting turns, avoidance maneuvers, and rapid escape flinches.
* **Engine Implementation:** Modeled via distinct biophysical profiles in [models/organism.py](file:///home/jason/projects/alife/models/organism.py) and [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py): `SSC_SUPERFICIAL` (Type 6), `ISC_INTERMEDIATE` (Type 7), and `DSC_DEEP` (Type 8). Distributed across dedicated astrocyte domains with laminar synaptic filtering.

**The Amygdala (BLA & CeA - Threat, Trauma & Fear-Freeze Processing)**
* **Biological Function:** An almond-shaped complex of limbic nuclei deep in the temporal lobes that processes fearful and threatening stimuli, mediates fear conditioning, and triggers autonomic and somatic survival reflexes. The Basolateral Amygdala (BLA) integrates polymodal exteroceptive threat cues (visual looming, predator scent), while the Central Amygdala (CeA) serves as the primary autonomic and somatic motor output orchestrating systemic fear-freeze immobility and sympathetic arousal.
* **Engine Implementation:** Architecturally split into `idx_amygdala_bla` (Node 12) and `idx_amygdala_cea` (Node 20) in [models/organism.py](file:///home/jason/projects/alife/models/organism.py) and [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). In Section 2.5 of `brain_step()`, threat evaluation computes `base_threat = max(cea_activity, pain_signal)` reading actual post-synaptic action potentials from the Central Amygdala (`activations[idx_amygdala_cea]`) and nociceptive pain signals, rather than raw sensory inputs. Subcortical trauma reflex pulses clear transiently to prevent multi-step latching across brain integration substeps. When effective threat exceeds threshold, panic suppresses feeding and exploratory foraging through physiological ambient GABA release (`ambient_gaba`) in hypothalamic domains and direct interoceptor inhibition, strictly preserving the integrity of raw sensory `inputs` buffers. Insulated from ambient GABA shutdown by a specialized astrocytic microenvironment (`fear_domains_mask`) so predator alarms stay alert even during high background GABA tone.

**The Central Pattern Generator (CPG) (Node 42 - Rhythmic Locomotion)**
* **Biological Function:** Biological neural circuits capable of producing rhythmic patterned motor outputs (such as crawling, walking, or swimming) autonomously, without requiring rhythmic sensory input or cortical command loops.
* **Engine Implementation:** Dedicated pacemaker node `idx_cpg` (Node 42) residing directly within the Motor Hub. Executes a biological sinusoidal burst oscillator that continuously pulses positive and negative voltages, allowing organisms to generate coordinated, serpentine crawling gaits without sensory jitter.

**The Hypothalamus (Homeostatic Anchor & Metabolic Command)**
* **Biological Function:** The master neuroendocrine control center coordinating metabolic homeostasis, hunger, satiety, circadian rhythms, and visceral autonomic functions.
* **Engine Implementation:** Modeled via the explicit `idx_hunger` and `idx_sated` nodes, reading real-time gut states from the `stomach` array. Acts as a counterweight to the Amygdala, capable of overriding fear protocols when starvation reaches critical levels (risk-sensitive foraging).

**The Locus Coeruleus (The Alarm Bell)**
* **Biological Function:** A principal noradrenergic nucleus in the dorsal pons responsible for mediating physiological responses to panic, vigilance, and environmental stress.
* **Engine Implementation:** Handled within [systems/simulator.py](file:///home/jason/projects/alife/systems/simulator.py) during damage delta evaluation, translating physical damage into massive, slowly decaying spikes in the `norepinephrine[0]` array.

**The Raphe Nuclei (The Patience & Mood Center)**
* **Biological Function:** Brainstem nuclei that synthesize and distribute Serotonin throughout the central nervous system, modulating mood, impulse control, and circadian tone.
* **Engine Implementation:** Handled implicitly alongside the Locus Coeruleus, establishing the baseline Tonic Serotonin curve linked to solar illumination and intercepting damage deltas to trigger Phasic LTD weight subtractions.

**The Suprachiasmatic Nucleus (SCN) (The Master Circadian Clock)**
* **Biological Function:** A hypothalamic nucleus situated directly above the optic chiasm. Houses the master autonomous molecular clock entrained by daylight via the retinohypothalamic tract, synchronizing diurnal physiological rhythms with the environmental day-night cycle.
* **Engine Implementation:** Modeled as sensory node `idx_scn` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). In Section 2.8 of `brain_step()`, photic entrainment integrates and averages photon flux strictly across living, curriculum-unlocked retinal photoreceptors (`allowed_node_mask[n] and neuron_health[n] > 0.0`), preventing locked Tier 0/1 organisms or blind organisms with necrotic eyes from entraining circadian phase or synthesizing tonic serotonin. Synchronizes circadian phase with diurnal illumination, drives baseline tonic serotonin, and calibrates the onset of nocturnal sleep pressure.

**The Tuberomammillary Nucleus (TMN) (The Histaminergic Wakefulness Pillar)**
* **Biological Function:** A cluster of histaminergic neurons in the posterior third of the hypothalamus that projects widely to the cerebral cortex and thalamus, providing crucial tonic excitatory drive to maintain consciousness and behavioral arousal during wakefulness.
* **Engine Implementation:** Modeled within the Ascending Reticular Activating System (ARAS) as an aminergic node counter-balancing the VLPO. Its output prevents daytime sleepiness during starvation by providing sustained arousal support alongside orexin.

**The Ventrolateral Preoptic Nucleus (VLPO) (The Sleep Switch)**
* **Biological Function:** A cluster of GABAergic and galaninergic neurons in the anterior hypothalamus that promotes sleep by directly inhibiting the major ascending monoaminergic and cholinergic arousal systems (LC, Raphe, TMN).
* **Engine Implementation:** Modeled as boolean `vlpo_state[0]`. Operates as a mutual-inhibition flip-flop switch triggered when `adenosine_pool` exceeds threshold. When active, it deploys `1.0` ambient GABA across neural domains, enforcing sleep paralysis and initiating the nocturnal glymphatic flush.

**Touch Reflex Bilateral Sensory Arrays (TOUCH_L & TOUCH_R)**
* **Biological Function:** Bilateral mechanoreceptive whiskers or rostral setae flanking the head that detect physical contacts and obstacles on either side of the body, driving monosynaptic directional motor flinches to steer away from barriers or predators.
* **Engine Implementation:** Sensory nodes `idx_touch_l` and `idx_touch_r` in `blueprint.reflex_sensors` mapped directly to motor actuators via the spinal reflex bypass mask in [models/organism.py](file:///home/jason/projects/alife/models/organism.py). Whiskers illuminate cyan on the client canvas upon physical contact.

---

### Part 3: Physiological Mechanics

**Active Biomechanics Maturation Gate (The Caloric Survival Threshold)**
* **Biological Function:** The ontogenetic transition from passive, maternal/yolk-dependent nutrient absorption during embryonic development to self-directed, active motor predation and chewing in juvenile and adult stages.
* **Engine Implementation:** Enforced in [core/physics_engine.py:L604](file:///home/jason/projects/alife/core/physics_engine.py#L604). For organisms in Stage 1 Embryo (`frames_lived < gene_embryonic_dur`), food contact within mouth range passively increments calories. Upon entering Stage 2 Juvenile (`frames_lived >= gene_embryonic_dur`), passive feeding is disabled: caloric intake strictly requires active muscular jaw actuation (`OUT_BITE > 0.08` within a frontal $\pm 60^\circ$ mouth arc).

**Astrocyte Capitalism & Apoptotic Starvation (Glial Resource Allocation)**
* **Biological Function:** Astrocytic energy distribution follows competitive trophic rules: glia preferentially allocate metabolic substrates (glucose, lactate, ATP) to synapses and neurons that demonstrate coordinated, functional activity. Inactive or uncoordinated cells are metabolically starved, accumulating cellular damage until apoptotic cascades are triggered.
* **Engine Implementation:** Enforced across the `ASTROCYTE_DOMAINS` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Astrocytes evaluate local eligibility traces and coordination; nodes failing to maintain minimal activation have their energy ration cut, inducing progressive health decay (`neuron_health -= decay`) and eventual structural culling.

**Biophysical Fire Door Protocol (Syncytial Excitotoxicity Quarantine)**
* **Biological Function:** Astrocytic gap junction channels (Connexin 43/30) allow free intercellular passage of small molecules and ions. However, during acute trauma, focal ischemia, or excessive calcium influx, gap junctions rapidly uncouple (close) via phosphorylation and calcium-dependent gating. This acts as a biological "fire door," quarantining the damaged region to prevent toxic calcium waves from spreading to healthy neural tissue.
* **Engine Implementation:** Enforced inside `syncytium_step` in [core/physiology_engine.py:L208](file:///home/jason/projects/alife/core/physiology_engine.py#L208). If a domain's intracellular calcium exceeds the seizure threshold (`domain_calcium > p_seiz_thresh`) or local Norepinephrine exceeds $0.5$, gap junction diffusion between that domain and its neighbors is immediately severed (`continue`), isolating excitotoxicity while volume-transmitted messengers diffuse freely.

**Depolarizing GABA Switch ($\text{NKCC1} \rightarrow \text{KCC2}$ Inversion)**
* **Biological Function:** In the embryonic brain, high expression of the $\text{Na}^+\text{-K}^+\text{-2Cl}^-$ cotransporter (NKCC1) accumulates intracellular chloride ($[Cl^-]_i$). Consequently, GABA binding opens chloride channels and causes chloride efflux, depolarizing the membrane and acting as an excitatory, trophic growth factor. Around birth, developmental upregulation of the $\text{K}^+\text{-Cl}^-$ cotransporter (KCC2) extrudes intracellular chloride, shifting the chloride reversal potential negative and establishing GABA's mature hyperpolarizing inhibitory role.
* **Engine Implementation:** Modeled as continuous developmental polarity in [core/physiology_engine.py:L582](file:///home/jason/projects/alife/core/physiology_engine.py#L582). During Stage 1 (`frames_lived < gene_embryonic_dur`), GABAergic transmission is multiplied by a transitioning scalar ($+1.0 \rightarrow 0.0 \rightarrow -1.0$), transforming early chaotic GABA from a developmental growth driver into the mature hyperpolarizing inhibitory brake.

**Dream Hallucinations (Offline Consolidation)**
* **Biological Function:** Spontaneous reactivation of recent waking neuronal firing patterns during sleep, driving Long-Term Potentiation (LTP) without external sensory input.
* **Engine Implementation:** During REM sleep, quiet neurons with strong lingering `node_traces` from daytime activity experience spontaneous stochastic spikes (`activations[i] = 1.0`). Driven by elevated Acetylcholine, this engages the Hebbian learning loop, permanently wiring daytime survival experiences into baseline synaptic weights.

**Glymphatic Vasomotion (The Infraslow Rhythm)**
* **Biological Function:** The rhythmic expansion and contraction of cerebral blood vessels during deep slow-wave sleep, acting as an active mechanical pump to drive cerebrospinal fluid through the interstitial space and flush away neurotoxic metabolic waste.
* **Engine Implementation:** During NREM sleep, `norepinephrine[0]` transitions from its awake panic role into a smooth, infraslow sine wave (`math.sin(coma_counter * 0.05)`). Metabolic waste clearance is driven dynamically as the wave crests (`metabolic_waste *= max(0.2, 0.95 - (ne * 0.40))`), creating a pulsing, biological washing cycle.

**NMDA Receptor Subunit Transition ($\text{NR2B} \rightarrow \text{NR2A}$ Switch)**
* **Biological Function:** Immature synapses are enriched in NR2B subunits, which exhibit slow deactivation kinetics ($\tau \approx 300\text{ ms}$), providing a generous temporal coincidence-detection window that promotes robust Long-Term Potentiation (LTP). During the juvenile critical period, sensory experience drives activity-dependent incorporation of NR2A subunits with rapid deactivation kinetics ($\tau \approx 50\text{ ms}$), restricting the coincidence window and stabilizing mature circuits.
* **Engine Implementation:** Modeled as `nr2a_maturation` in [core/physiology_engine.py:L310](file:///home/jason/projects/alife/core/physiology_engine.py#L310). Across Stage 2, it linearly scales from $0.0$ to $1.0$, shortening the synaptic coincidence window between pre- and post-synaptic activations and locking in mature sensorimotor mappings.

**Ontogenetic "Stages of Life" & Evolvable Adolescence (Neoteny)**
* **Biological Function:** The temporal progression of an organism through distinct developmental phases: Stage 1 (Embryonic/Fetal development: morphogenesis, dense initial connectivity, apoptosis), Stage 2 (Juvenile Critical Period: heightened synaptic plasticity, malleable NMDA kinetics, sensorimotor tuning), and Stage 3 (Mature Adulthood: stabilized circuits, active feeding, reproduction). Evolutionary variation in the duration of adolescence (**neoteny**) allows prolonged behavioral plasticity at the cost of delayed reproductive maturity.
* **Engine Implementation:** Governed by evolvable genes `physio_dna[18]` (Gene 18: Embryonic Duration) and `physio_dna[19]` (Gene 19: Juvenile Duration). All ontogenetic transition curves (GABA polarity, NMDA subunit composition, neurosteroid tone, jaw feeding mechanics, oviposition readiness) are dynamically normalized by individual progress $\tau$, enabling natural selection to discover lineages with either prolonged juvenile learning or precocious adult reproduction.

**Pcdhγ Homophilic Apoptotic Culling (Density-Dependent Apoptosis)**
* **Biological Function:** Clustered Gamma-Protocadherins ($\text{Pcdh}\gamma$) mediate homophilic cell-to-cell adhesion. When identical isoforms bind between neighboring neurons, they trigger intracellular signaling cascades (Akt phosphorylation) that inhibit the pro-apoptotic protein Bax. Neurons in overly dense clusters lacking functional synaptic innervation fail to receive sufficient survival signals and undergo programmed cell death (apoptosis), eliminating structural crowding.
* **Engine Implementation:** Implemented via `apply_pcdh_culling` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Before behavioral simulation begins, neurons in overcrowded local neighborhoods exceeding `crowd_capacity` that fail homophilic biophysics matching have their somatic health zeroed (`neuron_health = 0.0`), pruning excess spatial density.

**Phototransduction Dark Current & Sign Inversion Cascade**
* **Biological Function:** Unlike conventional sensory receptors, vertebrate photoreceptors are depolarized in the dark by a continuous inward sodium/calcium current ("the dark current") supported by cGMP-gated channels, constantly releasing glutamate. Light activates rhodopsin, triggering a PDE cascade that hydrolyzes cGMP, closes cation channels, and hyperpolarizes the cell (reducing glutamate release). ON-bipolar cells express the metabotropic receptor mGluR6, which keeps TRPM1 channels closed in the dark; light-induced glutamate reduction relieves this inhibition, depolarizing ON-bipolars.
* **Engine Implementation:** Modeled through the coupling of [core/vision_engine.py](file:///home/jason/projects/alife/core/vision_engine.py) and [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Photoreceptors maintain high baseline activation in darkness; photon reception induces graded hyperpolarization. The sign-inverting mGluR6 cascade (`sig_mglur6 = 1.0 - signals[j]`) flips this reduction into positive depolarization for downstream ON-bipolar channels.

**Spike-Frequency Adaptation (SFA) (Intrinsic Rate Regulation)**
* **Biological Function:** A reduction in a neuron's firing rate in response to a constant, sustained depolarizing stimulus, mediated by calcium-activated potassium currents ($I_{K,Ca}$) and slow inactivation of sodium channels. Prevents metabolic exhaustion and allows neurons to signal transient changes rather than steady states.
* **Engine Implementation:** Modeled as `sfa_decay` and `sfa_step` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Every time a neuron fires, its personal threshold is incremented by an adaptive offset ($\theta_{SFA}$), requiring progressively stronger inputs to maintain firing and preventing excitotoxic runaway.

**Synaptic Homeostasis Hypothesis (SHY) Downscaling (Nocturnal Energy Reset)**
* **Biological Function:** During wakefulness, widespread synaptic potentiation causes net increases in synaptic strength, consuming unsustainable amounts of cellular energy and saturating neural capacity. During slow-wave (NREM) sleep, spontaneous synchronized slow oscillations trigger generalized, proportional synaptic downscaling, restoring baseline metabolic demand while preserving relative differences in synaptic weight (memory traces).
* **Engine Implementation:** Modeled in [core/physiology_engine.py:L1039](file:///home/jason/projects/alife/core/physiology_engine.py#L1039). During deep NREM sleep, non-zero synaptic weights undergo global proportional downscaling (`weights *= 0.999`), reducing systemic metabolic drain and preventing weight saturation without corrupting learned behavioral topologies.

**Synaptic Tagging and Capture (STC) (Consolidation of Transient Plasticity)**
* **Biological Function:** The two-phase model of long-term memory formation. Weak synaptic activation sets a localized, transient "synaptic eligibility tag" but cannot trigger gene transcription. Strong, emotionally salient stimuli trigger monoaminergic (dopamine/norepinephrine) bursts that initiate somatic transcription of Plasticity-Related Proteins (PRPs). Diffusing PRPs are "captured" only by tagged synapses, converting transient potentiation into persistent structural memory.
* **Engine Implementation:** Modeled via the `synaptic_tags` array in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Hebbian co-activity sets local synaptic tags ($0.0 \rightarrow 1.0$) that decay over time. When a global dopamine burst (reward) or serotonin/norepinephrine surge occurs, available somatic PRPs consolidate the tagged synapses into permanent synaptic `weights`.

**The Harrowing (Astrocytic Synaptic Pruning Audit & Phylogenetic Ancestor Protection)**
* **Biological Function:** During late embryonic and early postnatal development, astrocytes and microglia extend processes to audit newly formed synapses. Synapses with low activity, poor temporal coordination, or insufficient eligibility markers are engulfed and phagocytosed, pruning >80% of initial chaotic connections to uncover an efficient functional connectome while strictly preserving ancestral phylogenetic circuits and vital survival reflex arcs.
* **Engine Implementation:** Executed by `apply_the_harrowing` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py) at the culmination of Stage 1 (`frames_lived == int(gene_embryonic_dur)`). Astrocytes audit all non-protected synapses. Crucially, incorporates **Phylogenetic Ancestor Protection** (`phylogenetic_mask` / `protected_nodes_mask`): synapses between ancestral nodes unlocked in earlier curriculum stages, as well as hardwired reflex arcs, are immune from harrowing apoptosis (`is_protected = is_ancestral or is_reflex`). Non-protected connections with coordination indices below `min_coordination` ($0.04$) or tag levels below $0.05$ have their weights permanently tombstoned to $0.0$, culling uncoordinated initial synaptogenesis without corrupting inherited ancestral behaviors (phototaxis, chemotaxis, reflex withdrawals).

**The REM Split & REM Atonia (Dreaming & Motor Paralysis)**
* **Biological Function:** The paradoxical state of sleep where the brain becomes as electrically active as wakefulness (high ACh) to consolidate memories, while monoamines (NE/5-HT) are completely silenced, and somatic motor neurons in the spinal cord are hyperpolarized by glycine and GABA (Atonia) to prevent dream enactment.
* **Engine Implementation:** Triggered during deep sleep cycles (`coma_counter[0] > 200`). Acetylcholine surges to `1.0`, while `norepinephrine[0]` and `serotonin[0]` are clamped to `0.0`. Motor domains are selectively clamped with `1.0` ambient GABA to prevent thruster movement during dream replay.

**2.5D Isometric Multi-Card Brain Topology (The PCI Daughterboard Architecture)**
* **Biological / Neuromorphic Function:** Biological brains mitigate axonal wire length and volume constraints by folding neural sheets into stacked cortical columns, laminar layers, and subcortical nuclei. In neuromorphic hardware, this is mirrored by a modular printed circuit board architecture: a horizontal subcortical motherboard chassis hosting upright vertical daughterboards connected via high-density edge connectors.
* **Engine Implementation:** Defined in `topology_2_5d` in [species_org_v10.json](file:///home/jason/projects/alife/species_org_v10.json) and executed in [models/organism.py](file:///home/jason/projects/alife/models/organism.py). Features a compacted $16 \times 16$ Motherboard (nodes 768..1023) and three $16 \times 16$ vertical daughterboards (`CARD_VIS_L`, `CARD_VIS_R`, `CARD_COG_DG`, 256 nodes each). Inter-board axonal distances are strictly evaluated via 16-pin connector buses along the West, East, and North board perimeters, eliminating non-physical coordinate tunneling while reducing Euclidean wiring tax by 4x on the compacted chassis.

**Ghost Slots (Subcortical Bus & Connector Pin Forensics)**
* **Biological / Neuromorphic Function:** In modular systems, isolating or uncoupling a specialized peripheral board allows engineers to observe the baseline throughput, timing, and calcium dynamics of the underlying subcortical bus without cortical feedback noise.
* **Engine Implementation:** Real-time visual toggling (`[1]`, `[2]`, `[3]`, `[0]`) in [runners/headed.py](file:///home/jason/projects/alife/runners/headed.py). Toggling off a daughterboard hides all vertical nodes ($Z > 0$) while illuminating the 16 base connector pins in gold along the motherboard edge alongside a floating callout badge, indicating live slot bus traffic and intracellular calcium dynamics.

**The 20-Gene Unified Physiology Genome (`physio_dna`)**
* **Biological Function:** In addition to structural synaptic connectivity (the connectome), neurobiological function is governed by an organism's endocrine, metabolic, and biophysical profile (the genome). Evolving these continuous physiological traits alongside synaptic weights allows natural selection to tune learning rates, stress responses, developmental timing, and metabolic trade-offs to ecological niches.
* **Engine Implementation:** Encoded as a contiguous 1D `float64` array (`physio_dna`) of length 20, appended directly to the synaptic weight matrix in the organism's DNA vector. Every allele is subjected to continuous mutation (`mutate_dna`) clamped within `[physio_min, physio_max]`:
  * **Gene 0 (`physio_dna[0]` - Hebbian Learning Rate):** Neo-Hebbian STDP potentiation update multiplier ($\eta$).
  * **Gene 1 (`physio_dna[1]` - Dopamine Decay Tax):** Astrocyte synaptic maintenance decay rate on unreinforced weights.
  * **Gene 2 (`physio_dna[2]` - CPG Pacemaker):** Basal period of sinusoidal central pattern generator locomotion.
  * **Gene 3 (`physio_dna[3]` - Basal Metabolism):** Baseline somatic ATP drain consumed per frame of life.
  * **Gene 4 (`physio_dna[4]` - Astrocyte Refill Cost):** Caloric tax deducted from stomach reserves to synthesize vesicular GABA.
  * **Gene 5 (`physio_dna[5]` - Cellular Heal Multiplier):** Cellular somatic repair rate during sleep and recovery phases.
  * **Gene 6 (`physio_dna[6]` - Excitotoxic Damage Rate):** Somatic health penalty inflicted when intracellular calcium exceeds apoptosis thresholds.
  * **Gene 7 (`physio_dna[7]` - GABA Start Threshold):** Intracellular calcium threshold triggering active astrocytic GABA exocytosis.
  * **Gene 8 (`physio_dna[8]` - GABA Action Multiplier):** Suppressive shunting factor of ambient GABA on postsynaptic currents.
  * **Gene 9 (`physio_dna[9]` - Apoptosis Calcium Threshold):** Lethal intracellular calcium concentration initiating caspase-dependent cell death.
  * **Gene 10 (`physio_dna[10]` - Activation Threshold):** Depolarization threshold required for excitatory nodes to fire action potentials ($V_{\text{thresh}}$).
  * **Gene 11 (`physio_dna[11]` - Global Feedback Inhibition):** Scaling coefficient for central interneuron lateral feedback inhibition.
  * **Gene 12 (`physio_dna[12]` - Gasp Locomotor Fuel Cost):** Minimum remaining vesicle threshold permitting emergency gasping locomotion under exhaustion.
  * **Gene 13 (`physio_dna[13]` - Gasp Locomotor Action Cost):** Minimum neural trace activity threshold permitting emergency gasping locomotion.
  * **Gene 14 (`physio_dna[14]` - Adult Neurogenesis Probability):** Basal probability of nascent granule cell sprouting during NREM deep sleep.
  * **Gene 15 (`physio_dna[15]` - Adult Neurogenesis Trophic Demand):** Local astrocytic metabolic demand required to trigger neurogenic division.
  * **Gene 16 (`physio_dna[16]` - GABA Fear Threshold):** Amygdalar CeA activation threshold triggering pan-cortical ambient GABA freezing.
  * **Gene 17 (`physio_dna[17]` - Hunger Fear Override):** Hypothalamic hunger drive strength required to disinhibit the amygdala and force risk-seeking foraging.
  * **Gene 18 (`physio_dna[18]` - Embryonic Stage Duration):** Total frame duration of Stage 1 embryonic morphogenesis (Pcdh culling & Harrowing audit).
  * **Gene 19 (`physio_dna[19]` - Juvenile Stage Duration):** Total frame duration of Stage 2 juvenile critical period (NR2B $\rightarrow$ NR2A maturation).

**Biophysics Profile Taxonomy (`PROFILE_MAP` / `node_biophysics_type`)**
* **Biological / Neuromorphic Function:** Real brains are not homogeneous networks of identical integrate-and-fire units; specialized neural subclasses exhibit radically different membrane kinetics, neurotransmitter phenotypes, firing thresholds, and adaptation dynamics. The engine classifies every neuron into one of 9 discrete biophysical profiles:
  * **Type 0 (`CANONICAL_LIF`):** Canonical Leaky Integrate-and-Fire neuron with exponential voltage decay, standard threshold spiking ($V_{\text{thresh}}$), and relative refractory lockout. Represents default cortical and subcortical interneurons.
  * **Type 1 (`ANALOG_PHOTORECEPTOR`):** Graded analog retinal photoreceptors. Non-spiking sensory transducers operating via a constitutive inward dark current that produces continuous graded potentials ($0.0$ to $1.0$). Displays photic hyperpolarization under illumination without action potentials or refractory lockout.
  * **Type 2 (`SAC_DUAL_TRANSMITTER`):** Starburst Amacrine Cells (SACs). Specialized retinal interneurons that co-package and co-release excitatory acetylcholine (ACh) and inhibitory GABA to compute directional optical flow and motion vectors.
  * **Type 3 (`DG_GRANULE_CELL`):** Dentate Gyrus Granule Cells. Highly hyperpolarized hippocampal principal neurons maintaining ultra-sparse population coding ($1\text{--}10\%$) for episodic memory pattern separation. Modulated by vesicular zinc co-release, NR2B-to-NR2A critical period maturation, and adult neurogenesis (abGC hyper-excitability). Direct $DG \rightarrow DG$ recurrent excitation is permanently zeroed in the connectome to prevent epileptic seizures.
  * **Type 4 (`HILAR_MOSSY_CELL`):** Hippocampal Hilar Mossy Cells. Excitatory interneurons in the hilus governed by Exponential Integrate-and-Fire (EIF) dynamics with rapid adaptive spike fatigue. Mediates indirect recurrent excitation to granule cells while driving wide-field basket-cell lateral inhibition across neighboring Dentate Gyrus domains.
  * **Type 5 (`CPG_BURST_OSCILLATOR`):** Locomotor Central Pattern Generator (CPG) Pacemaker Neurons. Endogenous burst oscillators generating undulatory motor rhythms with rapid onset and slow fatigue recovery. Ascending efferent projections into the hippocampus and retinas are structurally blocked to isolate cognitive circuits from locomotor chatter.
  * **Type 6 (`SC_WFV_LOOMING`):** Superior Colliculus Wide-Field Vertical (WFV) Looming Detectors. Superficial tectal neurons equipped with non-linear dendritic coincidence detection tuned to detect accelerating visual expansion (approaching aerial predators). Direct projections to motor actuators and `OUT_BITE` are strictly blocked ($0.0$), forcing threat avoidance to route through intermediate premotor or amygdalar circuits.
  * **Type 7 (`SC_PREMOTOR_VECTOR`):** Superior Colliculus Intermediate/Deep Premotor Burst Neurons ($d\text{SC}$). Tectal command neurons that translate sensory spatial error vectors into ballistic motor bursts. Directly drives motor actuators (`OUT_L`, `OUT_R`, `OUT_M`), while ascending connections to the hippocampus are blocked to preserve pattern separation. Allows inhibitory corollary discharge to visual layers while blocking excitatory feedback.
  * **Type 8 (`SC_FIXATION_OPN`):** Superior Colliculus Omnipause Neurons (OPNs). Brainstem/tectal gating interneurons that exhibit spontaneous tonic pacemaking ($1.0$) during quiet visual fixation, clamping motor burst neurons to suppress saccadic jitter. Forms a reciprocal push-pull circuit with `SC_PREMOTOR_VECTOR`; disinhibited when salient targets or looming threats break the fixation clamp.
* **Engine Implementation:** Defined in [models/organism.py](file:///home/jason/projects/alife/models/organism.py) via `PROFILE_MAP` and stored per neuron in `blueprint.node_biophysics_type`. Enforced in structural connectome synthesis via `_build_anatomy_mask()` and executed natively inside the Numba `brain_step()` kernel in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py).

**Thalamic Sensory Gating & Retinotopic Blindfold**
* **Biological Function:** During sleep, thalamocortical relay circuits enter burst-firing hyperpolarization that decouples the cerebral cortex from incoming external sensory streams, insulating sleep continuity and fragile memory consolidation loops from ambient sensory disturbance.
* **Engine Implementation:** Enforced in Section 8.5 of `brain_step()` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). When `is_asleep` is active (`vlpo_state[0] > 0`), thalamic gating zeroes nociceptive pain inputs (`idx_pain_l`, `idx_pain_r`) and systematically blanks all 64 nodes of each compound retinotopic eye array (nodes `0..63` for `EYE_L`, nodes `256..319` for `EYE_R`). Blinding all 128 photoreceptors prevents waking photon influx across the visual field from destabilizing sleep states, corrupting circadian phase, or triggering premature waking.

**Thermoregulatory Sleep Gating (Thermal Sensor Modulation & Hypothermia Arousal)**
* **Biological Function:** Environmental temperature strongly gates sleep architecture. Moderate cold promotes slow-wave sleep initiation, whereas extreme freezing triggers intense locus coeruleus arousal and motor activation to prevent lethal hypothermia.
* **Engine Implementation:** Enforced in Section 7 of `brain_step()` in [core/physiology_engine.py](file:///home/jason/projects/alife/core/physiology_engine.py). Ambient temperature sensors calculate `avg_hot` and `avg_cold`, shifting the VLPO sleep threshold (`dynamic_sleep_thresh += (avg_cold * 100.0) - (avg_hot * 30.0)`). Severe freezing (`avg_cold > 0.75`) triggers an emergency hypothermia wakeup. Photic and thermal drives are strictly gated by curriculum unlocks and cellular viability (`allowed_node_mask[idx]` and `neuron_health[idx] > 0.0`), utilizing continuous graded receptor potentials scaled by `neuron_health[idx]`.

**Embryonic Coma Immunity & Stage 2 Motility Audit ("The Sin of Sloth")**
* **Biological Function:** Embryonic development within an egg requires metabolic quiescence and complete motor immobility without being penalized as catatonia. Upon hatching, the juvenile must demonstrate active exploratory motility to search for food and escape nest competitors.
* **Engine Implementation:** Enforced in [systems/simulator.py](file:///home/jason/projects/alife/systems/simulator.py). Incubating embryos (`frames_lived < p_embryo`) are fully exempt from catatonic coma (`coma_counter[1] = 0`). Post-hatching, the Motility Audit ("Executed for the sin of sloth") is evaluated 150 frames post-hatching (`motility_eval_frame = int(p_embryo) + 150`), requiring the juvenile to have crawled at least $5.0\text{ px}$ from spawn coordinates (`dist_from_spawn >= 5.0`), or face immediate culling. When awake post-hatching, the Central Pattern Generator (`idx_cpg_pacemaker`) drives sinusoidal alternating left/right thrust to sustain exploratory foraging across the arena.

**3D Retinotopic Raycasting (Albedo Shading & Analytical Shadows)**
* **Biological Function:** Visual systems perceive spatial geometry and depth through differential photon absorption, surface albedo, and shadows cast by celestial illumination.
* **Engine Implementation:** Modeled in `calculate_retinotopic_vision()` in [core/vision_engine.py](file:///home/jason/projects/alife/core/vision_engine.py). 3D analytical rays compute exact intersections against ground planes, arena boundaries, food spheres, and predators. The engine calculates dynamic solar elevation angles ($\theta_{sun}$) and azimuth, applying Lambertian physical albedo shading to surface materials and casting analytical shadow rays from hit surfaces back toward the solar vector to project realistic occlusion shadows.
