This glossary documents the biological and neurological systems that have been actively modeled within the Neuro-Glial Worm Engine, translating complex organic functions into high-performance, C-compiled Numba arrays.

---

### Part 1: Neurotransmitters & Neuromodulators

**Acetylcholine (ACh) (The Cognitive Conductor)**

* **Biological Function:** An excitatory neuromodulator essential for sustained attention, sensory processing, and memory encoding. It also paradoxically spikes during REM sleep to drive dreaming.
* **Engine Implementation:** Modeled as acetylcholine[0]. It acts as a strict multiplier on the worm_lr (Learning Rate) and sensory arrays. It is physically suppressed by high Adenosine (simulating "Brain Fog"). During REM sleep, it spikes to 1.0 to enable offline memory consolidation.

**Adenosine (The Sleep Pressure Accumulator)**

* **Biological Function:** A byproduct of ATP hydrolysis (energy consumption) that accumulates in the extracellular space during wakefulness, binding to A1 receptors to progressively inhibit neural activity and induce sleep pressure.
* **Engine Implementation:** Modeled as `adenosine_pool[0]`. It increments by `0.2` every active frame the worm spends awake. Once it crosses the DNA-defined `act_thresh`, it triggers the VLPO sleep switch. It is rapidly flushed (decayed) while the worm is asleep.

**ATP (Adenosine Triphosphate - Cellular Energy)**

* **Biological Function:** The fundamental molecular currency of intracellular energy transfer, required for all metabolic processes including synaptic transmission and membrane potential maintenance.
* **Engine Implementation:** Modeled implicitly via the `stomach` array. Every synaptic transmission (firing a node) deducts a micro-fraction of this energy. Astrocytes also consume ATP (`gaba_atp_tax`) to actively clear neurotransmitters from the synaptic cleft.

**Calcium ($Ca^{2+}$) (Action Potentials & Excitotoxicity)**

* **Biological Function:** An intracellular ion that floods into a neuron during an action potential, triggering neurotransmitter release. Prolonged high levels lead to excitotoxicity and cell death.
* **Engine Implementation:** Modeled via the `calcium` array. It spikes upon node activation (`calcium_spike`) and decays linearly (`calcium_decay`). If the local concentration exceeds the lethal threshold of `2.0`, the neuron begins suffering necrosis (physical damage).

**Dopamine (The Reward Broadcast & Plasticity Gate)**

* **Biological Function:** A neuromodulator released by the VTA that signals reward prediction errors, gates Long-Term Potentiation (LTP), and assigns salience to recent actions.
* **Engine Implementation:** Modeled via the `dopamine[0]` array. It acts as a global broadcast signal triggered by caloric intake (eating). It functions as the crucial "third factor" in the Neo-Hebbian STDP learning rule, converting lingering `node_traces` (short-term memory) into permanent synaptic `weights`.

**GABA (gamma-Aminobutyric Acid) (The Inhibitory Brake)**

* **Biological Function:** The primary inhibitory neurotransmitter in the mammalian central nervous system, responsible for reducing neuronal excitability and preventing runaway excitation (seizures).
* **Engine Implementation:** Modeled as `ambient_gaba` at the localized Domain level. Astrocytes dynamically release GABA into specific brain regions to mathematically choke outgoing signals (`activation * (1.0 - gaba)`), acting as an emergency brake against fatal calcium accumulation.

**Norepinephrine (NE) (The Panic & Pulse Hormone)**

* **Biological Function:** Released by the Locus Coeruleus, NE acts as the brain's primary alarm system. It aggressively sensitizes the Amygdala to threats—lowering the threshold for panic and driving cardiovascular fight-or-flight responses. Conversely, during deep sleep, it pulses in a synchronized "infraslow rhythm." These micro-bursts trigger vasomotion (vascular contractions) that act as a mechanical pump, driving cerebrospinal fluid through the brain to wash away neurotoxins.
* **Engine Implementation:** Modeled as the explicit norepinephrine[0] array. During wakefulness, it spikes upon taking damage but decays very slowly (* 0.99). This decouples panic from instantaneous pain, creating a lingering state of hyper-vigilance long after a predator retreats. During NREM sleep, it detaches from trauma to generate a slow sine wave, driving the wash_multiplier to rhythmically flush metabolic_waste precisely as the wave crests.

**Orexin / Hypocretin (The Homeostatic Wake Stabilizer)**

* **Biological Function:** A neuropeptide produced in the hypothalamus that regulates arousal, wakefulness, and appetite. It stabilizes the sleep-wake flip-flop switch, preventing narcolepsy.
* **Engine Implementation:** Modeled as `orexin_level`. It is calculated dynamically as the inverse of the stomach state (`1.0 - (stomach[0] / max_stomach)`). High orexin acts as a desperation multiplier, lowering activation thresholds, widening visual/olfactory fields, and keeping the worm awake during starvation.

**Serotonin (5-HT) (The Resilience & Pruning Hormone)**

* **Biological Function:** Released by the Raphe Nuclei, Serotonin regulates mood, promotes wakefulness, and triggers Long-Term Depression (LTD) to "unlearn" actions that resulted in negative prediction errors (pain).
* **Engine Implementation:** Modeled as serotonin[0] using a dual Tonic/Phasic system. Its baseline "Tonic" level mirrors the sun_intensity to fight sleep pressure. Upon trauma, it violently spikes (Phasic), dampening the Amygdala (promoting emotional resilience instead of blind panic) and actively subtracting synaptic weights (w -= ltd) to break bad habits.

---

### Part 2: Neural Structures & Organs

**Ascending Reticular Activating System (ARAS)**

* **Biological Function:** A network of neurons in the brainstem that projects to the thalamus and cortex, regulating global arousal, wakefulness, and the sleep-wake transition.
* **Engine Implementation:** Not a single node, but an emergent systemic architecture. Your ARAS is a multi-layered neuromodulatory dial driven by the interactions between the Stomach (Orexin), the Amygdala (Threats/Norepinephrine), and the VLPO (Adenosine).

**Astrocytes (The Glial Capitalists)**

* **Biological Function:** Star-shaped glial cells that provide trophic (metabolic) support to neurons, regulate blood flow, clear neurotransmitters, and physically prune unused synapses.
* **Engine Implementation:** Modeled as spatial domain managers (`ASTROCYTE_DOMAINS`). They evaluate the "eligibility trace" (usefulness) of hidden neurons. They actively withhold energy from lazy neurons (triggering Apoptosis) and spend systemic energy to deploy GABA brakes against hyperactive nodes.

**The Amygdala (Node 12 - Threat Processing)**

* **Biological Function:** An almond-shaped cluster of nuclei deep within the temporal lobes responsible for processing emotional responses, particularly fear, and triggering autonomic survival reflexes.
* **Engine Implementation:** A dedicated sensory node (`idx_fear`). When highly stimulated by predators or pain, it triggers a systemic override. It can induce a massive GABA flood in the deep hidden layers, paralyzing complex "cognitive" behaviors (foraging) to prioritize immediate reflex-arc escapes.

**The Central Pattern Generator (CPG) (Node 42 - Locomotion)**

* **Biological Function:** Biological neural circuits capable of producing rhythmic patterned outputs (like walking or swimming) without conscious sensory feedback.
* **Engine Implementation:** A dedicated rhythmic node (`idx_cpg`). It uses a biological sine-wave algorithm to continuously pulse positive and negative voltages, allowing worms in Phase 4 of the curriculum to evolve smooth, serpentine crawling gaits without needing to rely on chaotic external noise.

**The Hypothalamus (Homeostatic Anchor)**

* **Biological Function:** The vital link between the nervous system and the endocrine system. It houses the set-points for metabolic health, hunger, thirst, and body temperature.
* **Engine Implementation:** Modeled as the explicit `idx_hunger` and `idx_sated` input nodes, allowing the network to "read" its own `stomach` state. It acts as a counter-balance to the Amygdala, capable of overriding fear protocols when starvation reaches critical levels (risk-sensitive foraging).

**The Ventrolateral Preoptic Nucleus (VLPO) (The Sleep Switch)**

* **Biological Function:** A small cluster of neurons situated in the hypothalamus that is primarily responsible for promoting sleep by sending inhibitory signals to the major arousal centers of the brain.
* **Engine Implementation:** Modeled as the boolean `vlpo_state[0]`. It functions as a flip-flop switch triggered by the `adenosine_pool`. When active, it forces the systemic deployment of `1.0` GABA across all neural domains, paralyzing the organism (Sleep Coma) and engaging the nocturnal flush of metabolic waste.

**The Locus Coeruleus (The Alarm Bell)**

* **Biological Function:** A nucleus in the pons responsible for synthesizing Norepinephrine. It mediates physiological responses to stress and panic.
* **Engine Implementation:** Handled implicitly within simulator.py during the Delta-Trauma calculation, translating physical damage deltas into massive, slow-decaying spikes in the norepinephrine[0] array.

**The Raphe Nuclei (The Patience Center)**

* **Biological Function:** A cluster of nuclei in the brainstem that synthesizes Serotonin, modulating circadian rhythms and suppressing impulsive behaviors.
* **Engine Implementation:** Handled implicitly alongside the Locus Coeruleus, establishing the baseline Tonic Serotonin curve and intercepting physical damage to trigger Phasic LTD spikes.


### Part 3: Physiological Mechanics

**The REM Split & REM Atonia (Dreaming)**

* **Biological Function:** The paradoxical state of sleep where the brain becomes as electrically active as wakefulness (high ACh) to consolidate memories, while monoamines (NE/5-HT) are completely silenced, and the motor cortex is paralyzed (Atonia) to prevent sleepwalking.
* **Engine Implementation:** Triggered when coma_counter[0] > 200. The engine forces acetylcholine[0] = 1.0, norepinephrine[0] = 0.0, and serotonin[0] = 0.0. ambient_gaba is selectively maximized only in the motor domains.

**Dream Hallucinations (Offline Consolidation)**

* **Biological Function:** The spontaneous replay of recent experiences during sleep, driving Long-Term Potentiation (LTP) without external sensory input.
* **Engine Implementation:** During REM, if a neuron is currently quiet but has a strong lingering node_traces value (from daytime activity), the high Acetylcholine state introduces a random probability for it to spontaneously spike (activations[i] = 1.0). This triggers the Hebbian loop, permanently wiring the survival behavior into the DNA weights.

**Glymphatic Vasomotion (The Infraslow Rhythm)**

* **Biological Function:** The rhythmic expansion and contraction of blood vessels during deep sleep, acting as a mechanical pump to clear neurotoxic waste.
* **Engine Implementation:** During NREM sleep, norepinephrine[0] abandons its panic function and becomes a slow sine wave (math.sin(coma_counter * 0.05)). metabolic_waste is only cleared when this wave crests, creating a pulsing, biological "washing machine" effect on the visualizer.
