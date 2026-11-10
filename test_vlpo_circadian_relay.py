"""
test_vlpo_circadian_relay.py
============================
Verification Suite for Phase 6: Two-Stage VLPO Relay & Circadian Refinement.

Biophysical Literature Citations:
- Saper, Chou, Scammell (2001, 2005); Gallopin et al. (2000):
  Two-stage VLPO cellular architecture (Type-2 permissive sleep-initiators vs.
  Type-1 executive sleep-maintainers; aminergic clamp and nocturnal melatonin unclamping).
- Berson, Dunn, Takao (2002); Hattar et al. (2002):
  Intrinsically photosensitive retinal ganglion cells (ipRGCs) expressing melanopsin,
  slow-adapting low-pass photic integration filtering out transient shadow flickers.

Verifies:
1. ipRGC Melanopsin Photic Entrainment & Shadow Invariance:
   - Sustained daylight entrains SCN circadian phase to midday (pi/2).
   - Transient shadow flickers (5-frame drops to 0 light) do NOT reset or desynchronize
     the master circadian clock due to slow-adapting melanopsin filtering.
2. Type-2 Permissive Sleep Initiation via A2A Adenosine & 5-HT2C Serotonin:
   - High daytime adenosine + waking 5-HT stimulates Type-2 permissive cells (vlpo_state[1]=1).
   - High waking monoamines keep Type-1 clamped (vlpo_state[2]=0, vlpo_state[0]=0),
     demonstrating permissive sleep initiation without premature sleep latching.
3. Type-1 Executive Sleep Maintenance & Melatonin Monoaminergic Unclamping:
   - Nocturnal melatonin suppresses aminergic inhibition, lifting the clamp on Type-1 cells.
   - Type-1 executive cells fire, latching the flip-flop switch into NREM sleep
     (vlpo_state[0]=1, vlpo_state[1]=1, vlpo_state[2]=1).
4. Coupled REM Limit Cycle & Wake Schmitt Trigger Hysteresis:
   - Cholinergic REM limit cycle transitions (vlpo_state[0]=2, with Type-1/Type-2 active).
   - Sleep termination hysteresis resets all 3 registers upon somnogenic debt clearance (<= 8.0)
     or emergency nociceptive / starvation arousal.
5. Live WormEnvironment Simulation Execution:
   - 30 full physics and physiology steps on species_org_v10.json.
"""

import os
import sys
import copy
import math
import numpy as np

# Ensure projects/alife is in Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment, EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physiology_engine import brain_step

V10_PATH = os.path.join(os.path.dirname(__file__), "species_org_v10.json")


def _build_test_env():
    """Helper to instantiate a standard test environment."""
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum, target_tier=5)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=5)
    env.allowed_node_mask.fill(True)
    env.neuron_health.fill(1.0)
    return bp, env


def _call_brain_step(env, frames_lived=2000, sun_intensity=-1.0):
    """Directly invokes brain_step on the environment state."""
    bp = env.blueprint
    return brain_step(
        frames_lived,
        env.activations, env.weights, env.inputs, env.neuron_health,
        env.calcium, env.vesicles, env.node_traces,
        env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
        env.norepinephrine, env.acetylcholine, env.melatonin,
        env.stomach, env.max_stomach,
        env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
        env.refractory_timers, env.node_to_domain,
        env.signals, bp.node_signs,
        env.adenosine_pool, env.metabolic_waste,
        env.neuron_fatigue, env.synaptic_tags,
        env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type,
        env.vesicular_zinc,
        env.sac_ach, env.sac_gaba,
        bp.num_neurons, env.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        env.num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, env.max_vesicle_pool,
        env.physio_dna,
        bp.flat_anatomy_mask, env.flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
        env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        env.rem_ach, env.satiety_cck, env.satiety_leptin, env.satiety_ghrelin, env.a1_receptors,
        bp.fear_domains_mask,
        env.nitric_oxide,
        bp.idx_stomach_cramp,
        bp.visual_domains_mask,
        bp.abgc_domains_mask,
        bp.dg_domains_mask,
        env.idx_bite,
        env.ecb_2ag,
        env.domain_ip3,
        env.domain_lactate,
        bp.idx_lhb_lateral,
        bp.idx_lhb_medial,
        env.lhb_state,
        env.domain_potassium,
        bp.idx_amygdala_bla,
        env.domain_d_serine,
        env.domain_glycine,
        env.cb_state,
        bp.idx_io_climbing_l,
        bp.idx_io_climbing_r,
        bp.idx_vestib_proprio_l,
        bp.idx_vestib_proprio_r,
        bp.aldoc_domains_mask,
        bp.cerebellar_domains_mask,
        env.oxytocin,
        env.oxt_metabolite,
        bp.idx_oxytocin_pvn,
        bp.idx_smell_bots_l,
        bp.idx_smell_bots_r,
        bp.idx_touch_l,
        bp.idx_touch_r,
        env.iprgc_melanopsin,
        sun_intensity
    )


def test_iprgc_melanopsin_photic_entrainment_and_shadow_invariance():
    """Verify ipRGC melanopsin slow integration entrains SCN and ignores transient shadow flickers."""
    print("\n--- Test 1: ipRGC Melanopsin Photic Entrainment & Shadow Invariance ---")
    bp, env = _build_test_env()

    assert env.iprgc_melanopsin.shape == (1,), f"iprgc_melanopsin must be shape (1,), got {env.iprgc_melanopsin.shape}"
    assert env.iprgc_melanopsin[0] == 0.0, "Initial ipRGC melanopsin irradiance should be 0.0"

    # Step 1: Sustained daylight (sun_intensity = 0.90 for 30 steps)
    env.circadian_phase[0] = 0.0  # Midnight start
    for step in range(30):
        _call_brain_step(env, frames_lived=step, sun_intensity=0.90)

    melanopsin_daylight = env.iprgc_melanopsin[0]
    scn_phase = env.circadian_phase[0]
    print(f"  After 30 steps daylight: ipRGC Melanopsin={melanopsin_daylight:.4f}, SCN Phase={scn_phase:.4f} rad")
    assert melanopsin_daylight > 0.50, f"ipRGC melanopsin must integrate sustained daylight (>0.50), got {melanopsin_daylight:.4f}"
    # Target phase for midday photic entrainment is pi / 2 (~1.5708)
    assert abs(scn_phase - (math.pi / 2.0)) < 1.30, f"Circadian phase should entrain towards midday (pi/2), got {scn_phase:.4f}"

    # Step 2: Transient shadow flicker (5 frames of 0 light, e.g. passing under an object)
    phase_before_shadow = env.circadian_phase[0]
    for step in range(30, 35):
        _call_brain_step(env, frames_lived=step, sun_intensity=0.0)

    melanopsin_shadow = env.iprgc_melanopsin[0]
    phase_after_shadow = env.circadian_phase[0]
    print(f"  After 5 frames shadow: ipRGC Melanopsin={melanopsin_shadow:.4f}, SCN Phase={phase_after_shadow:.4f} rad")
    # Melanopsin should drop slightly due to slow kinetics, but stay above entrainment threshold (>0.40)
    assert melanopsin_shadow > 0.40, f"ipRGC melanopsin must filter out shadow flicker (>0.40), got {melanopsin_shadow:.4f}"
    phase_delta = abs(phase_after_shadow - phase_before_shadow)
    assert phase_delta < 0.10, f"Shadow flicker must not disrupt SCN master clock phase, delta={phase_delta:.4f}"

    # Step 3: Sustained night (sun_intensity = 0.0 for 50 frames)
    for step in range(35, 85):
        _call_brain_step(env, frames_lived=step, sun_intensity=0.0)

    melanopsin_night = env.iprgc_melanopsin[0]
    print(f"  After 50 frames sustained night: ipRGC Melanopsin={melanopsin_night:.4f}, Melatonin={env.melatonin[0]:.4f}")
    assert melanopsin_night < 0.10, f"ipRGC melanopsin should decay during prolonged darkness (<0.10), got {melanopsin_night:.4f}"
    assert env.melatonin[0] > 0.0, "Nocturnal melatonin should accumulate during prolonged darkness"
    print("  ✅ ipRGC melanopsin photic entrainment & shadow flicker invariance verified.")


def test_type2_permissive_sleep_initiation():
    """Verify Type-2 permissive sleep-initiator activation via A2A adenosine & 5-HT2C serotonin."""
    print("\n--- Test 2: Type-2 Permissive Sleep Initiation (A2A + 5-HT2C) ---")
    bp, env = _build_test_env()

    assert env.vlpo_state.shape == (3,), f"vlpo_state must have shape (3,), got {env.vlpo_state.shape}"
    assert np.all(env.vlpo_state == 0), "Initially awake: all 3 registers must be 0"

    # Low adenosine & awake: Type-2 should be inactive
    env.adenosine_pool.fill(10.0)
    env.melatonin[0] = 0.0
    _call_brain_step(env, frames_lived=100)
    assert env.vlpo_state[0] == 0 and env.vlpo_state[1] == 0 and env.vlpo_state[2] == 0, (
        f"Organism must remain fully awake at low adenosine: vlpo_state={env.vlpo_state}"
    )
    print(f"  Low Adenosine State: vlpo_state={env.vlpo_state.tolist()} (Awake, Type-2 Off, Type-1 Off)")

    # Daytime high adenosine debt (adenosine = 85.0) + wake serotonin (5-HT = 0.50) + high NE (0.50)
    # Melatonin = 0.0 (daytime wakefulness)
    env.adenosine_pool.fill(85.0)
    env.serotonin.fill(0.50)
    env.norepinephrine.fill(0.50)
    env.melatonin[0] = 0.0
    _call_brain_step(env, frames_lived=101)

    print(f"  High Adenosine + Wake Monoamines (Melatonin=0): vlpo_state={env.vlpo_state.tolist()}")
    # Type-2 permissive cells should be ACTIVE (vlpo_state[1] == 1) because A2A + 5-HT2C drive is high
    assert env.vlpo_state[1] == 1, "Type-2 permissive sleep-initiators must activate under high adenosine + 5-HT2C (vlpo_state[1]=1)"
    # BUT wake monoamines (5-HT via 5-HT1A, NE via alpha-2) clamp Type-1 maintainers shut!
    assert env.vlpo_state[2] == 0, "Type-1 executive cells must remain clamped shut by waking monoamines (vlpo_state[2]=0)"
    # Therefore, macro state remains awake (vlpo_state[0] == 0)
    assert env.vlpo_state[0] == 0, "Macro state must remain awake during permissive initiation (vlpo_state[0]=0)"
    print("  ✅ Type-2 permissive sleep initiation without premature sleep latching verified.")


def test_type1_executive_sleep_maintenance_and_melatonin_unclamping():
    """Verify Type-1 executive sleep maintenance upon nocturnal melatonin monoaminergic unclamping."""
    print("\n--- Test 3: Type-1 Executive Sleep Maintenance & Melatonin Unclamping ---")
    bp, env = _build_test_env()

    # Set up primed Type-2 state with high adenosine
    env.adenosine_pool.fill(85.0)
    env.serotonin.fill(0.40)
    env.norepinephrine.fill(0.40)

    # Night falls: Nocturnal melatonin rises
    env.melatonin[0] = 0.65
    _call_brain_step(env, frames_lived=200)

    print(f"  High Adenosine + Nocturnal Melatonin (0.65): vlpo_state={env.vlpo_state.tolist()}")
    # With melatonin dampening the aminergic clamp, Type-1 executive cells fire!
    assert env.vlpo_state[1] == 1, "Type-2 permissive cell must remain active"
    assert env.vlpo_state[2] == 1, "Type-1 executive cell must fire upon melatonin monoaminergic unclamping (vlpo_state[2]=1)"
    assert env.vlpo_state[0] == 1, "Macro sleep switch must flip to NREM sleep (vlpo_state[0]=1)"
    print("  ✅ Melatonin monoaminergic unclamping and Type-1 NREM sleep latching verified.")


def test_coupled_rem_limit_cycle_and_wake_hysteresis():
    """Verify coupled REM limit cycle and sleep termination Schmitt trigger hysteresis."""
    print("\n--- Test 4: Coupled REM Limit Cycle & Sleep Termination Hysteresis ---")
    bp, env = _build_test_env()

    # Put organism into NREM sleep
    env.vlpo_state[0] = 1
    env.vlpo_state[1] = 1
    env.vlpo_state[2] = 1
    env.adenosine_pool.fill(80.0)
    env.norepinephrine.fill(0.10)
    env.serotonin.fill(0.10)
    env.rem_ach[0] = 0.60  # High cholinergic tone triggers REM

    _call_brain_step(env, frames_lived=300)
    print(f"  High REM ACh (0.60): vlpo_state={env.vlpo_state.tolist()} (REM Sleep Engaged)")
    assert env.vlpo_state[0] == 2, f"Macro state must transition to REM sleep (vlpo_state[0]=2), got {env.vlpo_state[0]}"
    assert env.vlpo_state[1] == 1 and env.vlpo_state[2] == 1, "Type-1 and Type-2 should remain active during sleep"

    # Test Somnogenic Debt Clearance Hysteresis (adenosine <= 8.0)
    env.adenosine_pool.fill(5.0)
    _call_brain_step(env, frames_lived=301)
    print(f"  Cleared Somnogenic Debt (Adenosine=5.0): vlpo_state={env.vlpo_state.tolist()} (Awake)")
    assert env.vlpo_state[0] == 0, "Macro state must return to awake (0)"
    assert env.vlpo_state[1] == 0, "Type-2 register must reset to 0"
    assert env.vlpo_state[2] == 0, "Type-1 register must reset to 0"

    # Test Emergency Nociceptive Wakeup: Re-enter sleep, then trigger acute pain
    env.vlpo_state[0] = 1
    env.vlpo_state[1] = 1
    env.vlpo_state[2] = 1
    env.adenosine_pool.fill(80.0)
    # Apply acute pain signal
    pain_node = bp.idx_pain_l
    if pain_node >= 0:
        env.inputs[pain_node] = 1.0

    _call_brain_step(env, frames_lived=302)
    print(f"  Emergency Pain Arousal: vlpo_state={env.vlpo_state.tolist()} (Awake)")
    assert env.vlpo_state[0] == 0, "Emergency pain must shatter sleep (vlpo_state[0]=0)"
    assert env.vlpo_state[1] == 0, "Emergency arousal must reset Type-2 register (vlpo_state[1]=0)"
    assert env.vlpo_state[2] == 0, "Emergency arousal must reset Type-1 register (vlpo_state[2]=0)"
    print("  ✅ Coupled REM limit cycle & Schmitt trigger wake hysteresis verified.")


def test_live_simulation_execution():
    """Verify 30 live environment steps with full physics & brain step on species_org_v10.json."""
    print("\n--- Test 5: Live WormEnvironment Simulation Execution ---")
    bp, env = _build_test_env()

    for step in range(30):
        obs, reward, done, info = env.step()
        assert not env.is_dead, f"Organism unexpectedly died at step {step}"
        assert not np.isnan(env.worm_health[0]), f"NaN encountered in worm_health at step {step}"
        assert not np.isnan(env.iprgc_melanopsin[0]), f"NaN encountered in iprgc_melanopsin at step {step}"

    assert env.vlpo_state.shape == (3,), f"env.vlpo_state shape must be (3,), got {env.vlpo_state.shape}"
    assert env.iprgc_melanopsin.shape == (1,), f"env.iprgc_melanopsin shape must be (1,), got {env.iprgc_melanopsin.shape}"
    print(f"  30 steps successfully completed.")
    print(f"  Final state: vlpo_state={env.vlpo_state.tolist()}, iprgc_melanopsin={env.iprgc_melanopsin[0]:.4f}, frames_lived={env.frames_lived}")
    print("  ✅ Live WormEnvironment simulation execution verified.")


if __name__ == "__main__":
    test_iprgc_melanopsin_photic_entrainment_and_shadow_invariance()
    test_type2_permissive_sleep_initiation()
    test_type1_executive_sleep_maintenance_and_melatonin_unclamping()
    test_coupled_rem_limit_cycle_and_wake_hysteresis()
    test_live_simulation_execution()
    print("\n" + "=" * 65)
    print("🎉 ALL PHASE 6 TWO-STAGE VLPO & CIRCADIAN TESTS PASSED!")
    print("=" * 65)
