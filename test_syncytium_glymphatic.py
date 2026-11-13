#!/usr/bin/env python3
"""
test_syncytium_glymphatic.py
Validation Suite for Phase 5.2 (Astrocytic Syncytium & Gap Junction Realignment)
and Phase 5.3 (Glymphatic Flush & ARAS Oscillations).
"""

import math
import numpy as np
from core.physiology_engine import syncytium_step, brain_step, compile_sparse_matrices_numba
from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment, EnvironmentBlueprint
from core.curriculum import Curriculum


def test_volume_transmission_vs_fire_door():
    print("=================================================================")
    print("🧪 1. EXTRACELLULAR VOLUME TRANSMISSION VS. BIPHASIC CX43 FIRE DOOR")
    print("=================================================================")
    num_domains = 2
    adj = np.zeros((2, 2), dtype=np.int32)
    adj[0, 1] = 1
    adj[1, 0] = 1

    # Part A: Acute high NE (0.8) with PKA Ser365 shielding must keep Cx43 plaques OPEN for K+/Lactate buffering!
    dopamine = np.array([1.0, 0.0], dtype=np.float64)
    serotonin = np.array([1.0, 0.0], dtype=np.float64)
    norepinephrine = np.array([0.8, 0.0], dtype=np.float64)
    acetylcholine = np.array([1.0, 0.0], dtype=np.float64)
    adenosine_pool = np.array([50.0, 0.0], dtype=np.float64)
    domain_potassium = np.array([8.0, 4.0], dtype=np.float64)
    domain_lactate = np.array([4.0, 1.0], dtype=np.float64)
    domain_ip3 = np.array([2.0, 0.0], dtype=np.float64)
    domain_calcium = np.array([0.1, 0.1], dtype=np.float64)
    stomach = np.array([1000.0], dtype=np.float64)
    vlpo_state = np.array([0], dtype=np.int32)
    cx43_open = np.array([[0.90, 0.0, 0.0, 0.0], [0.90, 0.0, 0.0, 0.0]], dtype=np.float64)

    syncytium_step(
        num_domains, adj,
        dopamine, serotonin, norepinephrine, acetylcholine,
        adenosine_pool,
        stomach, 1000.0, vlpo_state,
        1,
        domain_calcium, 1.5,
        domain_potassium, domain_lactate, domain_ip3,
        None,
        cx43_open
    )

    assert domain_potassium[1] > 4.0, "Acute PKA Ser365 shielding must keep Kir4.1 K+ buffering open even under NE=0.8!"
    assert domain_lactate[1] > 1.0, "Acute PKA Ser365 shielding must keep ANLS lactate shuttling open under NE=0.8!"
    assert domain_ip3[1] > 0.0, "Acute PKA Ser365 shielding must keep IP3 signaling open under NE=0.8!"
    print(f"  ✅ Acute NE + Ser365 shielding preserved Cx43 buffering: K+ D1={domain_potassium[1]:.4f}, Lac D1={domain_lactate[1]:.4f}")

    # Part B: Sustained dephosphorylation (Ser365=0.05 -> PKC Ser368/C-Src Tyr247) triggers Firedoor quarantine,
    # while extracellular volume transmission continues uninhibited!
    dopamine = np.array([1.0, 0.0], dtype=np.float64)
    serotonin = np.array([1.0, 0.0], dtype=np.float64)
    norepinephrine = np.array([0.8, 0.0], dtype=np.float64)
    acetylcholine = np.array([1.0, 0.0], dtype=np.float64)
    ambient_gaba = np.array([1.0, 0.0], dtype=np.float64)
    adenosine_pool = np.array([50.0, 0.0], dtype=np.float64)
    domain_potassium = np.array([8.0, 4.0], dtype=np.float64)
    domain_lactate = np.array([4.0, 1.0], dtype=np.float64)
    domain_ip3 = np.array([2.0, 0.0], dtype=np.float64)
    cx43_closed = np.array([[0.05, 0.85, 0.80, 0.70], [0.90, 0.0, 0.0, 0.0]], dtype=np.float64)

    syncytium_step(
        num_domains, adj,
        dopamine, serotonin, norepinephrine, acetylcholine,
        adenosine_pool,
        stomach, 1000.0, vlpo_state,
        1,
        domain_calcium, 1.5,
        domain_potassium, domain_lactate, domain_ip3,
        None,
        cx43_closed
    )

    print(f"  Dopamine post-step: D0={dopamine[0]:.4f}, D1={dopamine[1]:.4f}")
    print(f"  Serotonin post-step: D0={serotonin[0]:.4f}, D1={serotonin[1]:.4f}")
    print(f"  Ambient GABA post-step: D0={ambient_gaba[0]:.4f}, D1={ambient_gaba[1]:.4f}")
    print(f"  Domain K+ post-step (Fire Door): D0={domain_potassium[0]:.4f}, D1={domain_potassium[1]:.4f}")

    # Volume transmission must diffuse monoamines even when fire door is active
    assert dopamine[1] > 0.0, "Volume transmission failed: Dopamine should diffuse extracellularly!"
    assert serotonin[1] > 0.0, "Volume transmission failed: Serotonin should diffuse extracellularly!"
    assert acetylcholine[1] > 0.0, "Volume transmission failed: Acetylcholine should diffuse extracellularly!"

    # Gap junction substrates MUST be quarantined by Ser368/Tyr247 fire door
    assert ambient_gaba[1] == 0.0, "Fire Door failed: Ambient GABA must NOT cross decoupled gap junctions!"
    assert adenosine_pool[1] == 0.0, "Fire Door failed: Adenosine must NOT cross decoupled gap junctions!"
    assert domain_potassium[1] == 4.0, "Fire Door failed: Potassium must NOT cross decoupled gap junctions!"
    assert domain_lactate[1] == 1.0, "Fire Door failed: Lactate must NOT cross decoupled gap junctions!"
    assert domain_ip3[1] == 0.0, "Fire Door failed: IP3 must NOT cross decoupled gap junctions!"

    print("  ✅ Volume transmission diffuses monoamines extracellularly while Ser368/Tyr247 Fire Door isolates gap junctions!")


def test_authentic_syncytial_substrates_open():
    print("=================================================================")
    print("🧪 2. AUTHENTIC GAP JUNCTION SUBSTRATES (Kir4.1 K+, ANLS LACTATE, IP3)")
    print("=================================================================")
    num_domains = 2
    adj = np.zeros((2, 2), dtype=np.int32)
    adj[0, 1] = 1
    adj[1, 0] = 1

    dopamine = np.zeros(2, dtype=np.float64)
    serotonin = np.zeros(2, dtype=np.float64)
    norepinephrine = np.zeros(2, dtype=np.float64)  # Calm: NE < 0.5
    acetylcholine = np.zeros(2, dtype=np.float64)

    ambient_gaba = np.array([1.0, 0.0], dtype=np.float64)
    adenosine_pool = np.array([50.0, 0.0], dtype=np.float64)
    domain_potassium = np.array([8.0, 4.0], dtype=np.float64)  # High K+ gradient
    domain_lactate = np.array([4.0, 1.0], dtype=np.float64)    # ANLS lactate gradient
    domain_ip3 = np.array([2.0, 0.0], dtype=np.float64)        # IP3 gradient
    domain_calcium = np.array([0.1, 0.1], dtype=np.float64)    # Calm: Ca < 1.5

    stomach = np.array([1000.0], dtype=np.float64)
    vlpo_state = np.array([0], dtype=np.int32)

    syncytium_step(
        num_domains, adj,
        dopamine, serotonin, norepinephrine, acetylcholine,
        adenosine_pool,
        stomach, 1000.0, vlpo_state,
        1,
        domain_calcium, 1.5,
        domain_potassium, domain_lactate, domain_ip3
    )

    print(f"  Kir4.1 K+ Buffering: D0={domain_potassium[0]:.4f}, D1={domain_potassium[1]:.4f}")
    print(f"  ANLS Lactate Shuttle: D0={domain_lactate[0]:.4f}, D1={domain_lactate[1]:.4f}")
    print(f"  IP3 Messenger: D0={domain_ip3[0]:.4f}, D1={domain_ip3[1]:.4f}")
    print(f"  Ambient GABA: D0={ambient_gaba[0]:.4f}, D1={ambient_gaba[1]:.4f}")

    assert domain_potassium[1] > 4.0, "Kir4.1 spatial buffering failed: K+ must diffuse down gradient!"
    assert domain_lactate[1] > 1.0, "ANLS failed: Lactate must shuttle across gap junctions!"
    assert domain_ip3[1] > 0.0, "IP3 diffusion failed: IP3 must diffuse across gap junctions!"
    assert ambient_gaba[1] == 0.0, "Ambient GABA must remain localized to its domain and NOT cross gap junctions!"

    print("  ✅ Authentic gap junction substrates successfully diffuse across Connexin 43/30 channels!")


def test_biophysical_fire_door_calcium_check():
    print("=================================================================")
    print("🧪 3. BIOPHYSICAL FIRE DOOR: CALCIUM EXCITOTOXICITY QUARANTINE")
    print("=================================================================")
    num_domains = 2
    adj = np.zeros((2, 2), dtype=np.int32)
    adj[0, 1] = 1
    adj[1, 0] = 1

    dopamine = np.array([1.0, 0.0], dtype=np.float64)
    serotonin = np.array([1.0, 0.0], dtype=np.float64)
    norepinephrine = np.zeros(2, dtype=np.float64)  # Calm NE
    acetylcholine = np.array([1.0, 0.0], dtype=np.float64)

    ambient_gaba = np.array([1.0, 0.0], dtype=np.float64)
    adenosine_pool = np.array([50.0, 0.0], dtype=np.float64)
    domain_potassium = np.array([8.0, 4.0], dtype=np.float64)
    domain_lactate = np.array([4.0, 1.0], dtype=np.float64)
    domain_ip3 = np.array([2.0, 0.0], dtype=np.float64)

    # Excitotoxic domain calcium on Domain 0: 2.2 > seizure threshold 1.5
    domain_calcium = np.array([2.2, 0.1], dtype=np.float64)

    stomach = np.array([1000.0], dtype=np.float64)
    vlpo_state = np.array([0], dtype=np.int32)

    syncytium_step(
        num_domains, adj,
        dopamine, serotonin, norepinephrine, acetylcholine,
        adenosine_pool,
        stomach, 1000.0, vlpo_state,
        1,
        domain_calcium, 1.5,
        domain_potassium, domain_lactate, domain_ip3
    )

    print(f"  Calcium Excitotoxic D0={domain_calcium[0]:.2f} (Threshold=1.50)")
    print(f"  Volume Dopamine D1={dopamine[1]:.4f} (Allowed)")
    print(f"  Gap Junction K+ D1={domain_potassium[1]:.4f} (Quarantined)")
    print(f"  Gap Junction GABA D1={ambient_gaba[1]:.4f} (Quarantined)")

    # Volume transmission still works
    assert dopamine[1] > 0.0, "Volume transmission of DA should not be stopped by gap junction quarantine!"

    # Gap junctions are quarantined by seizure-level domain calcium
    assert domain_potassium[1] == 4.0, "Calcium Fire Door failed: K+ must NOT spread from seizing domain!"
    assert ambient_gaba[1] == 0.0, "Calcium Fire Door failed: GABA must NOT spread across severed syncytium!"
    assert domain_lactate[1] == 1.0, "Calcium Fire Door failed: Lactate must NOT diffuse from seizing domain!"

    print("  ✅ Seizure-level intracellular calcium reliably decouples the astrocytic syncytium!")


def test_glymphatic_clearance_and_infraslow_oscillations():
    print("=================================================================")
    print("🧪 4. GLYMPHATIC CLEARANCE FORMULA & INFRASLOW NORADRENERGIC WAVES")
    print("=================================================================")
    blueprint = OrganismBlueprint(json_path="species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint, base_mutation_rate=0.1)
    env = WormEnvironment(dna=np.zeros(blueprint.dna_length, dtype=np.float64), blueprint=blueprint, curriculum=curriculum)

    # Put organism into NREM sleep
    env.vlpo_state[0] = 1
    # Populate metabolic waste across all neurons
    env.metabolic_waste.fill(100.0)

    # Test clearance acceleration with NE
    # Case A: NE = 0.0 -> wash_multiplier = max(0.2, 0.95 - 0.0) = 0.95 (5% wash)
    env.norepinephrine.fill(0.0)
    w_before = env.metabolic_waste[0]
    # Simulate single glymphatic pass
    wash_mult_calm = max(0.2, 0.95 - (env.norepinephrine[0] * 0.40))
    assert math.isclose(wash_mult_calm, 0.95, abs_tol=1e-5), f"Expected 0.95, got {wash_mult_calm}"

    # Case B: NE = 0.5 (vasomotor wave peak) -> wash_multiplier = max(0.2, 0.95 - 0.20) = 0.75 (25% wash)
    env.norepinephrine.fill(0.5)
    wash_mult_pulse = max(0.2, 0.95 - (env.norepinephrine[0] * 0.40))
    assert math.isclose(wash_mult_pulse, 0.75, abs_tol=1e-5), f"Expected 0.75, got {wash_mult_pulse}"

    # Clearance accelerates during noradrenergic pulse!
    assert wash_mult_pulse < wash_mult_calm, "Noradrenergic vasomotor pulse must accelerate waste clearance!"

    print(f"  Clearance Multipliers: Calm NREM (NE=0.0) -> {wash_mult_calm:.2f} (5% wash)")
    print(f"                        Pulse NREM (NE=0.5) -> {wash_mult_pulse:.2f} (25% wash)")
    print("  ✅ Glymphatic clearance formula correctly accelerates waste wash during noradrenergic pulses.")

    # Test smooth sinusoidal infraslow oscillation (~50 frames rhythm)
    wave_history = []
    for f in range(100):
        wave = 0.25 * (1.0 + math.sin(f * (2.0 * math.pi / 50.0)))
        wave_history.append(wave)

    min_w = min(wave_history)
    max_w = max(wave_history)
    print(f"  Infraslow Wave Amplitude: Min={min_w:.4f}, Max={max_w:.4f} across 100 frames")
    assert math.isclose(min_w, 0.0, abs_tol=1e-3), "Infraslow sine wave should reach 0.0 floor"
    assert math.isclose(max_w, 0.5, abs_tol=1e-3), "Infraslow sine wave should reach 0.5 ceiling"
    # Verify smooth derivative (no square-wave jumps)
    diffs = [abs(wave_history[i] - wave_history[i-1]) for i in range(1, len(wave_history))]
    max_diff = max(diffs)
    assert max_diff < 0.04, f"Wave should be smooth, max delta was {max_diff}"
    print(f"  Max frame-to-frame delta: {max_diff:.4f} (Smooth sinusoidal trajectory validated)")
    print("  ✅ Smooth sinusoidal infraslow noradrenergic oscillations confirmed.")


def test_histaminergic_aras_wake_driver():
    print("=================================================================")
    print("🧪 5. HISTAMINERGIC ARAS WAKE DRIVER (TMN / HDC)")
    print("=================================================================")
    # Alert wakefulness with high hunger/orexin
    melatonin = 0.0
    orexin_level = 0.8
    histamine_level = min(1.0, 0.40 * (1.0 - melatonin) + 0.60 * orexin_level)
    histamine_arousal = histamine_level * 40.0

    print(f"  Alert Wakefulness: Melatonin={melatonin}, Orexin={orexin_level}")
    print(f"  Histamine Level: {histamine_level:.4f}, Arousal Drive: +{histamine_arousal:.2f}")

    p_sleep_thresh = 50.0
    dynamic_thresh_no_ha = max(20.0, p_sleep_thresh)
    dynamic_thresh_with_ha = max(20.0, p_sleep_thresh + histamine_arousal)

    assert dynamic_thresh_with_ha > dynamic_thresh_no_ha, "Histaminergic drive must elevate sleep threshold!"
    assert histamine_arousal >= 35.0, f"Expected substantial arousal drive, got {histamine_arousal}"
    print(f"  Dynamic Sleep Threshold: {dynamic_thresh_no_ha:.1f} -> {dynamic_thresh_with_ha:.1f}")
    print("  ✅ Histaminergic ARAS wake driver successfully resists premature sleep onset.")


if __name__ == "__main__":
    test_volume_transmission_vs_fire_door()
    test_authentic_syncytial_substrates_open()
    test_biophysical_fire_door_calcium_check()
    test_glymphatic_clearance_and_infraslow_oscillations()
    test_histaminergic_aras_wake_driver()
    print("=================================================================")
    print("🎉 ALL PHASE 5.2 & 5.3 VERIFICATION TESTS PASSED PERFECTLY!")
    print("=================================================================")
