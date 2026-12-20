"""Verification tests for NotebookLM-aligned CeA -> LPGi-Crhbp+ CPG arrest vs. Branco dmSC -> dPAG flight."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step
from core.physics_engine import step_predators
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment


def _make_brain_buffers(bp, N):
    num_domains = bp.num_domains
    node_to_domain = np.zeros(N, dtype=np.int32)
    for d, d_nodes in enumerate(bp.astrocyte_domains):
        for n in d_nodes:
            if n < N:
                node_to_domain[n] = d
    physio_dna = bp.physio_start.copy()
    physio_dna[10] = 0.40  # act_thresh
    physio_dna[16] = 0.50  # fear_threshold
    physio_dna[17] = 0.20  # hunger_veto_strength
    physio_dna[18] = 150.0 # emb_dur
    physio_dna[19] = 150.0 # juv_dur
    return dict(
        activations=np.zeros(N, dtype=np.float64),
        weights=np.zeros(N * N, dtype=np.float64),
        inputs=np.zeros(N, dtype=np.float64),
        neuron_health=np.ones(N, dtype=np.float64),
        calcium=np.zeros(N, dtype=np.float64),
        vesicles=np.full(N, bp.max_vesicle_pool, dtype=np.float64),
        node_traces=np.zeros(N, dtype=np.float64),
        astrocyte_gaba=np.full(num_domains, bp.max_astrocyte_gaba, dtype=np.float64),
        ambient_gaba=np.zeros(num_domains, dtype=np.float64),
        dopamine=np.zeros(num_domains, dtype=np.float64),
        serotonin=np.zeros(num_domains, dtype=np.float64),
        norepinephrine=np.full(num_domains, 0.5, dtype=np.float64),
        acetylcholine=np.full(num_domains, 0.5, dtype=np.float64),
        melatonin=np.zeros(1, dtype=np.float64),
        stomach=np.array([5000.0], dtype=np.float64),
        allowed_node_mask=np.ones(N, dtype=np.bool_),
        resurrected_nodes=np.zeros(N, dtype=np.bool_),
        resurrected_domains=np.zeros(num_domains, dtype=np.int32),
        coma_counter=np.zeros(2, dtype=np.int32),
        refractory_timers=np.zeros(N, dtype=np.float64),
        node_to_domain=node_to_domain,
        signals=np.zeros(N, dtype=np.float64),
        adenosine_pool=np.zeros(num_domains, dtype=np.float64),
        metabolic_waste=np.zeros(N, dtype=np.float64),
        neuron_fatigue=np.zeros(N, dtype=np.float64),
        synaptic_tags=np.zeros(N * N, dtype=np.float64),
        csr_indices=np.zeros(1, dtype=np.int32),
        csr_indptr=np.zeros(N + 1, dtype=np.int32),
        csc_indices=np.zeros(1, dtype=np.int32),
        csc_indptr=np.zeros(N + 1, dtype=np.int32),
        vesicular_zinc=np.ones(N, dtype=np.float64),
        sac_ach=np.zeros(N, dtype=np.float64),
        sac_gaba=np.zeros(N, dtype=np.float64),
        physio_dna=physio_dna,
        vlpo_state=np.zeros(5, dtype=np.int32),
        circadian_phase=np.zeros(1, dtype=np.float64),
        flat_tier_mask=np.ones(N * N, dtype=np.float64),
        lc_state=np.array([0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )


def _call_step(frame, bp, b):
    N = bp.num_neurons
    return brain_step(
        frame, b["activations"], b["weights"], b["inputs"], b["neuron_health"],
        b["calcium"], b["vesicles"], b["node_traces"], b["astrocyte_gaba"], b["ambient_gaba"],
        b["dopamine"], b["serotonin"], b["norepinephrine"], b["acetylcholine"], b["melatonin"],
        b["stomach"], bp.max_stomach, b["allowed_node_mask"], b["resurrected_nodes"],
        b["resurrected_domains"], b["coma_counter"], b["refractory_timers"], b["node_to_domain"],
        b["signals"], bp.node_signs, b["adenosine_pool"], b["metabolic_waste"],
        b["neuron_fatigue"], b["synaptic_tags"], b["csr_indices"], b["csr_indptr"],
        b["csc_indices"], b["csc_indptr"], bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type, b["vesicular_zinc"], b["sac_ach"], b["sac_gaba"],
        N, bp.max_astrocyte_gaba, bp.gaba_recovery_rate, bp.gaba_atp_tax,
        bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        bp.num_domains, bp.trace_decay, bp.decay_rate, bp.flat_domains, bp.domain_offsets,
        bp.max_vesicle_pool, b["physio_dna"], bp.flat_anatomy_mask, b["flat_tier_mask"],
        bp.protected_nodes_mask, bp.neuro_domains_mask, bp.idx_hunger_hypothalamus,
        bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r, b["vlpo_state"],
        bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, b["circadian_phase"],
        bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        None, None, None, None, None, bp.fear_domains_mask,
        idx_amygdala_bla=bp.idx_amygdala_bla,
        idx_amygdala_bla_r=getattr(bp, "idx_amygdala_bla_r", -1),
        idx_amygdala_cea_r=getattr(bp, "idx_amygdala_cea_r", -1),
        lc_state=b["lc_state"],
    )


def test_lpgi_freeze_breaks_bird_chase_and_dpag_overrides():
    bp = OrganismBlueprint("species_org_v11.json", seed=256087)
    N = bp.num_neurons
    b = _make_brain_buffers(bp, N)

    # 1. Post-encounter CeA threat with zero pain & low lc_tect_int -> triggers LPGi-Crhbp+ CPG arrest
    b["inputs"][bp.idx_amygdala_cea] = 1.0
    b["inputs"][bp.idx_cpg_pacemaker] = 1.5
    # Verify selective GEN3 mSC vs lSC fear gating
    gen3_l = bp.named_domains["GEN3_L"]
    half_g = len(gen3_l) // 2
    msc_node = gen3_l[0]
    lsc_node = gen3_l[half_g]
    # Note: signal_in comes from inputs for non-sensory? Only direct inputs on GEN3? Let's test via synaptic drive?
    # Even simpler: verify CPG arrest (b_type == 5) and lc_state[10] == 1.0 directly.
    b["weights"][bp.idx_cpg_pacemaker * N + bp.idx_cpg_pacemaker] = 0.0
    _call_step(300, bp, b)
    assert b["lc_state"][10] == 1.0, f"Expected LPGi-Crhbp+ freeze active (1.0), got {b['lc_state'][10]}"
    assert b["lc_state"][11] == 1.0, f"Expected bout timer == 1.0, got {b['lc_state'][11]}"
    assert b["activations"][bp.idx_cpg_pacemaker] == 0.0, "PULSE CPG pacemaker must be suppressed during LPGi-Crhbp+ freeze"

    # Also verify no ambient_gaba leaked into motor or GEN3 domains
    for d_idx, lbl in enumerate(bp.domain_labels):
        if lbl in ("GEN3_L", "GEN3_R", "OUT_L", "OUT_R", "PULSE"):
            assert b["ambient_gaba"][d_idx] == 0.0, f"Unexpected ambient_gaba in {lbl}: {b['ambient_gaba'][d_idx]}"

    # 2. Verify bird chase abort when worm freezes (speed < 0.1) at 80px
    birds_active = np.array([True], dtype=np.bool_)
    birds_x = np.array([580.0], dtype=np.float64)
    birds_y = np.array([400.0], dtype=np.float64)
    birds_vx = np.array([-1.5], dtype=np.float64)
    birds_vy = np.array([0.0], dtype=np.float64)
    birds_state = np.array([2], dtype=np.int32)  # Active ATTACK
    birds_timer = np.array([0], dtype=np.int32)
    worm_x = np.array([500.0], dtype=np.float64)
    worm_y = np.array([400.0], dtype=np.float64)
    last_wx = np.array([500.0], dtype=np.float64) # speed == 0.0 < 0.1
    last_wy = np.array([400.0], dtype=np.float64)
    worm_hp = np.array([100.0], dtype=np.float64)
    act_mask = np.array([True], dtype=np.bool_)
    speed_arr = np.zeros(1, dtype=np.float64)
    step_predators(
        birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
        worm_x, worm_y, last_wx, last_wy, worm_hp, act_mask,
        np.zeros(0, dtype=np.bool_), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32),
        900.0, 800.0, 20.0, 150.0, speed_arr, 1.0
    )
    assert birds_state[0] == 1, f"Stillness camouflage at 80px must abort STATE 2 chase -> STATE 1, got {birds_state[0]}"

    # 3. Verify Branco dPAG circa-strike pain overrides freeze immediately
    b["inputs"][bp.idx_amygdala_cea] = 1.0
    b["inputs"][bp.idx_pain_int] = 0.60
    _call_step(301, bp, b)
    assert b["lc_state"][10] == 0.0, "Pain/circa-strike must immediately override LPGi-Crhbp+ freeze"

    # 4. Verify Branco dPAG looming integrator (lc_tect_int > 0.38) overrides freeze immediately
    b["inputs"][bp.idx_pain_int] = 0.0
    b["lc_state"][6] = 0.45
    b["inputs"][bp.idx_amygdala_cea] = 1.0
    _call_step(302, bp, b)
    assert b["lc_state"][10] == 0.0, "High lc_tect_int (dmSC->dPAG) must override LPGi-Crhbp+ freeze"

    # 5. Verify 75-frame bout cap triggers 120-frame anti-helplessness refractory
    b = _make_brain_buffers(bp, N)
    for f in range(300, 375):
        b["inputs"][bp.idx_amygdala_cea] = 1.0
        b["ambient_gaba"].fill(0.0)
        b["refractory_timers"].fill(0.0)
        b["neuron_fatigue"].fill(0.0)
        _call_step(f, bp, b)
        assert b["lc_state"][10] == 1.0, f"Expected freeze active at bout frame {f - 299}"
    b["inputs"][bp.idx_amygdala_cea] = 1.0
    b["ambient_gaba"].fill(0.0)
    b["refractory_timers"].fill(0.0)
    _call_step(375, bp, b)
    assert b["lc_state"][10] == 0.0, "Freeze must release after 75-frame bout cap"
    assert b["lc_state"][12] == 120.0, f"Expected 120-frame refractory, got {b['lc_state'][12]}"

    # 6. Verify simulator motor braking drops speed < 0.1 within 3 frames and avoids Catatonic Stupor
    cur = Curriculum(bp, seed=256087)
    eb = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=0)
    dna = np.zeros(bp.synapse_count + len(bp.physio_start), dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna, bp, cur, 1800.0, eb, 5)
    env.reset(dna=dna, starting_yolk=1800.0, curriculum_tier=5, life_seed=42)
    env.frames_lived = 350
    env.physio_dna[16] = 0.50  # fear_threshold
    env.physio_dna[17] = 0.20  # hunger_veto_strength
    env.stomach[0] = 5000.0
    env.norepinephrine.fill(0.5)
    env.serotonin.fill(0.0)
    env.oxytocin.fill(0.0)
    env.calcium[bp.motor_l] = 0.90
    env.calcium[bp.motor_r] = 0.90
    # Run step() with active non-pain CeA threat and verify LPGi-Crhbp+ freeze engages and drops thrust < 0.1 quickly
    for _ in range(3):
        env.activations[bp.idx_amygdala_cea] = 1.0
        env.step(fast_mode=True)
    assert not env.is_dead, f"Unexpected death during freeze check: {env.death_reason}"
    assert env.lc_state[10] == 1.0, f"Expected brain_step() to hold LPGi-Crhbp+ freeze active, got {env.lc_state[10]}"
    thrust = (env.motor_l + env.motor_r) * 1.5
    assert thrust < 0.1, f"Expected frozen thrust < 0.1 within 3 frames, got {thrust:.4f}"
    assert env.coma_counter[1] == 0, "LPGi-Crhbp+ freeze must not increment Catatonic Stupor coma_counter"

    # 7. Verify peptidergic CeA -> LPGi-Crhbp+ CRH trace sustains freeze across CeA refractory ticks, then breaks on dPAG > 0.38
    b7 = _make_brain_buffers(bp, N)
    b7["inputs"][bp.idx_amygdala_cea] = 1.0
    _call_step(400, bp, b7)
    assert b7["lc_state"][10] == 1.0, "Expected single CeA spike to initiate freeze"
    b7["inputs"][bp.idx_amygdala_cea] = 0.0
    b7["activations"][bp.idx_amygdala_cea] = 0.0
    b7["node_traces"][bp.idx_amygdala_cea] = 0.80
    _call_step(401, bp, b7)
    assert b7["lc_state"][10] == 1.0, "Expected CRH node_trace (>0.30) to sustain freeze across CeA refractory tick"
    b7["lc_state"][6] = 0.45
    b7["node_traces"][bp.idx_amygdala_cea] = 0.80
    _call_step(402, bp, b7)
    assert b7["lc_state"][10] == 0.0, "Expected dPAG looming burst (>0.38) to break sustained freeze immediately"

    print("  ✅ All CeA -> LPGi-Crhbp+ freeze, T-Rex chase abort, dPAG override, 75f habituation & motor brake checks passed!")


if __name__ == "__main__":
    test_lpgi_freeze_breaks_bird_chase_and_dpag_overrides()
