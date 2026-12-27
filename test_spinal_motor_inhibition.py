"""
test_spinal_motor_inhibition.py
===============================
Verification suite for the biologically grounded Spinal Motor Inhibition & Homeostatic E:I
Architecture (v11 spinal_inhibition_architecture + 36-gene Unified Genome):

1. Ventral-horn perisomatic stoichiometry (70% local inh in OUT_L/R, 56% in OUT_M),
   medial Lamina VIII commissural interneurons (66.7% V0d/dI6 inh CINs, 33.3% V0v/V3 exc CINs),
   descending reticulospinal 25% inhibitory white matter (GEN3, PULSE), L<->R mirroring,
   and 50-seed Tier 0 zero-desert guarantee + upgraded audit_tier0_seed scoring.
2. Renshaw interneuron (PROFILE_MAP=13) BBB safety invariants (OUT_L/R only, OUT_BITE strictly
   omitted, zero motor->motor / motor->exc Rocketship Latch, strictly ipsilateral axons, zero
   direct GEN3->Renshaw), MN->RC high-Pr STD, RC->target facilitation (Gene 35), and opposing
   5-HT (+gain) / LC-NE (-gain) / REM (-85%) gain switch.
3. Mammalian ventral-horn 2-AG calibration (30% spinal CB1R DSI vs 85% hippocampal CA1/DG DSI,
   slower sparse-MAGL clearance, astroglial CB1R->IP3->A1R excitatory DSE without sleep crosstalk)
   and conductance-based divisive perisomatic shunting + spinal 5-HT2A->KCC2 Ser940 reinforcement.
4. Vogels (2011) / D'amour-Froemke (2015) symmetric homeostatic iSTDP (Gene 34 rho_0 equilibrium,
   Ca2+-gated iLTP, unconditional non-DA depression below rho_0, biphasic DA / phasic eCB-iLTD
   learning gate, retrograde NO heterosynaptic LTP_GABA with S-nitrosylation ceiling, and spinal
   5-HT1A/REBUS protection).
5. Full v10 backwards compatibility (spinal_inhibition_architecture=False preserves v10 topology,
   zero Renshaw cells, strict motor isolation, and clean simulation).
"""
import os
import numpy as np

from models.organism import OrganismBlueprint, PROFILE_MAP
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import PHYSIO_GENE_UNLOCK_TIER, generate_dna
from core.physiology_engine import brain_step, compile_sparse_matrices_numba
from systems.simulator import WormEnvironment
from systems.state_manager import audit_tier0_seed

V11_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")
V10_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def _call_brain_step(env, frames_lived=2000):
    bp = env.blueprint
    return brain_step(
        frames_lived,
        env.activations, env.weights, env.inputs, env.neuron_health,
        env.calcium, env.vesicles, env.node_traces,
        env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin, env.norepinephrine,
        env.acetylcholine, env.melatonin, env.stomach, env.max_stomach,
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
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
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
        getattr(bp, "idx_io_climbing_l", -1),
        getattr(bp, "idx_io_climbing_r", -1),
        getattr(bp, "idx_vestib_proprio_l", -1),
        getattr(bp, "idx_vestib_proprio_r", -1),
        getattr(bp, "aldoc_domains_mask", None),
        getattr(bp, "cerebellar_domains_mask", None),
        env.oxytocin,
        env.oxt_metabolite,
        getattr(bp, "idx_oxytocin_pvn", -1),
        getattr(bp, "idx_smell_bots_l", -1),
        getattr(bp, "idx_smell_bots_r", -1),
        getattr(bp, "idx_touch_l", -1),
        getattr(bp, "idx_touch_r", -1),
        env.iprgc_melanopsin,
        0.5,
        env.lc_state,
        env.cx43_state,
        env.dopegal,
        getattr(bp, "node_hemisphere", None),
        getattr(bp, "domain_hemisphere", None),
        env.signal_history,
        getattr(bp, "splenial_seam_mask", None),
        getattr(bp, "tau_callosum", 0),
        getattr(bp, "tau_callosum_fast", 0),
        env.gaba_b_clamp,
        getattr(bp, "idx_amygdala_bla_r", -1),
        getattr(bp, "idx_amygdala_cea_r", -1),
        getattr(bp, "idx_lhb_lateral_r", -1),
        getattr(bp, "idx_lhb_medial_r", -1),
        getattr(bp, "spinal_domain_mask", None),
    )


def _make_clean_v11_env(tier=6, seed=42):
    bp = OrganismBlueprint(V11_PATH, seed=seed)
    curr = Curriculum(blueprint=bp, seed=seed)
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=EnvironmentBlueprint(), curriculum_tier=tier)
    env.activations.fill(0.0)
    env.signals.fill(0.0)
    env.inputs.fill(0.0)
    env.calcium.fill(0.0)
    env.node_traces.fill(0.0)
    env.refractory_timers.fill(0.0)
    env.neuron_fatigue.fill(0.0)
    env.ambient_gaba.fill(0.0)
    env.dopamine.fill(0.0)
    env.serotonin.fill(0.20)
    env.norepinephrine.fill(0.10)
    env.acetylcholine.fill(0.80)
    env.ecb_2ag.fill(0.0)
    env.nitric_oxide.fill(0.0)
    env.domain_ip3.fill(0.0)
    env.adenosine_pool.fill(0.0)
    env.neuron_health.fill(1.0)
    env.vesicles.fill(1.0)
    env.vlpo_state.fill(0.0)
    env.stomach[0] = env.max_stomach
    return env, bp


def test_1_ventral_horn_stoichiometry_and_50_seed_zero_desert():
    bp = OrganismBlueprint(V11_PATH, seed=42)
    assert bp.spinal_inhibition_architecture is True
    assert PROFILE_MAP["RENSHAW_INTERNEURON"] == 13
    assert len(bp.physio_start) == 38
    assert len(bp.physio_min) == 38 and len(bp.physio_max) == 38
    assert len(bp.get_physio_labels()) == 38
    assert len(PHYSIO_GENE_UNLOCK_TIER) == 38

    N = bp.num_neurons
    dist = bp.distance_buffer.reshape((N, N))
    special = set(bp.sensory_and_cpg_nodes + bp.motor_nodes)

    # OUT_L & OUT_R: 7/10 (70%) local perisomatic inhibition within r_max, 2 Renshaw cells per side
    for dom_name, motors in (("OUT_L", bp.motor_l), ("OUT_R", bp.motor_r)):
        hidden = [n for n in bp.named_domains[dom_name] if n not in special]
        local = [n for n in hidden if min(dist[n, m] for m in motors) <= bp.r_max]
        local_inh = [n for n in local if bp.node_signs[n] < 0.0]
        renshaw = [n for n in hidden if bp.node_biophysics_type[n] == 13]
        assert len(local) == 10, f"{dom_name} expected 10 local cells, got {len(local)}"
        assert len(local_inh) == 7, f"{dom_name} expected 7/10 (70%) local inhibitors, got {len(local_inh)}"
        assert len(renshaw) == 2, f"{dom_name} expected 2 Renshaw cells, got {len(renshaw)}"
        assert all(bp.node_signs[n] == -1.0 and bp.neuron_type[n] == 0 for n in renshaw)

    # Exact L <-> R mirror pairing of Renshaw cells
    rc_l = [n for n in bp.named_domains["OUT_L"] if bp.node_biophysics_type[n] == 13]
    rc_r = [n for n in bp.named_domains["OUT_R"] if bp.node_biophysics_type[n] == 13]
    assert {int(bp.mirror_partner[n]) for n in rc_l} == set(rc_r)

    # OUT_M (masticatory jaw pool): 5/9 (55.6%) inhibitory, ZERO Renshaw cells
    out_m_hid = [n for n in bp.named_domains["OUT_M"] if n not in special]
    assert sum(bp.node_signs[n] < 0.0 for n in out_m_hid) == 5
    assert all(bp.node_biophysics_type[n] != 13 for n in out_m_hid)

    # SPINAL_REFLEX_L/R: 6 medial CIN projection neurons (4/6 = 66.7% inhibitory V0d/dI6) + 8 lateral GM (50% inh)
    for dom_name, is_left in (("SPINAL_REFLEX_L", True), ("SPINAL_REFLEX_R", False)):
        sr_hid = [n for n in bp.named_domains[dom_name] if n not in special]
        cins = [n for n in sr_hid if bp.neuron_type[n] == 1]
        lats = [n for n in sr_hid if bp.neuron_type[n] == 0]
        assert len(cins) == 6 and len(lats) == 8
        assert sum(bp.node_signs[n] < 0.0 for n in cins) == 4, f"{dom_name} expected 4/6 (66.7%) V0d inh CINs"
        assert sum(bp.node_signs[n] < 0.0 for n in lats) == 4, f"{dom_name} expected 4/8 (50%) lateral inh INs"

    # GEN3_L/R and PULSE: ~25% inhibitory descending white matter
    for dom_name in ("GEN3_L", "GEN3_R"):
        wm = [n for n in bp.named_domains[dom_name] if bp.neuron_type[n] == 1]
        wm_inh = [n for n in wm if bp.node_signs[n] < 0.0]
        assert len(wm) >= 8 and len(wm_inh) >= 2
        frac = len(wm_inh) / len(wm)
        assert 0.15 <= frac <= 0.35, f"{dom_name} inhibitory WM fraction {frac:.2f} outside [0.15, 0.35]"

    pulse_wm = [n for n in bp.named_domains["PULSE"] if n not in special and bp.neuron_type[n] == 1]
    assert sum(bp.node_signs[n] < 0.0 for n in pulse_wm) >= 1

    # 50-seed Tier 0 zero-desert sweep + upgraded audit_tier0_seed validation
    for s in range(100, 150):
        b_s = OrganismBlueprint(V11_PATH, seed=s)
        c_s = Curriculum(blueprint=b_s, seed=s)
        t0 = set(c_s.get_tier(0).unlocked_nodes)
        d_s = b_s.distance_buffer.reshape((b_s.num_neurons, b_s.num_neurons))
        for dom_name, motors in (("OUT_L", b_s.motor_l), ("OUT_R", b_s.motor_r)):
            t0_local_inh = [
                n for n in b_s.named_domains[dom_name]
                if n in t0 and n not in motors and b_s.node_signs[n] < 0.0
                and min(d_s[n, m] for m in motors) <= b_s.r_max
            ]
            t0_rc = [n for n in t0_local_inh if b_s.node_biophysics_type[n] == 13]
            assert len(t0_local_inh) >= 2, f"Seed {s} {dom_name} starved in Tier 0 ({len(t0_local_inh)} inh)"
            assert len(t0_rc) >= 1, f"Seed {s} {dom_name} missing Tier 0 Renshaw cell"

    audit = audit_tier0_seed(V11_PATH, seed=42)
    assert audit["viable"] is True, f"v11 seed 42 should be viable, flags={audit['red_flags']}"
    assert 0.18 <= audit["motor_inhib_frac"] <= 0.65, f"Unexpected motor_inhib_frac={audit['motor_inhib_frac']:.3f}"
    assert audit["renshaw_count"] >= 2
    assert audit["contra_inhib_cins"] >= 2
    assert audit["score"] >= 75.0, f"Expected healthy score >= 75, got {audit['score']:.2f}"


def test_2_renshaw_bbb_safety_std_facilitation_and_monoamine_switch():
    env, bp = _make_clean_v11_env(tier=6, seed=42)
    N = bp.num_neurons
    mask = bp.flat_anatomy_mask.reshape((N, N))

    out_l = bp.named_domains["OUT_L"]
    out_r = bp.named_domains["OUT_R"]
    sr_l = bp.named_domains["SPINAL_REFLEX_L"]
    sr_r = bp.named_domains["SPINAL_REFLEX_R"]
    gen3_all = bp.named_domains["GEN3_L"] + bp.named_domains["GEN3_R"]
    rc_l = [n for n in out_l if bp.node_biophysics_type[n] == 13]
    rc_r = [n for n in out_r if bp.node_biophysics_type[n] == 13]
    all_rc = rc_l + rc_r

    # BBB safety invariants: zero Rocketship Latch, OUT_BITE strictly omitted, ipsilateral Renshaw only
    assert np.all(mask[np.ix_(bp.motor_nodes, bp.motor_nodes)] == 0.0)
    exc_nodes = np.where(bp.node_signs > 0.0)[0]
    assert np.all(mask[np.ix_(bp.motor_nodes, exc_nodes)] == 0.0)
    assert np.all(mask[bp.idx_bite, :] == 0.0), "OUT_BITE must have zero Renshaw / retrograde feedback!"
    assert np.all(mask[np.ix_(bp.motor_l, rc_l)] == 1.0)
    assert np.all(mask[np.ix_(bp.motor_r, rc_r)] == 1.0)
    assert np.all(mask[np.ix_(bp.motor_l, rc_r)] == 0.0)
    assert np.all(mask[np.ix_(bp.motor_r, rc_l)] == 0.0)

    right_hemi = np.where(bp.node_hemisphere == 1)[0]
    left_hemi = np.where(bp.node_hemisphere == -1)[0]
    assert np.all(mask[np.ix_(rc_l, right_hemi)] == 0.0), "Adult Renshaw axons must NEVER cross midline!"
    assert np.all(mask[np.ix_(rc_r, left_hemi)] == 0.0)
    assert np.all(mask[np.ix_(gen3_all, all_rc)] == 0.0), "No direct monosynaptic reticulospinal -> Renshaw!"

    # Excitatory OUT_L <-> OUT_R ping-pong blocked; V0d/V0v CINs open contralaterally
    out_l_exc = [n for n in out_l if bp.node_signs[n] > 0.0 and n not in bp.motor_nodes]
    out_r_exc = [n for n in out_r if bp.node_signs[n] > 0.0 and n not in bp.motor_nodes]
    assert np.all(mask[np.ix_(out_l_exc, out_r_exc)] == 0.0)
    sr_l_cin_inh = [n for n in sr_l if bp.neuron_type[n] == 1 and bp.node_signs[n] < 0.0]
    assert np.all(mask[np.ix_(sr_l_cin_inh, bp.motor_r)] == 1.0)

    # Functional Renshaw tests: opposing 5-HT (+gain) vs LC/NE (-gain) vs REM (-85%) + MN->RC STD
    m_l1 = int(bp.motor_l[0])
    rc0 = rc_l[0]
    d_rc = int(env.node_to_domain[rc0])

    def _probe_rc(ser_val=0.20, ne_val=0.10, rem=False, motor_trace=0.0, g35=1.0):
        e, _ = _make_clean_v11_env(tier=6, seed=42)
        e.physio_dna[35] = g35
        e.weights[m_l1 * N + rc0] = 0.60
        compile_sparse_matrices_numba(e.weights, N, e.csr_indices, e.csr_indptr, e.csc_indices, e.csc_indptr)
        e.activations[m_l1] = 1.0
        e.node_traces[m_l1] = motor_trace
        e.serotonin[d_rc] = ser_val
        e.norepinephrine[d_rc] = ne_val
        e.vlpo_state[0] = 2.0 if rem else 0.0
        _call_brain_step(e, frames_lived=2000)
        return float(e.activations[rc0]), float(e.signals[rc0])

    # Check threshold crossing under 5-HT enhancement vs LC/NE suppression vs REM suppression
    # Using a near-threshold collateral weight (0.20) so monoamine switch toggles firing cleanly
    def _probe_rc_firing(ser_val=0.20, ne_val=0.10, rem=False, motor_trace=0.0, w_col=0.22, g35=1.0):
        e, _ = _make_clean_v11_env(tier=6, seed=42)
        e.physio_dna[35] = g35
        e.weights[m_l1 * N + rc0] = w_col
        compile_sparse_matrices_numba(e.weights, N, e.csr_indices, e.csr_indptr, e.csc_indices, e.csc_indptr)
        e.activations[m_l1] = 1.0
        e.node_traces[m_l1] = motor_trace
        e.serotonin[d_rc] = ser_val
        e.norepinephrine[d_rc] = ne_val
        e.vlpo_state[0] = 2.0 if rem else 0.0
        _call_brain_step(e, frames_lived=2000)
        return float(e.activations[rc0])

    # Baseline vs 5-HT enhancement vs LC/NE suppression vs REM suppression vs MN->RC STD
    # Motor collateral signal is ~1.14; rc_thresh = 0.18:
    # - w_col=0.13 -> baseline ~0.148 (<0.18, silent); high 5-HT2A (~1.55x) -> ~0.23 (>0.18, fires!)
    # - w_col=0.28 -> baseline ~0.32 (>0.18, fires); high LC/NE (~0.40x) -> ~0.128 (<0.18, silent!)
    # - w_col=0.26 -> fresh motor_trace=0.0 (~0.295, fires); sustained motor_trace=0.90 (*0.415 -> 0.122, silent!)
    assert _probe_rc_firing(ser_val=0.0, ne_val=0.10, w_col=0.13) == 0.0
    assert _probe_rc_firing(ser_val=2.0, ne_val=0.10, w_col=0.13) == 1.0, "5-HT2A must enhance Renshaw gain!"
    assert _probe_rc_firing(ser_val=0.20, ne_val=0.10, w_col=0.28) == 1.0
    assert _probe_rc_firing(ser_val=0.20, ne_val=2.00, w_col=0.28) == 0.0, "LC/NE must suppress Renshaw braking!"
    assert _probe_rc_firing(ser_val=0.20, ne_val=0.10, rem=True, w_col=0.60) == 0.0, "REM must suppress Renshaw cells!"
    assert _probe_rc_firing(ser_val=0.20, ne_val=0.10, motor_trace=0.0, w_col=0.26) == 1.0
    assert _probe_rc_firing(ser_val=0.20, ne_val=0.10, motor_trace=0.90, w_col=0.26) == 0.0, "MN->RC collateral must show >50% STD!"

    # RC -> target facilitation with Ca2+ and Gene 35 scaling
    e_lo, _ = _make_clean_v11_env(tier=6, seed=42)
    e_hi, _ = _make_clean_v11_env(tier=6, seed=42)
    e_lo.physio_dna[35] = 0.60
    e_hi.physio_dna[35] = 1.60
    e_lo.activations[rc0] = 1.0
    e_hi.activations[rc0] = 1.0
    e_lo.calcium[rc0] = 0.05
    e_hi.calcium[rc0] = 0.65
    _call_brain_step(e_lo, frames_lived=2000)
    _call_brain_step(e_hi, frames_lived=2000)
    assert e_hi.signals[rc0] < e_lo.signals[rc0] < 0.0, (
        f"Facilitating high-Ca/high-G35 Renshaw release ({e_hi.signals[rc0]:.3f}) must exceed low ({e_lo.signals[rc0]:.3f})"
    )


def test_3_spinal_2ag_calibration_astroglial_a1r_dse_and_divisive_shunting():
    env, bp = _make_clean_v11_env(tier=6, seed=42)
    N = bp.num_neurons
    m_l1 = int(bp.motor_l[0])
    d_mot = int(env.node_to_domain[m_l1])
    # Pick a perisomatic F-type inhibitor and a local excitatory cell in OUT_L
    out_l = bp.named_domains["OUT_L"]
    inh_m = [n for n in out_l if bp.node_signs[n] < 0.0 and bp.node_biophysics_type[n] == 0][0]
    exc_m = [n for n in out_l if bp.node_signs[n] > 0.0 and n not in bp.motor_nodes][0]

    # Pick a DG cell + inhibitory cell in CORE1_L (non-spinal cortical/hippocampal comparison)
    c1_l = bp.named_domains["CORE1_L"]
    dg_post = c1_l[0]
    dg_inh = [n for n in c1_l if bp.node_signs[n] < 0.0 and n != dg_post]
    if not dg_inh:
        bp.node_signs[c1_l[1]] = -1.0
        dg_inh = [c1_l[1]]
    dg_pre = dg_inh[0]

    # 1) Compare 2-AG clearance rate: ventral horn (0.40 * p_magl_decay) vs DG (1.0 * p_magl_decay)
    e_clr, _ = _make_clean_v11_env(tier=6, seed=42)
    e_clr.ecb_2ag[m_l1] = 1.0
    e_clr.ecb_2ag[dg_post] = 1.0
    _call_brain_step(e_clr, frames_lived=2000)
    assert e_clr.ecb_2ag[m_l1] > e_clr.ecb_2ag[dg_post] + 0.08, (
        f"Sparse ventral MAGL must clear 2-AG slower on motor ({e_clr.ecb_2ag[m_l1]:.3f}) than DG ({e_clr.ecb_2ag[dg_post]:.3f})"
    )

    # 2) Verify 30% spinal CB1R DSI cap on motor (inhibitory brake remains 70% intact even at ecb_2ag=1.0)
    #    vs 85% hippocampal DSI on DG (brake collapses to 15%)
    def _motor_fires(ecb_val, w_exc, w_inh, ip3_val=0.0, ser_val=0.0):
        e, _ = _make_clean_v11_env(tier=6, seed=42)
        e.weights[exc_m * N + m_l1] = w_exc
        e.weights[inh_m * N + m_l1] = w_inh
        compile_sparse_matrices_numba(e.weights, N, e.csr_indices, e.csr_indptr, e.csc_indices, e.csc_indptr)
        e.activations[exc_m] = 1.0
        e.activations[inh_m] = 1.0
        e.ecb_2ag[m_l1] = ecb_val
        e.domain_ip3[d_mot] = ip3_val
        e.serotonin[d_mot] = ser_val
        _call_brain_step(e, frames_lived=2000)
        return float(e.activations[m_l1]), float(e.refractory_timers[m_l1]), float(e.adenosine_pool[d_mot])

    # With w_exc=0.50, w_inh=1.20: 70% retained spinal inhibition still vetoes firing at ecb_2ag=1.0
    # (whereas an 85% hippocampal DSI collapse would drop w_inh to 0.18 and let it fire!)
    act_mot_dsi, _, aden_after = _motor_fires(ecb_val=1.0, w_exc=0.50, w_inh=1.20)
    assert act_mot_dsi == 0.0, "Spinal 30% CB1R DSI cap must preserve >=70% motor inhibition (no 85% runaway disinhibition)!"
    assert aden_after < 0.10, "Ventral astroglial A1R DSE must not pollute global VLPO adenosine sleep pressure!"

    # 3) Verify astroglial CB1R -> IP3 -> A1R excitatory DSE reduces motor firing drive
    #    exc_m signal ~1.68; w_exc=0.10 -> 0.168 > 0.15 (fires), while IP3=1.5 A1R DSE -> ~0.141 < 0.15 (vetoed)
    act_no_ip3, ref_no_ip3, _ = _motor_fires(ecb_val=0.0, w_exc=0.10, w_inh=0.0, ip3_val=0.0)
    act_hi_ip3, ref_hi_ip3, _ = _motor_fires(ecb_val=0.0, w_exc=0.10, w_inh=0.0, ip3_val=1.5)
    assert act_no_ip3 == 1.0 and act_hi_ip3 == 0.0, "Astroglial IP3->A1R excitatory DSE must dampen sub-ceiling motor drive!"

    # 4) Verify divisive perisomatic shunting + spinal 5-HT2A -> KCC2 Ser940 reinforcement:
    #    Under high excitatory drive (w_exc=1.8, w_inh=1.5), motor stays inside modulated rate-coding range
    #    (refractory_timers > 0 -> non-saturated ISI) rather than slamming into max-rate refractory=0!
    _, ref_unshunted, _ = _motor_fires(ecb_val=0.0, w_exc=1.8, w_inh=0.0, ser_val=0.0)
    _, ref_shunted, _ = _motor_fires(ecb_val=0.0, w_exc=1.8, w_inh=1.5, ser_val=0.0)
    _, ref_kcc2, _ = _motor_fires(ecb_val=0.0, w_exc=1.8, w_inh=1.5, ser_val=1.6)
    assert ref_shunted > ref_unshunted, (
        f"Divisive shunting must restore graded rate-coding (ref_shunted={ref_shunted} > ref_unshunted={ref_unshunted})"
    )
    assert ref_kcc2 > ref_shunted, (
        f"Spinal 5-HT2A->KCC2 Ser940 must strengthen inhibitory shunting (kcc2={ref_kcc2} > shunted={ref_shunted})"
    )


def test_4_vogels_froemke_homeostatic_istdp_and_divergent_neuromodulation():
    bp_ref = OrganismBlueprint(V11_PATH, seed=42)
    N = bp_ref.num_neurons
    m_l1 = int(bp_ref.motor_l[0])
    out_l = bp_ref.named_domains["OUT_L"]
    inh_m = [n for n in out_l if bp_ref.node_signs[n] < 0.0 and bp_ref.node_biophysics_type[n] == 0][0]
    w_idx = inh_m * N + m_l1

    def _run_istdp(y_post, ca_post=0.60, da=0.20, ser=0.20, ecb=0.0, no=0.0, w_init=0.40, rho0=0.25):
        e, _ = _make_clean_v11_env(tier=6, seed=42)
        d_m = int(e.node_to_domain[m_l1])
        e.physio_dna[0] = 0.05  # amplified lr for clear single-step readout
        e.physio_dna[34] = rho0
        e.weights[w_idx] = w_init
        compile_sparse_matrices_numba(e.weights, N, e.csr_indices, e.csr_indptr, e.csc_indices, e.csc_indptr)
        e.node_traces[inh_m] = 0.80
        e.node_traces[m_l1] = y_post
        e.calcium[m_l1] = ca_post
        e.dopamine[d_m] = da
        e.serotonin[d_m] = ser
        e.ecb_2ag[m_l1] = ecb
        e.nitric_oxide[m_l1] = no
        _call_brain_step(e, frames_lived=2000)
        return float(e.weights[w_idx])

    # (a) Overactive motor (y_post = 0.80 > rho_0 = 0.25) -> self-limiting iLTP!
    w_iltp = _run_istdp(y_post=0.80, ca_post=0.60, da=0.25, w_init=0.40)
    assert w_iltp > 0.40, f"Overactive motor must trigger Vogels iLTP, got {w_iltp:.6f}"
    # Lower Ca2+ reduces iLTP (D'amour & Froemke self-limiting Ca2+/NMDAR gate)
    w_iltp_loca = _run_istdp(y_post=0.80, ca_post=0.05, da=0.25, w_init=0.40)
    assert w_iltp > w_iltp_loca > 0.40, "Higher postsynaptic Ca2+ must drive stronger self-limiting iLTP"

    # (b) Silenced motor (y_post = 0.0 < rho_0 = 0.25) -> unconditional non-DA relaxation (no DA punishment!)
    w_silent_lo_da = _run_istdp(y_post=0.0, da=0.05, w_init=0.40)
    w_silent_hi_da = _run_istdp(y_post=0.0, da=0.35, w_init=0.40)
    assert 0.005 <= w_silent_lo_da < 0.40, "Silenced motor must gently relax inhibition via Vogels offset"
    assert np.isclose(w_silent_lo_da, w_silent_hi_da, atol=1e-9), (
        f"Silent-post relaxation must be unconditional (not DA-amplified): lo={w_silent_lo_da:.6f}, hi={w_silent_hi_da:.6f}"
    )

    # (c) Gene 34 (rho_0) controls equilibrium set-point: at y_post=0.30, rho0=0.18 -> iLTP, rho0=0.42 -> iLTD
    w_low_rho = _run_istdp(y_post=0.30, rho0=0.18, w_init=0.40)
    w_hi_rho = _run_istdp(y_post=0.30, rho0=0.42, w_init=0.40)
    assert w_low_rho > 0.40 and w_hi_rho < 0.40, f"Gene 34 must shift iSTDP equilibrium: {w_low_rho:.6f} vs {w_hi_rho:.6f}"

    # (d) Biphasic Dopamine + 2-AG eCB-iLTD disinhibition window at high phasic DA (> 0.50)
    w_tonic_da = _run_istdp(y_post=0.60, da=0.25, ecb=0.80, w_init=0.40)
    w_phasic_da = _run_istdp(y_post=0.60, da=1.20, ecb=0.80, w_init=0.40)
    assert w_phasic_da < w_tonic_da, (
        f"Phasic DA + 2-AG must open disinhibitory eCB-iLTD window vs tonic DA: {w_phasic_da:.6f} vs {w_tonic_da:.6f}"
    )

    # (e) Retrograde NO heterosynaptic LTP_GABA with S-nitrosylation saturation ceiling at |w| = 1.40
    w_no_mid = _run_istdp(y_post=0.25, no=0.85, w_init=0.40)
    w_no_ceil = _run_istdp(y_post=0.25, no=0.85, w_init=1.45)
    assert w_no_mid > 0.40, f"Retrograde NO must drive heterosynaptic LTP_GABA, got {w_no_mid:.6f}"
    assert np.isclose(w_no_ceil, 1.45, atol=1e-7), f"S-nitrosylation ceiling must cap NO LTP above 1.40, got {w_no_ceil:.6f}"

    # (f) Spinal 5-HT protection: supra-tonic serotonin does NOT prune spinal motor inhibition
    w_calm_5ht = _run_istdp(y_post=0.25, da=0.05, ser=0.20, w_init=0.85)
    w_hi_5ht = _run_istdp(y_post=0.25, da=0.05, ser=1.80, w_init=0.85)
    assert np.isclose(w_calm_5ht, w_hi_5ht, atol=1e-9), "Spinal motor inhibition must be protected from 5-HT1A/REBUS erasure!"


def test_5_v10_backwards_compatibility_and_live_v11_rollout():
    import copy
    import json
    import tempfile

    bp11 = OrganismBlueprint(V11_PATH, seed=42)
    raw_legacy = copy.deepcopy(bp11.raw_json)
    raw_legacy["spinal_inhibition_architecture"] = False
    with tempfile.TemporaryDirectory() as tmpdir:
        legacy_path = os.path.join(tmpdir, "legacy_no_spinal.json")
        with open(legacy_path, "w") as f:
            json.dump(raw_legacy, f)
        bp10 = OrganismBlueprint(legacy_path, seed=42)
    assert bp10.spinal_inhibition_architecture is False
    assert int(np.sum(bp10.node_biophysics_type == 13)) == 0
    mask10 = bp10.flat_anatomy_mask.reshape((bp10.num_neurons, bp10.num_neurons))
    assert np.all(mask10[bp10.motor_nodes, :] == 0.0), "legacy opt-out strict motor isolation must remain unchanged"

    cur10 = Curriculum(bp10, seed=42)
    dna10 = generate_dna(bp10, cur10, target_tier=0, seed=42)
    env10 = WormEnvironment(dna=dna10, blueprint=bp10, curriculum=cur10, curriculum_tier=0)
    for _ in range(25):
        env10.step(fast_mode=True)
        assert not np.isnan(env10.activations).any()

    # Live v11 Tier 0 simulation smoke test through fast_physics_step -> brain_step
    cur11 = Curriculum(bp11, seed=42)
    dna11 = generate_dna(bp11, cur11, target_tier=0, seed=42)
    env11 = WormEnvironment(dna=dna11, blueprint=bp11, curriculum=cur11, curriculum_tier=0)
    for _ in range(60):
        env11.step(fast_mode=True)
        assert not np.isnan(env11.activations).any()
    assert not np.isnan(env11.weights).any()


if __name__ == "__main__":
    test_1_ventral_horn_stoichiometry_and_50_seed_zero_desert()
    test_2_renshaw_bbb_safety_std_facilitation_and_monoamine_switch()
    test_3_spinal_2ag_calibration_astroglial_a1r_dse_and_divisive_shunting()
    test_4_vogels_froemke_homeostatic_istdp_and_divergent_neuromodulation()
    test_5_v10_backwards_compatibility_and_live_v11_rollout()
    print("🎉 ALL SPINAL MOTOR INHIBITION & HOMEOSTATIC E:I TESTS PASSED!")
