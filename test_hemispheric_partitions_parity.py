"""
test_hemispheric_partitions_parity.py
=====================================
Phase 5 Gate Verification Suite:
1. POSIX SHM hemispheric ring buffer lifecycle (create, zero-copy attach, close, unlink).
2. Lockstep tau_callosum arrival parity between monolithic WormEnvironment (headless.py path)
   and the 3-worker POSIX SHM hemispheric split (HEMISPHERE_L + HEMISPHERE_R + MIDLINE_HUB).
3. End-to-end 50-tick bilateral 8x8 sensory -> callosal ring -> fibrous syncytium -> egress_ring flow.
"""
import os
import random
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH
from systems.simulator import WormEnvironment
from partitions.hemisphere_worker import HemisphereWorker
from partitions.midline_hub import MidlineHubWorker

V11_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def _unique_shm_id():
    return random.randint(20000, 90000)


def test_shm_hemispheric_ring_buffers_lifecycle():
    """Verify zero-copy POSIX SHM visibility across creator & consumer attachments for all v11 rings."""
    cid = _unique_shm_id()
    owner = OrganismSharedMemory(client_id=cid, create=True)
    consumer = None
    try:
        consumer = OrganismSharedMemory(client_id=cid, create=False)
        owner.callosum_l2r_ring[3, 128] = 1.75
        owner.callosum_r2l_ring[5, 384] = -0.85
        owner.midline_signals_ring[2, 856] = 0.90
        owner.hemi_meta_ring[1, 6] = 1.0
        owner.syncytium_meta_ring[0, 12] = 2.25

        assert consumer.callosum_l2r_ring[3, 128] == 1.75
        assert consumer.callosum_r2l_ring[5, 384] == -0.85
        assert consumer.midline_signals_ring[2, 856] == 0.90
        assert consumer.hemi_meta_ring[1, 6] == 1.0
        assert consumer.syncytium_meta_ring[0, 12] == 2.25
    finally:
        if consumer is not None:
            consumer.close()
        owner.close()
        owner.unlink()


def test_lockstep_tau_callosum_parity_monolithic_vs_3worker_shm():
    """
    Verify exact tick-for-tick arrival parity between:
    (A) Monolithic WormEnvironment (headless.py brain_step with signal_history, tau_callosum=2, tau_fast=1)
    (B) 3-Worker POSIX SHM split (HEMISPHERE_L + HEMISPHERE_R + MIDLINE_HUB over callosum_ring)
    Testing all four pathways simultaneously:
      - Intrahemispheric L -> L (tick 0 = 1 frame)
      - Fast commissural GEN3_L -> GEN3_R (tick 1 = 2 frames, tau_fast=1)
      - General callosal OLF_L -> OLF_R_inh (tick 2 = 3 frames, tau_callosum=2)
      - Midline hub relay OLF_L -> INTERO (tick 0) -> OLF_R (tick 1 = 2 frames via dynamical relay!)
    """
    cid = _unique_shm_id()
    shm_gw = OrganismSharedMemory(client_id=cid, create=True)
    shm_l = shm_r = shm_m = None
    try:
        shm_l = OrganismSharedMemory(client_id=cid, create=False)
        shm_r = OrganismSharedMemory(client_id=cid, create=False)
        shm_m = OrganismSharedMemory(client_id=cid, create=False)

        bp = OrganismBlueprint(V11_PATH)
        curr = Curriculum(blueprint=bp)
        env_bp = EnvironmentBlueprint()
        N = bp.num_neurons

        dna = np.zeros(bp.dna_length, dtype=np.float64)
        dna[bp.synapse_count:] = bp.physio_start.copy()

        # Select deterministic probe neurons matching all legal v11 BBB rules
        src_olf_l = [n for n in bp.named_domains["OLFACTORY_L"] if bp.node_signs[n] > 0 and not bp.protected_nodes_mask[n]][0]
        tgt_olf_l = [n for n in bp.named_domains["OLFACTORY_L"] if n != src_olf_l and not bp.protected_nodes_mask[n]][0]
        tgt_olf_r_callosal = [n for n in bp.named_domains["OLFACTORY_R"] if bp.node_signs[n] < 0 and not bp.protected_nodes_mask[n]][0]
        src_gen3_l = [n for n in bp.named_domains["GEN3_L"] if bp.node_signs[n] > 0][0]
        tgt_gen3_r_fast = [n for n in bp.named_domains["GEN3_R"] if bp.node_signs[n] > 0][0]
        mid_relay = [n for n in bp.named_domains["SOMA1"] if bp.node_signs[n] > 0][0]
        tgt_olf_r_mid = [n for n in bp.named_domains["OLFACTORY_R"] if n != tgt_olf_r_callosal and bp.node_signs[n] > 0 and not bp.protected_nodes_mask[n]][0]

        # Wire probe connectome identically into monolithic DNA and all 3 SHM workers
        for s, t in (
            (src_olf_l, tgt_olf_l),
            (src_olf_l, tgt_olf_r_callosal),
            (src_gen3_l, tgt_gen3_r_fast),
            (src_olf_l, mid_relay),
            (mid_relay, tgt_olf_r_mid),
        ):
            dna[s * N + t] = 1.4
            bp.flat_anatomy_mask[s * N + t] = 1.0  # ensure clean test probe

        # --- (A) Monolithic headless.py brain_step instance ---
        mono = WormEnvironment(dna=dna.copy(), blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=6)
        # --- (B) 3-Worker POSIX SHM instances ---
        wl = HemisphereWorker(shm_l, side="L", schema_path=V11_PATH, dna=dna.copy(), tier=6)
        wr = HemisphereWorker(shm_r, side="R", schema_path=V11_PATH, dna=dna.copy(), tier=6)
        wm = MidlineHubWorker(shm_m, schema_path=V11_PATH, dna=dna.copy(), tier=6)

        for inst in (mono, wl, wr, wm):
            inst.allowed_node_mask[:] = True
            inst.neuron_health[:] = 1.0
            inst.refractory_timers[:] = 0.0
            inst.neuron_fatigue[:] = 0.0
            inst.ambient_gaba[:] = 0.0
            inst.signal_history[:] = 0.0
            inst.gaba_b_clamp[:] = 0.0
            inst.stomach[0] = 0.0
            inst.satiety_ghrelin[0] = 1.0
            inst.satiety_leptin[0] = 0.0
            inst.weights[:] = dna[:bp.synapse_count]
            inst.blueprint.flat_anatomy_mask[:] = bp.flat_anatomy_mask[:]
            inst.compile_sparse_matrices()
            inst.activations[:] = 0.0

        # Identical t=0 single-tick presynaptic pulse in Left Hemisphere
        for inst in (mono, wl):
            inst.activations[src_olf_l] = 1.0
            inst.activations[src_gen3_l] = 1.0
            inst.calcium[src_gen3_l] = 0.8

        mono_trace = []
        shm_trace = []
        mid_fired_t0 = False
        mid_relayed_to_r = False

        for tick in range(4):
            # Step Monolithic
            mono.inputs[:] = 0.0
            brain_step(
                tick,
                mono.activations, mono.weights, mono.inputs, mono.neuron_health,
                mono.calcium, mono.vesicles, mono.node_traces,
                mono.astrocyte_gaba, mono.ambient_gaba, mono.dopamine, mono.serotonin,
                mono.norepinephrine, mono.acetylcholine, mono.melatonin,
                mono.stomach, bp.max_stomach,
                mono.allowed_node_mask, mono.resurrected_nodes, mono.resurrected_domains, mono.coma_counter,
                mono.refractory_timers, mono.node_to_domain,
                mono.signals, bp.node_signs,
                mono.adenosine_pool, mono.metabolic_waste,
                mono.neuron_fatigue, mono.synaptic_tags,
                mono.csr_indices, mono.csr_indptr, mono.csc_indices, mono.csc_indptr,
                bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
                mono.vesicular_zinc, mono.sac_ach, mono.sac_gaba,
                bp.num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
                bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
                bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
                bp.num_domains, bp.trace_decay, bp.decay_rate,
                bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
                mono.physio_dna, bp.flat_anatomy_mask, mono.flat_tier_mask,
                bp.protected_nodes_mask, bp.neuro_domains_mask,
                bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
                bp.idx_eye_l, bp.idx_eye_r,
                mono.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
                bp.motor_domain_mask,
                bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
                mono.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
                rem_ach=mono.rem_ach, satiety_cck=mono.satiety_cck, satiety_leptin=mono.satiety_leptin,
                satiety_ghrelin=mono.satiety_ghrelin, a1_receptors=mono.a1_receptors,
                fear_domains_mask=bp.fear_domains_mask, nitric_oxide=mono.nitric_oxide,
                idx_stomach_cramp=bp.idx_stomach_cramp, visual_domains_mask=bp.visual_domains_mask,
                abgc_domains_mask=bp.abgc_domains_mask, dg_domains_mask=bp.dg_domains_mask,
                idx_bite=bp.idx_bite, ecb_2ag=mono.ecb_2ag, domain_ip3=mono.domain_ip3,
                domain_lactate=mono.domain_lactate, idx_lhb_lateral=bp.idx_lhb_lateral,
                idx_lhb_medial=bp.idx_lhb_medial, lhb_state=mono.lhb_state,
                domain_potassium=mono.domain_potassium, idx_amygdala_bla=bp.idx_amygdala_bla,
                domain_d_serine=mono.domain_d_serine, domain_glycine=mono.domain_glycine,
                cb_state=mono.cb_state,
                idx_io_climbing_l=bp.idx_io_climbing_l, idx_io_climbing_r=bp.idx_io_climbing_r,
                idx_vestib_proprio_l=bp.idx_vestib_proprio_l, idx_vestib_proprio_r=bp.idx_vestib_proprio_r,
                aldoc_domains_mask=bp.aldoc_domains_mask, cerebellar_domains_mask=bp.cerebellar_domains_mask,
                oxytocin=mono.oxytocin, oxt_metabolite=mono.oxt_metabolite,
                idx_oxytocin_pvn=bp.idx_oxytocin_pvn,
                idx_smell_bots_l=getattr(bp, 'idx_smell_bots_l', -1),
                idx_smell_bots_r=getattr(bp, 'idx_smell_bots_r', -1),
                iprgc_melanopsin=mono.iprgc_melanopsin, sun_intensity=1.0,
                lc_state=mono.lc_state, cx43_state=mono.cx43_state, dopegal=mono.dopegal,
                node_hemisphere=bp.node_hemisphere,
                domain_hemisphere=bp.domain_hemisphere,
                signal_history=mono.signal_history,
                splenial_seam_mask=bp.splenial_seam_mask,
                tau_callosum=bp.tau_callosum,
                tau_callosum_fast=bp.tau_callosum_fast,
                gaba_b_clamp=mono.gaba_b_clamp,
                idx_amygdala_bla_r=bp.idx_amygdala_bla_r,
                idx_amygdala_cea_r=bp.idx_amygdala_cea_r,
                idx_lhb_lateral_r=bp.idx_lhb_lateral_r,
                idx_lhb_medial_r=bp.idx_lhb_medial_r,
                spinal_domain_mask=bp.spinal_domain_mask,
            )

            # Step 3 SHM workers in lockstep (L & R publish callosal rings, then Midline relays)
            wl.step_tick(tick, inject_sensors=False)
            wr.step_tick(tick, inject_sensors=False)
            wm.step_tick(tick, inject_sensors=False)

            mono_snap = (
                int(mono.activations[tgt_olf_l] > 0.5),
                int(mono.activations[tgt_gen3_r_fast] > 0.5),
                int(mono.activations[tgt_olf_r_callosal] > 0.5),
            )
            shm_snap = (
                int(wl.activations[tgt_olf_l] > 0.5),
                int(wr.activations[tgt_gen3_r_fast] > 0.5),
                int(wr.activations[tgt_olf_r_callosal] > 0.5),
            )
            mono_trace.append(mono_snap)
            shm_trace.append(shm_snap)
            if tick == 0 and wm.activations[mid_relay] > 0.5 and mono.activations[mid_relay] > 0.5:
                mid_fired_t0 = True
            if wr.activations[tgt_olf_r_mid] > 0.5:
                mid_relayed_to_r = True

            # Silence pulse sources after tick 0
            mono.activations[src_olf_l] = 0.0
            mono.activations[src_gen3_l] = 0.0
            wl.activations[src_olf_l] = 0.0
            wl.activations[src_gen3_l] = 0.0

        # Exact tick-for-tick arrival parity across all 3 direct pathways!
        assert mono_trace == shm_trace, f"Parity mismatch!\n  Monolithic: {mono_trace}\n  3-Worker SHM: {shm_trace}"
        # Confirm expected arrival ticks:
        # tick 0: ipsi=1, fast=0, callosal=0
        # tick 1: fast=1, callosal=0
        # tick 2: callosal=1
        assert mono_trace[0] == (1, 0, 0), f"Unexpected tick 0 pattern: {mono_trace[0]}"
        assert mono_trace[1][1] == 1 and mono_trace[1][2] == 0, f"Unexpected tick 1 pattern: {mono_trace[1]}"
        assert mono_trace[2][2] == 1, f"Unexpected tick 2 pattern: {mono_trace[2]}"
        assert mid_fired_t0, "Midline hub relay neuron must fire at tick 0 matching monolithic brain_step!"
        assert mid_relayed_to_r, "Midline hub must relay spike across midline_signals_ring to HEMISPHERE_R!"
    finally:
        for s in (shm_l, shm_r, shm_m):
            if s is not None:
                s.close()
        shm_gw.close()
        shm_gw.unlink()


def test_3worker_shm_live_50_ticks_end_to_end():
    """Verify 50 live ticks across HEMISPHERE_L + HEMISPHERE_R + MIDLINE_HUB over POSIX SHM."""
    cid = _unique_shm_id()
    shm_gw = OrganismSharedMemory(client_id=cid, create=True)
    shm_l = shm_r = shm_m = None
    try:
        shm_l = OrganismSharedMemory(client_id=cid, create=False)
        shm_r = OrganismSharedMemory(client_id=cid, create=False)
        shm_m = OrganismSharedMemory(client_id=cid, create=False)

        bp = OrganismBlueprint(V11_PATH)
        dna = np.zeros(bp.dna_length, dtype=np.float64)
        dna[bp.synapse_count:] = bp.physio_start.copy()

        wl = HemisphereWorker(shm_l, side="L", schema_path=V11_PATH, dna=dna.copy(), tier=6)
        wr = HemisphereWorker(shm_r, side="R", schema_path=V11_PATH, dna=dna.copy(), tier=6)
        wm = MidlineHubWorker(shm_m, schema_path=V11_PATH, dna=dna.copy(), tier=6)

        for tick in range(50):
            slot = tick % RING_BUFFER_DEPTH
            s = shm_gw.sensory_ring[slot]
            s.fill(0.0)
            s[0] = float(tick)
            s[2] = 500.0  # w_x
            s[3] = 500.0  # w_y
            s[4] = 0.0    # w_angle (facing +X)
            s[5] = 2500.0 # stomach
            s[6] = 100.0  # health
            s[7] = 1.0    # sun_intensity
            s[8] = 800.0  # sun_x
            s[9] = 500.0  # sun_y
            s[10] = 22.0  # temp
            s[17] = 2.0   # 2 foods ahead-left and ahead-right
            s[20], s[21] = 540.0, 480.0
            s[22], s[23] = 540.0, 520.0

            wl.step_tick(tick, s)
            wr.step_tick(tick, s)
            wm.step_tick(tick, s)

            egress = shm_gw.egress_ring[slot]
            assert int(egress[2]) == len(bp.motor_nodes)
            assert not np.isnan(egress).any()
            assert not np.isnan(wl.activations).any() and not np.isnan(wr.activations).any()

        # Confirm both left and right eyes sensed visual targets via ipsilateral 8x8 raycasters
        assert np.max(wl.inputs[0:64]) > 0.0, "Left Hemisphere 8x8 eye must detect ahead-left food!"
        assert np.max(wr.inputs[256:320]) > 0.0, "Right Hemisphere 8x8 eye must detect ahead-right food!"
    finally:
        for s in (shm_l, shm_r, shm_m):
            if s is not None:
                s.close()
        shm_gw.close()
        shm_gw.unlink()
