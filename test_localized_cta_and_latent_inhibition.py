# test_localized_cta_and_latent_inhibition.py
# Verifies anatomically localized visceral CTA (OLFACTORY + INSULA_PBN only),
# periglomerular lateral inhibition, local CCK x DA latent inhibition across 900f,
# physical SUBTYPE_ELPBN_CGRP requirement, and stratified Tier 4 INSULA_PBN unlocks.
# All comments strictly use Python # syntax throughout.
import numpy as np

from models.organism import (
    OrganismBlueprint,
    PROFILE_MAP,
    SUBTYPE_AIC_GUST,
    SUBTYPE_ELPBN_CGRP,
)
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment


def _make_env(tier=5, seed=839149, life_seed=4242):
    bp = OrganismBlueprint("species_org_v12.json", seed=seed)
    curr = Curriculum(blueprint=bp, seed=seed)
    t_obj = curr.get_tier(tier)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=0, num_birds=0)
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna, bp, curr, starting_yolk=t_obj.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
    env.reset(dna=dna, starting_yolk=t_obj.starting_yolk, curriculum_tier=tier, life_seed=life_seed)
    env.frames_lived = int(env.physio_dna[18] + env.physio_dna[19]) + 100
    env.neuron_health[:] = 1.0
    env.allowed_node_mask[:] = True
    env.vlpo_state[:] = 0
    env.stomach[0] = env.max_stomach
    env.worm_health[0] = 100.0
    env.birds_active[:] = False
    env.bots_active[:] = False
    env.foods_active[:] = False
    return bp, curr, env


def _drive_chemo_bite(env, bp, or1_val, or2_val, cck_val, da_val, ach_val=0.90, frames=6):
    N = bp.num_neurons
    or1_nodes = [bp.idx_smell_food_l_1, bp.idx_smell_food_r_1]
    or2_nodes = [bp.idx_smell_food_l_2, bp.idx_smell_food_r_2]
    for _ in range(frames):
        env.inputs.fill(0.0)
        for n in or1_nodes:
            if 0 <= n < N:
                env.inputs[n] = or1_val
        for n in or2_nodes:
            if 0 <= n < N:
                env.inputs[n] = or2_val
        if 0 <= bp.idx_bite < N:
            env.inputs[bp.idx_bite] = 0.95
            env.refractory_timers[bp.idx_bite] = 0.0
            env.activations[bp.idx_bite] = 1.0
            env.next_activations = None
        env.satiety_cck[0] = cck_val
        env.dopamine[:] = da_val
        env.acetylcholine[:] = ach_val
        env.stomach[0] = 0.80 * env.max_stomach
        env.worm_health[0] = 100.0
        env.vlpo_state[:] = 0
        env.env_objects[25, 2] = 0.0
        # Invoke brain_step directly so physics does not overwrite injected sensor values
        from core.physiology_engine import brain_step
        brain_step(
            env.frames_lived,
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
            bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
            env.vesicular_zinc, env.sac_ach, env.sac_gaba,
            bp.num_neurons, env.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            env.num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
            env.physio_dna, bp.flat_anatomy_mask, env.flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
            env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
            satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
            fear_domains_mask=bp.fear_domains_mask, nitric_oxide=env.nitric_oxide,
            idx_stomach_cramp=bp.idx_stomach_cramp, visual_domains_mask=bp.visual_domains_mask,
            abgc_domains_mask=bp.abgc_domains_mask, dg_domains_mask=bp.dg_domains_mask,
            idx_bite=bp.idx_bite, ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3,
            domain_lactate=env.domain_lactate, idx_lhb_lateral=bp.idx_lhb_lateral,
            idx_lhb_medial=bp.idx_lhb_medial, lhb_state=env.lhb_state,
            domain_potassium=env.domain_potassium, idx_amygdala_bla=bp.idx_amygdala_bla,
            domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
            cb_state=env.cb_state,
            idx_io_climbing_l=bp.idx_io_climbing_l, idx_io_climbing_r=bp.idx_io_climbing_r,
            idx_vestib_proprio_l=bp.idx_vestib_proprio_l, idx_vestib_proprio_r=bp.idx_vestib_proprio_r,
            aldoc_domains_mask=bp.aldoc_domains_mask, cerebellar_domains_mask=bp.cerebellar_domains_mask,
            oxytocin=env.oxytocin, oxt_metabolite=env.oxt_metabolite,
            idx_oxytocin_pvn=bp.idx_oxytocin_pvn,
            idx_smell_bots_l=getattr(bp, 'idx_smell_bots_l', -1),
            idx_smell_bots_r=getattr(bp, 'idx_smell_bots_r', -1),
            iprgc_melanopsin=env.iprgc_melanopsin, sun_intensity=1.0,
            lc_state=env.lc_state, cx43_state=env.cx43_state, dopegal=env.dopegal,
            node_hemisphere=bp.node_hemisphere,
            domain_hemisphere=bp.domain_hemisphere,
            signal_history=env.signal_history,
            splenial_seam_mask=bp.splenial_seam_mask,
            tau_callosum=bp.tau_callosum,
            tau_callosum_fast=bp.tau_callosum_fast,
            gaba_b_clamp=env.gaba_b_clamp,
            idx_amygdala_bla_r=bp.idx_amygdala_bla_r,
            idx_amygdala_cea_r=bp.idx_amygdala_cea_r,
            idx_lhb_lateral_r=bp.idx_lhb_lateral_r,
            idx_lhb_medial_r=bp.idx_lhb_medial_r,
            spinal_domain_mask=getattr(bp, 'spinal_domain_mask', None),
            rng_state=env.brain_rng_state,
            node_metab_weight=env.node_metab_weight,
            node_synaptic_maturity=env.node_synaptic_maturity,
            connectome_ratio_u=env.connectome_ratio_u,
            raw_bird_odor=env.raw_bird_odor,
            bird_sensor_nodes=bp.bird_sensor_nodes,
            bird_odor_state=env.bird_odor_state,
            domain_metab_state=env.domain_metab_state,
            scratch_nf=env.brain_scratch_nf,
            scratch_nb=env.brain_scratch_nb,
            scratch_df=env.brain_scratch_df,
            scratch_di=env.brain_scratch_di,
            scratch_db=env.brain_scratch_db,
            p_struct=env.p_struct,
            cog_state=env.cog_state,
            node_in_domain_pos=getattr(bp, 'node_in_domain_pos', None),
            hipp_pfc_nodes=getattr(bp, 'hipp_pfc_nodes', None),
            gm_rmax_enforced=True,
            chemosensory_domains_mask=bp.chemosensory_domains_mask,
            node_subtype_id=bp.node_subtype_id,
        )
        env.frames_lived += 1


def test_1_strict_anatomical_localization_no_global_flood():
    bp, _, env = _make_env(tier=5)
    # Verify chemosensory mask covers strictly OLFACTORY_* and INSULA_PBN_*
    chemo_doms = [bp.domain_labels[d] for d in range(bp.num_domains) if bp.chemosensory_domains_mask[d]]
    assert set(chemo_doms) == {"OLFACTORY_L", "OLFACTORY_R", "INSULA_PBN_L", "INSULA_PBN_R"}, (
        f"Unexpected chemosensory domains: {chemo_doms}"
    )

    # Simultaneously drive non-chemosensory receptors + SMELL_FOOD_L_1 during OUT_BITE
    non_chemo_names = ["TEMP_HOT_L", "TEMP_COLD_L", "TEMP_HOT_R", "TEMP_COLD_R", "TOUCH_L", "TOUCH_R", "PAIN_L", "PAIN_R", "SCN_CLOCK", "CPG_PACEMAKER"]
    non_chemo_ids = [bp.anatomy_map[k] for k in non_chemo_names if k in bp.anatomy_map]
    from core.physiology_engine import brain_step
    for _ in range(4):
        env.inputs.fill(0.0)
        for nid in non_chemo_ids:
            env.inputs[nid] = 0.95
        env.inputs[bp.idx_smell_food_l_1] = 0.95
        env.inputs[bp.idx_bite] = 0.95
        env.refractory_timers[bp.idx_bite] = 0.0
        env.activations[bp.idx_bite] = 1.0
        env.satiety_cck[0] = 0.0
        env.dopamine[:] = 0.0
        env.acetylcholine[:] = 0.90
        brain_step(
            env.frames_lived,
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
            bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
            env.vesicular_zinc, env.sac_ach, env.sac_gaba,
            bp.num_neurons, env.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            env.num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
            env.physio_dna, bp.flat_anatomy_mask, env.flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
            env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
            satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
            fear_domains_mask=bp.fear_domains_mask, nitric_oxide=env.nitric_oxide,
            idx_stomach_cramp=bp.idx_stomach_cramp, visual_domains_mask=bp.visual_domains_mask,
            abgc_domains_mask=bp.abgc_domains_mask, dg_domains_mask=bp.dg_domains_mask,
            idx_bite=bp.idx_bite, ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3,
            domain_lactate=env.domain_lactate, idx_lhb_lateral=bp.idx_lhb_lateral,
            idx_lhb_medial=bp.idx_lhb_medial, lhb_state=env.lhb_state,
            domain_potassium=env.domain_potassium, idx_amygdala_bla=bp.idx_amygdala_bla,
            domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
            cb_state=env.cb_state,
            idx_io_climbing_l=bp.idx_io_climbing_l, idx_io_climbing_r=bp.idx_io_climbing_r,
            idx_vestib_proprio_l=bp.idx_vestib_proprio_l, idx_vestib_proprio_r=bp.idx_vestib_proprio_r,
            aldoc_domains_mask=bp.aldoc_domains_mask, cerebellar_domains_mask=bp.cerebellar_domains_mask,
            oxytocin=env.oxytocin, oxt_metabolite=env.oxt_metabolite,
            idx_oxytocin_pvn=bp.idx_oxytocin_pvn,
            idx_smell_bots_l=getattr(bp, 'idx_smell_bots_l', -1),
            idx_smell_bots_r=getattr(bp, 'idx_smell_bots_r', -1),
            iprgc_melanopsin=env.iprgc_melanopsin, sun_intensity=1.0,
            lc_state=env.lc_state, cx43_state=env.cx43_state, dopegal=env.dopegal,
            node_hemisphere=bp.node_hemisphere,
            domain_hemisphere=bp.domain_hemisphere,
            signal_history=env.signal_history,
            splenial_seam_mask=bp.splenial_seam_mask,
            tau_callosum=bp.tau_callosum,
            tau_callosum_fast=bp.tau_callosum_fast,
            gaba_b_clamp=env.gaba_b_clamp,
            idx_amygdala_bla_r=bp.idx_amygdala_bla_r,
            idx_amygdala_cea_r=bp.idx_amygdala_cea_r,
            idx_lhb_lateral_r=bp.idx_lhb_lateral_r,
            idx_lhb_medial_r=bp.idx_lhb_medial_r,
            spinal_domain_mask=getattr(bp, 'spinal_domain_mask', None),
            rng_state=env.brain_rng_state,
            node_metab_weight=env.node_metab_weight,
            node_synaptic_maturity=env.node_synaptic_maturity,
            connectome_ratio_u=env.connectome_ratio_u,
            raw_bird_odor=env.raw_bird_odor,
            bird_sensor_nodes=bp.bird_sensor_nodes,
            bird_odor_state=env.bird_odor_state,
            domain_metab_state=env.domain_metab_state,
            scratch_nf=env.brain_scratch_nf,
            scratch_nb=env.brain_scratch_nb,
            scratch_df=env.brain_scratch_df,
            scratch_di=env.brain_scratch_di,
            scratch_db=env.brain_scratch_db,
            p_struct=env.p_struct,
            cog_state=env.cog_state,
            node_in_domain_pos=getattr(bp, 'node_in_domain_pos', None),
            hipp_pfc_nodes=getattr(bp, 'hipp_pfc_nodes', None),
            gm_rmax_enforced=True,
            chemosensory_domains_mask=bp.chemosensory_domains_mask,
            node_subtype_id=bp.node_subtype_id,
        )
        env.frames_lived += 1

    assert float(env.cog_state[5, bp.idx_smell_food_l_1]) > 0.40
    for nm, nid in zip(non_chemo_names, non_chemo_ids):
        assert float(env.cog_state[5, nid]) == 0.0, f"Non-chemosensory leak onto {nm}: {env.cog_state[5, nid]}"
    print("  PASS test_1_strict_anatomical_localization_no_global_flood")


def test_2_glomerular_contrast_and_latent_inhibition_across_900f():
    bp, _, env = _make_env(tier=5)
    # 1. t=0: Eat 1 toxic OR1 berry (strong OR1=0.95, weak background OR2=0.25, no CCK/DA burst)
    _drive_chemo_bite(env, bp, or1_val=0.95, or2_val=0.25, cck_val=0.0, da_val=0.0, ach_val=0.90, frames=3)
    assert float(env.cog_state[5, bp.idx_smell_food_l_1]) > 0.80
    assert float(env.cog_state[5, bp.idx_smell_food_l_2]) == 0.0, "Glomerular lateral inhibition must shunt weak OR2 background!"

    # 2. Across 900 frames, eat 5 safe OR2 berries (strong OR2=0.95, background OR1=0.25, immediate CCK + DA reward)
    for meal_i in range(5):
        for _ in range(177):
            env.inputs.fill(0.0)
            env.cog_state[5, :] *= 0.99963
            env.frames_lived += 1
        _drive_chemo_bite(env, bp, or1_val=0.25, or2_val=0.95, cck_val=0.40, da_val=0.35, ach_val=0.90, frames=3)

    tox_tag = float(env.cog_state[5, bp.idx_smell_food_l_1])
    safe_tag = float(env.cog_state[5, bp.idx_smell_food_l_2])
    assert tox_tag > 0.35, f"Toxic OR1 tag decayed too far over 900f: {tox_tag:.3f}"
    assert safe_tag < 0.25, f"Safe OR2 tag was not suppressed by CCK x DA latent inhibition: {safe_tag:.3f}"
    assert tox_tag > (2.5 * max(safe_tag, 1e-6)), f"Expected strong TOXIC >> SAFE contrast, got tox={tox_tag:.3f}, safe={safe_tag:.3f}"
    print(f"  PASS test_2_glomerular_contrast_and_latent_inhibition_across_900f (tox={tox_tag:.3f} vs safe={safe_tag:.3f})")


def test_3_physical_elpbn_cgrp_gate_for_delayed_cta():
    bp, _, env_intact = _make_env(tier=5)
    _, _, env_lesion = _make_env(tier=5)
    N = bp.num_neurons
    olf_src = bp.idx_smell_food_l_1
    bla_tgt = bp.idx_amygdala_bla
    d2_nodes = [n for n in np.where(bp.node_biophysics_type == PROFILE_MAP["STRIATAL_D2_MSN"])[0] if bp.node_hemisphere[n] < 0]
    d1_nodes = [n for n in np.where(bp.node_biophysics_type == PROFILE_MAP["STRIATAL_D1_MSN"])[0] if bp.node_hemisphere[n] < 0]
    pbn_l = [n for n in bp.named_domains["INSULA_PBN_L"] if bp.node_subtype_id[n] == SUBTYPE_ELPBN_CGRP]
    assert len(pbn_l) > 0 and len(d2_nodes) > 0 and len(d1_nodes) > 0

    for env in (env_intact, env_lesion):
        env.weights[olf_src * N + bla_tgt] = 0.20
        env.weights[olf_src * N + d2_nodes[0]] = 0.20
        env.weights[olf_src * N + d1_nodes[0]] = 0.50
        env.compile_sparse_matrices()
        env.cog_state[5, olf_src] = 0.85
        env.dopamine[:] = 0.05

    # Lesion physical SUBTYPE_ELPBN_CGRP neurons in env_lesion
    for pbn_n in pbn_l:
        env_lesion.neuron_health[pbn_n] = 0.0

    for env in (env_intact, env_lesion):
        env.stomach[0] = 0.01 * env.max_stomach
        env.step(fast_mode=True)
        env.stomach[0] = 0.01 * env.max_stomach
        env.step(fast_mode=True)

    assert env_intact.weights[olf_src * N + bla_tgt] > 0.25, "Intact elPBN CGRP+ must potentiate OLF->BLA"
    assert env_intact.weights[olf_src * N + d2_nodes[0]] > 0.25, "Intact elPBN CGRP+ must potentiate OLF->D2"
    assert env_intact.weights[olf_src * N + d1_nodes[0]] < 0.50, "Intact elPBN CGRP+ must depress OLF->D1"

    assert np.isclose(env_lesion.weights[olf_src * N + bla_tgt], 0.20, atol=5e-4), "Lesioned elPBN CGRP+ must block OLF->BLA CTA"
    assert np.isclose(env_lesion.weights[olf_src * N + d2_nodes[0]], 0.20, atol=5e-4), "Lesioned elPBN CGRP+ must block OLF->D2 CTA"
    assert np.isclose(env_lesion.weights[olf_src * N + d1_nodes[0]], 0.50, atol=5e-4), "Lesioned elPBN CGRP+ must block OLF->D1 CTA"
    print("  PASS test_3_physical_elpbn_cgrp_gate_for_delayed_cta")


def test_4_stratified_insula_pbn_and_curriculum_staging():
    bp = OrganismBlueprint("species_org_v12.json", seed=839149)
    curr = Curriculum(blueprint=bp, seed=839149)
    u4 = set(curr.get_all_unlocked_nodes_up_to(4))

    for d_name in ("INSULA_PBN_L", "INSULA_PBN_R"):
        unlocked = [n for n in bp.named_domains[d_name] if n in u4]
        n_aic = sum(1 for n in unlocked if int(bp.node_subtype_id[n]) == SUBTYPE_AIC_GUST)
        n_pbn = sum(1 for n in unlocked if int(bp.node_subtype_id[n]) == SUBTYPE_ELPBN_CGRP)
        n_inh = sum(1 for n in unlocked if bp.node_signs[n] < 0.0)
        assert n_aic >= 1 and n_pbn >= 1 and n_inh >= 1, (
            f"{d_name} Tier 4 unlock must be stratified (AIC={n_aic}, PBN={n_pbn}, INH={n_inh})"
        )

    assert curr.get_tier(4).toxic_food_fraction == 0.0
    assert curr.get_tier(5).toxic_food_fraction == 0.24
    assert curr.get_tier(4).hero_threshold == 35000
    assert curr.get_tier(5).hero_threshold == 35000
    assert curr.get_tier(6).hero_threshold == 35000
    print("  PASS test_4_stratified_insula_pbn_and_curriculum_staging")


if __name__ == "__main__":
    test_1_strict_anatomical_localization_no_global_flood()
    test_2_glomerular_contrast_and_latent_inhibition_across_900f()
    test_3_physical_elpbn_cgrp_gate_for_delayed_cta()
    test_4_stratified_insula_pbn_and_curriculum_staging()
    print("\nALL 4 LOCALIZED CTA & LATENT INHIBITION TESTS PASSED!")
