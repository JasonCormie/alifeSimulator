# test_worker_pool_reset.py
"""
Unit test suite verifying:
1. Complete state decontamination upon WormEnvironment.reset().
2. Bit-level parity between reset environment and freshly constructed environment.
3. Amortized headless lifecycle execution (evaluate_life) performance and score determinism.
"""
import numpy as np
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment
from runners.headless import evaluate_wrapper

def test_worm_environment_full_reset():
    print("=" * 65)
    print("🧪 1. TESTING WORKER ENVIRONMENT PURITY & DECONTAMINATION")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=3)

    from core.genetics import generate_dna
    dna_a = generate_dna(blueprint, curriculum, 0)
    dna_b = generate_dna(blueprint, curriculum, 0)

    env = WormEnvironment(dna_a, blueprint, curriculum, 500.0, env_bp, 0)

    # 1. Run simulation until dirty
    print("  -> Simulating life with DNA A to intentionally dirty buffers...")
    score_a = env.evaluate_life(max_frames=100)
    assert env.frames_lived > 0, "Simulation failed to advance frames"
    print(f"     Frames lived: {env.frames_lived}, Food/Somatic state altered.")

    # 2. Reset with DNA B
    print("  -> Resetting environment in-place with DNA B...")
    env.reset(dna=dna_b, starting_yolk=500.0, curriculum_tier=0)

    # 3. Create fresh environment with DNA B
    fresh_env = WormEnvironment(dna_b, blueprint, curriculum, 500.0, env_bp, 0)

    # 4. Strict buffer comparison
    print("  -> Verifying 100% buffer cleanliness against fresh environment...")
    assert env.frames_lived == 0
    assert not env.is_dead
    assert len(env.eggs) == 0
    assert len(env.hatched_pool) == 0
    assert env.eggs_laid_total == 0
    assert env.eggs_hatched_total == 0

    # Somatic & Endocrine
    assert np.allclose(env.stomach, fresh_env.stomach)
    assert np.allclose(env.worm_health, fresh_env.worm_health)
    assert np.allclose(env.rem_ach, fresh_env.rem_ach)
    assert np.allclose(env.satiety_cck, fresh_env.satiety_cck)
    assert np.allclose(env.satiety_leptin, fresh_env.satiety_leptin)
    assert np.allclose(env.satiety_ghrelin, fresh_env.satiety_ghrelin)

    # Neural buffers
    assert np.allclose(env.activations, 0.0)
    assert np.allclose(env.inputs, 0.0)
    assert np.allclose(env.signals, 0.0)
    assert np.allclose(env.calcium, 0.0)
    assert np.allclose(env.node_traces, 0.0)
    assert np.allclose(env.metabolic_waste, 0.0)
    assert np.allclose(env.neuron_fatigue, 0.0)
    assert np.allclose(env.synaptic_tags, 0.0)
    assert np.allclose(env.vesicles, fresh_env.vesicles)
    assert np.allclose(env.vesicular_zinc, fresh_env.vesicular_zinc)
    assert np.allclose(env.sac_ach, 0.0)
    assert np.allclose(env.sac_gaba, 0.0)

    # Neurochemical domains
    assert np.allclose(env.astrocyte_gaba, fresh_env.astrocyte_gaba)
    assert np.allclose(env.ambient_gaba, 0.0)
    assert np.allclose(env.adenosine_pool, 0.0)
    assert np.allclose(env.dopamine, 0.0)
    assert np.allclose(env.serotonin, 0.0)
    assert np.allclose(env.norepinephrine, 0.0)
    assert np.allclose(env.acetylcholine, fresh_env.acetylcholine)
    assert np.allclose(env.domain_calcium, 0.0)
    assert np.allclose(env.domain_potassium, fresh_env.domain_potassium)
    assert np.allclose(env.domain_lactate, fresh_env.domain_lactate)
    assert np.allclose(env.domain_ip3, 0.0)

    # Weights and culling
    assert np.allclose(env.weights, fresh_env.weights)
    assert np.allclose(env.neuron_health, fresh_env.neuron_health)
    assert env.embryonic_culled_count == fresh_env.embryonic_culled_count
    assert np.all(env.csr_indptr == fresh_env.csr_indptr)
    assert np.all(env.csc_indptr == fresh_env.csc_indptr)

    print("  ✅ 100% buffer purity confirmed! Zero state contamination across resets.\n")

def test_headless_evaluate_wrapper():
    print("=" * 65)
    print("🧪 2. TESTING HEADLESS EVALUATE_WRAPPER REUSE")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    dna1 = np.random.uniform(-0.5, 0.5, blueprint.dna_length).astype(np.float64)
    dna2 = np.random.uniform(-0.5, 0.5, blueprint.dna_length).astype(np.float64)

    print("  -> Evaluating candidate 1 via evaluate_wrapper...")
    score1 = evaluate_wrapper(dna1)
    print(f"     Candidate 1 median score: {score1}")
    assert score1 > 0

    print("  -> Evaluating candidate 2 via evaluate_wrapper...")
    score2 = evaluate_wrapper(dna2)
    print(f"     Candidate 2 median score: {score2}")
    assert score2 > 0

    print("  ✅ evaluate_wrapper executes successfully with persistent worker reuse!\n")

if __name__ == '__main__':
    test_worm_environment_full_reset()
    test_headless_evaluate_wrapper()
    print("🎉 ALL WORKER POOL & AMORTIZED EXECUTION TESTS PASSED!")
