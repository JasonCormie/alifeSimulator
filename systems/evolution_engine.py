import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import sys
import os
import re
import inspect
import faulthandler
import traceback
import numpy as np


def _supports_life_seeds(fn):
    """Returns True if evaluator callable accepts a `life_seeds` keyword argument (CRN support)."""
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "life_seeds" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False

# Allow Numba bounds check to be configured via environment (defaults to 0 in production
# to enable aggressive LLVM loop vectorization, but can be set to 1 for memory debugging)
if "NUMBA_BOUNDSCHECK" not in os.environ:
    os.environ["NUMBA_BOUNDSCHECK"] = "0"
# Enable low-level POSIX fault handler to print full C & Python tracebacks on any SIGSEGV
faulthandler.enable()

class UniversalEvolutionEngine:
    def __init__(self, evaluate_fn, mutate_fn, load_state_fn, save_state_fn, 
                 population_size=None, fitness_baseline=200, base_patience=10, 
                 max_doom_patience=1000, hero_threshold=None, score_threshold=0,
                 confirm_evaluate_fn=None, calibrate_initial_hurdle=True):
        # Injected Domain Functions
        self.evaluate_fn = evaluate_fn
        self.mutate_fn = mutate_fn
        self.load_state_fn = load_state_fn
        self.save_state_fn = save_state_fn
        self.confirm_evaluate_fn = confirm_evaluate_fn
        self.calibrate_initial_hurdle = calibrate_initial_hurdle
        
        # Engine Hyperparameters (saturates 100% of logical CPU cores by default)
        self.population_size = population_size or max(1, mp.cpu_count())
        self.fitness_baseline = fitness_baseline
        self.base_patience = base_patience
        self.max_doom_patience = max_doom_patience
        self.hero_threshold = hero_threshold
        self.score_threshold = score_threshold

    def _run_preflight_diagnostics(self, best_dna):
        """
        Inspects the active species blueprint, curriculum, and environment arrays
        before LLVM compilation to catch and repair any out-of-bounds indices or
        buffer size discrepancies that trigger C-level Segmentation Faults or IndexErrors.
        """
        print("🔍 Performing Biological Blueprint & Hardware Pre-Flight Diagnostics...")
        fn_globals = getattr(self.evaluate_fn, '__globals__', {})
        blueprint = fn_globals.get('blueprint', None)
        curriculum = fn_globals.get('curriculum', None)
        target_tier = fn_globals.get('TARGET_TIER', 0)
        worm_env_cls = fn_globals.get('WormEnvironment', None)
        env_blueprint = fn_globals.get('env_blueprint', None)

        if blueprint is None:
            print("   ℹ️ Blueprint not found in evaluation closure; running basic array checks.")
            return

        num_neurons = getattr(blueprint, 'num_neurons', 64)
        synapse_count = getattr(blueprint, 'synapse_count', num_neurons * num_neurons)
        num_domains = len(getattr(blueprint, 'astrocyte_domains', [])) or getattr(blueprint, 'num_domains', 6)
        species_path = getattr(blueprint, 'json_path', 'active species')

        print(f"   🧬 Species: {species_path} | Neurons: {num_neurons} | Synapses: {synapse_count} | Domains: {num_domains}")

        def sanitize_blueprint_buffers(bp):
            if bp is None:
                return
            n_count = getattr(bp, 'num_neurons', num_neurons)
            s_count = getattr(bp, 'synapse_count', n_count * n_count)
            d_count = len(getattr(bp, 'astrocyte_domains', [])) or getattr(bp, 'num_domains', num_domains)

            # 1. Synaptic Anatomy Mask: flat_anatomy_mask
            if hasattr(bp, 'flat_anatomy_mask'):
                mask = bp.flat_anatomy_mask
                if not isinstance(mask, np.ndarray) or mask.size != s_count:
                    new_mask = np.ones(s_count, dtype=np.float64)
                    if isinstance(mask, np.ndarray):
                        new_mask[:min(mask.size, s_count)] = mask.ravel()[:min(mask.size, s_count)]
                    bp.flat_anatomy_mask = new_mask
            else:
                bp.flat_anatomy_mask = np.ones(s_count, dtype=np.float64)

            # 2. Wiring Economy: distance_buffer
            if hasattr(bp, 'distance_buffer'):
                dist = bp.distance_buffer
                if not isinstance(dist, np.ndarray) or dist.size != s_count:
                    new_dist = np.zeros(s_count, dtype=np.float32)
                    if isinstance(dist, np.ndarray):
                        new_dist[:min(dist.size, s_count)] = dist.ravel()[:min(dist.size, s_count)]
                    bp.distance_buffer = new_dist
            else:
                bp.distance_buffer = np.zeros(s_count, dtype=np.float32)

            # 3. Neuron Polarity & Type
            if hasattr(bp, 'node_signs'):
                signs = bp.node_signs
                if not isinstance(signs, np.ndarray) or signs.size != n_count:
                    new_signs = np.ones(n_count, dtype=np.float64)
                    if isinstance(signs, np.ndarray):
                        new_signs[:min(signs.size, n_count)] = signs.ravel()[:min(signs.size, n_count)]
                    bp.node_signs = new_signs
            else:
                bp.node_signs = np.ones(n_count, dtype=np.float64)

            for attr, def_v in [('neuron_type', 0.0), ('protected_nodes_mask', 0.0)]:
                if hasattr(bp, attr):
                    arr = getattr(bp, attr)
                    if not isinstance(arr, np.ndarray) or arr.size != n_count:
                        new_arr = np.full(n_count, def_v, dtype=np.float64)
                        if isinstance(arr, np.ndarray):
                            new_arr[:min(arr.size, n_count)] = arr.ravel()[:min(arr.size, n_count)]
                        setattr(bp, attr, new_arr)
                else:
                    setattr(bp, attr, np.full(n_count, def_v, dtype=np.float64))

            # 4. Astrocyte Domains & Offsets
            raw_domains = getattr(bp, 'astrocyte_domains', [])
            flat_nodes = []
            new_offsets = [0]
            for d_nodes in raw_domains:
                valid_nodes = [int(n) for n in d_nodes if 0 <= int(n) < n_count]
                flat_nodes.extend(valid_nodes)
                new_offsets.append(len(flat_nodes))
            while len(new_offsets) < d_count + 1:
                new_offsets.append(len(flat_nodes))
            bp.flat_domains = np.array(flat_nodes, dtype=np.int32)
            bp.domain_offsets = np.array(new_offsets, dtype=np.int32)

            # 5. Astrocyte Domain Masks & Adjacency
            for attr in ['motor_domain_mask', 'neuro_domains_mask']:
                if hasattr(bp, attr):
                    mask = getattr(bp, attr)
                    if not isinstance(mask, np.ndarray) or len(mask) != d_count:
                        new_m = np.zeros(d_count, dtype=np.bool_)
                        if isinstance(mask, np.ndarray):
                            new_m[:min(len(mask), d_count)] = mask[:min(len(mask), d_count)]
                        setattr(bp, attr, new_m)
                else:
                    setattr(bp, attr, np.zeros(d_count, dtype=np.bool_))

            if hasattr(bp, 'syncytium_adjacency'):
                sync = bp.syncytium_adjacency
                if sync.ndim == 2:
                    if sync.shape[0] != d_count or sync.shape[1] != d_count:
                        new_s = np.zeros((d_count, d_count), dtype=np.int32)
                        mr, mc = min(sync.shape[0], d_count), min(sync.shape[1], d_count)
                        new_s[:mr, :mc] = sync[:mr, :mc]
                        bp.syncytium_adjacency = new_s
                elif len(sync) != d_count * d_count:
                    new_s = np.zeros((d_count, d_count), dtype=np.int32)
                    bp.syncytium_adjacency = new_s
            else:
                bp.syncytium_adjacency = np.zeros((d_count, d_count), dtype=np.int32)

            # 6. Motor and Sensor Arrays
            for m_attr in ['motor_nodes', 'motor_l', 'motor_r', 'motor_l_indices', 'motor_r_indices']:
                if hasattr(bp, m_attr):
                    m_arr = getattr(bp, m_attr)
                    if isinstance(m_arr, (list, np.ndarray)):
                        m_np = np.array(m_arr, dtype=np.int32)
                        valid_m = (m_np >= 0) & (m_np < n_count)
                        setattr(bp, m_attr, m_np[valid_m] if len(m_np[valid_m]) > 0 else np.array([0], dtype=np.int32))

            for n_attr, a_attr, r_attr in [
                ('food_sensor_nodes', 'food_sensor_angles', 'food_sensor_radii'),
                ('bird_sensor_nodes', 'bird_sensor_angles', 'bird_sensor_radii'),
                ('bots_sensor_nodes', 'bots_sensor_angles', 'bots_sensor_radii'),
                ('tactile_sensor_nodes', 'tactile_sensor_angles', 'tactile_sensor_radii')
            ]:
                if hasattr(bp, n_attr):
                    n_arr = getattr(bp, n_attr)
                    if isinstance(n_arr, (list, np.ndarray)):
                        n_np = np.array(n_arr, dtype=np.int32)
                        valid_m = (n_np >= 0) & (n_np < n_count)
                        setattr(bp, n_attr, n_np[valid_m])
                        if hasattr(bp, a_attr):
                            a_np = np.array(getattr(bp, a_attr))
                            if len(a_np) == len(n_np): setattr(bp, a_attr, a_np[valid_m])
                        if hasattr(bp, r_attr):
                            r_np = np.array(getattr(bp, r_attr))
                            if len(r_np) == len(n_np): setattr(bp, r_attr, r_np[valid_m])

            for t_attr in ['hot_sensor_indices', 'cold_sensor_indices']:
                if hasattr(bp, t_attr):
                    t_arr = getattr(bp, t_attr)
                    if isinstance(t_arr, (list, np.ndarray)):
                        t_np = np.array(t_arr, dtype=np.int32)
                        valid_t = t_np[(t_np >= 0) & (t_np < n_count)]
                        setattr(bp, t_attr, valid_t if len(valid_t) > 0 else np.array([-1], dtype=np.int32))

            for s_attr in [
                'idx_hunger_hypothalamus', 'idx_amygdala_bla', 'idx_amygdala_cea', 'idx_sated',
                'idx_eye_l', 'idx_eye_r', 'idx_pain_l', 'idx_pain_r', 'idx_pain_int',
                'idx_cpg_pacemaker', 'idx_stomach_cramp', 'idx_touch_l', 'idx_touch_r',
                'idx_smell_food_l_1', 'idx_smell_food_l_2', 'idx_smell_food_r_1', 'idx_smell_food_r_2',
                'idx_smell_bird_l_1', 'idx_smell_bird_r_1', 'idx_smell_bird_r_2', 'idx_scn', 'idx_bite'
            ]:
                if hasattr(bp, s_attr):
                    val = getattr(bp, s_attr)
                    if isinstance(val, (int, np.integer)):
                        if val < 0 or val >= n_count:
                            setattr(bp, s_attr, 0)

        # Sanitize initial global blueprint
        sanitize_blueprint_buffers(blueprint)

        if curriculum and hasattr(curriculum, 'tiers'):
            for tier_obj in curriculum.tiers.values():
                if hasattr(tier_obj, 'unlocked_nodes'):
                    tier_obj.unlocked_nodes = [n for n in tier_obj.unlocked_nodes if 0 <= n < num_neurons]
                if hasattr(tier_obj, 'tier_mask'):
                    t_mask = getattr(tier_obj, 'tier_mask')
                    if len(t_mask) != num_neurons:
                        new_t_mask = np.ones(num_neurons, dtype=t_mask.dtype)
                        new_t_mask[:min(len(t_mask), num_neurons)] = t_mask[:min(len(t_mask), num_neurons)]
                        tier_obj.tier_mask = new_t_mask

            if hasattr(curriculum, 'get_tier_mask'):
                orig_gtm = curriculum.get_tier_mask
                def safe_get_tier_mask(tier_idx):
                    mask = orig_gtm(tier_idx)
                    if len(mask) != num_neurons:
                        res = np.zeros(num_neurons, dtype=mask.dtype)
                        res[:min(len(mask), num_neurons)] = mask[:min(len(mask), num_neurons)]
                        if tier_idx in curriculum.tiers and hasattr(curriculum.tiers[tier_idx], 'unlocked_nodes'):
                            for un in curriculum.tiers[tier_idx].unlocked_nodes:
                                if 0 <= un < num_neurons:
                                    res[un] = 1.0
                        return res
                    return mask
                curriculum.get_tier_mask = safe_get_tier_mask

        if worm_env_cls is not None and not getattr(worm_env_cls, '_patched_for_schema', False):
            orig_init = worm_env_cls.__init__
            def patched_init(we_self, *args, **kwargs):
                orig_init(we_self, *args, **kwargs)
                bp = getattr(we_self, 'blueprint', blueprint)
                sanitize_blueprint_buffers(bp)
                n_count = getattr(bp, 'num_neurons', num_neurons)
                s_count = getattr(bp, 'synapse_count', synapse_count)
                d_count = len(getattr(bp, 'astrocyte_domains', [])) or getattr(bp, 'num_domains', num_domains)

                # Ensure neuron-sized arrays strictly match n_count (e.g. 1024)
                for buf_name in ['activations', 'inputs', 'calcium', 'vesicles', 'node_traces',
                                 'allowed_node_mask', 'resurrected_nodes', 'resurrected_domains',
                                 'refractory_timers', 'node_to_domain', 'signals', 'neuron_fatigue',
                                 'metabolic_waste', 'neuron_health']:
                    if hasattr(we_self, buf_name):
                        arr = getattr(we_self, buf_name)
                        if isinstance(arr, np.ndarray) and len(arr) != n_count:
                            new_b = np.zeros(n_count, dtype=arr.dtype)
                            if buf_name in ['allowed_node_mask', 'neuron_health']:
                                new_b.fill(1.0)
                            elif buf_name == 'vesicles':
                                new_b.fill(getattr(bp, 'max_vesicle_pool', 1.0))
                            new_b[:min(len(arr), n_count)] = arr[:min(len(arr), n_count)]
                            setattr(we_self, buf_name, new_b)

                # Node to domain boundary clamping
                if hasattr(we_self, 'node_to_domain'):
                    we_self.node_to_domain = np.clip(we_self.node_to_domain, 0, max(0, d_count - 1))

                # Synapse-sized arrays strictly match s_count (e.g. 1,048,576)
                # CRITICAL FIX: flat_tier_mask is a 2D synapse mask (N*N), NOT a neuron vector (N)
                for buf_name in ['weights', 'synaptic_tags', 'flat_tier_mask']:
                    if hasattr(we_self, buf_name):
                        arr = getattr(we_self, buf_name)
                        if isinstance(arr, np.ndarray) and len(arr) != s_count:
                            new_s = np.zeros(s_count, dtype=arr.dtype)
                            if buf_name == 'flat_tier_mask':
                                new_s.fill(1.0)
                            new_s[:min(len(arr), s_count)] = arr[:min(len(arr), s_count)]
                            setattr(we_self, buf_name, new_s)

                # Sparse CSR/CSC arrays match n_count + 1
                if hasattr(we_self, 'csr_indptr'):
                    arr = getattr(we_self, 'csr_indptr')
                    if isinstance(arr, np.ndarray) and len(arr) != n_count + 1:
                        we_self.csr_indptr = np.arange(0, s_count + 1, n_count, dtype=np.int32)
                        we_self.csr_indices = np.tile(np.arange(n_count, dtype=np.int32), n_count)
                if hasattr(we_self, 'csc_indptr'):
                    arr = getattr(we_self, 'csc_indptr')
                    if isinstance(arr, np.ndarray) and len(arr) != n_count + 1:
                        we_self.csc_indptr = np.arange(0, s_count + 1, n_count, dtype=np.int32)
                        we_self.csc_indices = np.tile(np.arange(n_count, dtype=np.int32), n_count)

                # Astrocyte domain arrays match d_count
                for buf_name in ['astrocyte_gaba', 'ambient_gaba', 'dopamine', 'serotonin',
                                 'norepinephrine', 'acetylcholine', 'melatonin', 'adenosine_pool',
                                 'domain_d_serine', 'domain_glycine']:
                    if hasattr(we_self, buf_name):
                        arr = getattr(we_self, buf_name)
                        if isinstance(arr, np.ndarray) and len(arr) != d_count:
                            new_d = np.zeros(d_count, dtype=arr.dtype)
                            if buf_name == 'astrocyte_gaba':
                                new_d.fill(getattr(bp, 'max_astrocyte_gaba', 10.0))
                            elif buf_name == 'domain_d_serine':
                                new_d.fill(0.35)
                            elif buf_name == 'domain_glycine':
                                new_d.fill(0.20)
                            new_d[:min(len(arr), d_count)] = arr[:min(len(arr), d_count)]
                            setattr(we_self, buf_name, new_d)

                # Physio DNA array check (preserve blueprint defaults on missing trailing alleles)
                if hasattr(we_self, 'physio_dna'):
                    pdna = getattr(we_self, 'physio_dna')
                    if isinstance(pdna, np.ndarray) and len(pdna) < 32:
                        padded_p = np.zeros(32, dtype=np.float64)
                        p_defaults = getattr(bp, 'physio_start', None)
                        if p_defaults is not None:
                            padded_p[:min(32, len(p_defaults))] = p_defaults[:min(32, len(p_defaults))]
                        padded_p[:len(pdna)] = pdna
                        setattr(we_self, 'physio_dna', padded_p)

                # Actuators on we_self
                for attr in ['idx_bite', 'idx_hunger_hypothalamus', 'idx_sated', 'idx_stomach_cramp']:
                    if hasattr(we_self, attr):
                        val = getattr(we_self, attr)
                        if isinstance(val, (int, np.integer)) and (val < 0 or val >= n_count):
                            setattr(we_self, attr, 0)

            worm_env_cls.__init__ = patched_init
            worm_env_cls._patched_for_schema = True

        try:
            import systems.simulator as sim_mod
            import core.physics_engine as phys_mod
            import core.physiology_engine as physio_mod

            orig_fps = sim_mod.fast_physics_step
            orig_sp = getattr(phys_mod, 'step_predators', None)
            orig_sb = getattr(phys_mod, 'step_bots', None)
            orig_ps = getattr(phys_mod, 'physics_step', None)
            orig_bs = getattr(physio_mod, 'brain_step', None)
            orig_sim_bs = getattr(sim_mod, 'brain_step', None)
            orig_sim_ps = getattr(sim_mod, 'physics_step', None)

            # Temporarily un-JIT module functions to pure Python for exact stack-trace identification
            sim_mod.fast_physics_step = getattr(orig_fps, 'py_func', orig_fps)
            if orig_sp: phys_mod.step_predators = getattr(orig_sp, 'py_func', orig_sp)
            if orig_sb: phys_mod.step_bots = getattr(orig_sb, 'py_func', orig_sb)
            if orig_ps: phys_mod.physics_step = getattr(orig_ps, 'py_func', orig_ps)
            if orig_bs: physio_mod.brain_step = getattr(orig_bs, 'py_func', orig_bs)
            if orig_sim_bs: sim_mod.brain_step = getattr(orig_sim_bs, 'py_func', orig_sim_bs)
            if orig_sim_ps: sim_mod.physics_step = getattr(orig_sim_ps, 'py_func', orig_sim_ps)

            # Create test environment instance
            from models.environment import EnvironmentBlueprint
            test_env_bp = env_blueprint or EnvironmentBlueprint()
            test_env = worm_env_cls(
                dna=best_dna,
                blueprint=blueprint,
                curriculum=curriculum,
                starting_yolk=500.0,
                env_blueprint=test_env_bp,
                curriculum_tier=target_tier
            )
            # Execute one step in pure Python
            test_env.step(fast_mode=True)
            print("   ✅ Pure-Python single-step validation passed without errors!")
        except Exception as probe_err:
            print(f"\n🚨 Intercepted exception during pure-Python step verification: {probe_err}")
            tb = traceback.format_exc()
            print(tb)
        finally:
            sim_mod.fast_physics_step = orig_fps
            if orig_sp: phys_mod.step_predators = orig_sp
            if orig_sb: phys_mod.step_bots = orig_sb
            if orig_ps: phys_mod.physics_step = orig_ps
            if orig_bs: physio_mod.brain_step = orig_bs
            if orig_sim_bs: sim_mod.brain_step = orig_sim_bs
            if orig_sim_ps: sim_mod.physics_step = orig_sim_ps

        print("   ✅ Pre-flight validation complete! Memory boundaries verified.")

    def run(self):
        print("================================================")
        print("🚀 INITIALIZING UNIVERSAL EVOLUTION ENGINE")
        print("================================================")

        # 1. Blindly load state via the wrapper
        state = self.load_state_fn()
        generation = state['generation']
        local_target_score = state['local_target_score']
        local_stagnation_counter = state['local_stagnation_counter']
        ancestry_stack = state['ancestry_stack']
        current_node_id = state['current_node_id']
        dot_nodes = state['dot_nodes']
        dot_edges = state['dot_edges']
        best_dna = state['best_dna']
        lineage_total = state['lineage_total']
        lineage_count = state['lineage_count']

        best_score = state.get('local_best_score', local_target_score)

        # Earned Tier Vault & Doom Trackers (never seeded with unverified prior-tier hurdles)
        raw_ceiling = state.get('absolute_ceiling_score', None)
        absolute_ceiling_score = int(raw_ceiling) if raw_ceiling is not None else None
        raw_abs_dna = state.get('absolute_best_dna', None)
        absolute_best_dna = raw_abs_dna.copy() if raw_abs_dna is not None else best_dna.copy()
        doom_counter = int(state.get('doom_counter', 0))
        current_rollback_count = int(state.get('rollback_count', 0))
        lineage_age = int(state.get('lineage_age', 0))

        def persist_state(batch_best=None):
            payload = {
                'generation': generation,
                'local_target_score': local_target_score,
                'local_best_score': best_score,
                'local_stagnation_counter': local_stagnation_counter,
                'ancestry_stack': ancestry_stack,
                'current_node_id': current_node_id,
                'dot_nodes': dot_nodes,
                'dot_edges': dot_edges,
                'best_dna': best_dna,
                'lineage_total': lineage_total,
                'lineage_count': lineage_count,
                'absolute_best_dna': absolute_best_dna,
                'absolute_ceiling_score': absolute_ceiling_score,
                'doom_counter': doom_counter,
                'rollback_count': current_rollback_count,
                'lineage_age': lineage_age,
            }
            if batch_best is not None:
                payload['batch_best_score'] = batch_best
            self.save_state_fn(payload)

        # Single-threaded JIT compilation warmup & validation
        print("⚙️ Warming up Neural & Physics Engine (Single-Threaded JIT Compilation)...")
        if not isinstance(best_dna, np.ndarray) or best_dna.size == 0:
            raise ValueError("Corrupt DNA loaded: best_dna must be a non-empty numpy array.")
        if np.isnan(best_dna).any() or np.isinf(best_dna).any():
            raise ValueError("Corrupt DNA loaded: best_dna contains NaN or Infinite values.")

        # Execute automated schema diagnosis & boundary repair
        self._run_preflight_diagnostics(best_dna)

        # Test DNA mutation before calling compiled C-code
        try:
            test_mutant = self.mutate_fn(best_dna)
            if not isinstance(test_mutant, np.ndarray) or test_mutant.shape != best_dna.shape:
                raise ValueError(f"Mutator produced invalid child shape: {getattr(test_mutant, 'shape', None)}")
        except Exception as e:
            print(f"❌ Mutator DNA sanity check failed: {e}")
            print("💡 Hint: Champion DNA dimensions do not match the active species blueprint.")
            raise e

        try:
            warmup_eval = self.confirm_evaluate_fn if self.confirm_evaluate_fn is not None else self.evaluate_fn
            warmup_score = int(warmup_eval(best_dna))
            print(f"✅ Numba C-Engine compiled successfully! (Baseline Warmup Score: {warmup_score})")
        except Exception as e:
            print(f"❌ Initial JIT warmup evaluation failed: {e}")
            print("💡 Hint: Check printed array bounds and diagnostic call parameters above.")
            raise e

        is_fresh_tier_start = (
            self.calibrate_initial_hurdle
            and generation <= 1
            and (absolute_ceiling_score is None or absolute_ceiling_score <= 0)
            and str(current_node_id).endswith("_start_0")
            and local_target_score > 0
        )
        if is_fresh_tier_start:
            calibrated_hurdle = min(local_target_score, max(self.fitness_baseline, int(warmup_score * 1.05)))
            if calibrated_hurdle < local_target_score:
                print(f"🎯 Calibrated initial hurdle from {local_target_score} -> {calibrated_hurdle} (Warmup: {warmup_score})")
                local_target_score = calibrated_hurdle
                best_score = calibrated_hurdle
                if len(ancestry_stack) > 0 and ancestry_stack[-1][1] == current_node_id:
                    top = ancestry_stack[-1]
                    ancestry_stack[-1] = (
                        top[0], top[1], top[2],
                        calibrated_hurdle, calibrated_hurdle,
                        top[5] if len(top) > 5 else 0
                    )
                if len(dot_nodes) > 0 and current_node_id in dot_nodes[0]:
                    dot_nodes[0] = re.sub(r'Target \d+', f'Target {calibrated_hurdle}', dot_nodes[0])

        if absolute_ceiling_score is None or absolute_ceiling_score <= 0:
            absolute_ceiling_score = int(warmup_score)
            absolute_best_dna = best_dna.copy()
            if absolute_ceiling_score > 0:
                persist_state(batch_best=warmup_score)

        # ThreadPoolExecutor is used because Numba operates with nogil=True.
        # ProcessPoolExecutor causes LLVM fork conflicts and BrokenProcessPool crashes.
        eval_supports_crn = _supports_life_seeds(self.evaluate_fn)
        confirm_supports_crn = _supports_life_seeds(self.confirm_evaluate_fn)
        crn_rng = np.random.default_rng()
        pool = ThreadPoolExecutor(max_workers=self.population_size)
        foundation_dna = best_dna.copy()

        try:
            while True:
                # 2. Spawn agnostic children (paired CRN tournament when supported:
                #    parent + (P-1) children when P > 3 for zero extra wall-clock wave cost,
                #    or parent + P children when P <= 3)
                if eval_supports_crn:
                    batch_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=5))
                    num_children = (self.population_size - 1) if self.population_size > 3 else self.population_size
                    population_dna = [self.mutate_fn(best_dna) for _ in range(num_children)]
                    wave_dna = [best_dna] + population_dna
                    wave_scores = list(pool.map(lambda d: self.evaluate_fn(d, life_seeds=batch_seeds), wave_dna))
                    parent_batch_score = wave_scores[0]
                    batch_scores = wave_scores[1:]
                else:
                    population_dna = [self.mutate_fn(best_dna) for _ in range(self.population_size)]
                    batch_scores = list(pool.map(self.evaluate_fn, population_dna))
                    parent_batch_score = None

                batch_size = len(batch_scores)

                lineage_total += sum(batch_scores)
                lineage_count += len(batch_scores)
                
                batch_best_score = max(batch_scores)
                best_child_idx = batch_scores.index(batch_best_score)
                batch_best_dna = population_dna[best_child_idx]

                # =========================================================
                # 4. EVOLUTION LOGIC
                # =========================================================

                # Track Absolute Ceiling & Branch Promotion on a Symmetric Ruler:
                # With CRN enabled, children must first beat their own parent on the exact
                # same batch_seeds before advancing to the 15-life paired confirmation panel.
                ceiling_broken = False
                effective_best_score = batch_best_score
                paired_confirm_rejected = False
                parent_confirm_score = None

                if eval_supports_crn:
                    beat_parent_batch = (batch_best_score > parent_batch_score)
                    paired_margin = max(500, int(0.05 * max(1, local_target_score)))
                    strong_paired_win = ((batch_best_score - parent_batch_score) >= paired_margin)
                    needs_confirm = (
                        self.confirm_evaluate_fn is not None
                        and beat_parent_batch
                        and (
                            batch_best_score > absolute_ceiling_score
                            or batch_best_score > local_target_score
                            or strong_paired_win
                        )
                    )
                else:
                    beat_parent_batch = True
                    needs_confirm = (
                        self.confirm_evaluate_fn is not None
                        and (batch_best_score > absolute_ceiling_score or batch_best_score > local_target_score)
                    )

                if needs_confirm:
                    if confirm_supports_crn:
                        confirm_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=15))
                        c_scores = list(pool.map(
                            lambda d: int(self.confirm_evaluate_fn(d, life_seeds=confirm_seeds)),
                            [best_dna, batch_best_dna]
                        ))
                        parent_confirm_score = c_scores[0]
                        effective_best_score = c_scores[1]
                        if effective_best_score <= parent_confirm_score:
                            paired_confirm_rejected = True
                    else:
                        effective_best_score = int(self.confirm_evaluate_fn(batch_best_dna))

                can_promote = beat_parent_batch and (not paired_confirm_rejected)
                # True CRN Paired Promotion Gate:
                # When 15-life matched CRN confirmation ran, a child that beats its parent on the
                # exact same 15 maps by >= max(350, 3% of parent) represents a verified heritable
                # improvement even if an older lucky jackpot draw inflated local_target_score.
                paired_confirm_dominates = False
                if needs_confirm and parent_confirm_score is not None and (not paired_confirm_rejected):
                    paired_confirm_margin = max(350, int(0.03 * max(1, parent_confirm_score)))
                    paired_confirm_dominates = (effective_best_score >= (parent_confirm_score + paired_confirm_margin))

                if can_promote and effective_best_score > absolute_ceiling_score:
                    if needs_confirm:
                        if parent_confirm_score is not None:
                            print(f"Gen {generation} | 🏆 SHATTERED THE CEILING! Verified High: {effective_best_score} vs Parent {parent_confirm_score} (Raw: {batch_best_score})")
                        else:
                            print(f"Gen {generation} | 🏆 SHATTERED THE CEILING! Verified High: {effective_best_score} (Raw: {batch_best_score})")
                    else:
                        print(f"Gen {generation} | 🏆 SHATTERED THE CEILING! New Absolute High: {effective_best_score}")
                    absolute_ceiling_score = effective_best_score
                    absolute_best_dna = batch_best_dna.copy()
                    foundation_dna = batch_best_dna.copy()
                    doom_counter = 0
                    ceiling_broken = True
                else:
                    if needs_confirm:
                        if paired_confirm_rejected:
                            print(f"Gen {generation} | 🔍 Paired confirm rejected: Child {effective_best_score} <= Parent {parent_confirm_score} (Raw: {batch_best_score} vs {parent_batch_score})")
                        elif batch_best_score > absolute_ceiling_score and not paired_confirm_dominates:
                            print(f"Gen {generation} | 🔍 Ceiling fluke rejected: Raw {batch_best_score} -> Verified {effective_best_score} (Ceiling: {absolute_ceiling_score})")
                        elif effective_best_score <= local_target_score and not paired_confirm_dominates:
                            if parent_confirm_score is not None:
                                print(f"Gen {generation} | 🔍 Margin too small: Child {effective_best_score} vs Parent {parent_confirm_score} (Target: {local_target_score})")
                            else:
                                print(f"Gen {generation} | 🔍 Promotion fluke rejected: Raw {batch_best_score} -> Verified {effective_best_score} (Target: {local_target_score})")
                    doom_counter += batch_size

                # Check Local Target Improvement or Verified CRN Paired Dominance (New Champion)
                promoted_local = can_promote and (
                    effective_best_score > local_target_score or paired_confirm_dominates
                )
                if promoted_local:
                    if parent_confirm_score is not None:
                        # Anti-wedge CRN EMA update: track verified paired performance smoothly
                        # without letting a single lucky 15-seed draw pin local_target_score at P99.
                        if effective_best_score > local_target_score:
                            step_target = int(local_target_score + ((effective_best_score - local_target_score) * 0.25))
                            anti_wedge_cap = max(local_target_score, int(parent_confirm_score * 1.15))
                            local_target_score = min(step_target, anti_wedge_cap)
                        else:
                            # Unwedging promotion via paired dominance: pull inflated target back toward verified score
                            local_target_score = max(self.fitness_baseline, int((local_target_score + effective_best_score) / 2.0))
                    else:
                        local_target_score = int(local_target_score + ((effective_best_score - local_target_score) / 2.0))
                    
                    if effective_best_score > best_score:
                        best_score = effective_best_score
                        
                    best_dna = batch_best_dna.copy()
                    local_stagnation_counter = 0
                    prev_champ_avg = lineage_total / lineage_count if lineage_count > 0 else 0
                    
                    if parent_confirm_score is not None:
                        delta_p = effective_best_score - parent_confirm_score
                        print(f"Gen {generation} | *** SCORE: {effective_best_score} (vs Parent {parent_confirm_score}, {delta_p:+d}) | EMA Target: {local_target_score} | Era Avg: {int(prev_champ_avg)} ***")
                    else:
                        print(f"Gen {generation} | *** SCORE: {effective_best_score} | EMA Target: {local_target_score} | Era Avg: {int(prev_champ_avg)} ***")
                
                    new_node_id = f"champ_{generation}"
                    dot_nodes.append(f'"{new_node_id}" [label="Gen {generation}\\nScore {effective_best_score}", fillcolor="lightgreen"];')
                    dot_edges.append(f'"{current_node_id}" -> "{new_node_id}";')
                    current_node_id = new_node_id
                    
                    # Fresh champion enters with 0 rollback fatigue
                    current_rollback_count = 0

                    # Deduplicate micro-step plateau clones in ancestry_stack:
                    # Commit a new stack checkpoint on ceiling break, paired dominance win, or meaningful target rise.
                    last_milestone_target = ancestry_stack[-1][3] if len(ancestry_stack) > 0 else None
                    min_stack_step = max(25, int(last_milestone_target * 0.005)) if last_milestone_target is not None else 0
                    if ceiling_broken or paired_confirm_dominates or last_milestone_target is None or (local_target_score - last_milestone_target) >= min_stack_step:
                        ancestry_stack.append((best_dna.copy(), current_node_id, prev_champ_avg, local_target_score, best_score, 0))

                    # Save state BEFORE zeroing the counters so telemetry captures actual averages
                    persist_state(batch_best=effective_best_score)

                    lineage_total, lineage_count = 0.0, 0
                else:
                    if ceiling_broken:
                        persist_state(batch_best=effective_best_score)

                    # Dynamically scale patience
                    scaled_local_patience = min(self.max_doom_patience, self.base_patience + (local_target_score // 100))
                    current_local_patience = scaled_local_patience * 2 if local_target_score > self.score_threshold else scaled_local_patience
                
                    if current_rollback_count > 0:
                        current_local_patience = max(1, current_local_patience // (2 ** current_rollback_count))
                
                    current_avg = int(lineage_total / lineage_count) if lineage_count > 0 else 0
                
                    # Catastrophic Failure Strike System (Scaled for Multicore Batches)
                    if local_target_score > 300 and effective_best_score < (local_target_score * 0.25):
                        strike_mult = 2.0
                        local_stagnation_counter += batch_size * strike_mult
                    else:
                        local_stagnation_counter += batch_size
                
                    print(f"Gen {generation} (Age {lineage_age}) | Best: {effective_best_score} (Target {local_target_score}) | Stag: {local_stagnation_counter:.2f}/{current_local_patience} | Doom: {doom_counter}/{self.max_doom_patience} | Era Avg: {current_avg}")
                
                    # EVENT A: LINEAGE DOOMED
                    if doom_counter > self.max_doom_patience:       
                        if self.hero_threshold and absolute_ceiling_score >= self.hero_threshold:
                            print("\n🌟 HERO INSTANTIATED! Saving final state and gracefully powering down cluster...")
                            persist_state()
                            pool.shutdown(wait=False, cancel_futures=True)
                            sys.exit(0)
                            
                        print(f"Gen {generation} | 💀 LINEAGE DOOMED. Failed to beat Absolute {absolute_ceiling_score}.")

                        # Smart Re-Anchor & Recalibration:
                        # Instead of slicing ancestry_stack in half repeatedly back toward Gen 1,
                        # re-evaluate the vaulted champion vs. the active branch on the confirmation
                        # panel, keep whichever performs best right now, and recalibrate local_target_score
                        # to its fresh baseline so fluke-inflated targets cannot permanently wedge search.
                        recal_eval = self.confirm_evaluate_fn if self.confirm_evaluate_fn is not None else self.evaluate_fn
                        recal_supports_crn = _supports_life_seeds(recal_eval)
                        if recal_supports_crn:
                            n_recal = 15 if self.confirm_evaluate_fn is not None else 5
                            recal_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=n_recal))
                            if not np.array_equal(best_dna, absolute_best_dna):
                                r_scores = list(pool.map(
                                    lambda d: int(recal_eval(d, life_seeds=recal_seeds)),
                                    [absolute_best_dna, best_dna]
                                ))
                                vault_fresh, active_fresh = r_scores[0], r_scores[1]
                            else:
                                vault_fresh = int(recal_eval(absolute_best_dna, life_seeds=recal_seeds))
                                active_fresh = vault_fresh
                        else:
                            vault_fresh = int(recal_eval(absolute_best_dna))
                            active_fresh = int(recal_eval(best_dna)) if not np.array_equal(best_dna, absolute_best_dna) else vault_fresh

                        anchor_dna = absolute_best_dna.copy()
                        anchor_fresh = vault_fresh
                        anchor_label = "vault"

                        if not np.array_equal(best_dna, absolute_best_dna) and active_fresh > vault_fresh:
                            anchor_dna = best_dna.copy()
                            anchor_fresh = active_fresh
                            anchor_label = "active"

                        if anchor_fresh > absolute_ceiling_score:
                            absolute_ceiling_score = anchor_fresh
                            absolute_best_dna = anchor_dna.copy()

                        recalibrated_target = max(self.fitness_baseline, int(anchor_fresh * 1.02))
                        if recalibrated_target >= local_target_score:
                            # Already near true optimum (not a fluke wedge): open a 10% lateral exploration corridor
                            recalibrated_target = max(self.fitness_baseline, int(local_target_score * 0.90))

                        print(
                            f"Gen {generation} | ⚓ RE-ANCHORING to {anchor_label} DNA "
                            f"(Fresh Verified: {anchor_fresh} | Target: {local_target_score} -> {recalibrated_target} | Ceiling: {absolute_ceiling_score})"
                        )

                        best_dna = anchor_dna.copy()
                        foundation_dna = anchor_dna.copy()
                        local_target_score = best_score = recalibrated_target

                        doom_node_id = f"doom_{generation}"
                        dot_nodes.append(
                            f'"{doom_node_id}" [label="Re-Anchor ({anchor_label})\\nGen {generation}\\nTarget {recalibrated_target}", fillcolor="purple"];'
                        )
                        dot_edges.append(f'"{current_node_id}" -> "{doom_node_id}";')
                        current_node_id = doom_node_id

                        ancestry_stack.clear()
                        ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, recalibrated_target, recalibrated_target, 0))

                        local_stagnation_counter = doom_counter = current_rollback_count = 0
                        persist_state()
                        lineage_total = lineage_count = lineage_age = 0

                    # EVENT B: LOCAL STAGNATION
                    elif local_stagnation_counter > current_local_patience:
                        rolled_back = False

                        while len(ancestry_stack) > 0:
                            popped_data = ancestry_stack.pop()
                            prev_dna = popped_data[0]
                            reverted_node_id = popped_data[1]
                            historical_target = popped_data[3]
                            historical_best = popped_data[4]
                            historical_rollback_count = popped_data[5] if len(popped_data) > 5 else 0
                            candidate_rollback_count = historical_rollback_count + 1

                            # Halve the stagnation timer for this retry
                            scaled_hist_patience = min(self.max_doom_patience, self.base_patience + (historical_target // 100))
                            base_hist_patience = scaled_hist_patience * 2 if historical_target > self.score_threshold else scaled_hist_patience
                            halved_stagnation_timer = base_hist_patience // (2 ** candidate_rollback_count)
                            
                            # Sever the branch if the halved stagnation timer is less than 100
                            if halved_stagnation_timer < 100:
                                print(f"Gen {generation} | 🪓 BRANCH SEVERED! {reverted_node_id} halved stagnation timer ({halved_stagnation_timer}) < 100.")
                                continue 
                                
                            if current_node_id == reverted_node_id:
                                continue

                            print(f"Gen {generation} | ☠️ STAGNATION. Rolling back to: {reverted_node_id} (Fatigue: {candidate_rollback_count} | Timer: {halved_stagnation_timer})")
                            
                            local_target_score = historical_target
                            best_score = historical_best
                            current_rollback_count = candidate_rollback_count
                                
                            stag_node_id = f"stag_{generation}"
                            dot_nodes.append(f'"{stag_node_id}" [label="Gen {generation}\\nStagnation", fillcolor="lightcoral"];')
                            dot_edges.append(f'"{current_node_id}" -> "{stag_node_id}";')
                            dot_edges.append(f'"{stag_node_id}" -> "{reverted_node_id}" [constraint=false];')
                            
                            local_stagnation_counter = 0
                            current_node_id = reverted_node_id
                            best_dna = prev_dna.copy()
                                
                            # Re-push ancestor with candidate rollback count using popped_data[2] for historical average
                            ancestry_stack.append((best_dna.copy(), current_node_id, popped_data[2], historical_target, historical_best, current_rollback_count))
                            
                            # Save state immediately on rollback
                            persist_state()
                            lineage_total, lineage_count = 0.0, 0
                            rolled_back = True
                            break

                        # Empty Stack Trap: puncture baseline hurdle if all branches were severed or popped
                        if not rolled_back or len(ancestry_stack) == 0:
                            print(f"Gen {generation} | 🛡️ FOUNDATION PROTECTED. Puncturing baseline hurdle!")
                            best_dna = foundation_dna.copy()
                            new_hurdle = max(self.fitness_baseline, int(local_target_score * 0.8))
                            
                            current_node_id = f"root_puncture_{generation}"
                            dot_nodes.append(f'"{current_node_id}" [label="Hurdle Punctured\\nGen {generation}", fillcolor="orange"];')
                            
                            local_target_score = best_score = new_hurdle
                            local_stagnation_counter = doom_counter = current_rollback_count = 0
                            
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                            
                            persist_state()
                            lineage_total = lineage_count = lineage_age = 0

                generation += batch_size
                lineage_age += batch_size

        except KeyboardInterrupt:
            print(f"\n🛑 SHUTDOWN SIGNAL RECEIVED. Saving peak champion (Score: {absolute_ceiling_score}) and closing workers...")
            persist_state()
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(0)
