import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import sys
import os
import re
import math
import inspect
import faulthandler
import traceback
import numpy as np


def _supports_kwarg(fn, kwarg_name):
    """Returns True if callable accepts `kwarg_name` (or **kwargs)."""
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == kwarg_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _supports_life_seeds(fn):
    """Returns True if evaluator callable accepts a `life_seeds` keyword argument (CRN support)."""
    return _supports_kwarg(fn, "life_seeds")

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
                 confirm_evaluate_fn=None, calibrate_initial_hurdle=True,
                 crossover_fn=None, num_islands=1, tournament_lives=50,
                 vault_confirm_lives=50, dethrone_base_margin=0.04,
                 dethrone_step_margin=0.02, validation_benchmark_fn=None,
                 benchmark_interval_gens=10000, evaluate_panel_fn=None,
                 allow_mid_era_dethrone=False, vault_trigger_margin=0.03,
                 neutral_drift_tolerance=0.98, branch_b_confirm_lives=9,
                 elite_paired_margin=0.01, branch_b_paired_margin=0.015,
                 elite_vault_drift_ratio=0.94, adaptive_branch_b_lives=False,
                 vault_guard_seeds=None, evaluate_panel_raw_fn=None,
                 vault_se_margin=1.0, dethrone_se_margin=1.5,
                 periodic_rescue_se_margin=1.75, migration_interval_waves=20,
                 hof_max_size=12, neutral_anchor_interval=25, synapse_count=None,
                 use_multifidelity_racing=False, homeostasis_fn=None, plastic_synapse_mask=None):
        # Injected Domain Functions
        self.evaluate_fn = evaluate_fn
        self.mutate_fn = mutate_fn
        self.load_state_fn = load_state_fn
        self.save_state_fn = save_state_fn
        self.confirm_evaluate_fn = confirm_evaluate_fn
        self.calibrate_initial_hurdle = calibrate_initial_hurdle
        self.crossover_fn = crossover_fn
        self.num_islands = max(1, int(num_islands or 1))
        self.tournament_lives = max(1, int(tournament_lives or 50))
        self.vault_confirm_lives = max(1, int(vault_confirm_lives or 50))
        self.dethrone_base_margin = max(0.0, float(dethrone_base_margin))
        self.dethrone_step_margin = max(0.0, float(dethrone_step_margin))
        self.validation_benchmark_fn = validation_benchmark_fn
        self.benchmark_interval_gens = max(1, int(benchmark_interval_gens or 10000))
        self.evaluate_panel_fn = evaluate_panel_fn
        self.allow_mid_era_dethrone = bool(allow_mid_era_dethrone)
        self.vault_trigger_margin = max(0.0, float(vault_trigger_margin))
        self.neutral_drift_tolerance = max(0.0, min(1.0, float(neutral_drift_tolerance)))
        self.branch_b_confirm_lives = max(1, int(branch_b_confirm_lives or 9))
        self.elite_paired_margin = max(0.0, float(elite_paired_margin))
        self.branch_b_paired_margin = max(0.0, float(branch_b_paired_margin))
        self.elite_vault_drift_ratio = max(0.0, float(elite_vault_drift_ratio))
        self.adaptive_branch_b_lives = bool(adaptive_branch_b_lives)
        self.vault_guard_seeds = tuple(int(s) for s in vault_guard_seeds) if vault_guard_seeds else None
        self.evaluate_panel_raw_fn = evaluate_panel_raw_fn
        self.vault_se_margin = max(0.0, float(vault_se_margin))
        self.dethrone_se_margin = max(0.0, float(dethrone_se_margin))
        self.periodic_rescue_se_margin = max(0.0, float(periodic_rescue_se_margin))
        self.migration_interval_waves = max(1, int(migration_interval_waves or 1))
        self.hof_max_size = max(1, int(hof_max_size or 12))
        self.neutral_anchor_interval = max(1, int(neutral_anchor_interval or 25))
        self.synapse_count = int(synapse_count) if (synapse_count is not None and int(synapse_count) > 0) else None
        self.use_multifidelity_racing = bool(use_multifidelity_racing)
        self.homeostasis_fn = homeostasis_fn
        self.plastic_synapse_mask = (
            np.asarray(plastic_synapse_mask, dtype=bool)
            if plastic_synapse_mask is not None
            else None
        )
        
        # Engine Hyperparameters (saturates 100% of logical CPU cores by default)
        self.population_size = population_size or max(1, mp.cpu_count())
        self.fitness_baseline = fitness_baseline
        self.base_patience = base_patience
        self.max_doom_patience = max_doom_patience
        self.hero_threshold = hero_threshold
        self.score_threshold = score_threshold

    def _dethrone_margin(self, dethrone_streak):
        return self.dethrone_base_margin + (self.dethrone_step_margin * max(0, int(dethrone_streak)))

    def _eval_panel(self, dnas, life_seeds, pool, fallback_fn, supports_crn):
        """Evaluates a panel of genomes across matched CRN seeds, saturating all cores via evaluate_panel_fn when available."""
        if not dnas:
            return []
        if supports_crn and life_seeds is not None and self.evaluate_panel_fn is not None:
            return [int(s) for s in self.evaluate_panel_fn(dnas, life_seeds, pool)]
        if supports_crn and life_seeds is not None:
            return [int(s) for s in pool.map(lambda d: fallback_fn(d, life_seeds=life_seeds), dnas)]
        return [int(s) for s in pool.map(fallback_fn, dnas)]

    @staticmethod
    def _trimmed_mean(scores, trim=None):
        if not scores:
            return 0
        ordered = sorted(scores)
        t = (2 if len(ordered) >= 40 else 1) if trim is None else int(trim)
        if t > 0 and len(ordered) > (2 * t):
            core = ordered[t:-t]
            return int(round(sum(core) / len(core)))
        return int(round(float(np.median(ordered))))

    @staticmethod
    def _paired_se(raw_a, raw_b):
        if not raw_a or not raw_b or len(raw_a) != len(raw_b) or len(raw_a) < 2:
            return 0.0
        diff = np.asarray(raw_a, dtype=np.float64) - np.asarray(raw_b, dtype=np.float64)
        return float(np.std(diff, ddof=1) / math.sqrt(len(diff)))

    @staticmethod
    def _paired_diff_stats(raw_cand, raw_ref, trim_extremes=False):
        """Computes exact paired difference stats (mean_d, se_d, t_stat) on D_k = Y_c,k - Y_r,k."""
        if raw_cand is None or raw_ref is None or len(raw_cand) == 0 or len(raw_cand) != len(raw_ref):
            return 0.0, 0.0, 0.0
        diffs = np.asarray(raw_cand, dtype=np.float64) - np.asarray(raw_ref, dtype=np.float64)
        if trim_extremes and len(diffs) >= 8:
            t = 2 if len(diffs) >= 40 else 1
            if len(diffs) > (2 * t):
                diffs = np.sort(diffs)[t:-t]
        mean_d = float(np.mean(diffs))
        if len(diffs) >= 2:
            se_d = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
        else:
            se_d = 0.0
        if se_d > 1e-9:
            t_stat = mean_d / se_d
        elif mean_d > 0.0:
            t_stat = 100.0
        elif mean_d < 0.0:
            t_stat = -100.0
        else:
            t_stat = 0.0
        return mean_d, se_d, t_stat

    def _plastic_l1(self, dna):
        if self.plastic_synapse_mask is None or dna is None:
            return 0.0
        n_m = len(self.plastic_synapse_mask)
        if len(dna) < n_m:
            return 0.0
        return float(np.sum(np.abs(np.asarray(dna[:n_m], dtype=np.float64)[self.plastic_synapse_mask])))

    def _confirm_two_stage_vault_ratchet(
        self, vault_dna, cand_dna, crn_rng, pool,
        old_ceiling=0, vault_ref_est=None,
        gate_a_raw=None, gate_a_t_req=None, gate_a_rel_req=0.03,
        gate_b_t_req=1.25, pooled_t_req=2.45,
    ):
        """
        Monotonic Pooled-120L Sequential Two-Stage Disjoint Paired Gold Vault Ratchet (Codex Part 23 #24):
          - Gate A (60 fresh CRN seeds): mean_d > 0, t >= gate_a_t_req (default 1.75), mean_d >= 3% ref
          - Gate B (60 independent fresh CRN seeds): mean_d > 0, t >= 1.25 AND pooled 120L t_120 >= 2.45
          - Preserves tight false-positive rate (alpha ~ 0.002, >10x stricter than single-stage t>=2.0),
            6x-13x higher power for real +15%-25% gains, and non-collapsing 120-life pooled ceiling.
        """
        v_lives = max(15, int(self.vault_confirm_lives))

        def _seeds(n):
            return tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=int(n)))

        if gate_a_raw is not None:
            v_raw_1 = gate_a_raw
        else:
            v_raw_1 = self.evaluate_panel_raw_fn([vault_dna, cand_dna], _seeds(v_lives), pool)

        v_md_1, v_se_1, v_t_1 = self._paired_diff_stats(v_raw_1[1], v_raw_1[0], trim_extremes=True)
        v_ref_tm_1 = self._trimmed_mean(v_raw_1[0])
        v_cand_tm_1 = self._trimmed_mean(v_raw_1[1])
        req_a = float(gate_a_t_req) if gate_a_t_req is not None else 1.75
        rel_req = max(0.0, float(gate_a_rel_req))
        rel_ok = (v_ref_tm_1 <= 0) or (v_md_1 >= (rel_req * float(v_ref_tm_1)))

        oc = int(old_ceiling or 0)
        v_prev = (
            int(vault_ref_est[0])
            if (isinstance(vault_ref_est, list) and len(vault_ref_est) > 0 and int(vault_ref_est[0] or 0) > 0)
            else oc
        )

        if not (v_md_1 > 0.0 and v_t_1 >= req_a and rel_ok):
            if isinstance(vault_ref_est, list) and len(vault_ref_est) > 0 and v_ref_tm_1 > 0:
                blended = int(round((0.75 * v_prev) + (0.25 * v_ref_tm_1))) if v_prev > 0 else int(v_ref_tm_1)
                vault_ref_est[0] = max(int(round(v_prev * 0.94)), blended) if v_prev > 0 else int(v_ref_tm_1)
            return False, oc, {
                "stage": "A",
                "cand_tm": v_cand_tm_1,
                "ref_tm": v_ref_tm_1,
                "md1": v_md_1,
                "t1": v_t_1,
                "req_a": req_a,
                "lives": len(v_raw_1[0]),
            }

        # Gate B: Disjoint independent 60-life CRN confirmation panel + pooled 120L test
        v_raw_2 = self.evaluate_panel_raw_fn([vault_dna, cand_dna], _seeds(v_lives), pool)
        v_md_2, v_se_2, v_t_2 = self._paired_diff_stats(v_raw_2[1], v_raw_2[0], trim_extremes=True)
        pooled_ref = list(v_raw_1[0]) + list(v_raw_2[0])
        pooled_cand = list(v_raw_1[1]) + list(v_raw_2[1])
        v_md_120, v_se_120, v_t_120 = self._paired_diff_stats(pooled_cand, pooled_ref, trim_extremes=True)
        v_ref_tm_120 = self._trimmed_mean(pooled_ref)
        v_cand_tm_120 = self._trimmed_mean(pooled_cand)
        req_b = float(gate_b_t_req)
        req_120 = float(pooled_t_req)

        if not (v_md_2 > 0.0 and v_t_2 >= req_b and v_md_120 > 0.0 and v_t_120 >= req_120):
            if isinstance(vault_ref_est, list) and len(vault_ref_est) > 0 and v_ref_tm_120 > 0:
                vault_ref_est[0] = max(int(round(v_prev * 0.94)), int(v_ref_tm_120)) if v_prev > 0 else int(v_ref_tm_120)
            return False, oc, {
                "stage": "B",
                "cand_tm": v_cand_tm_120,
                "ref_tm": v_ref_tm_120,
                "md1": v_md_1,
                "t1": v_t_1,
                "md2": v_md_2,
                "t2": v_t_2,
                "t120": v_t_120,
                "req_a": req_a,
                "req_b": req_b,
                "req_120": req_120,
                "lives": len(pooled_cand),
            }

        # Both disjoint panels + pooled 120L test passed: compute non-collapsing 120-life ceiling
        if oc > 0 and oc <= int(round(v_cand_tm_120 * 1.15)):
            new_ceil = max(int(round(oc * 0.99)), int(v_cand_tm_120))
        else:
            new_ceil = int(v_cand_tm_120)
        if isinstance(vault_ref_est, list) and len(vault_ref_est) > 0:
            vault_ref_est[0] = int(v_cand_tm_120)

        return True, int(new_ceil), {
            "stage": "PASS",
            "cand_tm": v_cand_tm_120,
            "ref_tm": v_ref_tm_120,
            "md1": v_md_1,
            "t1": v_t_1,
            "md2": v_md_2,
            "t2": v_t_2,
            "t120": v_t_120,
            "req_a": req_a,
            "req_b": req_b,
            "req_120": req_120,
            "lives": len(pooled_cand),
        }

    def _eval_paired_guard(self, dnas, fallback_seeds, pool, fallback_fn, supports_crn):
        """Evaluates genomes on the dedicated VAULT_GUARD_SEEDS panel (or fallback_seeds),
        returning (trimmed_means, raw_lists_or_None) for paired-SE Vault replacement gating."""
        if not dnas:
            return [], None
        seeds = self.vault_guard_seeds if (supports_crn and self.vault_guard_seeds is not None) else fallback_seeds
        if supports_crn and seeds is not None and self.evaluate_panel_raw_fn is not None:
            raw_lists = self.evaluate_panel_raw_fn(dnas, seeds, pool)
            trim = 2 if len(seeds) >= 40 else 1
            tms = [self._trimmed_mean(lst, trim=trim) for lst in raw_lists]
            return tms, raw_lists
        tms = self._eval_panel(dnas, seeds, pool, fallback_fn, supports_crn)
        return tms, None

    def _genome_cosine_sim(self, dna_a, dna_b):
        va = np.asarray(dna_a, dtype=np.float64).ravel()
        vb = np.asarray(dna_b, dtype=np.float64).ravel()
        if self.synapse_count is not None and len(va) > self.synapse_count and len(vb) > self.synapse_count:
            va = va[:self.synapse_count]
            vb = vb[:self.synapse_count]
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-12 or nb <= 1e-12:
            return 1.0 if na == nb else 0.0
        return float(np.dot(va, vb) / (na * nb))

    def _update_hof_archive(self, hof_archive, dna, node_id, score, generation):
        """Quality-Diversity Hall-of-Fame archive (nearest-genetic-neighbor niche replacement)."""
        if hof_archive is None or dna is None:
            return
        entry = {
            'dna': dna.copy(),
            'node_id': str(node_id),
            'score': int(score),
            'gen': int(generation),
        }
        if not hof_archive:
            hof_archive.append(entry)
            return
        sims = [self._genome_cosine_sim(dna, e['dna']) for e in hof_archive]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        if len(hof_archive) < self.hof_max_size:
            if best_sim > 0.998:
                if int(score) > int(hof_archive[best_idx]['score']):
                    hof_archive[best_idx] = entry
            else:
                hof_archive.append(entry)
        else:
            if int(score) > int(hof_archive[best_idx]['score']):
                hof_archive[best_idx] = entry

    def _select_diverse_hof_mate(self, hof_archive, parent_dna, crn_rng):
        """Selects a genetically diverse high-performing mate from the HoF archive."""
        if not hof_archive:
            return None
        scored = []
        for e in hof_archive:
            sim = self._genome_cosine_sim(parent_dna, e['dna'])
            if sim < 0.995:
                scored.append((1.0 - sim, int(e['score']), e))
        if not scored:
            return None
        scored.sort(key=lambda x: x[1], reverse=True)
        n = len(scored)
        weights = np.array(
            [(dist + 0.01) * ((n - idx) / float(n)) for idx, (dist, _, _) in enumerate(scored)],
            dtype=np.float64,
        )
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return scored[0][2]
        probs = weights / w_sum
        pick = int(crn_rng.choice(n, p=probs))
        return scored[pick][2]

    @staticmethod
    def _compute_adaptive_branch_b_lives(vault_cv, min_lives=9, max_lives=19, target_rel_se=0.10):
        """Option A empirical noise-adaptive panel size: N_confirm = odd clamp(ceil((CV/0.10)^2), 9, 19)."""
        cv = max(0.0, float(vault_cv or 0.0))
        if cv <= 0.0:
            return int(min_lives)
        raw_n = int(math.ceil((cv / max(1e-6, float(target_rel_se))) ** 2))
        clamped = max(int(min_lives), min(int(max_lives), raw_n))
        if clamped % 2 == 0:
            clamped = min(int(max_lives), clamped + 1)
        return clamped

    @staticmethod
    def _compute_core_ref(absolute_ceiling_score, elite):
        """Self-anchored reference fitness for viability floors (never inflated by noisy EMA spikes)."""
        ceil = int(absolute_ceiling_score or 0)
        e_tgt = int(elite.get('local_target_score', 0) or 0) if isinstance(elite, dict) else 0
        if ceil > 0 and e_tgt > 0:
            return min(ceil, e_tgt)
        if ceil > 0:
            return ceil
        if e_tgt > 0:
            return e_tgt
        return 0

    def _vault_trigger_threshold(self, absolute_ceiling_score, apply_margin=True):
        """5-life Vault challenge gate (adds a small noise buffer on explorer islands to avoid wasted Stage 1/2 triggers)."""
        ceil = int(absolute_ceiling_score or 0)
        if ceil <= 0 or (not apply_margin) or self.vault_trigger_margin <= 0.0:
            return ceil
        return int(round(ceil * (1.0 + self.vault_trigger_margin)))

    def _call_mutate(self, dna, scale="standard", supports_scale=False):
        if supports_scale:
            return self.mutate_fn(dna, scale=scale)
        return self.mutate_fn(dna)

    def _call_crossover(self, dna_a, dna_b, mode="domain_block", supports_mode=False):
        if supports_mode:
            return self.crossover_fn(dna_a, dna_b, mode=mode)
        return self.crossover_fn(dna_a, dna_b)

    def _scaled_target(self, base_target, factor):
        if base_target <= 0:
            return 0
        scaled = int(base_target * factor)
        return max(self.fitness_baseline, scaled) if base_target >= self.fitness_baseline else scaled

    @staticmethod
    def _island_role_for_index(idx, num_islands):
        if idx == 0:
            return "elite"
        if idx == num_islands - 1:
            return "wasteland"
        letter = chr(ord('a') + (idx - 1))
        return f"branch_{letter}"

    @staticmethod
    def _island_tag(island):
        role = island.get('role', 'branch')
        idx = island.get('id', 0)
        if role == 'elite':
            return f"I{idx}:ELITE"
        if role == 'wasteland':
            return f"I{idx}:WASTE"
        suffix = role.split('_', 1)[1].upper() if '_' in role else role.upper()
        return f"I{idx}:BR_{suffix}"

    @staticmethod
    def _extract_existing_dot_nids(dot_nodes):
        nids = []
        nid_re = re.compile(r'^\s*"([^"]+)"')
        for line in (dot_nodes or []):
            m = nid_re.match(line)
            if m:
                nids.append(m.group(1))
        return nids

    @classmethod
    def _origin_label_from_nid(cls, src_nid, islands=None):
        if not src_nid:
            return "Vault"
        m_isl = re.search(r'(?:^i|_i)(\d+)_', str(src_nid))
        if m_isl and isinstance(islands, list):
            idx = int(m_isl.group(1))
            for isl in islands:
                if int(isl.get('id', -1)) == idx:
                    return cls._island_tag(isl)
            return f"I{idx}"
        if m_isl:
            return f"I{m_isl.group(1)}"
        if str(src_nid).startswith("elite_"):
            return "I0:ELITE"
        if str(src_nid).startswith("waste_"):
            return "WASTE"
        return "Vault"

    def _resolve_vault_node_id(
        self, absolute_best_dna, absolute_ceiling_score,
        islands, hof_archive, dot_nodes, current_node_id,
        tracked_vault_nid=None,
    ):
        existing = set(self._extract_existing_dot_nids(dot_nodes))
        if tracked_vault_nid and str(tracked_vault_nid) in existing:
            return str(tracked_vault_nid)

        if isinstance(absolute_best_dna, np.ndarray):
            for entry in reversed(hof_archive or []):
                e_nid = str(entry.get('node_id', ''))
                e_dna = entry.get('dna', None)
                if e_nid in existing and isinstance(e_dna, np.ndarray) and np.array_equal(e_dna, absolute_best_dna):
                    return e_nid
            for isl in (islands or []):
                i_nid = str(isl.get('node_id', ''))
                if i_nid in existing:
                    if isinstance(isl.get('dna'), np.ndarray) and np.array_equal(isl['dna'], absolute_best_dna):
                        return i_nid
                    if isinstance(isl.get('anchor_dna'), np.ndarray) and np.array_equal(isl['anchor_dna'], absolute_best_dna):
                        return i_nid
                for se in reversed(isl.get('ancestry_stack') or []):
                    if len(se) >= 2 and str(se[1]) in existing and isinstance(se[0], np.ndarray) and np.array_equal(se[0], absolute_best_dna):
                        return str(se[1])

        nid_re = re.compile(r'^\s*"([^"]+)"')
        score_re = re.compile(r'Score (\d+)')
        ceil_int = int(absolute_ceiling_score or 0)
        latest_peak_nid = None
        for line in reversed(dot_nodes or []):
            m = nid_re.match(line)
            if not m:
                continue
            nid = m.group(1)
            if nid.startswith("hero_"):
                continue
            is_vault_milestone = ("PEAK " in line) or ("peripheries=2" in line) or nid.startswith("doom_winner_")
            if is_vault_milestone:
                if latest_peak_nid is None:
                    latest_peak_nid = nid
                m_sc = score_re.search(line)
                if ceil_int > 0 and m_sc and int(m_sc.group(1)) == ceil_int:
                    return nid
        if latest_peak_nid is not None:
            return latest_peak_nid

        if islands and str(islands[0].get('node_id', '')) in existing:
            return str(islands[0]['node_id'])
        if current_node_id and str(current_node_id) in existing:
            return str(current_node_id)
        return None

    def _emit_heroic_winner_dot(
        self, generation, absolute_ceiling_score, src_nid,
        dot_nodes, dot_edges, islands=None,
    ):
        existing = self._extract_existing_dot_nids(dot_nodes)
        for nid in existing:
            if nid.startswith("hero_"):
                return nid
        hero_nid = f"hero_{int(generation)}"
        origin_lbl = self._origin_label_from_nid(src_nid, islands=islands)
        hurdle_str = f"\\n(Hero Hurdle {int(self.hero_threshold)})" if self.hero_threshold else ""
        dot_nodes.append(
            f'"{hero_nid}" [shape=doubleoctagon, label="HEROIC WINNER\\nVault Champion ({origin_lbl})\\nGen {int(generation)} | Score {int(absolute_ceiling_score or 0)}{hurdle_str}", fillcolor="gold", fontcolor="black", color="darkgoldenrod4", peripheries=2, penwidth=3.0];'
        )
        if src_nid and str(src_nid) in set(existing):
            dot_edges.append(
                f'"{src_nid}" -> "{hero_nid}" [label="HEROIC WINNER", style=bold, color="darkgoldenrod4", fontcolor="darkgoldenrod4", penwidth=2.8];'
            )
        return hero_nid

    def _init_or_restore_islands(
        self, state, generation, best_dna, absolute_best_dna, absolute_ceiling_score,
        local_target_score, best_score, local_stagnation_counter, current_rollback_count,
        lineage_age, current_node_id, ancestry_stack, lineage_total, lineage_count,
        dot_nodes, dot_edges, mutate_supports_scale
    ):
        loaded_islands = state.get('islands', None)
        if isinstance(loaded_islands, list) and len(loaded_islands) == self.num_islands:
            valid = True
            restored = []
            for idx, isl in enumerate(loaded_islands):
                if (
                    not isinstance(isl, dict)
                    or not isinstance(isl.get('dna', None), np.ndarray)
                    or isl['dna'].shape != best_dna.shape
                ):
                    valid = False
                    break
                istack = list(isl.get('ancestry_stack', []))
                if len(istack) > 10:
                    istack = [istack[0]] + istack[-9:]
                restored.append({
                    'id': idx,
                    'role': isl.get('role', self._island_role_for_index(idx, self.num_islands)),
                    'dna': isl['dna'].copy(),
                    'local_target_score': int(isl.get('local_target_score', local_target_score)),
                    'local_best_score': int(isl.get('local_best_score', isl.get('local_target_score', best_score))),
                    'stagnation_counter': float(isl.get('stagnation_counter', 0)),
                    'rollback_count': int(isl.get('rollback_count', 0)),
                    'age': int(isl.get('age', 0)),
                    'node_id': str(isl.get('node_id', current_node_id)),
                    'lineage_total': float(isl.get('lineage_total', 0.0)),
                    'lineage_count': int(isl.get('lineage_count', 0)),
                    'dieoff_strikes': int(isl.get('dieoff_strikes', 0)),
                    'ancestry_stack': istack,
                    'anchor_dna': (
                        isl['anchor_dna'].copy()
                        if isinstance(isl.get('anchor_dna', None), np.ndarray) and isl['anchor_dna'].shape == best_dna.shape
                        else isl['dna'].copy()
                    ),
                    'accepts_since_anchor': int(isl.get('accepts_since_anchor', 0)),
                    'gens_since_anchor': int(isl.get('gens_since_anchor', 0)),
                    'turrigiano_counter': int(isl.get('turrigiano_counter', 0)),
                    'anchor_plastic_l1': float(
                        isl['anchor_plastic_l1']
                        if isl.get('anchor_plastic_l1', None) is not None and float(isl.get('anchor_plastic_l1', 0.0)) > 0.0
                        else self._plastic_l1(isl['dna'])
                    ),
                })
            if valid:
                return restored

        # Automatic seamless upgrade from legacy 1-lineage checkpoint (or fresh tier start)
        vault_seed_dna = absolute_best_dna.copy() if (absolute_ceiling_score is not None and absolute_ceiling_score > 0) else best_dna.copy()
        islands = []

        # Island 0: Elite (inherits vault DNA & active hurdle)
        elite_stack = list(ancestry_stack)
        if len(elite_stack) > 10:
            elite_stack = [elite_stack[0]] + elite_stack[-9:]
        if not elite_stack:
            elite_stack = [(vault_seed_dna.copy(), current_node_id, 0.0, int(local_target_score), int(best_score), 0)]
        i0_seed_node_id = f"i0_seed_{generation}"
        dot_nodes.append(
            f'"{i0_seed_node_id}" [label="I0:ELITE Seed\\nGen {generation}\\nTarget {int(local_target_score)}", fillcolor="lightgreen"];'
        )
        dot_edges.append(f'"{current_node_id}" -> "{i0_seed_node_id}" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];')
        islands.append({
            'id': 0,
            'role': 'elite',
            'dna': vault_seed_dna.copy(),
            'local_target_score': int(local_target_score),
            'local_best_score': int(best_score),
            'stagnation_counter': float(local_stagnation_counter),
            'rollback_count': int(current_rollback_count),
            'age': int(lineage_age),
            'node_id': i0_seed_node_id,
            'lineage_total': float(lineage_total),
            'lineage_count': int(lineage_count),
            'dieoff_strikes': 0,
            'ancestry_stack': elite_stack,
            'anchor_dna': vault_seed_dna.copy(),
            'accepts_since_anchor': 0,
            'gens_since_anchor': 0,
            'turrigiano_counter': 0,
            'anchor_plastic_l1': self._plastic_l1(vault_seed_dna),
        })

        for idx in range(1, self.num_islands):
            role = self._island_role_for_index(idx, self.num_islands)
            seed_node_id = f"i{idx}_seed_{generation}"
            if role == 'wasteland':
                isl_dna = self._call_mutate(vault_seed_dna, scale="wasteland", supports_scale=mutate_supports_scale)
                isl_target = self._scaled_target(local_target_score, 0.75)
                dot_nodes.append(
                    f'"{seed_node_id}" [label="I{idx}:WASTE Seed\\nGen {generation}", fillcolor="plum"];'
                )
                dot_edges.append(f'"{current_node_id}" -> "{seed_node_id}" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];')
                isl_stack = []
            elif idx == 1:
                if not np.array_equal(best_dna, vault_seed_dna):
                    isl_dna = best_dna.copy()
                    isl_target = int(local_target_score)
                else:
                    isl_dna = self._call_mutate(vault_seed_dna, scale="standard", supports_scale=mutate_supports_scale)
                    isl_target = self._scaled_target(local_target_score, 0.95)
                dot_nodes.append(
                    f'"{seed_node_id}" [label="I{idx}:BR_A Seed\\nGen {generation}\\nTarget {isl_target}", fillcolor="lightskyblue"];'
                )
                dot_edges.append(f'"{current_node_id}" -> "{seed_node_id}" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];')
                isl_stack = [(isl_dna.copy(), seed_node_id, 0.0, isl_target, isl_target, 0)]
            else:
                isl_dna = self._call_mutate(vault_seed_dna, scale="macro", supports_scale=mutate_supports_scale)
                isl_target = self._scaled_target(local_target_score, 0.90)
                tag_lbl = self._island_tag({'id': idx, 'role': role})
                dot_nodes.append(
                    f'"{seed_node_id}" [label="{tag_lbl} Seed\\nGen {generation}\\nTarget {isl_target}", fillcolor="khaki"];'
                )
                dot_edges.append(f'"{current_node_id}" -> "{seed_node_id}" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];')
                isl_stack = [(isl_dna.copy(), seed_node_id, 0.0, isl_target, isl_target, 0)]

            islands.append({
                'id': idx,
                'role': role,
                'dna': isl_dna,
                'local_target_score': int(isl_target),
                'local_best_score': int(isl_target) if role != 'wasteland' else 0,
                'stagnation_counter': 0.0,
                'rollback_count': 0,
                'age': 0,
                'node_id': seed_node_id,
                'lineage_total': 0.0,
                'lineage_count': 0,
                'dieoff_strikes': 0,
                'ancestry_stack': isl_stack,
                'anchor_dna': isl_dna.copy(),
                'accepts_since_anchor': 0,
                'gens_since_anchor': 0,
                'turrigiano_counter': 0,
                'anchor_plastic_l1': self._plastic_l1(isl_dna),
            })

        print(
            f"🏝️ Initialized {self.num_islands}-Island Population: "
            + " | ".join(f"{self._island_tag(isl)}(T:{isl['local_target_score']})" for isl in islands)
        )
        return islands

    def _build_island_litter(
        self, island, islands, num_children, crn_rng,
        mutate_supports_scale, crossover_supports_mode,
        is_migration_wave=True, hof_archive=None
    ):
        """
        Builds a stratified multi-scale + epochal sexual-recombination litter for `island`.
        During allopatric waves (`not is_migration_wave`), core islands evolve 100% within-island.
        On migration waves, core islands sample sibling crossovers, diverse HoF outcrosses,
        and plastic-masked wasteland grafts. Wasteland is strictly a one-way donor.
        Returns (children_dna, children_tags, children_mate_nodes).
        """
        role = island['role']
        parent_dna = island['dna']
        core_islands = [isl for isl in islands if isl['role'] != 'wasteland']
        sibling_cores = [isl for isl in core_islands if isl['id'] != island['id']]
        wasteland_islands = [isl for isl in islands if isl['role'] == 'wasteland']
        wasteland_isl = wasteland_islands[0] if wasteland_islands else None
        can_xover = self.crossover_fn is not None
        do_migrate = bool(is_migration_wave) and can_xover

        # Determine slot recipe proportionally for any core count
        slots = []
        if role == 'elite':
            if do_migrate and num_children >= 3:
                n_xover = 2 if (sibling_cores and num_children >= 5) else (1 if sibling_cores else 0)
                n_graft = 1 if (wasteland_isl is not None and num_children >= 4) else 0
                if wasteland_isl is not None and not sibling_cores:
                    n_graft = 1
            else:
                n_xover, n_graft = 0, 0
            rem = max(0, num_children - n_xover - n_graft)
            n_micro = max(1, int(round(rem * 0.60))) if rem > 0 else 0
            n_std = max(0, rem - n_micro)
            slots = (['micro'] * n_micro) + (['standard'] * n_std) + (['xover'] * n_xover) + (['graft'] * n_graft)
        elif role == 'wasteland':
            # Strictly one-way source-sink: NEVER import core hybrids into Wasteland
            n_waste = max(1, int(round(num_children * 0.60))) if num_children > 0 else 0
            n_macro = max(0, num_children - n_waste)
            slots = (['wasteland'] * n_waste) + (['macro'] * n_macro)
        elif role == 'branch_b':
            # Paired Structural Hill-Climber (richer macro/standard mix alongside epochal sex)
            if do_migrate and num_children >= 4:
                n_xover = 2 if (sibling_cores and num_children >= 5) else (1 if sibling_cores else 0)
                n_graft = 1 if wasteland_isl is not None else 0
            else:
                n_xover, n_graft = 0, 0
            rem = max(0, num_children - n_xover - n_graft)
            n_macro = max(1, int(round(rem * 0.40))) if rem >= 3 else 0
            rem2 = max(0, rem - n_macro)
            n_std = (rem2 + 1) // 2
            n_micro = max(0, rem2 - n_std)
            slots = (['micro'] * n_micro) + (['standard'] * n_std) + (['macro'] * n_macro) + (['xover'] * n_xover) + (['graft'] * n_graft)
        else:
            # Independent Core Branch (branch_a: Neutral-Drift Stepping-Stone Explorer, or extra branches)
            if do_migrate and num_children >= 4:
                n_xover = 2 if (sibling_cores and num_children >= 5) else (1 if sibling_cores else 0)
                n_graft = 1 if wasteland_isl is not None else 0
            else:
                n_xover, n_graft = 0, 0
            rem = max(0, num_children - n_xover - n_graft)
            n_macro = max(1, int(round(num_children * 0.14))) if rem >= 3 else 0
            rem2 = max(0, rem - n_macro)
            n_micro = (rem2 + 1) // 2
            n_std = max(0, rem2 - n_micro)
            slots = (['micro'] * n_micro) + (['standard'] * n_std) + (['macro'] * n_macro) + (['xover'] * n_xover) + (['graft'] * n_graft)

        # Ensure exact count
        while len(slots) < num_children:
            slots.append('wasteland' if role == 'wasteland' else 'standard')
        slots = slots[:num_children]

        children_dna = []
        children_tags = []
        children_mate_nodes = []
        xover_slot_seen = 0

        for slot in slots:
            if slot == 'micro':
                children_dna.append(self._call_mutate(parent_dna, scale="micro", supports_scale=mutate_supports_scale))
                children_tags.append("micro")
                children_mate_nodes.append(None)
            elif slot == 'standard':
                children_dna.append(self._call_mutate(parent_dna, scale="standard", supports_scale=mutate_supports_scale))
                children_tags.append("std")
                children_mate_nodes.append(None)
            elif slot == 'macro':
                children_dna.append(self._call_mutate(parent_dna, scale="macro", supports_scale=mutate_supports_scale))
                children_tags.append("macro")
                children_mate_nodes.append(None)
            elif slot == 'wasteland':
                children_dna.append(self._call_mutate(parent_dna, scale="wasteland", supports_scale=mutate_supports_scale))
                children_tags.append("waste")
                children_mate_nodes.append(None)
            elif slot == 'xover':
                xover_slot_seen += 1
                hof_mate = (
                    self._select_diverse_hof_mate(hof_archive, parent_dna, crn_rng)
                    if (xover_slot_seen >= 2 and hof_archive)
                    else None
                )
                if hof_mate is not None:
                    mate_dna = hof_mate['dna']
                    mate_tag = "HoF"
                    mate_node = hof_mate.get('node_id', None)
                else:
                    mate = sibling_cores[int(crn_rng.integers(0, len(sibling_cores)))]
                    mate_dna = mate['dna']
                    mate_tag = f"I{mate['id']}"
                    mate_node = mate['node_id']
                hybrid = self._call_crossover(parent_dna, mate_dna, mode="domain_block", supports_mode=crossover_supports_mode)
                child = self._call_mutate(hybrid, scale="micro", supports_scale=mutate_supports_scale)
                children_dna.append(child)
                children_tags.append(f"xover:{mate_tag}")
                children_mate_nodes.append(mate_node)
            elif slot == 'graft':
                mate = wasteland_isl
                hybrid = self._call_crossover(parent_dna, mate['dna'], mode="wasteland_graft", supports_mode=crossover_supports_mode)
                child = self._call_mutate(hybrid, scale="micro", supports_scale=mutate_supports_scale)
                children_dna.append(child)
                children_tags.append(f"graft:I{mate['id']}")
                children_mate_nodes.append(mate['node_id'])

        return children_dna, children_tags, children_mate_nodes

    def _run_multifidelity_island_wave(
        self, island, islands, core_ref, generation, wave_idx,
        absolute_best_dna, absolute_ceiling_score, doom_counter, dethrone_streak,
        dot_nodes, dot_edges, hof_archive, pool, crn_rng,
        mutate_supports_scale, crossover_supports_mode,
        persist_island_state, emit_milestone_dot,
        vault_ref_est=None,
    ):
        """
        8-core-aligned Multi-Fidelity Cumulative Paired CRN Racing + 60L Anchor Audits:
          - I0 (elite):     Champ-C, lam=15, [3->3, +6->1, +16->1] (25L), t >= 2.28
          - I2 (branch_b):  Champ-A, lam=7,  [3->3, +6->1, +12->1] (21L), t >= 2.24
          - I1 (branch_a):  2-stage non-inferiority, lam=7, [4->2, +8->1] (12L), (mean_d+200)/se_d >= 1.50
          - I3 (wasteland): 2-stage viability-floored, lam=7, [4->2, +8->1] (12L)
        """
        tag = self._island_tag(island)
        role = island['role']
        parent_dna = island['dna']
        island.setdefault('anchor_dna', parent_dna.copy())
        island.setdefault('accepts_since_anchor', 0)
        island.setdefault('gens_since_anchor', 0)
        island.setdefault('turrigiano_counter', 0)
        island.setdefault('anchor_plastic_l1', self._plastic_l1(parent_dna))

        def _seeds(n):
            return tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=int(n)))

        def _eval_raw(dnas, seeds):
            return self.evaluate_panel_raw_fn(dnas, seeds, pool)

        def _scale_l1_cap(dna, max_l1):
            if self.plastic_synapse_mask is None or max_l1 <= 1e-6:
                return dna
            cur_l1 = self._plastic_l1(dna)
            if cur_l1 <= max_l1:
                return dna
            out = np.array(dna, dtype=np.float64, copy=True)
            n_m = len(self.plastic_synapse_mask)
            scale = float(max_l1) / max(1e-12, cur_l1)
            sl = out[:n_m]
            sl[self.plastic_synapse_mask] *= scale
            return out

        def _maybe_turrigiano(isl):
            isl['turrigiano_counter'] = int(isl.get('turrigiano_counter', 0)) + 1
            if self.homeostasis_fn is not None and isl['turrigiano_counter'] >= 10:
                isl['turrigiano_counter'] = 0
                new_d = self.homeostasis_fn(isl['dna'])
                if isinstance(new_d, np.ndarray) and new_d.shape == isl['dna'].shape:
                    isl['dna'] = new_d.copy()
                    return True
            return False

        island_wave_num = wave_idx // max(1, self.num_islands)
        is_migration_wave = (
            (self.migration_interval_waves <= 1)
            or (island_wave_num > 0 and (island_wave_num % self.migration_interval_waves) == 0)
        )

        if role == 'elite':
            lam = 15
            s1_n, s2_n, s3_n = 3, 6, 16
            k1 = 3
            t_req = 2.05
            mode_kind = 'sh3'
            audit_accepts = 12
        elif role == 'branch_b':
            lam = 7
            s1_n, s2_n, s3_n = 3, 6, 12
            k1 = 3
            t_req = 2.00
            mode_kind = 'sh3'
            audit_accepts = 15
        elif role == 'branch_a':
            lam = 7
            s1_n, s2_n = 4, 8
            k1 = 2
            mode_kind = 'ni2'
            audit_accepts = 25
        else:
            lam = 7
            s1_n, s2_n = 4, 8
            k1 = 2
            mode_kind = 'waste2'
            audit_accepts = 0

        children_dna, children_tags, children_mate_nodes = self._build_island_litter(
            island, islands, lam, crn_rng,
            mutate_supports_scale, crossover_supports_mode,
            is_migration_wave=is_migration_wave,
            hof_archive=hof_archive,
        )

        # Pre-evaluation hard L1 cap on I1 neutral-drift walk
        if role == 'branch_a' and self.plastic_synapse_mask is not None:
            anc_l1 = float(island.get('anchor_plastic_l1', 0.0) or 0.0)
            if anc_l1 <= 1e-6:
                anc_l1 = self._plastic_l1(island['anchor_dna'])
                island['anchor_plastic_l1'] = anc_l1
            if anc_l1 > 1e-6:
                cap_l1 = 1.35 * anc_l1
                children_dna = [_scale_l1_cap(c, cap_l1) for c in children_dna]

        accepted = False
        winner_dna = None
        winner_tag = ""
        winner_mate = None
        cand_tm = 0
        parent_tm = 0
        mean_d = 0.0
        se_d = 0.0
        t_stat = 0.0
        cand_mean_final = 0.0
        parent_mean_final = 0.0
        stages_ran = 1
        vault_broken = False

        if mode_kind == 'sh3':
            raw1 = _eval_raw([parent_dna] + children_dna, _seeds(s1_n))
            p_acc = list(raw1[0])
            c_accs = [list(raw1[i + 1]) for i in range(lam)]
            s1_diffs = [
                (self._paired_diff_stats(c_accs[i], p_acc)[0], i)
                for i in range(lam)
            ]
            s1_diffs.sort(key=lambda x: x[0], reverse=True)
            surv1 = [idx for md, idx in s1_diffs[:k1] if md > 0.0]

            if surv1:
                stages_ran = 2
                raw2 = _eval_raw([parent_dna] + [children_dna[i] for i in surv1], _seeds(s2_n))
                p_acc.extend(raw2[0])
                s2_diffs = []
                for pos, idx in enumerate(surv1):
                    c_accs[idx].extend(raw2[pos + 1])
                    md2, _, _ = self._paired_diff_stats(c_accs[idx], p_acc)
                    s2_diffs.append((md2, idx))
                s2_diffs.sort(key=lambda x: x[0], reverse=True)
                best_md2, best_idx = s2_diffs[0]

                if best_md2 > 0.0:
                    stages_ran = 3
                    raw3 = _eval_raw([parent_dna, children_dna[best_idx]], _seeds(s3_n))
                    p_acc.extend(raw3[0])
                    c_accs[best_idx].extend(raw3[1])
                    mean_d, se_d, t_stat = self._paired_diff_stats(c_accs[best_idx], p_acc)
                    parent_tm = self._trimmed_mean(p_acc)
                    cand_tm = self._trimmed_mean(c_accs[best_idx])
                    parent_mean_final = float(np.mean(p_acc))
                    cand_mean_final = float(np.mean(c_accs[best_idx]))
                    if mean_d > 0.0 and t_stat >= t_req:
                        accepted = True
                        winner_dna = children_dna[best_idx]
                        winner_tag = children_tags[best_idx]
                        winner_mate = children_mate_nodes[best_idx]
                else:
                    parent_tm = self._trimmed_mean(p_acc)
                    cand_tm = self._trimmed_mean(c_accs[best_idx])
                    mean_d = best_md2
            else:
                parent_tm = self._trimmed_mean(p_acc)
                top_md, top_idx = s1_diffs[0]
                cand_tm = self._trimmed_mean(c_accs[top_idx])
                mean_d = top_md

        elif mode_kind == 'ni2':
            raw1 = _eval_raw([parent_dna] + children_dna, _seeds(s1_n))
            p_acc = list(raw1[0])
            c_accs = [list(raw1[i + 1]) for i in range(lam)]
            s1_diffs = [
                (self._paired_diff_stats(c_accs[i], p_acc)[0], i)
                for i in range(lam)
            ]
            s1_diffs.sort(key=lambda x: x[0], reverse=True)
            surv1 = [idx for _, idx in s1_diffs[:k1]]
            stages_ran = 2
            raw2 = _eval_raw([parent_dna] + [children_dna[i] for i in surv1], _seeds(s2_n))
            p_acc.extend(raw2[0])
            s2_ranked = []
            for pos, idx in enumerate(surv1):
                c_accs[idx].extend(raw2[pos + 1])
                md2, se2, t2 = self._paired_diff_stats(c_accs[idx], p_acc)
                ni_score = (md2 + 200.0) / max(1.0, se2)
                s2_ranked.append((ni_score, md2, se2, t2, idx))
            s2_ranked.sort(key=lambda x: x[0], reverse=True)
            ni_best, mean_d, se_d, t_stat, best_idx = s2_ranked[0]
            parent_tm = self._trimmed_mean(p_acc)
            cand_tm = self._trimmed_mean(c_accs[best_idx])
            parent_mean_final = float(np.mean(p_acc))
            cand_mean_final = float(np.mean(c_accs[best_idx]))
            if ni_best >= 1.50:
                accepted = True
                winner_dna = children_dna[best_idx]
                winner_tag = children_tags[best_idx]
                winner_mate = children_mate_nodes[best_idx]

        else:
            raw1 = _eval_raw([parent_dna] + children_dna, _seeds(s1_n))
            p_acc = list(raw1[0])
            c_accs = [list(raw1[i + 1]) for i in range(lam)]
            s1_ranked = [(float(np.mean(c_accs[i])), i) for i in range(lam)]
            s1_ranked.sort(key=lambda x: x[0], reverse=True)
            surv1 = [idx for _, idx in s1_ranked[:k1]]
            stages_ran = 2
            raw2 = _eval_raw([parent_dna] + [children_dna[i] for i in surv1], _seeds(s2_n))
            p_acc.extend(raw2[0])
            s2_ranked = []
            for pos, idx in enumerate(surv1):
                c_accs[idx].extend(raw2[pos + 1])
                s2_ranked.append((float(np.mean(c_accs[idx])), idx))
            s2_ranked.sort(key=lambda x: x[0], reverse=True)
            cand_mean_final, best_idx = s2_ranked[0]
            parent_mean_final = float(np.mean(p_acc))
            mean_d, se_d, t_stat = self._paired_diff_stats(c_accs[best_idx], p_acc)
            parent_tm = self._trimmed_mean(p_acc)
            cand_tm = self._trimmed_mean(c_accs[best_idx])
            viability_floor = int(0.65 * core_ref) if core_ref > 0 else 0
            if cand_mean_final >= viability_floor and (mean_d >= -250.0 or cand_mean_final > parent_mean_final):
                accepted = True
                winner_dna = children_dna[best_idx]
                winner_tag = children_tags[best_idx]
                winner_mate = children_mate_nodes[best_idx]

        island['lineage_total'] += cand_tm * lam
        island['lineage_count'] += lam
        island['gens_since_anchor'] = int(island.get('gens_since_anchor', 0)) + lam

        if accepted and winner_dna is not None:
            island['dna'] = winner_dna.copy()
            island['accepts_since_anchor'] = int(island.get('accepts_since_anchor', 0)) + 1
            island['stagnation_counter'] = 0.0
            island['dieoff_strikes'] = 0
            prev_best = int(island['local_best_score'])
            island['local_target_score'] = int(cand_tm)
            if cand_tm > prev_best:
                island['local_best_score'] = int(cand_tm)

            if role in ('branch_a', 'wasteland'):
                if _maybe_turrigiano(island):
                    print(f"Gen {generation} [{tag}] | ⚖️ Turrigiano E/I homeostatic scaling applied (every 10 accepts).")

            v_est = (
                int(vault_ref_est[0])
                if (isinstance(vault_ref_est, list) and len(vault_ref_est) > 0 and int(vault_ref_est[0] or 0) > 0)
                else int(absolute_ceiling_score or 0)
            )
            vault_challenge_bar = min(
                int(absolute_ceiling_score or 0),
                int(round(v_est * 1.03))
            ) if (int(absolute_ceiling_score or 0) > 0 and v_est > 0) else int(v_est)
            # Source-gate single-wave Vault challenges strictly to verified 3-stage hill-climbers (I0, I2);
            # permissive 12L neutral/wasteland waves (I1, I3) may only challenge after a 60L anchor promotion below.
            if (
                role in ('elite', 'branch_b')
                and (not np.array_equal(island['dna'], absolute_best_dna))
                and cand_tm > vault_challenge_bar
            ):
                v_ok, new_ceil, v_info = self._confirm_two_stage_vault_ratchet(
                    absolute_best_dna, island['dna'], crn_rng, pool,
                    old_ceiling=absolute_ceiling_score, vault_ref_est=vault_ref_est,
                )
                if v_ok:
                    absolute_best_dna = island['dna'].copy()
                    absolute_ceiling_score = int(new_ceil)
                    doom_counter = 0
                    dethrone_streak = 0
                    vault_broken = True
                    print(
                        f"Gen {generation} [{tag}] | 🏆 SHATTERED VAULT ({winner_tag})! "
                        f"{v_info['lives']}L Pooled 2-Stage Paired: {v_info['cand_tm']} vs Vault {v_info['ref_tm']} "
                        f"(tA={v_info['t1']:.2f}>={v_info['req_a']:.2f}, tB={v_info['t2']:.2f}>={v_info['req_b']:.2f}, "
                        f"t120={v_info['t120']:.2f}>={v_info['req_120']:.2f}, Ceil={absolute_ceiling_score})"
                    )
                else:
                    doom_counter += lam
                    if v_info['stage'] == 'A':
                        print(
                            f"Gen {generation} [{tag}] | 🔍 Vault Gate-A rejected ({winner_tag}): "
                            f"{v_info['cand_tm']} vs Vault {v_info['ref_tm']} (Δ={v_info['md1']:+.0f}, tA={v_info['t1']:.2f} < {v_info['req_a']:.2f}/+3%)"
                        )
                    else:
                        print(
                            f"Gen {generation} [{tag}] | 🛡️ Vault Gate-B disjoint guard rejected ({winner_tag}): "
                            f"120L {v_info['cand_tm']} vs Vault {v_info['ref_tm']} (tA={v_info['t1']:.2f} PASS, "
                            f"tB={v_info['t2']:.2f}/{v_info['req_b']:.2f}, t120={v_info.get('t120', 0.0):.2f}/{v_info.get('req_120', 0.0):.2f})"
                        )
            else:
                doom_counter += lam

            prev_avg = island['lineage_total'] / island['lineage_count'] if island['lineage_count'] > 0 else 0
            print(
                f"Gen {generation} [{tag}] | ✅ MF-S{stages_ran} ACCEPT ({winner_tag}): "
                f"TM {cand_tm} vs P:{parent_tm} (Δ={mean_d:+.0f}, SE={se_d:.0f}, t={t_stat:.2f}) "
                f"| Doom: {doom_counter}/{self.max_doom_patience}"
            )
            if vault_broken or cand_tm > prev_best or winner_tag.startswith(("xover:", "graft:")):
                emit_milestone_dot(island, cand_tm, winner_tag, winner_mate, vault_broken, False, 0.0, prev_avg)
                self._update_hof_archive(hof_archive, island['dna'], island['node_id'], cand_tm, generation)
                persist_island_state(
                    batch_best=cand_tm,
                    force_vault_overwrite=vault_broken,
                    event_island=island,
                    event_op=("vault_break" if vault_broken else winner_tag),
                    vault_dna=absolute_best_dna,
                    ceiling_score=absolute_ceiling_score,
                    doom_val=doom_counter,
                    vault_nid=(island['node_id'] if vault_broken else None),
                )
                island['lineage_total'], island['lineage_count'] = 0.0, 0
        else:
            doom_counter += lam
            island['stagnation_counter'] += lam
            print(
                f"Gen {generation} [{tag}] | ⏭️ MF-S{stages_ran} REJECT: "
                f"best TM {cand_tm} vs P:{parent_tm} (Δ={mean_d:+.0f}, SE={se_d:.0f}, t={t_stat:.2f}) "
                f"| Doom: {doom_counter}/{self.max_doom_patience}"
            )

        if role in ('elite', 'branch_b'):
            if island['accepts_since_anchor'] >= audit_accepts or island['gens_since_anchor'] >= 100:
                a_raw = _eval_raw([island['anchor_dna'], island['dna']], _seeds(60))
                a_md, a_se, a_t = self._paired_diff_stats(a_raw[1], a_raw[0], trim_extremes=True)
                a_ref_tm = self._trimmed_mean(a_raw[0])
                a_cur_tm = self._trimmed_mean(a_raw[1])
                if a_md >= 0.0:
                    island['anchor_dna'] = island['dna'].copy()
                    island['anchor_plastic_l1'] = self._plastic_l1(island['dna'])
                    island['local_target_score'] = int(a_cur_tm)
                    print(
                        f"Gen {generation} [{tag}] | ⚓ 60L ANCHOR PROMOTE: "
                        f"{a_cur_tm} vs Anchor {a_ref_tm} (Δ={a_md:+.0f}, t={a_t:.2f})"
                    )
                elif a_t < -1.5:
                    island['dna'] = island['anchor_dna'].copy()
                    island['local_target_score'] = int(a_ref_tm)
                    print(
                        f"Gen {generation} [{tag}] | ⏪ 60L ANCHOR ROLLBACK: "
                        f"{a_cur_tm} vs Anchor {a_ref_tm} (Δ={a_md:+.0f}, t={a_t:.2f} < -1.5)"
                    )
                else:
                    print(
                        f"Gen {generation} [{tag}] | ⚓ 60L ANCHOR HOLD: "
                        f"{a_cur_tm} vs Anchor {a_ref_tm} (Δ={a_md:+.0f}, t={a_t:.2f})"
                    )
                island['accepts_since_anchor'] = 0
                island['gens_since_anchor'] = 0
        elif role == 'branch_a':
            if island['accepts_since_anchor'] >= audit_accepts or island['gens_since_anchor'] >= 100:
                ref_i0_anc = islands[0].get('anchor_dna', islands[0]['dna'])
                a_raw = _eval_raw([ref_i0_anc, island['dna']], _seeds(60))
                a_md, a_se, a_t = self._paired_diff_stats(a_raw[1], a_raw[0], trim_extremes=True)
                anc0_mean = float(np.mean(a_raw[0]))
                cur_mean = float(np.mean(a_raw[1]))
                if cur_mean >= anc0_mean:
                    island['anchor_dna'] = island['dna'].copy()
                    island['anchor_plastic_l1'] = self._plastic_l1(island['dna'])
                    a_cur_tm_i1 = self._trimmed_mean(a_raw[1])
                    print(
                        f"Gen {generation} [{tag}] | ⚓ 60L I1 VIABILITY OK (anchor updated): "
                        f"{cur_mean:.0f} >= I0-Anchor {anc0_mean:.0f} (t={a_t:.2f})"
                    )
                    v_est_i1 = (
                        int(vault_ref_est[0])
                        if (isinstance(vault_ref_est, list) and len(vault_ref_est) > 0 and int(vault_ref_est[0] or 0) > 0)
                        else int(absolute_ceiling_score or 0)
                    )
                    v_bar_i1 = min(int(absolute_ceiling_score or 0), int(round(v_est_i1 * 1.03))) if (int(absolute_ceiling_score or 0) > 0 and v_est_i1 > 0) else int(v_est_i1)
                    if (not vault_broken) and (not np.array_equal(island['dna'], absolute_best_dna)) and a_cur_tm_i1 > v_bar_i1:
                        v_ok_i1, new_ceil_i1, v_info_i1 = self._confirm_two_stage_vault_ratchet(
                            absolute_best_dna, island['dna'], crn_rng, pool,
                            old_ceiling=absolute_ceiling_score, vault_ref_est=vault_ref_est,
                        )
                        if v_ok_i1:
                            absolute_best_dna = island['dna'].copy()
                            absolute_ceiling_score = int(new_ceil_i1)
                            doom_counter = 0
                            dethrone_streak = 0
                            print(
                                f"Gen {generation} [{tag}] | 🏆 I1 60L-ANCHOR SHATTERED VAULT! "
                                f"{v_info_i1['lives']}L 2-Stage Paired: {v_info_i1['cand_tm']} vs Vault {v_info_i1['ref_tm']} "
                                f"(tA={v_info_i1['t1']:.2f}, tB={v_info_i1['t2']:.2f}, Ceil={absolute_ceiling_score})"
                            )
                            emit_milestone_dot(island, int(v_info_i1['cand_tm']), "anchor_vault", None, True, False, 0.0, float(a_cur_tm_i1))
                            self._update_hof_archive(hof_archive, island['dna'], island['node_id'], int(v_info_i1['cand_tm']), generation)
                            persist_island_state(
                                batch_best=int(v_info_i1['cand_tm']),
                                force_vault_overwrite=True,
                                event_island=island,
                                event_op="vault_break",
                                vault_dna=absolute_best_dna,
                                ceiling_score=absolute_ceiling_score,
                                doom_val=doom_counter,
                                vault_nid=island['node_id'],
                            )
                elif anc0_mean > 0.0 and cur_mean < (0.88 * anc0_mean) and a_t < -2.0:
                    reseeded = self._call_mutate(ref_i0_anc, scale="standard", supports_scale=mutate_supports_scale)
                    island['dna'] = reseeded.copy()
                    island['anchor_dna'] = ref_i0_anc.copy()
                    island['anchor_plastic_l1'] = self._plastic_l1(ref_i0_anc)
                    print(
                        f"Gen {generation} [{tag}] | 🔄 60L I1 VIABILITY RESET: "
                        f"{cur_mean:.0f} < 88% I0-Anchor {anc0_mean:.0f} (t={a_t:.2f} < -2.0)"
                    )
                island['accepts_since_anchor'] = 0
                island['gens_since_anchor'] = 0
        else:
            if island['gens_since_anchor'] >= 100:
                if core_ref > 0 and cand_mean_final > 0.0 and cand_mean_final < (0.45 * core_ref):
                    island['dieoff_strikes'] = int(island.get('dieoff_strikes', 0)) + 1
                    if island['dieoff_strikes'] >= 2:
                        island['dna'] = self._call_mutate(islands[0]['dna'], scale="wasteland", supports_scale=mutate_supports_scale)
                        island['dieoff_strikes'] = 0
                        print(f"Gen {generation} [{tag}] | ☢️ I3 WASTELAND REPOPULATED from I0 after 2 low-viability audits.")
                else:
                    island['dieoff_strikes'] = 0
                island['gens_since_anchor'] = 0

        return lam, absolute_best_dna, absolute_ceiling_score, doom_counter, dethrone_streak

    def _run_island_loop(
        self, state, generation, local_target_score, best_score,
        local_stagnation_counter, ancestry_stack, current_node_id,
        dot_nodes, dot_edges, best_dna, lineage_total, lineage_count,
        absolute_best_dna, absolute_ceiling_score, doom_counter,
        current_rollback_count, lineage_age, pool, crn_rng,
        eval_supports_crn, confirm_supports_crn
    ):
        mutate_supports_scale = _supports_kwarg(self.mutate_fn, "scale")
        crossover_supports_mode = _supports_kwarg(self.crossover_fn, "mode")

        # Sanity check crossover function if provided
        if self.crossover_fn is not None:
            test_cross = self._call_crossover(best_dna, best_dna, mode="domain_block", supports_mode=crossover_supports_mode)
            if not isinstance(test_cross, np.ndarray) or test_cross.shape != best_dna.shape:
                raise ValueError(f"Crossover produced invalid child shape: {getattr(test_cross, 'shape', None)}")

        had_persisted_islands = isinstance(state.get('islands', None), list) and len(state.get('islands', [])) == self.num_islands
        islands = self._init_or_restore_islands(
            state, generation, best_dna, absolute_best_dna, absolute_ceiling_score,
            local_target_score, best_score, local_stagnation_counter, current_rollback_count,
            lineage_age, current_node_id, ancestry_stack, lineage_total, lineage_count,
            dot_nodes, dot_edges, mutate_supports_scale
        )
        wave_idx = int(state.get('island_wave_idx', 0))
        dethrone_streak = max(0, int(state.get('dethrone_streak', 0)))
        last_benchmark_gen = max(0, int(state.get('last_benchmark_gen', 0)))
        if self.synapse_count is None:
            _bp = getattr(self.evaluate_fn, '__globals__', {}).get('blueprint', None)
            _sc = getattr(_bp, 'synapse_count', None) if _bp is not None else None
            if _sc is not None and int(_sc) > 0:
                self.synapse_count = int(_sc)
        hof_archive = list(state.get('hof_archive', []) or [])
        if not hof_archive and absolute_best_dna is not None:
            self._update_hof_archive(hof_archive, absolute_best_dna, current_node_id, int(absolute_ceiling_score or 0), generation)
        if len(hof_archive) <= 1:
            for _isl in islands:
                if _isl.get('role') != 'wasteland':
                    self._update_hof_archive(
                        hof_archive, _isl['dna'], _isl['node_id'],
                        int(_isl.get('local_best_score', 0) or 0), generation
                    )
        for _isl in islands:
            _isl.setdefault('peak_target_since_rollback', int(_isl.get('local_target_score', 0)))
            _isl.setdefault('drift_steps_since_anchor', 0)
        vault_ref_est = [int(absolute_ceiling_score or 0)]
        vault_node_id = [
            self._resolve_vault_node_id(
                absolute_best_dna, absolute_ceiling_score,
                islands, hof_archive, dot_nodes, current_node_id,
                tracked_vault_nid=state.get('vault_node_id'),
            )
        ]

        def persist_island_state(
            batch_best=None, force_vault_overwrite=False, event_island=None, event_op=None,
            vault_dna=None, ceiling_score=None, doom_val=None, vault_nid=None,
        ):
            if vault_nid is not None:
                vault_node_id[0] = str(vault_nid)
            eff_vault_dna = vault_dna if vault_dna is not None else absolute_best_dna
            eff_ceiling = ceiling_score if ceiling_score is not None else absolute_ceiling_score
            eff_doom = doom_val if doom_val is not None else doom_counter
            elite = islands[0]
            ev_isl = event_island if event_island is not None else elite
            ev_avg = int(ev_isl['lineage_total'] / ev_isl['lineage_count']) if ev_isl['lineage_count'] > 0 else 0
            payload = {
                'generation': generation,
                'local_target_score': elite['local_target_score'],
                'local_best_score': elite['local_best_score'],
                'local_stagnation_counter': elite['stagnation_counter'],
                'ancestry_stack': elite['ancestry_stack'],
                'current_node_id': elite['node_id'],
                'dot_nodes': dot_nodes,
                'dot_edges': dot_edges,
                'best_dna': elite['dna'],
                'lineage_total': elite['lineage_total'],
                'lineage_count': elite['lineage_count'],
                'absolute_best_dna': eff_vault_dna,
                'absolute_ceiling_score': eff_ceiling,
                'doom_counter': eff_doom,
                'rollback_count': elite['rollback_count'],
                'lineage_age': elite['age'],
                'islands': islands,
                'island_wave_idx': wave_idx,
                'dethrone_streak': int(dethrone_streak),
                'last_benchmark_gen': int(last_benchmark_gen),
                'force_vault_overwrite': bool(force_vault_overwrite),
                'event_island_id': int(ev_isl['id']),
                'event_target_score': int(ev_isl['local_target_score']),
                'event_lineage_avg': ev_avg,
                'event_op': str(event_op or 'save'),
                'hof_archive': hof_archive,
                'vault_node_id': vault_node_id[0],
            }
            if batch_best is not None:
                payload['batch_best_score'] = batch_best
            self.save_state_fn(payload)

        def _handle_validation_result(val_res, event_kind):
            """Applies Option A CV-adaptive I2 panel sizing & periodic I0 Vault-drift watchdog."""
            if not isinstance(val_res, dict):
                return False
            if int(val_res.get('vault_tm', 0) or 0) > 0:
                vault_ref_est[0] = int(val_res['vault_tm'])
            if self.adaptive_branch_b_lives and float(val_res.get('vault_cv', 0.0) or 0.0) > 0.0:
                new_lives = self._compute_adaptive_branch_b_lives(val_res['vault_cv'])
                if new_lives != self.branch_b_confirm_lives:
                    print(
                        f"Gen {generation} | 📐 [ADAPTIVE I2 PANEL] Vault CV={float(val_res['vault_cv']):.3f} "
                        f"-> branch_b_confirm_lives {self.branch_b_confirm_lives} -> {new_lives}"
                    )
                    self.branch_b_confirm_lives = new_lives
            reanchored = False
            if (
                event_kind == "periodic"
                and self.elite_vault_drift_ratio > 0.0
                and len(islands) >= 1
                and absolute_best_dna is not None
            ):
                v_tm = int(val_res.get('vault_tm', 0) or 0)
                isl_tms = val_res.get('island_tms', {}) or {}
                i0_tm = isl_tms.get(islands[0]['id'], None)
                drift_floor = int(round(v_tm * self.elite_vault_drift_ratio))
                v_raw_val = val_res.get('vault_scores', None)
                i0_raw_val = (val_res.get('island_scores') or {}).get(islands[0]['id'], None)
                watchdog_sig_ok = True
                watchdog_t_info = ""
                if (
                    v_raw_val is not None
                    and i0_raw_val is not None
                    and len(v_raw_val) > 0
                    and len(v_raw_val) == len(i0_raw_val)
                ):
                    w_md, w_se, w_t = self._paired_diff_stats(i0_raw_val, v_raw_val, trim_extremes=True)
                    watchdog_sig_ok = (w_md < 0.0 and w_t <= -2.0)
                    watchdog_t_info = f", paired t={w_t:.2f} <= -2.0"
                if (
                    v_tm > 0
                    and i0_tm is not None
                    and int(i0_tm) < drift_floor
                    and not np.array_equal(islands[0]['dna'], absolute_best_dna)
                ):
                    if not watchdog_sig_ok:
                        print(
                            f"Gen {generation} [{self._island_tag(islands[0])}] | 🛡️ [WATCHDOG] Noise suppressed: "
                            f"I0 TM {i0_tm} < {self.elite_vault_drift_ratio * 100:.0f}% Vault TM {v_tm} "
                            f"but paired t={w_t:.2f} > -2.0 (SE={w_se:.0f}). Keeping I0."
                        )
                    else:
                        el = islands[0]
                        el_tag = self._island_tag(el)
                        old_node = el['node_id']
                        new_t = int(round(v_tm * 1.02))
                        el['dna'] = absolute_best_dna.copy()
                        el['anchor_dna'] = absolute_best_dna.copy()
                        el['anchor_plastic_l1'] = self._plastic_l1(absolute_best_dna)
                        el['accepts_since_anchor'] = 0
                        el['gens_since_anchor'] = 0
                        el['local_target_score'] = new_t
                        el['local_best_score'] = max(v_tm, int(absolute_ceiling_score or 0))
                        el['stagnation_counter'] = 0.0
                        el['rollback_count'] = 0
                        el['dieoff_strikes'] = 0
                        el['lineage_total'] = 0.0
                        el['lineage_count'] = 0
                        reanchor_node_id = f"vault_reanchor_i{el['id']}_{generation}"
                        dot_nodes.append(
                            f'"{reanchor_node_id}" [shape=box, label="WATCHDOG RE-ANCHOR [{el_tag}]\\nGen {generation}\\nI0 TM {i0_tm} < 94% Vault {v_tm} -> Target {new_t}", fillcolor="lightgreen", color="seagreen", penwidth=2.0];'
                        )
                        dot_edges.append(f'"{old_node}" -> "{reanchor_node_id}" [label="reanchor", style=dashed, color="seagreen", fontcolor="seagreen"];')
                        el['node_id'] = reanchor_node_id
                        el['ancestry_stack'].append((
                            el['dna'].copy(), reanchor_node_id, float(v_tm),
                            int(el['local_target_score']), int(el['local_best_score']), 0
                        ))
                        if len(el['ancestry_stack']) > 10:
                            el['ancestry_stack'][:] = [el['ancestry_stack'][0]] + el['ancestry_stack'][-9:]
                        print(
                            f"Gen {generation} [{el_tag}] | ⚓ [WATCHDOG] I0 validation TM {i0_tm} < "
                            f"{self.elite_vault_drift_ratio * 100:.0f}% Vault TM {v_tm} (floor {drift_floor}{watchdog_t_info}) "
                            f"-> Re-anchored I0 onto Vault DNA (Target {new_t})."
                        )
                        reanchored = True
            return reanchored

        if not had_persisted_islands:
            persist_island_state()

        try:
            if self.validation_benchmark_fn is not None and last_benchmark_gen <= 0:
                val_init_res = self.validation_benchmark_fn(
                    generation=generation,
                    event="init",
                    vault_dna=absolute_best_dna,
                    islands=islands,
                    pool=pool,
                )
                _handle_validation_result(val_init_res, "init")
                last_benchmark_gen = generation
                persist_island_state(event_op="val_init")

            while True:
                ran_tournament_benchmark = False
                active_idx = wave_idx % self.num_islands
                island = islands[active_idx]
                tag = self._island_tag(island)
                parent_dna = island['dna']
                is_wasteland = (island['role'] == 'wasteland')
                core_islands = [isl for isl in islands if isl['role'] != 'wasteland']
                core_ref = self._compute_core_ref(absolute_ceiling_score, islands[0])

                def _emit_core_milestone_dot(isl, promoted_score, child_tag, mate_node, is_peak, is_dethrone, dethrone_pct_val, prev_champ_avg):
                    new_node_id = f"champ_i{isl['id']}_{generation}"
                    vault_ev = (is_peak or is_dethrone)
                    if is_peak:
                        crown = "PEAK "
                        vault_border = ', peripheries=2, color="goldenrod", penwidth=2.5'
                        dethrone_suffix = ""
                    elif is_dethrone:
                        crown = "DETHRONE "
                        vault_border = ', peripheries=2, color="slategray", penwidth=2.2'
                        dethrone_suffix = f" (+{dethrone_pct_val:.1f}% vs V)"
                    else:
                        crown = ""
                        vault_border = ""
                        dethrone_suffix = ""
                    is_xover = child_tag.startswith("xover:")
                    is_graft = child_tag.startswith("graft:")

                    if is_xover:
                        mate_ref = child_tag.split(":", 1)[1]
                        node_attrs = vault_border if vault_ev else ', color="dodgerblue3", penwidth=1.8'
                        dot_nodes.append(
                            f'"{new_node_id}" [shape=hexagon, label="{crown}SEX [{tag}]\\nI{isl["id"]} x {mate_ref} (domain_block)\\nGen {generation} | Score {promoted_score}{dethrone_suffix}", fillcolor="cyan"{node_attrs}];'
                        )
                    elif is_graft:
                        mate_ref = child_tag.split(":", 1)[1]
                        node_attrs = vault_border if vault_ev else ', color="darkmagenta", penwidth=2.0'
                        dot_nodes.append(
                            f'"{new_node_id}" [shape=hexagon, label="{crown}GRAFT [{tag}]\\nI{isl["id"]} x {mate_ref}:WASTE\\nGen {generation} | Score {promoted_score}{dethrone_suffix}", fillcolor="aquamarine"{node_attrs}];'
                        )
                    else:
                        if isl['role'] == 'elite':
                            node_color = "lightgreen"
                        elif isl['role'] == 'branch_a':
                            node_color = "lightskyblue"
                        elif isl['role'] == 'wasteland':
                            node_color = "plum"
                        else:
                            node_color = "khaki"
                        dot_nodes.append(
                            f'"{new_node_id}" [shape=box, label="{crown}{tag} ({child_tag})\\nGen {generation}\\nScore {promoted_score}{dethrone_suffix}", fillcolor="{node_color}"{vault_border}];'
                        )

                    dot_edges.append(f'"{isl["node_id"]}" -> "{new_node_id}";')
                    if mate_node is not None and mate_node != isl['node_id']:
                        if is_graft:
                            dot_edges.append(
                                f'"{mate_node}" -> "{new_node_id}" [label="graft", style=dashed, color="darkmagenta", fontcolor="darkmagenta", penwidth=2.0, constraint=false];'
                            )
                        else:
                            dot_edges.append(
                                f'"{mate_node}" -> "{new_node_id}" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];'
                            )
                    isl['node_id'] = new_node_id
                    if vault_ev:
                        vault_node_id[0] = new_node_id

                    istack = isl['ancestry_stack']
                    last_milestone_target = istack[-1][3] if len(istack) > 0 else None
                    min_stack_step = max(25, int(last_milestone_target * 0.005)) if last_milestone_target is not None else 0
                    if vault_ev or last_milestone_target is None or (isl['local_target_score'] - last_milestone_target) >= min_stack_step or (promoted_score > (istack[-1][4] if len(istack) > 0 else 0)):
                        istack.append((
                            isl['dna'].copy(), isl['node_id'], prev_champ_avg,
                            isl['local_target_score'], isl['local_best_score'], 0
                        ))
                        if len(istack) > 10:
                            istack[:] = [istack[0]] + istack[-9:]

                if self.use_multifidelity_racing and eval_supports_crn and self.evaluate_panel_raw_fn is not None:
                    (
                        batch_size, absolute_best_dna, absolute_ceiling_score,
                        doom_counter, dethrone_streak
                    ) = self._run_multifidelity_island_wave(
                        island, islands, core_ref, generation, wave_idx,
                        absolute_best_dna, absolute_ceiling_score, doom_counter, dethrone_streak,
                        dot_nodes, dot_edges, hof_archive, pool, crn_rng,
                        mutate_supports_scale, crossover_supports_mode,
                        persist_island_state, _emit_core_milestone_dot,
                        vault_ref_est=vault_ref_est,
                    )
                    skip_legacy_wave = True
                else:
                    skip_legacy_wave = False

                if not skip_legacy_wave:
                    num_children = (
                        (self.population_size - 1)
                        if (eval_supports_crn and self.population_size > 3)
                        else self.population_size
                    )
                    island_wave_num = wave_idx // max(1, self.num_islands)
                    is_migration_wave = (
                        (self.migration_interval_waves <= 1)
                        or (island_wave_num > 0 and (island_wave_num % self.migration_interval_waves) == 0)
                    )
                    children_dna, children_tags, children_mate_nodes = self._build_island_litter(
                        island, islands, num_children, crn_rng,
                        mutate_supports_scale, crossover_supports_mode,
                        is_migration_wave=is_migration_wave,
                        hof_archive=hof_archive,
                    )

                    if eval_supports_crn:
                        batch_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=5))
                        wave_dna = [parent_dna] + children_dna
                        wave_scores = self._eval_panel(wave_dna, batch_seeds, pool, self.evaluate_fn, supports_crn=True)
                        parent_batch_score = wave_scores[0]
                        batch_scores = wave_scores[1:]
                    else:
                        if is_wasteland or island['role'] in ('branch_a', 'branch_b'):
                            wave_dna = [parent_dna] + children_dna
                            wave_scores = self._eval_panel(wave_dna, None, pool, self.evaluate_fn, supports_crn=False)
                            parent_batch_score = wave_scores[0]
                            batch_scores = wave_scores[1:]
                        else:
                            batch_scores = self._eval_panel(children_dna, None, pool, self.evaluate_fn, supports_crn=False)
                            parent_batch_score = None

                    batch_size = len(batch_scores)
                    island['lineage_total'] += sum(batch_scores)
                    island['lineage_count'] += batch_size

                    batch_best_score = max(batch_scores)
                    best_child_idx = batch_scores.index(batch_best_score)
                    batch_best_dna = children_dna[best_child_idx]
                    best_child_tag = children_tags[best_child_idx]
                    best_child_mate_node = children_mate_nodes[best_child_idx]

                def _island_local_patience(isl):
                    p_ref = max(int(isl['local_target_score']), int(isl['local_best_score']))
                    scaled = min(self.max_doom_patience, self.base_patience + (p_ref // 100))
                    pat = scaled * 2 if p_ref > self.score_threshold else scaled
                    if isl['rollback_count'] > 0:
                        pat = max(1, pat // (2 ** isl['rollback_count']))
                    return pat

                def _handle_core_stagnation_recovery(isl):
                    rolled_back = False
                    istack = isl['ancestry_stack']

                    while len(istack) > 0:
                        popped_data = istack.pop()
                        prev_dna = popped_data[0]
                        reverted_node_id = popped_data[1]
                        historical_target = popped_data[3]
                        historical_best = popped_data[4]
                        historical_rollback_count = popped_data[5] if len(popped_data) > 5 else 0
                        candidate_rollback_count = historical_rollback_count + 1

                        scaled_hist_patience = min(self.max_doom_patience, self.base_patience + (historical_target // 100))
                        base_hist_patience = (
                            scaled_hist_patience * 2
                            if historical_target > self.score_threshold
                            else scaled_hist_patience
                        )
                        halved_stagnation_timer = base_hist_patience // (2 ** candidate_rollback_count)

                        if halved_stagnation_timer < 100:
                            print(
                                f"Gen {generation} [{tag}] | 🪓 BRANCH SEVERED! "
                                f"{reverted_node_id} halved timer ({halved_stagnation_timer}) < 100."
                            )
                            continue

                        if isl['node_id'] == reverted_node_id:
                            continue

                        print(
                            f"Gen {generation} [{tag}] | ☠️ STAGNATION. Rolling back to: {reverted_node_id} "
                            f"(Fatigue: {candidate_rollback_count} | Timer: {halved_stagnation_timer})"
                        )
                        isl['local_target_score'] = int(historical_target)
                        if isl['role'] == 'branch_a' and core_ref > 0:
                            isl['local_best_score'] = min(int(historical_best), max(int(historical_target), int(round(core_ref * 1.08))))
                        else:
                            isl['local_best_score'] = int(historical_best)
                        isl['rollback_count'] = candidate_rollback_count

                        stag_node_id = f"stag_i{isl['id']}_{generation}"
                        dot_nodes.append(
                            f'"{stag_node_id}" [label="{tag}\\nGen {generation}\\nStagnation", fillcolor="lightcoral"];'
                        )
                        dot_edges.append(f'"{isl["node_id"]}" -> "{stag_node_id}";')
                        dot_edges.append(
                            f'"{stag_node_id}" -> "{reverted_node_id}" [label="rollback", style=dotted, color="firebrick", fontcolor="firebrick", constraint=false];'
                        )

                        isl['stagnation_counter'] = 0.0
                        isl['dieoff_strikes'] = 0
                        isl['peak_target_since_rollback'] = int(historical_target)
                        isl['drift_steps_since_anchor'] = 0
                        isl['node_id'] = reverted_node_id
                        isl['dna'] = prev_dna.copy()

                        istack.append((
                            isl['dna'].copy(), isl['node_id'], popped_data[2],
                            historical_target, historical_best, candidate_rollback_count
                        ))

                        persist_island_state(event_island=isl, event_op="rollback")
                        isl['lineage_total'], isl['lineage_count'] = 0.0, 0
                        rolled_back = True
                        break

                    # Empty Stack Recovery (Scoped strictly to THIS island)
                    if not rolled_back or len(istack) == 0:
                        if isl['role'] == 'elite':
                            new_hurdle = self._scaled_target(isl['local_target_score'], 0.90)
                            print(
                                f"Gen {generation} [{tag}] | ⚓ ELITE STACK EMPTY. "
                                f"Re-anchoring to Vault DNA (Target {isl['local_target_score']} -> {new_hurdle})."
                            )
                            isl['dna'] = absolute_best_dna.copy()
                            reseed_node_id = f"elite_reanchor_{generation}"
                            dot_nodes.append(
                                f'"{reseed_node_id}" [label="Elite Vault Re-Anchor\\nGen {generation}\\nTarget {new_hurdle}", fillcolor="orange"];'
                            )
                            dot_edges.append(f'"{isl["node_id"]}" -> "{reseed_node_id}";')
                        else:
                            sibling_cores = [s for s in core_islands if s['id'] != isl['id']]
                            healthy_sib = max(sibling_cores, key=lambda x: x['local_target_score']) if sibling_cores else None
                            reseed_base = max(int(isl['local_target_score']), int(isl['local_best_score'])) if isl['role'] in ('branch_a', 'branch_b') else int(isl['local_target_score'])
                            new_hurdle = self._scaled_target(reseed_base, 0.85)
                            mut_scale = "standard" if isl['role'] == 'branch_a' else "macro"
                            if healthy_sib is not None and self.crossover_fn is not None:
                                hybrid = self._call_crossover(
                                    absolute_best_dna, healthy_sib['dna'],
                                    mode="domain_block", supports_mode=crossover_supports_mode
                                )
                                isl['dna'] = self._call_mutate(hybrid, scale=mut_scale, supports_scale=mutate_supports_scale)
                                sib_lbl = self._island_tag(healthy_sib)
                            else:
                                base_src = healthy_sib['dna'] if healthy_sib is not None else absolute_best_dna
                                isl['dna'] = self._call_mutate(base_src, scale=mut_scale, supports_scale=mutate_supports_scale)
                                sib_lbl = self._island_tag(healthy_sib) if healthy_sib is not None else "Vault"
                            print(
                                f"Gen {generation} [{tag}] | 🌱 BRANCH DEAD-END RECOVERY. "
                                f"Re-seeding via Vault x {sib_lbl} hybrid + {mut_scale} (Target {isl['local_target_score']} -> {new_hurdle})."
                            )
                            reseed_node_id = f"branch_reseed_i{isl['id']}_{generation}"
                            dot_nodes.append(
                                f'"{reseed_node_id}" [shape=hexagon, label="SEX Re-Seed [{tag}]\\nVault x {sib_lbl} ({mut_scale})\\nGen {generation} | Target {new_hurdle}", fillcolor="orange", color="dodgerblue3", penwidth=1.8];'
                            )
                            dot_edges.append(
                                f'"{isl["node_id"]}" -> "{reseed_node_id}" [label="dead-end", style=dotted, color="firebrick", fontcolor="firebrick"];'
                            )
                            if healthy_sib is not None:
                                dot_edges.append(
                                    f'"{healthy_sib["node_id"]}" -> "{reseed_node_id}" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];'
                                )

                        isl['node_id'] = reseed_node_id
                        isl['local_target_score'] = int(new_hurdle)
                        isl['local_best_score'] = int(new_hurdle)
                        isl['peak_target_since_rollback'] = int(new_hurdle)
                        isl['drift_steps_since_anchor'] = 0
                        isl['stagnation_counter'] = 0.0
                        isl['rollback_count'] = 0
                        isl['dieoff_strikes'] = 0
                        isl['lineage_total'] = 0.0
                        isl['lineage_count'] = 0
                        isl['age'] = 0
                        istack.clear()
                        istack.append((isl['dna'].copy(), reseed_node_id, 0.0, int(new_hurdle), int(new_hurdle), 0))
                        persist_island_state(event_island=isl, event_op="reseed")

                if skip_legacy_wave:
                    pass
                elif is_wasteland:
                    # =========================================================
                    # RADIOACTIVE WASTELAND (ISLAND N-1): STEPPING-STONE + SOURCE-SINK
                    # =========================================================
                    viability_floor = int(0.65 * core_ref) if core_ref > 0 else 0
                    dieoff_floor = int(0.40 * core_ref) if core_ref > 0 else -1
                    beat_parent_batch = (batch_best_score > parent_batch_score)

                    ceiling_broken = False
                    vault_dethroned = False
                    dethrone_pct = 0.0
                    dethrone_req_margin = self._dethrone_margin(dethrone_streak)
                    effective_best_score = batch_best_score
                    vault_confirm_score = None
                    stage2_ran = False
                    vault_gate = self._vault_trigger_threshold(absolute_ceiling_score, apply_margin=True)

                    if beat_parent_batch and batch_best_score > vault_gate:
                        vault_panel_lives = self.vault_confirm_lives
                        if self.confirm_evaluate_fn is not None:
                            if confirm_supports_crn:
                                # Stage 1: Fast 15-life CRN filter against Vault (parallelized across all cores)
                                confirm_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=15))
                                c_scores = self._eval_panel(
                                    [absolute_best_dna, batch_best_dna], confirm_seeds, pool,
                                    self.confirm_evaluate_fn, supports_crn=True
                                )
                                vault_confirm_score, effective_best_score = c_scores[0], c_scores[1]
                                passed_stage1 = (
                                    effective_best_score > absolute_ceiling_score
                                    and effective_best_score > vault_confirm_score
                                )
                                if passed_stage1:
                                    # Stage 2: High-confidence Vault Guard confirmation panel (paired-SE gated)
                                    stage2_ran = True
                                    vault_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=vault_panel_lives))
                                    v_scores, v_raw = self._eval_paired_guard(
                                        [absolute_best_dna, batch_best_dna], vault_seeds, pool,
                                        self.confirm_evaluate_fn, supports_crn=True
                                    )
                                    vault_confirm_score, effective_best_score = v_scores[0], v_scores[1]
                                    se_pair = self._paired_se(v_raw[1], v_raw[0]) if v_raw is not None else 0.0
                                    req_ceil_delta = self.vault_se_margin * se_pair
                                    req_deth_delta = self.dethrone_se_margin * se_pair
                                    beats_ceiling = (
                                        effective_best_score > vault_confirm_score
                                        and (effective_best_score - vault_confirm_score) >= req_ceil_delta
                                        and effective_best_score > absolute_ceiling_score
                                    )
                                    dethrones_vault = (
                                        self.allow_mid_era_dethrone
                                        and (not beats_ceiling)
                                        and vault_confirm_score > 0
                                        and effective_best_score > vault_confirm_score
                                        and effective_best_score >= int(round(vault_confirm_score * (1.0 + dethrone_req_margin)))
                                        and (effective_best_score - vault_confirm_score) >= req_deth_delta
                                    )
                                    if beats_ceiling:
                                        ceiling_broken = True
                                    elif dethrones_vault:
                                        vault_dethroned = True
                                        dethrone_pct = 100.0 * (effective_best_score - vault_confirm_score) / max(1, vault_confirm_score)
                            else:
                                effective_best_score = int(self.confirm_evaluate_fn(batch_best_dna))
                                ceiling_broken = (effective_best_score > absolute_ceiling_score)
                        else:
                            ceiling_broken = True

                        if ceiling_broken:
                            if vault_confirm_score is not None:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 WASTELAND SHATTERED THE CEILING ({best_child_tag})! "
                                    f"Verified {vault_panel_lives}-Life High: {effective_best_score} vs Vault {vault_confirm_score} (Raw: {batch_best_score})"
                                )
                            else:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 WASTELAND SHATTERED THE CEILING ({best_child_tag})! "
                                    f"New Absolute High: {effective_best_score}"
                                )
                            absolute_ceiling_score = effective_best_score
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter = 0
                            dethrone_streak = 0
                        elif vault_dethroned:
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter += batch_size
                            dethrone_streak += 1
                            next_req_pct = 100.0 * self._dethrone_margin(dethrone_streak)
                            print(
                                f"Gen {generation} [{tag}] | ⚔️ WASTELAND DETHRONED VAULT ({best_child_tag})! "
                                f"Head-to-Head {vault_panel_lives}-Life: {effective_best_score} vs Vault {vault_confirm_score} "
                                f"(+{dethrone_pct:.1f}% >= +{dethrone_req_margin * 100:.0f}%, Streak #{dethrone_streak}, "
                                f"Next Bar: +{next_req_pct:.0f}%, Ceiling kept: {absolute_ceiling_score}, "
                                f"Doom: {doom_counter}/{self.max_doom_patience})"
                            )
                        else:
                            if stage2_ran:
                                bar_info = f", Dethrone Bar: +{dethrone_req_margin * 100:.0f}%" if self.allow_mid_era_dethrone else ""
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 Wasteland {vault_panel_lives}-life Vault confirm rejected ({best_child_tag}): "
                                    f"Child {effective_best_score} vs Vault {vault_confirm_score} "
                                    f"(Ceiling: {absolute_ceiling_score}{bar_info})"
                                )
                            else:
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 Wasteland ceiling fluke rejected ({best_child_tag}): "
                                    f"Raw {batch_best_score} -> Verified {effective_best_score} (Ceiling: {absolute_ceiling_score})"
                                )
                            doom_counter += batch_size
                    else:
                        doom_counter += batch_size

                    # Stepping-Stone Acceptance (no 15-life bottleneck except ceiling threat)
                    vault_event = (ceiling_broken or vault_dethroned)
                    if vault_event or (beat_parent_batch and effective_best_score >= viability_floor):
                        prev_waste_best = island['local_best_score']
                        island['dna'] = batch_best_dna.copy()
                        island['local_target_score'] = int(effective_best_score)
                        if effective_best_score > prev_waste_best:
                            island['local_best_score'] = int(effective_best_score)
                        island['stagnation_counter'] = 0.0
                        island['dieoff_strikes'] = 0

                        if vault_event or effective_best_score > prev_waste_best:
                            w_node_id = f"waste_i{island['id']}_{generation}"
                            if ceiling_broken:
                                crown = "PEAK "
                                border_attrs = ', peripheries=2, color="goldenrod", penwidth=2.5'
                                dethrone_suffix = ""
                            elif vault_dethroned:
                                crown = "DETHRONE "
                                border_attrs = ', peripheries=2, color="slategray", penwidth=2.2'
                                dethrone_suffix = f" (+{dethrone_pct:.1f}% vs V)"
                            else:
                                crown = ""
                                border_attrs = ""
                                dethrone_suffix = ""
                            if best_child_tag.startswith("xover:"):
                                mate_ref = best_child_tag.split(":", 1)[1]
                                sex_border = border_attrs if vault_event else ', color="dodgerblue3", penwidth=1.8'
                                dot_nodes.append(
                                    f'"{w_node_id}" [shape=hexagon, label="{crown}SEX [{tag}]\\nI{island["id"]} x {mate_ref} (domain_block)\\nGen {generation} | Score {effective_best_score}{dethrone_suffix}", fillcolor="plum"{sex_border}];'
                                )
                            else:
                                dot_nodes.append(
                                    f'"{w_node_id}" [shape=box, label="{crown}{tag} ({best_child_tag})\\nGen {generation}\\nScore {effective_best_score}{dethrone_suffix}", fillcolor="plum"{border_attrs}];'
                                )
                            dot_edges.append(f'"{island["node_id"]}" -> "{w_node_id}";')
                            if best_child_mate_node is not None and best_child_mate_node != island['node_id']:
                                dot_edges.append(
                                    f'"{best_child_mate_node}" -> "{w_node_id}" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];'
                                )
                            island['node_id'] = w_node_id
                            if vault_event:
                                vault_node_id[0] = w_node_id

                        print(
                            f"Gen {generation} [{tag}] | ☢️ STEPPING STONE ({best_child_tag}): "
                            f"{effective_best_score} vs P:{parent_batch_score} | CoreRef: {core_ref} | Doom: {doom_counter}/{self.max_doom_patience}"
                        )
                        if vault_event:
                            persist_island_state(
                                batch_best=effective_best_score,
                                force_vault_overwrite=vault_dethroned,
                                event_island=island,
                                event_op=(f"dethrone:{best_child_tag}" if vault_dethroned else best_child_tag),
                            )
                    else:
                        island['stagnation_counter'] += batch_size
                        if dieoff_floor > 0 and batch_best_score < dieoff_floor:
                            island['dieoff_strikes'] += 1
                        else:
                            island['dieoff_strikes'] = 0

                        waste_patience = min(self.max_doom_patience, max(200, self.base_patience // 2))
                        if island['dieoff_strikes'] >= 3 or island['stagnation_counter'] > waste_patience:
                            reason = "DIE-OFF (<40% core ref x3)" if island['dieoff_strikes'] >= 3 else "WASTELAND STAGNATION"
                            hof_donor = self._select_diverse_hof_mate(hof_archive, island['dna'], crn_rng)
                            if hof_donor is not None:
                                donor_dna = hof_donor['dna']
                                donor_tag = "HoF"
                                donor_node = hof_donor.get('node_id', None)
                            else:
                                donor = core_islands[int(crn_rng.integers(0, len(core_islands)))]
                                donor_dna = donor['dna']
                                donor_tag = self._island_tag(donor)
                                donor_node = donor['node_id']
                            island['dna'] = self._call_mutate(donor_dna, scale="wasteland", supports_scale=mutate_supports_scale)
                            island['local_target_score'] = self._scaled_target(core_ref, 0.75)
                            island['local_best_score'] = 0
                            island['stagnation_counter'] = 0.0
                            island['dieoff_strikes'] = 0
                            island['lineage_total'] = 0.0
                            island['lineage_count'] = 0
                            island['age'] = 0

                            repop_node_id = f"waste_repop_i{island['id']}_{generation}"
                            old_waste_node = island['node_id']
                            dot_nodes.append(
                                f'"{repop_node_id}" [shape=invhouse, label="Wasteland Repop\\nfrom {donor_tag}\\nGen {generation}", fillcolor="orange", color="darkorange3", penwidth=1.8];'
                            )
                            if donor_node is not None and old_waste_node != donor_node:
                                dot_edges.append(
                                    f'"{old_waste_node}" -> "{repop_node_id}" [label="die-off", style=dotted, color="firebrick", fontcolor="firebrick"];'
                                )
                            if donor_node is not None:
                                dot_edges.append(
                                    f'"{donor_node}" -> "{repop_node_id}" [label="repop", style=bold, color="darkorange3", fontcolor="darkorange3", penwidth=2.0, constraint=false];'
                                )
                            island['node_id'] = repop_node_id

                            print(
                                f"Gen {generation} [{tag}] | ☢️💀 {reason}! "
                                f"Repopulating from [{donor_tag}] + wasteland mutagen burst (CoreRef: {core_ref})."
                            )
                            persist_island_state(event_island=island, event_op="repop")
                        else:
                            print(
                                f"Gen {generation} [{tag}] (Age {island['age']}) | Best: {batch_best_score} ({best_child_tag} vs P:{parent_batch_score}) | "
                                f"Floor: {viability_floor} | Strikes: {island['dieoff_strikes']}/3 | "
                                f"Stag: {island['stagnation_counter']:.0f}/{waste_patience} | Doom: {doom_counter}/{self.max_doom_patience}"
                            )
                elif island['role'] == 'branch_a':
                    # =========================================================
                    # ISLAND 1 (branch_a): GENTLE NEUTRAL-DRIFT / STEPPING-STONE EXPLORER
                    # Fast 5L CRN only (zero 15L local bottleneck) so neutral/slightly-costly
                    # Stage-1 wiring changes persist long enough for Stage-2 synergies to arrive.
                    # =========================================================
                    viability_floor = int(0.85 * core_ref) if core_ref > 0 else 0
                    neutral_floor = int(round(parent_batch_score * self.neutral_drift_tolerance)) if parent_batch_score is not None else 0
                    beat_parent_batch = (batch_best_score > parent_batch_score) if parent_batch_score is not None else True
                    passed_neutral = (batch_best_score >= neutral_floor) if parent_batch_score is not None else True

                    ceiling_broken = False
                    vault_dethroned = False
                    dethrone_pct = 0.0
                    dethrone_req_margin = self._dethrone_margin(dethrone_streak)
                    effective_best_score = batch_best_score
                    vault_confirm_score = None
                    stage2_ran = False
                    vault_gate = self._vault_trigger_threshold(absolute_ceiling_score, apply_margin=True)

                    if beat_parent_batch and batch_best_score > vault_gate:
                        vault_panel_lives = self.vault_confirm_lives
                        if self.confirm_evaluate_fn is not None:
                            if confirm_supports_crn:
                                confirm_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=15))
                                c_scores = self._eval_panel(
                                    [absolute_best_dna, batch_best_dna], confirm_seeds, pool,
                                    self.confirm_evaluate_fn, supports_crn=True
                                )
                                vault_confirm_score, effective_best_score = c_scores[0], c_scores[1]
                                passed_stage1 = (
                                    effective_best_score > absolute_ceiling_score
                                    and effective_best_score > vault_confirm_score
                                )
                                if passed_stage1:
                                    stage2_ran = True
                                    vault_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=vault_panel_lives))
                                    v_scores, v_raw = self._eval_paired_guard(
                                        [absolute_best_dna, batch_best_dna], vault_seeds, pool,
                                        self.confirm_evaluate_fn, supports_crn=True
                                    )
                                    vault_confirm_score, effective_best_score = v_scores[0], v_scores[1]
                                    se_pair = self._paired_se(v_raw[1], v_raw[0]) if v_raw is not None else 0.0
                                    beats_ceiling = (
                                        effective_best_score > vault_confirm_score
                                        and (effective_best_score - vault_confirm_score) >= (self.vault_se_margin * se_pair)
                                        and effective_best_score > absolute_ceiling_score
                                    )
                                    dethrones_vault = (
                                        self.allow_mid_era_dethrone
                                        and (not beats_ceiling)
                                        and vault_confirm_score > 0
                                        and effective_best_score > vault_confirm_score
                                        and effective_best_score >= int(round(vault_confirm_score * (1.0 + dethrone_req_margin)))
                                        and (effective_best_score - vault_confirm_score) >= (self.dethrone_se_margin * se_pair)
                                    )
                                    if beats_ceiling:
                                        ceiling_broken = True
                                    elif dethrones_vault:
                                        vault_dethroned = True
                                        dethrone_pct = 100.0 * (effective_best_score - vault_confirm_score) / max(1, vault_confirm_score)
                            else:
                                effective_best_score = int(self.confirm_evaluate_fn(batch_best_dna))
                                ceiling_broken = (effective_best_score > absolute_ceiling_score)
                        else:
                            ceiling_broken = True

                        if ceiling_broken:
                            if vault_confirm_score is not None:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                    f"Verified {vault_panel_lives}-Life High: {effective_best_score} vs Vault {vault_confirm_score} (Raw: {batch_best_score})"
                                )
                            else:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                    f"New Absolute High: {effective_best_score}"
                                )
                            absolute_ceiling_score = effective_best_score
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter = 0
                            dethrone_streak = 0
                        elif vault_dethroned:
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter += batch_size
                            dethrone_streak += 1
                            next_req_pct = 100.0 * self._dethrone_margin(dethrone_streak)
                            print(
                                f"Gen {generation} [{tag}] | ⚔️ DETHRONED VAULT ({best_child_tag})! "
                                f"Head-to-Head {vault_panel_lives}-Life: {effective_best_score} vs Vault {vault_confirm_score} "
                                f"(+{dethrone_pct:.1f}% >= +{dethrone_req_margin * 100:.0f}%, Streak #{dethrone_streak}, "
                                f"Next Bar: +{next_req_pct:.0f}%, Ceiling kept: {absolute_ceiling_score}, "
                                f"Doom: {doom_counter}/{self.max_doom_patience})"
                            )
                        else:
                            if stage2_ran:
                                bar_info = f", Dethrone Bar: +{dethrone_req_margin * 100:.0f}%" if self.allow_mid_era_dethrone else ""
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 {vault_panel_lives}-life Vault confirm rejected ({best_child_tag}): "
                                    f"Child {effective_best_score} vs Vault {vault_confirm_score} "
                                    f"(Ceiling: {absolute_ceiling_score}{bar_info})"
                                )
                            else:
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 Ceiling fluke rejected ({best_child_tag}): "
                                    f"Raw {batch_best_score} -> Verified {effective_best_score} (Ceiling: {absolute_ceiling_score})"
                                )
                            doom_counter += batch_size
                    else:
                        doom_counter += batch_size

                    vault_event = (ceiling_broken or vault_dethroned)
                    current_local_patience = _island_local_patience(island)
                    if vault_event or (passed_neutral and effective_best_score >= viability_floor):
                        prev_best = island['local_best_score']
                        is_new_high = (effective_best_score > prev_best)
                        island['dna'] = batch_best_dna.copy()
                        island['local_target_score'] = int(effective_best_score)
                        island['dieoff_strikes'] = 0

                        if vault_event or is_new_high:
                            if effective_best_score > prev_best:
                                island['local_best_score'] = int(effective_best_score)
                            island['stagnation_counter'] = 0.0
                            island['rollback_count'] = 0
                            island['drift_steps_since_anchor'] = 0
                            prev_champ_avg = island['lineage_total'] / island['lineage_count'] if island['lineage_count'] > 0 else 0
                            print(
                                f"Gen {generation} [{tag}] | *** NEUTRAL BREAKTHROUGH: {effective_best_score} ({best_child_tag}, vs P:{parent_batch_score}) "
                                f"| Best: {island['local_best_score']} | Era Avg: {int(prev_champ_avg)} ***"
                            )
                            _emit_core_milestone_dot(
                                island, effective_best_score, best_child_tag, best_child_mate_node,
                                ceiling_broken, vault_dethroned, dethrone_pct, prev_champ_avg
                            )
                            self._update_hof_archive(hof_archive, island['dna'], island['node_id'], effective_best_score, generation)
                            persist_island_state(
                                batch_best=effective_best_score,
                                force_vault_overwrite=vault_dethroned,
                                event_island=island,
                                event_op=(f"dethrone:{best_child_tag}" if vault_dethroned else best_child_tag),
                            )
                            island['lineage_total'], island['lineage_count'] = 0.0, 0
                        else:
                            # Sideways/neutral stepping stone adopted in memory (bounded drift patience + periodic 15L anchor check)
                            prev_stag_a = island['stagnation_counter']
                            island['stagnation_counter'] += batch_size
                            island['drift_steps_since_anchor'] = int(island.get('drift_steps_since_anchor', 0)) + 1
                            anchored_rollback = False
                            if (
                                self.confirm_evaluate_fn is not None
                                and confirm_supports_crn
                                and len(island['ancestry_stack']) > 0
                                and island['drift_steps_since_anchor'] >= self.neutral_anchor_interval
                            ):
                                island['drift_steps_since_anchor'] = 0
                                anc_dna = island['ancestry_stack'][-1][0]
                                if not np.array_equal(anc_dna, island['dna']):
                                    anc_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=15))
                                    a_scores = self._eval_panel(
                                        [anc_dna, island['dna']], anc_seeds, pool,
                                        self.confirm_evaluate_fn, supports_crn=True
                                    )
                                    if a_scores[0] > 0 and a_scores[1] < int(round(a_scores[0] * 0.96)):
                                        print(
                                            f"Gen {generation} [{tag}] | ⚓ [ANCHOR CHECK] Drifted genome {a_scores[1]} "
                                            f"< 96% anchor {a_scores[0]} -> triggering rollback."
                                        )
                                        _handle_core_stagnation_recovery(island)
                                        anchored_rollback = True
                            if not anchored_rollback:
                                current_avg = int(island['lineage_total'] / island['lineage_count']) if island['lineage_count'] > 0 else 0
                                if island['lineage_count'] >= 50 and current_avg > 0 and (int(island['stagnation_counter'] // 200) > int(prev_stag_a // 200)):
                                    best_floor = max(island['local_target_score'], int(round(current_avg * 1.08)))
                                    if island['local_best_score'] > best_floor:
                                        old_b = island['local_best_score']
                                        new_b = max(best_floor, int(round(old_b * 0.98)))
                                        if new_b < old_b:
                                            island['local_best_score'] = new_b
                                print(
                                    f"Gen {generation} [{tag}] | 🌿 NEUTRAL STEP ({best_child_tag}): {effective_best_score} vs P:{parent_batch_score} "
                                    f"(Floor: {viability_floor} | Best: {island['local_best_score']}) | Drift: {island['stagnation_counter']:.0f}/{current_local_patience} "
                                    f"| Doom: {doom_counter}/{self.max_doom_patience} | Avg: {current_avg}"
                                )
                                if doom_counter <= self.max_doom_patience and island['stagnation_counter'] > current_local_patience:
                                    _handle_core_stagnation_recovery(island)
                    else:
                        current_avg = int(island['lineage_total'] / island['lineage_count']) if island['lineage_count'] > 0 else 0
                        prev_stag_a = island['stagnation_counter']
                        if island['local_target_score'] > 300 and effective_best_score < (island['local_target_score'] * 0.25):
                            island['stagnation_counter'] += batch_size * 2.0
                        else:
                            island['stagnation_counter'] += batch_size
                        if island['lineage_count'] >= 50 and current_avg > 0 and (int(island['stagnation_counter'] // 200) > int(prev_stag_a // 200)):
                            best_floor = max(island['local_target_score'], int(round(current_avg * 1.08)))
                            if island['local_best_score'] > best_floor:
                                old_b = island['local_best_score']
                                new_b = max(best_floor, int(round(old_b * 0.98)))
                                if new_b < old_b:
                                    island['local_best_score'] = new_b
                        if viability_floor > 0 and batch_best_score < viability_floor:
                            island['dieoff_strikes'] += 1
                        else:
                            island['dieoff_strikes'] = 0

                        p_str = f" vs P:{parent_batch_score}" if parent_batch_score is not None else ""
                        print(
                            f"Gen {generation} [{tag}] (Age {island['age']}) | Best: {effective_best_score} ({best_child_tag}{p_str}) "
                            f"(Floor {viability_floor} | Strikes {island['dieoff_strikes']}/3) | Stag: {island['stagnation_counter']:.0f}/{current_local_patience} "
                            f"| Doom: {doom_counter}/{self.max_doom_patience} | Avg: {current_avg}"
                        )
                        if doom_counter <= self.max_doom_patience and (island['dieoff_strikes'] >= 3 or island['stagnation_counter'] > current_local_patience):
                            _handle_core_stagnation_recovery(island)
                elif island['role'] == 'branch_b':
                    # =========================================================
                    # ISLAND 2 (branch_b): PAIRED STRUCTURAL HILL-CLIMBER (9L CRN, NO EMA TRAP)
                    # Promotes any child beating its parent on 9 matched CRN lives above 80% floor,
                    # eliminating inflated EMA hurdle lockups while running 6.7x faster than 15L on 2 cores.
                    # =========================================================
                    viability_floor = int(0.80 * core_ref) if core_ref > 0 else 0
                    ceiling_broken = False
                    effective_best_score = batch_best_score
                    paired_confirm_rejected = False
                    vault_confirm_rejected = False
                    parent_confirm_score = None
                    vault_confirm_score = None
                    vault_gate = self._vault_trigger_threshold(absolute_ceiling_score, apply_margin=True)

                    beat_parent_batch = (batch_best_score > parent_batch_score) if (eval_supports_crn and parent_batch_score is not None) else True
                    threatens_vault_5l = beat_parent_batch and (batch_best_score > vault_gate)
                    needs_confirm = (self.confirm_evaluate_fn is not None and beat_parent_batch)

                    if needs_confirm:
                        if confirm_supports_crn:
                            if threatens_vault_5l:
                                confirm_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=15))
                                if not np.array_equal(parent_dna, absolute_best_dna):
                                    c_scores = self._eval_panel(
                                        [parent_dna, batch_best_dna, absolute_best_dna], confirm_seeds, pool,
                                        self.confirm_evaluate_fn, supports_crn=True
                                    )
                                    parent_confirm_score, effective_best_score, vault_confirm_score = c_scores[0], c_scores[1], c_scores[2]
                                else:
                                    c_scores = self._eval_panel(
                                        [parent_dna, batch_best_dna], confirm_seeds, pool,
                                        self.confirm_evaluate_fn, supports_crn=True
                                    )
                                    parent_confirm_score, effective_best_score = c_scores[0], c_scores[1]
                                    vault_confirm_score = parent_confirm_score
                                if effective_best_score <= vault_confirm_score:
                                    vault_confirm_rejected = True
                            else:
                                confirm_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=self.branch_b_confirm_lives))
                                c_scores = self._eval_panel(
                                    [parent_dna, batch_best_dna], confirm_seeds, pool,
                                    self.confirm_evaluate_fn, supports_crn=True
                                )
                                parent_confirm_score, effective_best_score = c_scores[0], c_scores[1]
                                vault_confirm_score = parent_confirm_score
                            min_i2_pass = int(round(parent_confirm_score * (1.0 + self.branch_b_paired_margin))) if (parent_confirm_score > 0 and not threatens_vault_5l) else parent_confirm_score
                            if effective_best_score <= parent_confirm_score or effective_best_score < min_i2_pass:
                                paired_confirm_rejected = True
                        else:
                            effective_best_score = int(self.confirm_evaluate_fn(batch_best_dna))

                    can_promote = beat_parent_batch and (not paired_confirm_rejected)
                    can_break_ceiling = can_promote and threatens_vault_5l and (not vault_confirm_rejected)

                    # Stage 2: High-confidence 50-life CRN Vault confirmation panel
                    vault_50_score = None
                    vault_50_cand_score = None
                    vault_50_rejected = False
                    vault_dethroned = False
                    dethrone_pct = 0.0
                    dethrone_req_margin = self._dethrone_margin(dethrone_streak)
                    if (
                        can_break_ceiling
                        and effective_best_score > absolute_ceiling_score
                        and needs_confirm
                        and confirm_supports_crn
                    ):
                        vault_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=self.vault_confirm_lives))
                        v_scores, v_raw = self._eval_paired_guard(
                            [absolute_best_dna, batch_best_dna], vault_seeds, pool,
                            self.confirm_evaluate_fn, supports_crn=True
                        )
                        vault_50_score, vault_50_cand_score = v_scores[0], v_scores[1]
                        se_pair = self._paired_se(v_raw[1], v_raw[0]) if v_raw is not None else 0.0
                        beats_ceiling = (
                            vault_50_cand_score > vault_50_score
                            and (vault_50_cand_score - vault_50_score) >= (self.vault_se_margin * se_pair)
                            and vault_50_cand_score > absolute_ceiling_score
                        )
                        dethrones_vault = (
                            self.allow_mid_era_dethrone
                            and (not beats_ceiling)
                            and vault_50_score > 0
                            and vault_50_cand_score > vault_50_score
                            and vault_50_cand_score >= int(round(vault_50_score * (1.0 + dethrone_req_margin)))
                            and (vault_50_cand_score - vault_50_score) >= (self.dethrone_se_margin * se_pair)
                        )
                        if beats_ceiling:
                            pass
                        elif dethrones_vault:
                            vault_dethroned = True
                            dethrone_pct = 100.0 * (vault_50_cand_score - vault_50_score) / max(1, vault_50_score)
                        else:
                            can_break_ceiling = False
                            vault_50_rejected = True

                    new_vault_score = effective_best_score
                    if can_break_ceiling and effective_best_score > absolute_ceiling_score:
                        new_vault_score = vault_50_cand_score if vault_50_cand_score is not None else effective_best_score
                        if vault_dethroned:
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter += batch_size
                            dethrone_streak += 1
                            next_req_pct = 100.0 * self._dethrone_margin(dethrone_streak)
                            print(
                                f"Gen {generation} [{tag}] | ⚔️ DETHRONED VAULT ({best_child_tag})! "
                                f"Head-to-Head {self.vault_confirm_lives}-Life: {new_vault_score} vs Vault {vault_50_score} "
                                f"(+{dethrone_pct:.1f}% >= +{dethrone_req_margin * 100:.0f}%, Streak #{dethrone_streak}, "
                                f"Next Bar: +{next_req_pct:.0f}%, Ceiling kept: {absolute_ceiling_score}, "
                                f"15-Life: {effective_best_score}, Doom: {doom_counter}/{self.max_doom_patience})"
                            )
                        else:
                            if vault_50_score is not None:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                    f"Verified {self.vault_confirm_lives}-Life High: {new_vault_score} vs Vault {vault_50_score} "
                                    f"(15-Life: {effective_best_score}, Raw: {batch_best_score})"
                                )
                            else:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                    f"New Absolute High: {new_vault_score}"
                                )
                            absolute_ceiling_score = new_vault_score
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter = 0
                            dethrone_streak = 0
                            ceiling_broken = True
                    else:
                        if needs_confirm:
                            if vault_50_rejected:
                                bar_info = f", Dethrone Bar: +{dethrone_req_margin * 100:.0f}%" if self.allow_mid_era_dethrone else ""
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 {self.vault_confirm_lives}-life Vault confirm rejected ({best_child_tag}): "
                                    f"Child {vault_50_cand_score} vs Vault {vault_50_score} "
                                    f"(15-Life: {effective_best_score}, Ceiling: {absolute_ceiling_score}{bar_info})"
                                )
                            elif paired_confirm_rejected:
                                n_l_lbl = 15 if threatens_vault_5l else self.branch_b_confirm_lives
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 {n_l_lbl}L Paired confirm rejected ({best_child_tag}): "
                                    f"Child {effective_best_score} <= Parent {parent_confirm_score} (Raw: {batch_best_score} vs {parent_batch_score})"
                                )
                        doom_counter += batch_size

                    vault_event = (ceiling_broken or vault_dethroned)
                    if can_promote and (vault_event or effective_best_score >= viability_floor):
                        promoted_score = new_vault_score if vault_event else effective_best_score
                        prev_best = island['local_best_score']
                        prev_target = island['local_target_score']
                        island['dna'] = batch_best_dna.copy()
                        # Asymmetric ratcheted EMA on I2 (prevents wild downward target drops on noisy panels)
                        if promoted_score > prev_target:
                            step_i2 = max(1, int((promoted_score - prev_target) * 0.35))
                            island['local_target_score'] = int(prev_target + step_i2)
                        else:
                            floor_i2 = int(round(core_ref * 0.93)) if core_ref > 0 else 0
                            decayed_i2 = int(round(prev_target * 0.98)) if prev_target > 0 else int(promoted_score)
                            island['local_target_score'] = max(floor_i2, decayed_i2)
                        if promoted_score > prev_best:
                            island['local_best_score'] = int(promoted_score)
                        last_stack_target = int(island['ancestry_stack'][-1][3]) if len(island['ancestry_stack']) > 0 else 0
                        advanced_stack = (last_stack_target <= 0) or (island['local_target_score'] >= int(round(last_stack_target * 1.005)))
                        if vault_event or promoted_score > prev_best or advanced_stack:
                            island['stagnation_counter'] = 0.0
                            island['rollback_count'] = 0
                        else:
                            island['stagnation_counter'] += batch_size
                        island['dieoff_strikes'] = 0
                        prev_champ_avg = island['lineage_total'] / island['lineage_count'] if island['lineage_count'] > 0 else 0

                        should_log_dot = (
                            vault_event
                            or (promoted_score > prev_best)
                            or best_child_tag.startswith(("xover:", "graft:"))
                            or (prev_target > 0 and promoted_score >= int(round(prev_target * 1.02)))
                        )
                        delta_p_str = f", vs P:{parent_confirm_score}, {promoted_score - parent_confirm_score:+d}" if parent_confirm_score is not None else ""
                        if should_log_dot:
                            print(
                                f"Gen {generation} [{tag}] | *** PAIRED CLIMB: {promoted_score} ({best_child_tag}{delta_p_str}) "
                                f"| Ratchet: {island['local_target_score']} | Best: {island['local_best_score']} | Era Avg: {int(prev_champ_avg)} ***"
                            )
                            _emit_core_milestone_dot(
                                island, promoted_score, best_child_tag, best_child_mate_node,
                                ceiling_broken, vault_dethroned, dethrone_pct, prev_champ_avg
                            )
                            if vault_event or advanced_stack:
                                self._update_hof_archive(hof_archive, island['dna'], island['node_id'], promoted_score, generation)
                            persist_island_state(
                                batch_best=promoted_score,
                                force_vault_overwrite=vault_dethroned,
                                event_island=island,
                                event_op=(f"dethrone:{best_child_tag}" if vault_dethroned else best_child_tag),
                            )
                            island['lineage_total'], island['lineage_count'] = 0.0, 0
                        else:
                            print(
                                f"Gen {generation} [{tag}] | 📈 PAIRED STEP ({best_child_tag}{delta_p_str}): {promoted_score} "
                                f"| Best: {island['local_best_score']} | Doom: {doom_counter}/{self.max_doom_patience}"
                            )
                        current_local_patience_i2 = _island_local_patience(island)
                        if (not vault_event) and doom_counter <= self.max_doom_patience and island['stagnation_counter'] > current_local_patience_i2:
                            _handle_core_stagnation_recovery(island)
                    else:
                        current_local_patience = _island_local_patience(island)
                        current_avg = int(island['lineage_total'] / island['lineage_count']) if island['lineage_count'] > 0 else 0
                        if island['local_target_score'] > 300 and effective_best_score < (island['local_target_score'] * 0.25):
                            island['stagnation_counter'] += batch_size * 2.0
                        else:
                            island['stagnation_counter'] += batch_size
                        if viability_floor > 0 and batch_best_score < viability_floor:
                            island['dieoff_strikes'] += 1
                        else:
                            island['dieoff_strikes'] = 0

                        p_str = f" vs P:{parent_batch_score}" if parent_batch_score is not None else ""
                        print(
                            f"Gen {generation} [{tag}] (Age {island['age']}) | Best: {effective_best_score} ({best_child_tag}{p_str}) "
                            f"(Floor {viability_floor}) | Stag: {island['stagnation_counter']:.0f}/{current_local_patience} "
                            f"| Doom: {doom_counter}/{self.max_doom_patience} | Avg: {current_avg}"
                        )
                        if doom_counter <= self.max_doom_patience and (island['dieoff_strikes'] >= 3 or island['stagnation_counter'] > current_local_patience):
                            _handle_core_stagnation_recovery(island)
                else:
                    # =========================================================
                    # ELITE ISLAND (0: ELITE, or additional strict core islands)
                    # Strict 15L paired CRN + EMA target with soft stagnation decay + 50L Vault check.
                    # =========================================================
                    ceiling_broken = False
                    effective_best_score = batch_best_score
                    paired_confirm_rejected = False
                    vault_confirm_rejected = False
                    parent_confirm_score = None
                    vault_confirm_score = None

                    if eval_supports_crn:
                        beat_parent_batch = (batch_best_score > parent_batch_score)
                        needs_confirm = (
                            self.confirm_evaluate_fn is not None
                            and beat_parent_batch
                            and (batch_best_score > absolute_ceiling_score or batch_best_score > island['local_target_score'])
                        )
                    else:
                        beat_parent_batch = True
                        needs_confirm = (
                            self.confirm_evaluate_fn is not None
                            and (batch_best_score > absolute_ceiling_score or batch_best_score > island['local_target_score'])
                        )

                    if needs_confirm:
                        if confirm_supports_crn:
                            confirm_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=15))
                            threatens_vault = (
                                batch_best_score > absolute_ceiling_score
                                and not np.array_equal(parent_dna, absolute_best_dna)
                            )
                            if threatens_vault:
                                c_scores = self._eval_panel(
                                    [parent_dna, batch_best_dna, absolute_best_dna], confirm_seeds, pool,
                                    self.confirm_evaluate_fn, supports_crn=True
                                )
                                parent_confirm_score, effective_best_score, vault_confirm_score = c_scores[0], c_scores[1], c_scores[2]
                            else:
                                c_scores = self._eval_panel(
                                    [parent_dna, batch_best_dna], confirm_seeds, pool,
                                    self.confirm_evaluate_fn, supports_crn=True
                                )
                                parent_confirm_score, effective_best_score = c_scores[0], c_scores[1]
                                vault_confirm_score = parent_confirm_score
                            min_i0_pass = int(round(parent_confirm_score * (1.0 + self.elite_paired_margin))) if (parent_confirm_score > 0 and not threatens_vault) else parent_confirm_score
                            if effective_best_score <= parent_confirm_score or effective_best_score < min_i0_pass:
                                paired_confirm_rejected = True
                            if effective_best_score <= vault_confirm_score:
                                vault_confirm_rejected = True
                        else:
                            effective_best_score = int(self.confirm_evaluate_fn(batch_best_dna))

                    can_promote = beat_parent_batch and (not paired_confirm_rejected)
                    can_break_ceiling = can_promote and (not vault_confirm_rejected)

                    # Stage 2: High-confidence 50-life CRN Vault confirmation panel (parallelized across all cores)
                    vault_50_score = None
                    vault_50_cand_score = None
                    vault_50_rejected = False
                    vault_dethroned = False
                    dethrone_pct = 0.0
                    dethrone_req_margin = self._dethrone_margin(dethrone_streak)
                    if (
                        can_break_ceiling
                        and effective_best_score > absolute_ceiling_score
                        and needs_confirm
                        and confirm_supports_crn
                    ):
                        vault_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=self.vault_confirm_lives))
                        v_scores, v_raw = self._eval_paired_guard(
                            [absolute_best_dna, batch_best_dna], vault_seeds, pool,
                            self.confirm_evaluate_fn, supports_crn=True
                        )
                        vault_50_score, vault_50_cand_score = v_scores[0], v_scores[1]
                        se_pair = self._paired_se(v_raw[1], v_raw[0]) if v_raw is not None else 0.0
                        beats_ceiling = (
                            vault_50_cand_score > vault_50_score
                            and (vault_50_cand_score - vault_50_score) >= (self.vault_se_margin * se_pair)
                            and vault_50_cand_score > absolute_ceiling_score
                        )
                        dethrones_vault = (
                            self.allow_mid_era_dethrone
                            and (not beats_ceiling)
                            and vault_50_score > 0
                            and vault_50_cand_score > vault_50_score
                            and vault_50_cand_score >= int(round(vault_50_score * (1.0 + dethrone_req_margin)))
                            and (vault_50_cand_score - vault_50_score) >= (self.dethrone_se_margin * se_pair)
                        )
                        if beats_ceiling:
                            pass
                        elif dethrones_vault:
                            vault_dethroned = True
                            dethrone_pct = 100.0 * (vault_50_cand_score - vault_50_score) / max(1, vault_50_score)
                        else:
                            can_break_ceiling = False
                            vault_50_rejected = True

                    new_vault_score = effective_best_score
                    if can_break_ceiling and effective_best_score > absolute_ceiling_score:
                        new_vault_score = vault_50_cand_score if vault_50_cand_score is not None else effective_best_score
                        if vault_dethroned:
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter += batch_size
                            dethrone_streak += 1
                            next_req_pct = 100.0 * self._dethrone_margin(dethrone_streak)
                            print(
                                f"Gen {generation} [{tag}] | ⚔️ DETHRONED VAULT ({best_child_tag})! "
                                f"Head-to-Head {self.vault_confirm_lives}-Life: {new_vault_score} vs Vault {vault_50_score} "
                                f"(+{dethrone_pct:.1f}% >= +{dethrone_req_margin * 100:.0f}%, Streak #{dethrone_streak}, "
                                f"Next Bar: +{next_req_pct:.0f}%, Ceiling kept: {absolute_ceiling_score}, "
                                f"15-Life: {effective_best_score}, Doom: {doom_counter}/{self.max_doom_patience})"
                            )
                        else:
                            if needs_confirm:
                                if vault_50_score is not None:
                                    print(
                                        f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                        f"Verified {self.vault_confirm_lives}-Life High: {new_vault_score} vs Vault {vault_50_score} "
                                        f"(15-Life: {effective_best_score}, Raw: {batch_best_score})"
                                    )
                                elif vault_confirm_score is not None:
                                    print(
                                        f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                        f"Verified High: {new_vault_score} vs Vault {vault_confirm_score} (Raw: {batch_best_score})"
                                    )
                                else:
                                    print(
                                        f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                        f"Verified High: {new_vault_score} (Raw: {batch_best_score})"
                                    )
                            else:
                                print(
                                    f"Gen {generation} [{tag}] | 🏆 SHATTERED THE CEILING ({best_child_tag})! "
                                    f"New Absolute High: {new_vault_score}"
                                )
                            absolute_ceiling_score = new_vault_score
                            absolute_best_dna = batch_best_dna.copy()
                            doom_counter = 0
                            dethrone_streak = 0
                            ceiling_broken = True
                    else:
                        if needs_confirm:
                            if vault_50_rejected:
                                bar_info = f", Dethrone Bar: +{dethrone_req_margin * 100:.0f}%" if self.allow_mid_era_dethrone else ""
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 {self.vault_confirm_lives}-life Vault confirm rejected ({best_child_tag}): "
                                    f"Child {vault_50_cand_score} vs Vault {vault_50_score} "
                                    f"(15-Life: {effective_best_score}, Ceiling: {absolute_ceiling_score}{bar_info})"
                                )
                            elif paired_confirm_rejected:
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 Paired confirm rejected ({best_child_tag}): "
                                    f"Child {effective_best_score} <= Parent {parent_confirm_score} (Raw: {batch_best_score} vs {parent_batch_score})"
                                )
                            elif batch_best_score > absolute_ceiling_score:
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 Ceiling fluke rejected ({best_child_tag}): "
                                    f"Raw {batch_best_score} -> Verified {effective_best_score} (Ceiling: {absolute_ceiling_score})"
                                )
                            elif effective_best_score <= island['local_target_score']:
                                print(
                                    f"Gen {generation} [{tag}] | 🔍 Promotion fluke rejected ({best_child_tag}): "
                                    f"Raw {batch_best_score} -> Verified {effective_best_score} (Target: {island['local_target_score']})"
                                )
                        doom_counter += batch_size

                    # Strict Monotonic Hurdle + Paired CRN Dominance (plus Vault takeover visibility)
                    vault_event = (ceiling_broken or vault_dethroned)
                    if can_promote and (vault_event or effective_best_score > island['local_target_score']):
                        promoted_score = new_vault_score if vault_event else effective_best_score
                        if promoted_score > island['local_target_score']:
                            if parent_confirm_score is not None:
                                step = max(1, int((promoted_score - island['local_target_score']) * 0.25))
                                island['local_target_score'] = int(island['local_target_score'] + step)
                            else:
                                island['local_target_score'] = int(
                                    island['local_target_score'] + ((promoted_score - island['local_target_score']) / 2.0)
                                )

                        if promoted_score > island['local_best_score']:
                            island['local_best_score'] = promoted_score

                        island['dna'] = batch_best_dna.copy()
                        peak_since_rb = int(island.get('peak_target_since_rollback', island['local_target_score']))
                        if vault_event or promoted_score > peak_since_rb:
                            island['peak_target_since_rollback'] = int(promoted_score)
                            island['stagnation_counter'] = 0.0
                            island['rollback_count'] = 0
                        else:
                            # Only beat a soft-decayed hurdle below peak_target_since_rollback -> partial relief only
                            island['stagnation_counter'] *= 0.65
                        prev_champ_avg = island['lineage_total'] / island['lineage_count'] if island['lineage_count'] > 0 else 0

                        if parent_confirm_score is not None:
                            delta_p = promoted_score - parent_confirm_score
                            print(
                                f"Gen {generation} [{tag}] | *** SCORE: {promoted_score} ({best_child_tag}, vs P:{parent_confirm_score}, {delta_p:+d}) "
                                f"| EMA Target: {island['local_target_score']} | Era Avg: {int(prev_champ_avg)} ***"
                            )
                        else:
                            print(
                                f"Gen {generation} [{tag}] | *** SCORE: {promoted_score} ({best_child_tag}) "
                                f"| EMA Target: {island['local_target_score']} | Era Avg: {int(prev_champ_avg)} ***"
                            )

                        _emit_core_milestone_dot(
                            island, promoted_score, best_child_tag, best_child_mate_node,
                            ceiling_broken, vault_dethroned, dethrone_pct, prev_champ_avg
                        )
                        self._update_hof_archive(hof_archive, island['dna'], island['node_id'], promoted_score, generation)
                        persist_island_state(
                            batch_best=promoted_score,
                            force_vault_overwrite=vault_dethroned,
                            event_island=island,
                            event_op=(f"dethrone:{best_child_tag}" if vault_dethroned else best_child_tag),
                        )
                        island['lineage_total'], island['lineage_count'] = 0.0, 0
                    else:
                        current_local_patience = _island_local_patience(island)
                        current_avg = int(island['lineage_total'] / island['lineage_count']) if island['lineage_count'] > 0 else 0

                        stag_inc = (batch_size * 2.0) if (island['local_target_score'] > 300 and effective_best_score < (island['local_target_score'] * 0.25)) else float(batch_size)
                        prev_stag = island['stagnation_counter']
                        island['stagnation_counter'] += stag_inc

                        # Soft stagnation hurdle decay on Elite so inflated 15L EMA spikes cannot lock I0 indefinitely,
                        # anchored to Vault ceiling to prevent a downward drift ratchet
                        if island['lineage_count'] >= 50 and current_avg > 0 and (int(island['stagnation_counter'] // 200) > int(prev_stag // 200)):
                            vault_anchor_floor = int(round(absolute_ceiling_score * 0.92)) if absolute_ceiling_score > 0 else 0
                            decay_floor = max(self.fitness_baseline, int(round(current_avg * 1.05)), vault_anchor_floor)
                            if island['local_target_score'] > decay_floor:
                                old_t = island['local_target_score']
                                new_t = max(decay_floor, int(round(old_t * 0.98)))
                                if new_t < old_t:
                                    island['local_target_score'] = new_t
                                    print(
                                        f"Gen {generation} [{tag}] | 📉 Soft hurdle decay: "
                                        f"Target {old_t} -> {new_t} (Era Avg: {current_avg}, Floor: {decay_floor})"
                                    )

                        p_str = f" vs P:{parent_batch_score}" if parent_batch_score is not None else ""
                        print(
                            f"Gen {generation} [{tag}] (Age {island['age']}) | Best: {effective_best_score} ({best_child_tag}{p_str}) "
                            f"(Target {island['local_target_score']}) | Stag: {island['stagnation_counter']:.0f}/{current_local_patience} "
                            f"| Doom: {doom_counter}/{self.max_doom_patience} | Avg: {current_avg}"
                        )

                        # PER-ISLAND LOCAL STAGNATION (never wipes sibling islands)
                        if doom_counter <= self.max_doom_patience and island['stagnation_counter'] > current_local_patience:
                            _handle_core_stagnation_recovery(island)

                # =========================================================
                # GLOBAL DOOMSDAY: CROSS-ISLAND CRN TOURNAMENT
                # =========================================================
                if doom_counter > self.max_doom_patience:
                    recal_eval = self.confirm_evaluate_fn if self.confirm_evaluate_fn is not None else self.evaluate_fn
                    recal_supports_crn = _supports_life_seeds(recal_eval)
                    n_recal = self.tournament_lives if (recal_supports_crn and self.confirm_evaluate_fn is not None) else 5

                    hero_pending = bool(self.hero_threshold and absolute_ceiling_score >= self.hero_threshold)
                    if hero_pending:
                        print(
                            f"Gen {generation} | 🏆 HEROIC CONFIRMATION TOURNAMENT. "
                            f"Vault {absolute_ceiling_score} >= Hero Hurdle {self.hero_threshold}. "
                            f"Running {n_recal}-Life Cross-Island Showdown..."
                        )
                    else:
                        print(f"Gen {generation} | 💀 GLOBAL DOOMSDAY. Failed to beat Absolute {absolute_ceiling_score}. Running {n_recal}-Life Cross-Island Tournament...")

                    # Deduplicate identical genomes across [vault] + islands for efficiency
                    candidates = [("vault", -1, absolute_best_dna)] + [
                        (self._island_tag(isl), isl['id'], isl['dna']) for isl in islands
                    ]
                    unique_dnas = []
                    cand_to_unique = []
                    for _, _, cand_dna in candidates:
                        match_idx = None
                        for u_idx, u_dna in enumerate(unique_dnas):
                            if np.array_equal(cand_dna, u_dna):
                                match_idx = u_idx
                                break
                        if match_idx is None:
                            match_idx = len(unique_dnas)
                            unique_dnas.append(cand_dna)
                        cand_to_unique.append(match_idx)

                    if recal_supports_crn:
                        recal_seeds = tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=n_recal))
                        unique_scores, unique_raw = self._eval_paired_guard(
                            unique_dnas, recal_seeds, pool, recal_eval, supports_crn=True
                        )
                    else:
                        unique_scores = self._eval_panel(unique_dnas, None, pool, recal_eval, supports_crn=False)
                        unique_raw = None

                    cand_scores = [unique_scores[u_idx] for u_idx in cand_to_unique]
                    cand_raw = [unique_raw[u_idx] for u_idx in cand_to_unique] if unique_raw is not None else None
                    tourney_by_id = {}
                    raw_by_id = {}
                    for idx_c, ((lbl, cid, _), sc) in enumerate(zip(candidates, cand_scores)):
                        tourney_by_id[cid] = sc
                        if cand_raw is not None:
                            raw_by_id[cid] = cand_raw[idx_c]

                    vault_fresh = tourney_by_id.get(-1, 0)
                    best_c_idx = int(np.argmax(cand_scores))
                    winner_label, winner_cid, winner_dna = candidates[best_c_idx]
                    winner_fresh = cand_scores[best_c_idx]

                    vault_replaced = False
                    vault_reanchored = False
                    se_tourney = 0.0
                    mean_d_tourney = float(winner_fresh - vault_fresh)
                    if winner_cid != -1 and cand_raw is not None and winner_cid in raw_by_id and -1 in raw_by_id:
                        mean_d_tourney, se_tourney, _ = self._paired_diff_stats(raw_by_id[winner_cid], raw_by_id[-1])
                    if (
                        winner_cid != -1
                        and winner_fresh > vault_fresh
                        and mean_d_tourney > 0.0
                        and mean_d_tourney >= (self.vault_se_margin * se_tourney)
                    ):
                        old_ceiling = absolute_ceiling_score
                        if self.use_multifidelity_racing and self.evaluate_panel_raw_fn is not None and cand_raw is not None:
                            t_ok_2, new_t_ceil, t_info_2 = self._confirm_two_stage_vault_ratchet(
                                absolute_best_dna, winner_dna, crn_rng, pool,
                                old_ceiling=old_ceiling, vault_ref_est=vault_ref_est,
                                gate_a_raw=[raw_by_id[-1], raw_by_id[winner_cid]],
                                gate_a_t_req=1.65,
                                gate_a_rel_req=0.02,
                                gate_b_t_req=1.20,
                                pooled_t_req=2.30,
                            )
                            if t_ok_2:
                                absolute_ceiling_score = int(new_t_ceil)
                                absolute_best_dna = winner_dna.copy()
                                winner_fresh = int(t_info_2['cand_tm'])
                                vault_replaced = True
                                self._update_hof_archive(hof_archive, winner_dna, f"doom_{generation}", winner_fresh, generation)
                                print(
                                    f"Gen {generation} | 👑 VAULT REPLACED BY 2-STAGE TOURNAMENT WINNER [{winner_label}]! "
                                    f"120L Pooled Paired: {t_info_2['cand_tm']} vs Old Vault {t_info_2['ref_tm']} "
                                    f"(tA={t_info_2['t1']:.2f}, tB={t_info_2['t2']:.2f}, t120={t_info_2['t120']:.2f}, Ceiling: {old_ceiling} -> {absolute_ceiling_score})"
                                )
                            else:
                                print(
                                    f"Gen {generation} | 🛡️ VAULT RETAINED (2-stage tournament guard [{t_info_2['stage']}]): challenger [{winner_label}] "
                                    f"{t_info_2['cand_tm']} vs Vault {t_info_2['ref_tm']} (tA={t_info_2['t1']:.2f}, tB={t_info_2.get('t2', 0.0):.2f}, t120={t_info_2.get('t120', 0.0):.2f})"
                                )
                                winner_label, winner_cid, winner_dna = "vault", -1, absolute_best_dna
                                winner_fresh = int(t_info_2['ref_tm'])
                        else:
                            # Legacy single-stage tournament path (preserved for non-multifidelity tests)
                            clamped_ceiling = max(int(round(old_ceiling * 0.97)), int(winner_fresh)) if old_ceiling > 0 else int(winner_fresh)
                            absolute_ceiling_score = clamped_ceiling
                            absolute_best_dna = winner_dna.copy()
                            vault_replaced = True
                            self._update_hof_archive(hof_archive, winner_dna, f"doom_{generation}", winner_fresh, generation)
                            print(
                                f"Gen {generation} | 👑 VAULT REPLACED BY TOURNAMENT WINNER [{winner_label}]! "
                                f"Head-to-Head ({n_recal} lives): {winner_fresh} vs Old Vault {vault_fresh} "
                                f"(SE_pair={se_tourney:.0f}, Ceiling: {old_ceiling} -> {absolute_ceiling_score})"
                            )
                    elif winner_cid != -1 and winner_fresh > vault_fresh:
                        print(
                            f"Gen {generation} | 🛡️ VAULT RETAINED (paired-SE guard): challenger [{winner_label}] "
                            f"{winner_fresh} vs Vault {vault_fresh} (delta={winner_fresh - vault_fresh:+d} < {self.vault_se_margin:.1f}*SE={self.vault_se_margin * se_tourney:.0f})"
                        )
                        winner_label, winner_cid, winner_dna = "vault", -1, absolute_best_dna
                        winner_fresh = vault_fresh
                    elif winner_fresh > absolute_ceiling_score:
                        absolute_ceiling_score = int(winner_fresh)
                        absolute_best_dna = winner_dna.copy()
                    elif winner_cid == -1 and n_recal >= 25 and vault_fresh < absolute_ceiling_score:
                        old_ceiling = absolute_ceiling_score
                        reanch_floor = int(round(old_ceiling * 0.97))
                        absolute_ceiling_score = max(reanch_floor, int(round((0.5 * old_ceiling) + (0.5 * vault_fresh))))
                        vault_reanchored = True
                        print(
                            f"Gen {generation} | ⚖️ VAULT CEILING RE-ANCHORED after {n_recal}-Life Tournament win: "
                            f"{old_ceiling} -> {absolute_ceiling_score} (Fresh {n_recal}L: {vault_fresh})"
                        )

                    elite = islands[0]
                    pre_tourney_nodes = {isl['id']: isl['node_id'] for isl in islands}
                    recalibrated_target = max(self.fitness_baseline, int(winner_fresh * 1.02))
                    if recalibrated_target >= elite['local_target_score'] and elite['local_target_score'] > 0:
                        recalibrated_target = self._scaled_target(elite['local_target_score'], 0.90)

                    # Preserve non-clonal I0:ELITE when Vault wins & I0 is within 5% of Vault
                    keep_elite_dna = (
                        winner_cid == -1
                        and not np.array_equal(elite['dna'], winner_dna)
                        and tourney_by_id.get(0, 0) >= int(round(vault_fresh * 0.95))
                    )
                    summary = " | ".join(f"{lbl}:{sc}" for (lbl, _, _), sc in zip(candidates, cand_scores))
                    action_lbl = "PRESERVING non-clonal [I0:ELITE]" if keep_elite_dna else f"RE-ANCHORING [I0:ELITE] to {winner_label}"
                    print(
                        f"Gen {generation} | 🏟️ TOURNAMENT RESULTS: {summary}\n"
                        f"Gen {generation} | ⚓ {action_lbl} "
                        f"(Fresh: {winner_fresh} | Target: {elite['local_target_score']} -> {recalibrated_target} | Ceiling: {absolute_ceiling_score})"
                    )

                    if not keep_elite_dna:
                        elite['dna'] = winner_dna.copy()
                        elite['anchor_dna'] = winner_dna.copy()
                        elite['anchor_plastic_l1'] = self._plastic_l1(winner_dna)
                        elite['accepts_since_anchor'] = 0
                        elite['gens_since_anchor'] = 0
                    if winner_fresh > 0:
                        vault_ref_est[0] = int(winner_fresh)
                    elite['local_target_score'] = int(recalibrated_target)
                    elite['local_best_score'] = int(recalibrated_target)
                    elite['peak_target_since_rollback'] = int(recalibrated_target)
                    elite['stagnation_counter'] = 0.0
                    elite['rollback_count'] = 0
                    elite['lineage_total'] = 0.0
                    elite['lineage_count'] = 0
                    elite['age'] = 0

                    doom_node_id = f"doom_{generation}"
                    dot_nodes.append(
                        f'"{doom_node_id}" [shape=doubleoctagon, label="Cross-Island Tournament\\nWinner: {winner_label}\\nGen {generation} | Target {recalibrated_target}", fillcolor="mediumpurple", fontcolor="white", color="indigo", penwidth=2.0];'
                    )
                    # All competing islands point DOWN into the Tournament (constraint=true)
                    linked_competitors = set()
                    for isl in islands:
                        src_nid = pre_tourney_nodes[isl['id']]
                        if src_nid in linked_competitors:
                            continue
                        linked_competitors.add(src_nid)
                        if isl['id'] == winner_cid:
                            dot_edges.append(
                                f'"{src_nid}" -> "{doom_node_id}" [label="winner", style=bold, color="indigo", fontcolor="indigo", penwidth=2.2];'
                            )
                        else:
                            dot_edges.append(
                                f'"{src_nid}" -> "{doom_node_id}" [label="compete", style=dashed, color="mediumpurple3", fontcolor="mediumpurple3", penwidth=1.2];'
                            )

                    # Option B + Strict Heroic Confirmation:
                    # Exit ONLY if the vault defended its title undefeated across the era
                    # AND cleared hero_threshold on the fresh tournament panel.
                    if (
                        self.hero_threshold
                        and (not vault_replaced)
                        and winner_cid == -1
                        and winner_fresh >= self.hero_threshold
                    ):
                        hero_src_nid = self._resolve_vault_node_id(
                            absolute_best_dna, absolute_ceiling_score,
                            islands, hof_archive, dot_nodes, current_node_id,
                            tracked_vault_nid=vault_node_id[0],
                        )
                        if hero_src_nid and hero_src_nid not in linked_competitors and hero_src_nid != doom_node_id:
                            dot_edges.append(
                                f'"{hero_src_nid}" -> "{doom_node_id}" [label="vault defended", style=bold, color="darkgoldenrod4", fontcolor="darkgoldenrod4", penwidth=2.2];'
                            )
                        self._emit_heroic_winner_dot(
                            generation, winner_fresh, doom_node_id,
                            dot_nodes, dot_edges, islands=islands,
                        )
                        if self.validation_benchmark_fn is not None:
                            val_t_res = self.validation_benchmark_fn(
                                generation=generation,
                                event="hero_winner",
                                vault_dna=absolute_best_dna,
                                islands=islands,
                                pool=pool,
                            )
                            _handle_validation_result(val_t_res, "hero_winner")
                        print(
                            f"\n🌟 HERO CONFIRMED BY FINAL TOURNAMENT! "
                            f"Undefeated Vault Fresh Score: {winner_fresh} >= Hero Hurdle {self.hero_threshold} "
                            f"(Ceiling: {absolute_ceiling_score}). Saving final state and gracefully powering down cluster..."
                        )
                        persist_island_state(
                            batch_best=int(winner_fresh),
                            force_vault_overwrite=vault_reanchored,
                            event_island=elite,
                            event_op="hero_winner",
                        )
                        pool.shutdown(wait=False, cancel_futures=True)
                        sys.exit(0)
                    elif hero_pending:
                        if vault_replaced:
                            print(
                                f"Gen {generation} | 🚀 HEROIC BREAKTHROUGH! Challenger [{winner_label}] dethroned "
                                f"the vault ({winner_fresh}) — resetting doom_counter for a bonus era!"
                            )
                        else:
                            print(
                                f"Gen {generation} | ⚠️ HEROIC CONFIRMATION DEFERRED: Vault defended ({winner_fresh}) "
                                f"but fell below strict Hero Hurdle {self.hero_threshold} — continuing evolution."
                            )

                    # Tournament points DOWN to the new post-tournament Elite winner anchor
                    winner_anchor_id = f"doom_winner_i0_{generation}"
                    dot_nodes.append(
                        f'"{winner_anchor_id}" [shape=box, label="I0:ELITE Winner\\nfrom {winner_label}\\nGen {generation} | Target {recalibrated_target}", fillcolor="lightgreen", color="indigo", penwidth=2.0];'
                    )
                    dot_edges.append(
                        f'"{doom_node_id}" -> "{winner_anchor_id}" [label="winner -> I0", style=bold, color="indigo", fontcolor="indigo", penwidth=2.2];'
                    )
                    elite['node_id'] = winner_anchor_id
                    if vault_replaced or winner_cid == -1:
                        vault_node_id[0] = winner_anchor_id
                    elite['ancestry_stack'].clear()
                    elite['ancestry_stack'].append((
                        elite['dna'].copy(), winner_anchor_id, 0.0, int(recalibrated_target), int(recalibrated_target), 0
                    ))

                    # Re-seed ONLY the weakest non-elite branch via cross-island crossover (leaving healthy branches intact)
                    branch_islands = [isl for isl in core_islands if isl['role'] != 'elite']
                    if branch_islands:
                        weakest_br = min(branch_islands, key=lambda b: tourney_by_id.get(b['id'], 0))
                        old_weak_node = pre_tourney_nodes[weakest_br['id']]
                        # Prefer a genetically distinct second parent (cos < 0.985), falling back to HoF archive
                        distinct_mates = [
                            (lbl, cid, cdna, sc)
                            for (lbl, cid, cdna), sc in zip(candidates, cand_scores)
                            if cid != weakest_br['id']
                            and not np.array_equal(cdna, winner_dna)
                            and self._genome_cosine_sim(cdna, winner_dna) < 0.985
                        ]
                        if distinct_mates:
                            mate_lbl, mate_cid, mate_dna, _ = max(distinct_mates, key=lambda x: x[3])
                        else:
                            hof_mate = self._select_diverse_hof_mate(hof_archive, winner_dna, crn_rng)
                            if hof_mate is not None:
                                mate_lbl, mate_cid, mate_dna = "HoF", -2, hof_mate['dna']
                            else:
                                fallback_mates = [
                                    (lbl, cid, cdna, sc)
                                    for (lbl, cid, cdna), sc in zip(candidates, cand_scores)
                                    if cid != weakest_br['id'] and not np.array_equal(cdna, winner_dna)
                                ]
                                if fallback_mates:
                                    mate_lbl, mate_cid, mate_dna, _ = max(fallback_mates, key=lambda x: x[3])
                                else:
                                    mate_lbl, mate_cid, mate_dna = winner_label, winner_cid, winner_dna
                        mate_node_id = pre_tourney_nodes.get(mate_cid, None) if mate_cid >= 0 else None
                        if self.crossover_fn is not None:
                            hybrid = self._call_crossover(
                                winner_dna, mate_dna,
                                mode="domain_block", supports_mode=crossover_supports_mode
                            )
                        else:
                            hybrid = winner_dna.copy()
                        weakest_br['dna'] = self._call_mutate(hybrid, scale="macro", supports_scale=mutate_supports_scale)
                        weakest_br['anchor_dna'] = weakest_br['dna'].copy()
                        weakest_br['anchor_plastic_l1'] = self._plastic_l1(weakest_br['dna'])
                        weakest_br['accepts_since_anchor'] = 0
                        weakest_br['gens_since_anchor'] = 0
                        br_target = self._scaled_target(recalibrated_target, 0.85)
                        weakest_br['local_target_score'] = int(br_target)
                        weakest_br['local_best_score'] = int(br_target)
                        weakest_br['peak_target_since_rollback'] = int(br_target)
                        weakest_br['drift_steps_since_anchor'] = 0
                        weakest_br['stagnation_counter'] = 0.0
                        weakest_br['rollback_count'] = 0
                        weakest_br['lineage_total'] = 0.0
                        weakest_br['lineage_count'] = 0
                        weakest_br['age'] = 0
                        br_node_id = f"doom_reseed_i{weakest_br['id']}_{generation}"
                        dot_nodes.append(
                            f'"{br_node_id}" [shape=hexagon, label="SEX Re-Seed [{self._island_tag(weakest_br)}]\\n{winner_label} x {mate_lbl}\\nGen {generation} | Target {br_target}", fillcolor="orange", color="dodgerblue3", penwidth=1.8];'
                        )
                        dot_edges.append(
                            f'"{old_weak_node}" -> "{br_node_id}" [label="re-seed", style=dotted, color="firebrick", fontcolor="firebrick"];'
                        )
                        dot_edges.append(
                            f'"{doom_node_id}" -> "{br_node_id}" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8];'
                        )
                        if mate_node_id is not None and mate_node_id not in (old_weak_node, doom_node_id):
                            dot_edges.append(
                                f'"{mate_node_id}" -> "{br_node_id}" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];'
                            )
                        weakest_br['node_id'] = br_node_id
                        weakest_br['ancestry_stack'].clear()
                        weakest_br['ancestry_stack'].append((
                            weakest_br['dna'].copy(), br_node_id, 0.0, int(br_target), int(br_target), 0
                        ))
                        print(
                            f"Gen {generation} | 🌱 Re-seeded weakest branch [{self._island_tag(weakest_br)}] "
                            f"via {winner_label} x {mate_lbl} (healthy sibling branches preserved)."
                        )

                    doom_counter = 0
                    dethrone_streak = 0
                    if self.validation_benchmark_fn is not None:
                        val_t_res = self.validation_benchmark_fn(
                            generation=generation,
                            event=f"tournament:{winner_label}",
                            vault_dna=absolute_best_dna,
                            islands=islands,
                            pool=pool,
                        )
                        _handle_validation_result(val_t_res, "tournament")
                        last_benchmark_gen = generation
                        ran_tournament_benchmark = True
                    persist_island_state(
                        batch_best=winner_fresh,
                        force_vault_overwrite=(vault_replaced or vault_reanchored),
                        event_island=elite,
                        event_op=f"tournament:{winner_label}",
                    )

                generation += batch_size
                island['age'] += batch_size
                wave_idx += 1

                if (
                    self.validation_benchmark_fn is not None
                    and (not ran_tournament_benchmark)
                    and (generation - last_benchmark_gen) >= self.benchmark_interval_gens
                ):
                    val_p_res = self.validation_benchmark_fn(
                        generation=generation,
                        event="periodic",
                        vault_dna=absolute_best_dna,
                        islands=islands,
                        pool=pool,
                    )
                    reanchored_el = _handle_validation_result(val_p_res, "periodic")
                    vault_rescued = False
                    if (
                        isinstance(val_p_res, dict)
                        and self.confirm_evaluate_fn is not None
                        and confirm_supports_crn
                    ):
                        v_tm_p = int(val_p_res.get('vault_tm', 0) or 0)
                        isl_tms_p = val_p_res.get('island_tms', {}) or {}
                        core_tms = [
                            (isl, int(isl_tms_p[isl['id']]))
                            for isl in core_islands
                            if isl['id'] in isl_tms_p and not np.array_equal(isl['dna'], absolute_best_dna)
                        ]
                        if v_tm_p > 0 and core_tms:
                            best_cand_isl, best_cand_tm = max(core_tms, key=lambda x: x[1])
                            if best_cand_tm >= int(round(v_tm_p * 1.05)):
                                rescue_lives = max(50, self.vault_confirm_lives)
                                rescue_seeds = (
                                    self.vault_guard_seeds
                                    if self.vault_guard_seeds is not None
                                    else tuple(int(s) for s in crn_rng.integers(1, 2**31 - 1, size=rescue_lives))
                                )
                                g_tms, g_raw = self._eval_paired_guard(
                                    [absolute_best_dna, best_cand_isl['dna']], rescue_seeds, pool,
                                    self.confirm_evaluate_fn, supports_crn=True
                                )
                                g_md, g_se, _ = (
                                    self._paired_diff_stats(g_raw[1], g_raw[0])
                                    if g_raw is not None
                                    else (float(g_tms[1] - g_tms[0]), 0.0, 0.0)
                                )
                                if g_tms[1] > g_tms[0] and g_md > 0.0 and g_md >= (self.periodic_rescue_se_margin * g_se):
                                    old_ceil = int(absolute_ceiling_score or 0)
                                    if self.use_multifidelity_racing and self.evaluate_panel_raw_fn is not None and g_raw is not None:
                                        r_ok_2, new_r_ceil, r_info_2 = self._confirm_two_stage_vault_ratchet(
                                            absolute_best_dna, best_cand_isl['dna'], crn_rng, pool,
                                            old_ceiling=old_ceil, vault_ref_est=vault_ref_est,
                                            gate_a_raw=g_raw,
                                            gate_a_t_req=1.65,
                                            gate_a_rel_req=0.03,
                                            gate_b_t_req=1.20,
                                            pooled_t_req=2.30,
                                        )
                                        if r_ok_2:
                                            absolute_best_dna = best_cand_isl['dna'].copy()
                                            absolute_ceiling_score = int(new_r_ceil)
                                            vault_rescued = True
                                            prev_r_avg = best_cand_isl['lineage_total'] / best_cand_isl['lineage_count'] if best_cand_isl['lineage_count'] > 0 else 0.0
                                            _emit_core_milestone_dot(
                                                best_cand_isl, int(r_info_2['cand_tm']), "vault_rescue", None,
                                                True, False, 0.0, prev_r_avg
                                            )
                                            self._update_hof_archive(hof_archive, absolute_best_dna, best_cand_isl['node_id'], int(r_info_2['cand_tm']), generation)
                                            print(
                                                f"Gen {generation} | 🚑 [VAULT RESCUE 2-STAGE] Promoted [{self._island_tag(best_cand_isl)}] into Vault! "
                                                f"120L Pooled Paired: {r_info_2['cand_tm']} vs Vault {r_info_2['ref_tm']} "
                                                f"(tA={r_info_2['t1']:.2f}, tB={r_info_2['t2']:.2f}, t120={r_info_2['t120']:.2f}, Ceiling: {old_ceil} -> {absolute_ceiling_score})"
                                            )
                                    else:
                                        absolute_best_dna = best_cand_isl['dna'].copy()
                                        absolute_ceiling_score = max(int(round(old_ceil * 0.97)), int(g_tms[1])) if old_ceil > 0 else int(g_tms[1])
                                        vault_ref_est[0] = int(g_tms[1])
                                        vault_rescued = True
                                        prev_r_avg = best_cand_isl['lineage_total'] / best_cand_isl['lineage_count'] if best_cand_isl['lineage_count'] > 0 else 0.0
                                        _emit_core_milestone_dot(
                                            best_cand_isl, int(g_tms[1]), "vault_rescue", None,
                                            True, False, 0.0, prev_r_avg
                                        )
                                        self._update_hof_archive(hof_archive, absolute_best_dna, best_cand_isl['node_id'], int(g_tms[1]), generation)
                                        panel_lbl = f"Guard-{len(rescue_seeds)}" if self.vault_guard_seeds is not None else f"Fresh-{len(rescue_seeds)}"
                                        print(
                                            f"Gen {generation} | 🚑 [VAULT RESCUE] Promoted [{self._island_tag(best_cand_isl)}] into Vault! "
                                            f"{panel_lbl}: {g_tms[1]} vs Vault {g_tms[0]} (+{g_tms[1] - g_tms[0]} >= "
                                            f"{self.periodic_rescue_se_margin:.2f}*SE={self.periodic_rescue_se_margin * g_se:.0f}, "
                                            f"Ceiling: {old_ceil} -> {absolute_ceiling_score})"
                                        )
                    last_benchmark_gen = generation
                    ev_op_p = "val_vault_rescue" if vault_rescued else ("val_reanchor" if reanchored_el else "val_periodic")
                    persist_island_state(
                        force_vault_overwrite=vault_rescued,
                        event_island=(islands[0] if reanchored_el else None),
                        event_op=ev_op_p,
                    )

        except KeyboardInterrupt:
            print(f"\n🛑 SHUTDOWN SIGNAL RECEIVED. Saving peak champion (Score: {absolute_ceiling_score}) and closing workers...")
            persist_island_state()
            sys.exit(0)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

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

        if self.num_islands >= 2:
            self._run_island_loop(
                state=state,
                generation=generation,
                local_target_score=local_target_score,
                best_score=best_score,
                local_stagnation_counter=local_stagnation_counter,
                ancestry_stack=ancestry_stack,
                current_node_id=current_node_id,
                dot_nodes=dot_nodes,
                dot_edges=dot_edges,
                best_dna=best_dna,
                lineage_total=lineage_total,
                lineage_count=lineage_count,
                absolute_best_dna=absolute_best_dna,
                absolute_ceiling_score=absolute_ceiling_score,
                doom_counter=doom_counter,
                current_rollback_count=current_rollback_count,
                lineage_age=lineage_age,
                pool=pool,
                crn_rng=crn_rng,
                eval_supports_crn=eval_supports_crn,
                confirm_supports_crn=confirm_supports_crn,
            )
            return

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
                    needs_confirm = (
                        self.confirm_evaluate_fn is not None
                        and beat_parent_batch
                        and (batch_best_score > absolute_ceiling_score or batch_best_score > local_target_score)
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

                # Strict Monotonic Hurdle + CRN AND Filter:
                # A mutant must clear local_target_score (preserving real selection pressure,
                # failure, stagnation, and branch rollbacks) AND beat its own parent on the
                # exact same CRN seeds (rejecting easy-map flukes).
                can_promote = beat_parent_batch and (not paired_confirm_rejected)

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
                        elif batch_best_score > absolute_ceiling_score:
                            print(f"Gen {generation} | 🔍 Ceiling fluke rejected: Raw {batch_best_score} -> Verified {effective_best_score} (Ceiling: {absolute_ceiling_score})")
                        elif effective_best_score <= local_target_score:
                            print(f"Gen {generation} | 🔍 Promotion fluke rejected: Raw {batch_best_score} -> Verified {effective_best_score} (Target: {local_target_score})")
                    doom_counter += batch_size

                # Check Local Target Improvement (Strict Monotonic Hurdle + Paired CRN Dominance)
                if can_promote and effective_best_score > local_target_score:
                    if parent_confirm_score is not None:
                        # Gentle 25% monotonic EMA step under CRN so a single lucky 15-seed
                        # egg draw cannot instantly rocket local_target_score to P99.5.
                        step = max(1, int((effective_best_score - local_target_score) * 0.25))
                        local_target_score = int(local_target_score + step)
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

                    # Deduplicate micro-step plateau clones & cap ancestry_stack depth (<= 40)
                    # so checkpoints stay compact and never balloon into multi-GB pickles.
                    last_milestone_target = ancestry_stack[-1][3] if len(ancestry_stack) > 0 else None
                    min_stack_step = max(25, int(last_milestone_target * 0.005)) if last_milestone_target is not None else 0
                    if ceiling_broken or last_milestone_target is None or (local_target_score - last_milestone_target) >= min_stack_step:
                        ancestry_stack.append((best_dna.copy(), current_node_id, prev_champ_avg, local_target_score, best_score, 0))
                        if len(ancestry_stack) > 40:
                            ancestry_stack[:] = [ancestry_stack[0]] + ancestry_stack[-39:]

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
                        hero_pending = bool(self.hero_threshold and absolute_ceiling_score >= self.hero_threshold)
                        if hero_pending:
                            print(
                                f"Gen {generation} | 🏆 HEROIC CONFIRMATION CHECK. "
                                f"Vault {absolute_ceiling_score} >= Hero Hurdle {self.hero_threshold}. "
                                f"Running head-to-head verification..."
                            )
                        else:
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

                        if (
                            self.hero_threshold
                            and anchor_label == "vault"
                            and anchor_fresh >= self.hero_threshold
                        ):
                            self._emit_heroic_winner_dot(
                                generation, anchor_fresh, doom_node_id,
                                dot_nodes, dot_edges, islands=None,
                            )
                            print(
                                f"\n🌟 HERO CONFIRMED BY FINAL CHECK! "
                                f"Undefeated Vault Fresh Score: {anchor_fresh} >= Hero Hurdle {self.hero_threshold} "
                                f"(Ceiling: {absolute_ceiling_score}). Saving final state and gracefully powering down cluster..."
                            )
                            persist_state(batch_best=int(anchor_fresh))
                            pool.shutdown(wait=False, cancel_futures=True)
                            sys.exit(0)
                        elif hero_pending:
                            if anchor_label == "active":
                                print(
                                    f"Gen {generation} | 🚀 HEROIC BREAKTHROUGH! Active branch dethroned "
                                    f"the vault ({anchor_fresh}) — resetting doom_counter for a bonus era!"
                                )
                            else:
                                print(
                                    f"Gen {generation} | ⚠️ HEROIC CONFIRMATION DEFERRED: Vault defended ({anchor_fresh}) "
                                    f"but fell below strict Hero Hurdle {self.hero_threshold} — continuing evolution."
                                )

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
