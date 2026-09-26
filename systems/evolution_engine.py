import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import sys

class UniversalEvolutionEngine:
    def __init__(self, 
                 evaluate_fn, 
                 mutate_fn, 
                 load_state_fn, 
                 save_state_fn,
                 population_size=None,
                 fitness_baseline=200,
                 base_patience=10,
                 max_doom_patience=1000,
                 hero_threshold=None,
                 score_threshold=0):
        
        # Injected Domain Functions
        self.evaluate_fn = evaluate_fn
        self.mutate_fn = mutate_fn
        self.load_state_fn = load_state_fn
        self.save_state_fn = save_state_fn
        
        # Engine Hyperparameters
        self.population_size = population_size or max(1, mp.cpu_count() - 1)
        self.fitness_baseline = fitness_baseline
        self.base_patience = base_patience
        self.max_doom_patience = max_doom_patience
        self.hero_threshold = hero_threshold
        self.score_threshold = score_threshold

    def run(self):
        print("================================================")
        print("🚀 INITIALIZING UNIVERSAL EVOLUTION ENGINE")
        print("================================================")

        # 1. Blindly load state via wrapper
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

        best_score = local_target_score
        
        # Initialize Absolute Vault & Doom Trackers
        absolute_ceiling_score = local_target_score
        absolute_best_dna = best_dna.copy()
        doom_counter = 0
        current_rollback_count = 0
        lineage_age = 0

        pool = ProcessPoolExecutor(max_workers=self.population_size)
        foundation_dna = best_dna.copy()

        try:
            while True:
                # 2. Spawn agnostic children
                population_dna = [self.mutate_fn(best_dna) for _ in range(self.population_size)]

                # 3. Evaluate blindly (Black Box triathlon across parallel processes)
                batch_scores = list(pool.map(self.evaluate_fn, population_dna))
                batch_size = len(batch_scores) 

                lineage_total += sum(batch_scores)
                lineage_count += len(batch_scores)
                
                batch_best_score = max(batch_scores)
                best_child_idx = batch_scores.index(batch_best_score)
                batch_best_dna = population_dna[best_child_idx]

                # =========================================================
                # 4. EVOLUTION LOGIC
                # =========================================================

                # Track Absolute Ceiling
                if batch_best_score > absolute_ceiling_score:
                    print(f"Gen {generation} | 🏆 SHATTERED THE CEILING! New Absolute High: {batch_best_score}")
                    absolute_ceiling_score = batch_best_score
                    absolute_best_dna = batch_best_dna.copy()
                    doom_counter = 0
                else:
                    doom_counter += batch_size

                # Check Local Target Improvement (New Champion)
                if batch_best_score > local_target_score:
                    local_target_score = int(local_target_score + ((batch_best_score - local_target_score) / 2.0))
                    
                    if batch_best_score > best_score:
                        best_score = batch_best_score
                        
                    best_dna = batch_best_dna.copy()
                    local_stagnation_counter = 0
                    prev_champ_avg = lineage_total / lineage_count if lineage_count > 0 else 0
                    
                    print(f"Gen {generation} | *** SCORE: {batch_best_score} | EMA Target: {local_target_score} | Era Avg: {int(prev_champ_avg)} ***")
                
                    new_node_id = f"champ_{generation}"
                    dot_nodes.append(f'"{new_node_id}" [label="Gen {generation}\\nScore {batch_best_score}", fillcolor="lightgreen"];')
                    dot_edges.append(f'"{current_node_id}" -> "{new_node_id}";')
                    current_node_id = new_node_id
                    
                    # Fresh champion enters with 0 rollback fatigue
                    current_rollback_count = 0 
                    ancestry_stack.append((best_dna.copy(), current_node_id, prev_champ_avg, local_target_score, best_score, 0))

                    # Save state BEFORE zeroing the counters so telemetry captures actual averages
                    self.save_state_fn({
                        'generation': generation, 'local_target_score': local_target_score, 
                        'local_stagnation_counter': local_stagnation_counter, 'ancestry_stack': ancestry_stack, 
                        'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 
                        'best_dna': best_dna, 'lineage_total': lineage_total, 'lineage_count': lineage_count
                    })

                    lineage_total, lineage_count = 0.0, 0
                else:
                    # Dynamically scale patience
                    scaled_local_patience = min(self.max_doom_patience, self.base_patience + (local_target_score // 100))
                    current_local_patience = scaled_local_patience * 2 if local_target_score > self.score_threshold else scaled_local_patience
                
                    if current_rollback_count > 0:
                        current_local_patience = max(1, current_local_patience // (2 ** current_rollback_count))
                
                    current_avg = int(lineage_total / lineage_count) if lineage_count > 0 else 0
                
                    # Catastrophic Failure Strike System
                    if local_target_score > 300 and batch_best_score < (local_target_score * 0.25):
                        local_stagnation_counter += max(2, current_local_patience / 100)
                    else:
                        local_stagnation_counter += batch_size
                
                    print(f"Gen {generation} (Age {lineage_age}) | Best: {batch_best_score} (Target {local_target_score}) | Stag: {local_stagnation_counter:.2f}/{current_local_patience} | Doom: {doom_counter}/{self.max_doom_patience} | Era Avg: {current_avg}")
                
                    # EVENT A: LINEAGE DOOMED
                    if doom_counter > self.max_doom_patience:       
                        if self.hero_threshold and absolute_ceiling_score >= self.hero_threshold:
                            print("\n🌟 HERO INSTANTIATED! Saving final state and gracefully powering down cluster...")
                            self.save_state_fn({
                                'generation': generation, 'local_target_score': local_target_score, 
                                'local_stagnation_counter': local_stagnation_counter, 'ancestry_stack': ancestry_stack, 
                                'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 
                                'best_dna': absolute_best_dna, 'lineage_total': lineage_total, 'lineage_count': lineage_count
                            })
                            pool.shutdown(wait=False, cancel_futures=True)
                            sys.exit(0)
                            
                        print(f"Gen {generation} | 💀 LINEAGE DOOMED. Failed to beat Absolute {absolute_ceiling_score}.")
                        
                        if len(ancestry_stack) < 4:
                            print(f"Gen {generation} | 🛡️ FOUNDATION PROTECTED. Puncturing the baseline hurdle!")
                            best_dna = foundation_dna.copy()
                            new_hurdle = max(self.fitness_baseline, int(absolute_ceiling_score * 0.8))
                            current_node_id = f"root_puncture_{generation}"
                            dot_nodes.append(f'"{current_node_id}" [label="Hurdle Punctured\\nGen {generation}", fillcolor="orange"];')
                            absolute_ceiling_score = local_target_score = best_score = new_hurdle
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                        else:
                            prune_index = len(ancestry_stack) // 2 
                            safe_data = ancestry_stack[prune_index]
                            best_dna = safe_data[0].copy()
                            current_node_id = safe_data[1]
                            local_target_score = safe_data[3]
                            best_score = safe_data[4]
                            ancestry_stack = ancestry_stack[:prune_index]
                            
                            doom_node_id = f"doom_{generation}"
                            dot_nodes.append(f'"{doom_node_id}" [label="Deep Prune\\nGen {generation}", fillcolor="purple"];')
                            dot_edges.append(f'"{current_node_id}" -> "{doom_node_id}";')
                            current_node_id = doom_node_id

                        local_stagnation_counter = doom_counter = current_rollback_count = 0
                        
                        self.save_state_fn({
                            'generation': generation, 
                            'local_target_score': local_target_score, 
                            'local_stagnation_counter': local_stagnation_counter, 
                            'ancestry_stack': ancestry_stack, 
                            'current_node_id': current_node_id, 
                            'dot_nodes': dot_nodes, 
                            'dot_edges': dot_edges, 
                            'best_dna': best_dna, 
                            'lineage_total': lineage_total, 
                            'lineage_count': lineage_count
                        })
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
                            self.save_state_fn({
                                'generation': generation, 'local_target_score': local_target_score, 
                                'local_stagnation_counter': local_stagnation_counter, 'ancestry_stack': ancestry_stack, 
                                'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 
                                'best_dna': best_dna, 'lineage_total': lineage_total, 'lineage_count': lineage_count
                            })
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
                            
                            absolute_ceiling_score = local_target_score = best_score = new_hurdle
                            local_stagnation_counter = doom_counter = current_rollback_count = 0
                            
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                            
                            self.save_state_fn({
                                'generation': generation, 'local_target_score': local_target_score, 
                                'local_stagnation_counter': local_stagnation_counter, 'ancestry_stack': ancestry_stack, 
                                'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 
                                'best_dna': best_dna, 'lineage_total': lineage_total, 'lineage_count': lineage_count
                            })
                            lineage_total = lineage_count = lineage_age = 0

                generation += batch_size
                lineage_age += batch_size

        except KeyboardInterrupt:
            print("\n🛑 SHUTDOWN SIGNAL RECEIVED. Gracefully closing workers...")
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(0)
