# Milestone 2: Multi-Core Population Saturation & Full Curriculum Plan

### 1. The Core Question: Do We Just Run, or Make Changes?

**Direct Answer:** Do not start an unattended Tier $0\text{--}5$ cycle immediately without making **two small operational verifications**:

1. **Verify Scaling on Your Machine (Run `bench_scaling.py`):**
   * Before committing hours to training, verify how many candidate evaluations per second your machine actually pushes at $1, 2, 4, 8, \dots$ workers.
   * If scaling is $>75\%$ linear, your thread pool is fully unblocked by the zero-allocation refactor.

2. **Check the Batch Sizing in `UniversalEvolutionEngine`:**
   * If your CPU has 16 or 32 threads, but the evolutionary engine generates batches of only 8 candidates per step, half your CPU cores will sit idle between generations.
   * Ensure `batch_size >= num_worker_threads` so every core has work during every generational iteration.

---

### 2. Operational Checklist Before Launching Tier 0-5

| Step | Action | Command / Target | Purpose |
| :--- | :--- | :--- | :--- |
| **Step 1** | Run Scaling Audit | `python3 bench_scaling.py --tier 0 --evals 32` | Confirm linear speedup across CPU cores |
| **Step 2** | Verify Batch Sizing | Check `UniversalEvolutionEngine` batch parameter | Guarantee 100% core occupancy |
| **Step 3** | Launch Tier 0 Run | `python3 runners/headless.py --tier 0` | Begin unsupervised phylogenetic training |
| **Step 4** | Monitor Lineage Log | `python3 plot_evolution.py --tier 0` | Observe median fitness hurdles and hero promotion |

---

### 3. Curriculum Progression Dynamics (What to Expect)

* **Tier 0 (Forager):** Should resolve quickly (thousands of frames). The worm only needs to steer toward food without predator pressure.
* **Tier 1 (Gait Optimization):** CPG oscillator activates. Organisms develop rhythmic propulsion.
* **Tier 2 (Bumper Cars):** Touch and pain sensors activate. Starting yolk drops to 4,000; the organism must bounce off boundaries.
* **Tier 3 (Resource Management):** Hunger and satiety latches unlock. Energy consumption must balance with foraging speed.
* **Tier 4 (The Prey):** 10 birds spawn. Amygdala activates. Scores will temporarily dip as the network adapts to trauma signals and flight behavior.
* **Tier 5 (Social Kin):** Kin bot tracking unlocks. Final stabilization stage.
