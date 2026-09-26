# systems/telemetry.py
import numpy as np
import os

class TelemetryLogger:
    def __init__(self, filename="chem_log.csv"):
        self.filename = filename
        # Initialize file headers if it doesn't exist
        if not os.path.exists(self.filename):
            with open(self.filename, "w") as f:
                f.write("Frame,Domain,Dopamine,Serotonin,Avg_Calcium,Avg_Trace,Health\n")

    def log_chemical_state(self, env, frames_lived, num_domains, blueprint):
        """Called by headless.py or headed.py every N frames, NOT by the simulator"""
        with open(self.filename, "a") as log_file:
            for d in range(num_domains):
                start_idx = blueprint.domain_offsets[d]
                end_idx = blueprint.domain_offsets[d+1] if d+1 < num_domains else blueprint.num_neurons
                domain_nodes = blueprint.flat_domains[start_idx:end_idx]
                
                if len(domain_nodes) > 0:
                    avg_calc = float(np.mean(env.calcium[domain_nodes]))
                    avg_trace = float(np.mean(env.traces[domain_nodes]))
                    avg_health = float(np.mean(env.neuron_health[domain_nodes]))
                    
                    log_file.write(f"{frames_lived},{d},{env.dopamine[d]:.4f},{env.serotonin[d]:.4f},{avg_calc:.4f},{avg_trace:.4f},{avg_health:.4f}\n")
