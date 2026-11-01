# systems/telemetry.py
import numpy as np
import os

class TelemetryLogger:
    """
    DIAGNOSTIC TELEMETRY SUITE:
    Real-time neurochemical, metabolic, and gradient telemetry engine.
    
    Capabilities:
    1. Domain-specific Excitation-to-Inhibition (E/I) ratios, ambient GABA saturation,
       and local [Ca2+]d transients to diagnose and prevent runaway excitotoxicity early.
    2. Synaptic weight delta gradients (ΔW) across layers to monitor weight stability,
       exploding gradients, or NaN/Inf state corruption.
    3. Localized ATP depletion per node and domain-level Astrocyte Capitalism balance
       auditing metabolic burn against survival rewards.
    4. Backwards-compatible chemical logging interface for visualizer HUD.
    """

    def __init__(self, filename="chem_log.csv", diag_filename="diagnostic_telemetry.csv", csv_path=None):
        if csv_path is not None:
            filename = csv_path
        self.filename = filename
        self.diag_filename = diag_filename
        self.weights_snapshot = None
        self.excitotoxicity_warnings = []
        self.gradient_warnings = []

    @property
    def prev_weights(self):
        return self.weights_snapshot

    @prev_weights.setter
    def prev_weights(self, val):
        self.weights_snapshot = val

        # 1. Initialize Legacy Chemical Log Header
        if not os.path.exists(self.filename):
            with open(self.filename, "w") as f:
                f.write("Frame,Domain,Dopamine,Serotonin,Avg_Calcium,Avg_Trace,Health\n")

        # 2. Initialize Comprehensive Diagnostic Telemetry Log Header
        if not os.path.exists(self.diag_filename):
            with open(self.diag_filename, "w") as f:
                f.write(
                    "Frame,Domain,Domain_Name,EI_Ratio,Ambient_GABA,GABA_Sat,Avg_Ca,Max_Ca,"
                    "Excitotoxic_Risk,Max_Delta_W,Mean_Delta_W,Grad_Norm_L2,Domain_ATP_Burn,"
                    "Astro_Balance,Living_Nodes\n"
                )

    def log_chemical_state(self, env, frames_lived, num_domains, blueprint):
        """Called by headless.py or headed.py every N frames (legacy compatibility)."""
        with open(self.filename, "a") as log_file:
            for d in range(num_domains):
                start_idx = blueprint.domain_offsets[d]
                end_idx = blueprint.domain_offsets[d + 1] if d + 1 < num_domains else blueprint.num_neurons
                domain_nodes = blueprint.flat_domains[start_idx:end_idx]

                if len(domain_nodes) > 0:
                    avg_calc = float(np.mean(env.calcium[domain_nodes]))
                    avg_trace = float(np.mean(env.node_traces[domain_nodes]))
                    avg_health = float(np.mean(env.neuron_health[domain_nodes]))

                    log_file.write(
                        f"{frames_lived},{d},{env.dopamine[d]:.4f},{env.serotonin[d]:.4f},"
                        f"{avg_calc:.4f},{avg_trace:.4f},{avg_health:.4f}\n"
                    )

    def compute_domain_ei_ratios(self, env, blueprint):
        """
        Calculates domain-specific Excitation-to-Inhibition (E/I) ratios,
        ambient GABA saturation, and local [Ca2+]d transients.
        """
        num_domains = blueprint.num_domains
        domain_diagnostics = []
        self.excitotoxicity_warnings.clear()

        # Apoptosis threshold from physio_dna or default
        p_apoptosis = env.physio_dna[9] if hasattr(env, 'physio_dna') and len(env.physio_dna) > 9 else 2.0

        for d in range(num_domains):
            start_idx = blueprint.domain_offsets[d]
            end_idx = blueprint.domain_offsets[d + 1] if d + 1 < num_domains else blueprint.num_neurons
            domain_nodes = blueprint.flat_domains[start_idx:end_idx]
            d_name = blueprint.domain_labels[d] if d < len(blueprint.domain_labels) else f"DOM_{d}"

            if len(domain_nodes) == 0:
                continue

            node_acts = env.activations[domain_nodes]
            node_signs = blueprint.node_signs[domain_nodes]
            node_calc = env.calcium[domain_nodes]
            node_health = env.neuron_health[domain_nodes]

            # Separate excitatory and inhibitory activity
            excitatory_act = float(np.sum(node_acts[node_signs > 0]))
            inhibitory_act = float(np.sum(node_acts[node_signs < 0]))
            amb_gaba = float(env.ambient_gaba[d])
            gaba_sat = min(1.0, amb_gaba / max(1e-4, blueprint.max_astrocyte_gaba))

            # E/I ratio accounting for both local interneuron inhibition and ambient GABA
            ei_ratio = (excitatory_act + 1e-4) / (inhibitory_act + amb_gaba + 1e-4)

            avg_ca = float(np.mean(node_calc))
            max_ca = float(np.max(node_calc))
            living_count = int(np.sum(node_health > 0.0))

            # Excitotoxicity Early-Warning Risk Flag
            is_risk = False
            risk_level = "NORMAL"
            if max_ca >= (p_apoptosis * 0.85):
                is_risk = True
                risk_level = "CRITICAL_CALCIUM"
                self.excitotoxicity_warnings.append((d, d_name, max_ca, ei_ratio, "RUNAWAY_CALCIUM"))
            elif ei_ratio > 10.0 and max_ca > 0.80:
                is_risk = True
                risk_level = "HIGH_EI_IMBALANCE"
                self.excitotoxicity_warnings.append((d, d_name, max_ca, ei_ratio, "HIGH_EI_IMBALANCE"))

            domain_diagnostics.append({
                "domain_idx": d,
                "domain_name": d_name,
                "ei_ratio": ei_ratio,
                "excitatory_act": excitatory_act,
                "inhibitory_act": inhibitory_act,
                "ambient_gaba": amb_gaba,
                "gaba_saturation": gaba_sat,
                "avg_ca": avg_ca,
                "max_ca": max_ca,
                "risk_level": risk_level,
                "living_nodes": living_count,
                "total_nodes": len(domain_nodes)
            })

        global_max_ca = max([d["max_ca"] for d in domain_diagnostics]) if domain_diagnostics else 0.0
        return domain_diagnostics, global_max_ca

    def compute_weight_gradients(self, env_or_weights):
        """
        Monitors synaptic weight delta gradients (ΔW) across layers to diagnose
        exploding weights, NaN array states, or vanishing plasticity.
        """
        if hasattr(env_or_weights, 'weights'):
            curr_weights = env_or_weights.weights
        else:
            curr_weights = env_or_weights
        self.gradient_warnings.clear()

        # Check for NaN / Inf corruption
        is_nan = bool(np.isnan(curr_weights).any())
        is_inf = bool(np.isinf(curr_weights).any())
        if is_nan or is_inf:
            self.gradient_warnings.append("NAN_INF_DETECTED")

        if self.prev_weights is None or len(self.prev_weights) != len(curr_weights):
            self.prev_weights = np.copy(curr_weights)
            return {
                "max_delta_w": 0.0,
                "mean_delta_w": 0.0,
                "grad_norm_l2": 0.0,
                "max_abs_w": float(np.max(np.abs(curr_weights))),
                "is_exploding": False,
                "is_nan_inf": is_nan or is_inf
            }

        delta_w = curr_weights - self.prev_weights
        abs_delta_w = np.abs(delta_w)

        max_delta = float(np.max(abs_delta_w))
        mean_delta = float(np.mean(abs_delta_w))
        grad_norm_l2 = float(np.linalg.norm(delta_w))
        max_abs_w = float(np.max(np.abs(curr_weights)))

        # Exploding Gradient Check (> 0.5 per frame or weights exceeding boundary +/- 2.0)
        is_exploding = bool(max_delta > 0.50 or max_abs_w > 2.0001)
        if is_exploding:
            self.gradient_warnings.append(f"EXPLODING_GRADIENT (max_delta={max_delta:.4f}, max_w={max_abs_w:.4f})")

        # Update cache snapshot
        self.prev_weights = np.copy(curr_weights)

        return {
            "max_delta_w": max_delta,
            "mean_delta_w": mean_delta,
            "max_delta": max_delta,
            "mean_delta": mean_delta,
            "grad_norm_l2": grad_norm_l2,
            "max_abs_w": max_abs_w,
            "is_exploding": is_exploding,
            "exploding_weights": is_exploding,
            "is_nan_inf": is_nan or is_inf,
            "nan_inf_found": is_nan or is_inf
        }

    def compute_localized_atp_burn(self, env, blueprint):
        """
        Audits localized ATP depletion per node and Astrocyte Capitalism balance:
        verifies that metabolic energy burn is balanced against survival rewards.
        """
        num_neurons = blueprint.num_neurons
        num_domains = blueprint.num_domains
        p_astro_cost = env.physio_dna[4] if hasattr(env, 'physio_dna') and len(env.physio_dna) > 4 else 0.05
        decay_rate = blueprint.decay_rate
        p_heal_mult = env.physio_dna[5] if hasattr(env, 'physio_dna') and len(env.physio_dna) > 5 else 10.0

        # Per-node metabolic burn: spike action cost + calcium fatigue maintenance
        node_atp_burn = (env.activations * p_astro_cost) + (env.neuron_fatigue * 0.01)

        domain_atp_summary = []
        for d in range(num_domains):
            start_idx = blueprint.domain_offsets[d]
            end_idx = blueprint.domain_offsets[d + 1] if d + 1 < num_domains else num_neurons
            domain_nodes = blueprint.flat_domains[start_idx:end_idx]
            d_name = blueprint.domain_labels[d] if d < len(blueprint.domain_labels) else f"DOM_{d}"

            if len(domain_nodes) == 0:
                continue

            # Total energy consumed in domain this frame
            domain_burn = float(np.sum(node_atp_burn[domain_nodes]))
            
            # Astrocyte trophic heal reward supplied to domain
            domain_demand = float(np.sum(env.node_traces[domain_nodes]))
            trophic_reward = domain_demand * (decay_rate * p_heal_mult)
            
            # Astrocyte Balance = Trophic Benefit - Metabolic Burn
            astro_balance = trophic_reward - domain_burn

            domain_atp_summary.append({
                "domain_idx": d,
                "domain_name": d_name,
                "domain_atp_burn": domain_burn,
                "trophic_reward": trophic_reward,
                "astro_balance": astro_balance,
                "mean_node_burn": float(np.mean(node_atp_burn[domain_nodes]))
            })

        max_node_idx = int(np.argmax(node_atp_burn))
        return {
            "total_nodes": num_neurons,
            "total_atp_burn": float(np.sum(node_atp_burn)),
            "mean_atp_burn": float(np.mean(node_atp_burn)),
            "max_node_burn": float(np.max(node_atp_burn)),
            "max_atp_burn": float(np.max(node_atp_burn)),
            "max_node_idx": max_node_idx,
            "domain_summaries": domain_atp_summary
        }

    def log_diagnostic_frame(self, env, blueprint, frames_lived=0, frame=None):
        """
        Executes complete diagnostic pipeline:
        Records domain E/I ratios, [Ca2+]d transients, ΔW gradients, and ATP burn to CSV.
        """
        if frame is not None:
            frames_lived = frame
        ei_metrics, global_max_ca = self.compute_domain_ei_ratios(env, blueprint)
        grad_metrics = self.compute_weight_gradients(env)
        atp_metrics = self.compute_localized_atp_burn(env, blueprint)

        atp_by_domain = {item["domain_idx"]: item for item in atp_metrics["domain_summaries"]}

        with open(self.diag_filename, "a") as f:
            for d_info in ei_metrics:
                d = d_info["domain_idx"]
                atp_info = atp_by_domain.get(d, {"domain_atp_burn": 0.0, "astro_balance": 0.0})

                f.write(
                    f"{frames_lived},{d},{d_info['domain_name']},"
                    f"{d_info['ei_ratio']:.4f},{d_info['ambient_gaba']:.4f},{d_info['gaba_saturation']:.4f},"
                    f"{d_info['avg_ca']:.4f},{d_info['max_ca']:.4f},{d_info['risk_level']},"
                    f"{grad_metrics['max_delta_w']:.6f},{grad_metrics['mean_delta_w']:.6f},"
                    f"{grad_metrics['grad_norm_l2']:.6f},{atp_info['domain_atp_burn']:.6f},"
                    f"{atp_info['astro_balance']:.6f},{d_info['living_nodes']}\n"
                )

        return {
            "ei_metrics": ei_metrics,
            "gradient_metrics": grad_metrics,
            "atp_metrics": atp_metrics,
            "excitotoxicity_warnings": list(self.excitotoxicity_warnings),
            "gradient_warnings": list(self.gradient_warnings),
            "excitotoxicity_alert": len(self.excitotoxicity_warnings) > 0
        }
