import numpy as np
from config import *
from worm_engine import WormEnvironment

def run_audit():
    print("🔬 Loading Immortal DNA...")
    try:
        data = np.load("immortal_worm.npz")
        immortal_dna = data['weights']
    except FileNotFoundError:
        print("Error: immortal_worm.npz not found.")
        return

    # Instantiate the sterile environment
    env = WormEnvironment(immortal_dna)
    
    with open("immortal_autopsy.txt", "w") as f:
        f.write("=== IMMORTAL WORM METABOLIC AUTOPSY ===\n")
        f.write(f"DNA Array Length: {len(immortal_dna)}\n")
        f.write("-" * 50 + "\n")
        
        for frame in range(1, 100001):
            is_dead, death_reason, meal = env.step(phase_2_unlocked=False, fast_mode=True)
            
            # We log frame 1, every 5000th frame, and any major biological events
            if frame % 5000 == 0 or frame == 1 or meal or np.isnan(env.health).any():
                f.write(f"\n[Frame {frame:06d}]\n")
                f.write(f"  Stomach: {env.stomach:.2f} / {env.max_stomach:.2f}\n")
                f.write(f"  Health (Min/Max): {np.min(env.health):.6f} / {np.max(env.health):.6f}\n")
                f.write(f"  Dead Nodes: {np.sum(env.health <= 0)} / 64\n")
                
                # Check the exact health of the Motor outputs
                f.write(f"  Motor Healths: {env.health[MOTOR_NODES]}\n")
                
                if meal:
                    f.write("  >>> 🟢 ANOMALY: MEAL EATEN!\n")
                    
                # The Smoking Gun: NaN Propagation
                if np.isnan(env.health).any():
                    f.write("  >>> 🔴 FATAL MATH ERROR: NaN DETECTED IN BRAIN TISSUE!\n")
                    break
                    
            if is_dead:
                f.write(f"\n>>> 💀 WORM DIED AT FRAME {frame} ({death_reason})\n")
                break
                
        if not is_dead:
            f.write("\n>>> 🏆 WORM SURVIVED 100,000 FRAMES. IMMORTALITY CONFIRMED.\n")

    print("✅ Autopsy complete! Please share the contents of immortal_autopsy.txt")

if __name__ == '__main__':
    run_audit()
