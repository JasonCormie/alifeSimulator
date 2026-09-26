import pickle
import numpy as np
import os
import argparse

def analyze_pickle(tier_id):
    state_file = f"champions/tier_{tier_id}_state.pkl"
    npz_file = f"champions/tier_{tier_id}_best.npz"

    if not os.path.exists(state_file):
        print(f"❌ Could not find {state_file}. Is Tier {tier_id} running?")
        return

    print("=" * 50)
    print(f"📊 EVOLUTIONARY STATE ANALYSIS: TIER {tier_id}")
    print("=" * 50)

    try:
        with open(state_file, 'rb') as f:
            data = pickle.load(f)
            
        # Extract variables from dictionary
        generation = data.get('generation', 0)
        stagnation_counter = data.get('stagnation_counter', 0)
        ancestry_stack = data.get('ancestry_stack', [])
            
        best_score = 0
        if os.path.exists(npz_file):
            npz_data = np.load(npz_file)
            best_score = int(npz_data['time'])

        print("\n🟢 --- CURRENT VITALS ---")
        print(f"  Generation:        {generation}")
        print(f"  Triathlon Minimum: {best_score} frames (Champion's worst run)")
        print(f"  Stagnation Clock:  {stagnation_counter} / 2000 (Approaching cull?)")

        rollbacks = sum(1 for i in range(1, len(ancestry_stack)) if ancestry_stack[i][1] < ancestry_stack[i-1][1])
        new_bloodlines = sum(1 for i in range(1, len(ancestry_stack)) if ancestry_stack[i][1] > ancestry_stack[i-1][1] and "stag" in str(ancestry_stack[i-1][0]))

        print("\n📈 --- HISTORICAL TRENDS ---")
        print(f"  Total Champion Milestones: {len(ancestry_stack)}")
        print(f"  Total Rollbacks: {rollbacks}")
        print(f"  Extinction Events: {new_bloodlines}")

    except Exception as e:
        print(f"Error parsing state: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to analyze.")
    args = parser.parse_args()
    analyze_pickle(args.tier)
