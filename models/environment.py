# models/environment.py
import numpy as np
import math

class EnvironmentBlueprint:
    def __init__(self, width=1000.0,height=1000, num_foods=5, num_birds=10,  max_life_frames=20000, bird_kill_distance=20):
        self.width = width
        self.height = height
        self.num_foods = num_foods
        self.num_birds = num_birds
#        self.birds_state = np.zeros(num_birds)
        self.bird_kill_distance = bird_kill_distance
        self.max_life_frames = max_life_frames

        orbital_radius = 600
        # Inside env.step() or your main environment loop:
        # 3000 frames per 24h solar day/night cycle (125.0 frames/hour):
        # ~2000 frames habitual diurnal wakefulness + ~1000 frames consolidated nocturnal sleep
        # (aligning first nocturnal sleep onset cleanly past the frame-1500 Late Cull).
        cycle_speed = (2.0 * math.pi) / 3000.0
        
        # --- NEW THERMODYNAMIC PARAMETERS ---
        base_temp = 10.0       # Minimum ambient temperature at midnight (10°C)
        temp_amplitude = 20.0  # Maximum temperature added at high noon (peaks at 30°C)
        
        # Define the Laws of Physics as a static Numba array
        # [0]: Smell Falloff, [1]: Eat Dist, [2]: Bird Kill Dist, [3]: Bird Aware Dist, [4]: Cycles per day, [5] Suns orbital radius, [6]: Base Temp, [7]: Temp Amplitude
        


        # Smell Falloff = 50.0 px (matches OrganismBlueprint default and maximizes stereo nostril L-R gradient across 30-300 px)
        self.env_params = np.array([50.0,15.0,20.0,100.0, cycle_speed, orbital_radius, base_temp, temp_amplitude], dtype=np.float64)




