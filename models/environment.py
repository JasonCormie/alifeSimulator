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
        # Assuming 2000 frames is a full day/night cycle
        cycle_speed = (2.0 * math.pi) / 2000.0
        
        # --- NEW THERMODYNAMIC PARAMETERS ---
        base_temp = 10.0       # Minimum ambient temperature at midnight (10°C)
        temp_amplitude = 20.0  # Maximum temperature added at high noon (peaks at 30°C)
        
        # Define the Laws of Physics as a static Numba array
        # [0]: Smell Falloff, [1]: Eat Dist, [2]: Bird Kill Dist, [3]: Bird Aware Dist, [4]: Cycles per day, [5] Suns orbital radius, [6]: Base Temp, [7]: Temp Amplitude
        


        # CHANGED: Smell Falloff from 50.0 -> 300.0 so the gradient reaches across the map!
        #We SHOULD really calculate Smell Falloff based on nostril spacing, reset to 12
        self.env_params = np.array([12.0,15.0,20.0,100.0, cycle_speed, orbital_radius, base_temp, temp_amplitude], dtype=np.float64)




