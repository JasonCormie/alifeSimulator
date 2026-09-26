import os
import numpy as np

# ==========================================
# 🧬 NEURO-GLIAL WORM: MASTER CONFIGURATION
# ==========================================

# --- FILE PATHS ---
CHAMPIONS_DIR = "champions"
DEBUG_FILE = "worm_debug_log.txt"

# --- ENABLE/DISABLE DEEP STATE LOGGING ---
ENABLE_DEEP_LOGGING = True


# --- EVOLUTION & GENETICS ---
OPTIMAL_WORKERS = max(1, os.cpu_count() - 1) 
OPTIMAL_WORKERS = os.cpu_count()  
POPULATION_SIZE = OPTIMAL_WORKERS
