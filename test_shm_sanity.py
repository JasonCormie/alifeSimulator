import numpy as np
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE, MAX_AXON_VIS

def test_shm_pipeline():
    test_id = 999
    print(f"🧪 [Test 1] Allocating Shared Memory for Test ID #{test_id}...")
    
    # 1. Producer allocates SHM (as Gateway will do)
    producer_ctx = OrganismSharedMemory(client_id=test_id, create=True)
    
    # 2. Consumer attaches to existing SHM (as Workers will do)
    consumer_ctx = OrganismSharedMemory(client_id=test_id, create=False)
    
    print("✅ Producer and Consumer attached to identical POSIX memory blocks.")

    # 3. Test Ingress Ring Buffer writes & delayed reads
    test_ticks = 32
    axonal_delay = 2  # τ = 2 frames
    
    for t in range(test_ticks):
        w_idx = t % RING_BUFFER_DEPTH
        
        # Producer writes sensory tick metadata
        producer_ctx.sensory_ring[w_idx, 0] = float(t)
        producer_ctx.sensory_ring[w_idx, 2] = 100.0 + t  # Mock X coord
        producer_ctx.axon_vis_ring[w_idx, 0] = float(t * 10)  # Mock axonal spike
        
        # Consumer verifies immediate sensory frame t
        read_tick = consumer_ctx.sensory_ring[w_idx, 0]
        assert read_tick == float(t), f"Immediate read failed at frame {t}"
        
        # Consumer verifies delayed axonal projection (t - τ)
        if t >= axonal_delay:
            delay_idx = (t - axonal_delay) % RING_BUFFER_DEPTH
            delayed_val = consumer_ctx.axon_vis_ring[delay_idx, 0]
            expected_val = float((t - axonal_delay) * 10)
            assert delayed_val == expected_val, (
                f"Axonal delay mismatch at t={t}: got {delayed_val}, expected {expected_val}"
            )

    print(f"✅ Verified {test_ticks} frames of circular ring-buffer indexing and axonal delay tracking.")

    # 4. Clean up POSIX handles
    consumer_ctx.close()
    producer_ctx.close()
    producer_ctx.unlink()
    print("🧹 Shared memory segments successfully closed and unlinked.\n")

if __name__ == "__main__":
    test_shm_pipeline()
