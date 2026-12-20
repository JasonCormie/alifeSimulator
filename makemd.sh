#!/bin/bash

OUTPUT_FILE="combined.md"

# Clear or create the output file at the start
> "$OUTPUT_FILE"

# List your files here, or use a glob pattern like *.txt or files/*
FILES=(
    "client.py"
    "client_gateway.py"
    "server.py"
    "spectator.py"
    "plot_evolution.py"
    "inspect_dna.py"
    "species_org_v11.json"
    "core/curriculum.py"
    "core/genetics.py"
    "core/physics_engine.py"
    "core/physiology_engine.py"
    "core/vision_engine.py"
    "models/organism.py"
    "models/environment.py"
    "runners/headed.py"
    "runners/headless.py"
    "systems/evolution_engine.py"
    "systems/simulator.py"
    "systems/telemetry.py"
    "systems/state_manager.py"
    "systems/mmo_protocol.py"
    "partitions/cognitive_core.py"
    "partitions/hemisphere_worker.py"
    "partitions/midline_hub.py"
    "partitions/motor_hub.py"
    "partitions/visual_partition.py"
    "systems/ipc_shm.py"
)

# Loop through each file in the list
for file in "${FILES[@]}"; do
    if [ -f "$file" ]; then
        # Write filename header
        echo -e "\n========================================" >> "$OUTPUT_FILE"
        echo -e "FILE: $file" >> "$OUTPUT_FILE"
        echo -e "========================================\n" >> "$OUTPUT_FILE"

        # Append file content
        cat "$file" >> "$OUTPUT_FILE"

        # Add a trailing newline to avoid merged lines
        echo "" >> "$OUTPUT_FILE"
        echo "Appended: $file"
    else
        echo "Warning: $file not found, skipping..."
    fi
done

echo "Done! All files concatenated into $OUTPUT_FILE."
