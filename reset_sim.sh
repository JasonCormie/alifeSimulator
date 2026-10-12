#!/bin/bash

echo "=========================================="
echo "⚠️  WARNING: MASS EXTINCTION EVENT INITIATED"
echo "=========================================="
echo "This will permanently delete:"
echo " - evolution_state.pkl (Ancestry & Memory)"
echo " - best_worm_64.npz (Champion DNA)"
echo " - lineage.dot (Graphviz Tree)"
echo " - champions/ (All saved generations)"
echo " - worm_debug_log.txt (If it exists)"
echo " - history.csv (If it exists)"
echo " - __pycache__/ (Python cache)"
echo ""

read -p "Are you sure you want to wipe the simulation? (y/N): " confirm

if [[ "$confirm" =~ ^[Yy]$ ]]; then
    echo ""
    echo "Purging files..."
    
    rm -f evolution_state.pkl
    rm -f best_worm_64.npz
    rm -f lineage.dot
    rm -f worm_debug_log.txt
    rm -f history/history_tier*.csv history_tier*.csv
    rm -rf champions/
    rm -rf __pycache__/
    
    echo "✨ Extinction complete. The primordial soup is ready for Gen 1."
else
    echo ""
    echo "Aborted. The bloodline survives."
fi
