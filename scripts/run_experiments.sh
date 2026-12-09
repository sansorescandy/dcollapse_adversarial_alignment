#!/usr/bin/env bash
# ==============================================================================
# Full Experimental Protocol Orchestrator (Section 4)
# Runs 18 transfer tasks (6 Office-31 + 12 Office-Home) x 3 methods x 10 seeds
# ==============================================================================
set -e

SEEDS=(42 10 99 123 777 11 22 33 44 55)
METHODS=("Source" "DANN" "CDAN")
EPOCHS=50
BATCH_SIZE=32

echo "=== Starting Office-31 Benchmark (6 tasks x 3 methods x 10 seeds) ==="
OFFICE31_DOMAINS=("amazon" "dslr" "webcam")
for SRC in "${OFFICE31_DOMAINS[@]}"; do
  for TGT in "${OFFICE31_DOMAINS[@]}"; do
    if [ "$SRC" != "$TGT" ]; then
      for METHOD in "${METHODS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
          python -m src.main \
            --dataset office31 \
            --data_dir ./data/office31 \
            --source "$SRC" \
            --target "$TGT" \
            --method "$METHOD" \
            --seed "$SEED" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE"
        done
      done
    fi
  done
done

echo "=== Starting Office-Home Benchmark (12 tasks x 3 methods x 10 seeds) ==="
OFFICEHOME_DOMAINS=("Art" "Clipart" "Product" "Real World")
for SRC in "${OFFICEHOME_DOMAINS[@]}"; do
  for TGT in "${OFFICEHOME_DOMAINS[@]}"; do
    if [ "$SRC" != "$TGT" ]; then
      for METHOD in "${METHODS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
          python -m src.main \
            --dataset office_home \
            --data_dir ./data/office_home \
            --source "$SRC" \
            --target "$TGT" \
            --method "$METHOD" \
            --seed "$SEED" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE"
        done
      done
    fi
  done
done

echo "=== All 540 experimental runs completed successfully. ==="
