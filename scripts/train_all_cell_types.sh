#!/bin/bash
# Train all four cell types sequentially. Run after keratinocyte finishes.
export KMP_DUPLICATE_LIB_OK=TRUE
set -e

EPOCHS=${1:-80}
echo "Training all cell types for $EPOCHS epochs each"

for CT in keratinocyte lung_epithelial hepatocyte fibroblast; do
    echo ""
    echo "========================================"
    echo " Training: $CT"
    echo "========================================"
    python scripts/train_rigorous.py --cell-type $CT --epochs $EPOCHS
done

echo ""
echo "All training complete. Generating disease designs..."
python scripts/generate_disease_designs.py --disease all
