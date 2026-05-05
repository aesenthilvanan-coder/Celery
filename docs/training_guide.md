# Training

1. Install: `pip install -e ".[dev]"`.
2. Build batches from real inputs:  
   `python scripts/preprocess_all.py --h5ad path/to/data.h5ad --fasta path/to/sequences.fasta --cell-type keratinocyte --output data/processed/training_batches.pt`
3. Put `batches_path: data/processed/training_batches.pt` under `adversarial_training` in your YAML (or pass `--batches` to `celery-xeno train`).
4. Train: `celery-xeno train --config configs/training/pretrain.yaml --batches data/processed/training_batches.pt`

`gradient_penalty_weight` must be `0` (WGAN-GP on discrete tokens is not implemented; a non-zero value raises at runtime).
