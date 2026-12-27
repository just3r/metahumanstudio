#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
guard
mkdir -p reports/first
cd vendor/TOPOS
exec "$ROOT/.venv/bin/python" train_dit.py --config configs/dit_test.yaml SOLVER.logdir "$ROOT/reports/first" SOLVER.ckpt "$ROOT/models/TOPOS-DiT.model.pth" MODEL.vae_ckpt "$ROOT/models/TOPOS-VAE.model.pth" MODEL.image_cond_model_dir "$ROOT/vendor/dinov2" MODEL.image_cond_model_path "$ROOT/models/dinov2_vitl14_reg4_pretrain.pth" DATA.test.seeds "[0]"
