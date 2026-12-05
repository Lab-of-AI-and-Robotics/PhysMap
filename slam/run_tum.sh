#!/bin/bash
# TUM RGB-D: SLAM (+ feature map) (+ object map and online physics map).
# TUM has ground-truth camera poses but no instance labels, so STAGE=physics uses SAM 2 masks.
# Usage: SCENES="rgbd_dataset_freiburg1_desk" STAGE=physics bash run_tum.sh
#   STAGE=geo | lang | physics (default), see utils/stage_args.sh
#   MASK=sam2 (default)  SAM 2 masks (needs SAM2_CKPT), computed in the object mapping process, STAGE=physics only
#   MATERIAL_LOOP=1 (default)  coarse loop registration with the material probabilities of the map
#   MAX_MAP_KF (default 1000, all keyframes): keyframes the mapper keeps. Lower it when GPU memory is short.
# Paths: TUM_ROOT (default data/TUM), EXP_ROOT (default experiments)
# Outputs: <EXP_ROOT>/<scene>/<geo|lang|physics_sam2>/  (metrics.txt, traj_est.txt, scene.ply, instances/physics_online.json)
set +u
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$CODE_DIR"
TUM="${TUM_ROOT:-$CODE_DIR/data/TUM}"
SAM2_CKPT="${SAM2_CKPT:-$CODE_DIR/weights/sam2.1_hiera_base_plus.pt}"
MASK="${MASK:-sam2}"; MATERIAL_LOOP="${MATERIAL_LOOP:-1}"
EXP_ROOT="${EXP_ROOT:-$CODE_DIR/experiments}"; LOG_DIR="$EXP_ROOT/logs"; mkdir -p "$LOG_DIR"
source utils/stage_args.sh
for s in ${SCENES:-rgbd_dataset_freiburg1_desk rgbd_dataset_freiburg2_xyz rgbd_dataset_freiburg3_long_office_household}; do
  stage_args "$TUM/$s/gt_instance" || continue
  OUT="$EXP_ROOT/$s/$RUN/"; LOG="$LOG_DIR/${s}_$RUN.log"
  echo "[$s] SLAM ($RUN) $(date)"
  python -W ignore physmap_slam.py --dataset_path "$TUM/$s" --config "configs/TUM/$s.txt" --output_path "$OUT" \
    --keyframe_freq 30 --knn_maxd 99999.0 --overlapped_th 1e-3 --max_correspondence_distance 0.03 --trackable_opacity_th 0.09 \
    --downsample_rate 5 --post_training_iter 0 --save_results --system_fps_limit ${FPS_LIMIT:-15.0} \
    --n_trackable_keyframes 100 --loop_constraint_noise 1e-2 --loopclosing_global_correspondence_distance 0.1 \
    --loopclosing_local_correspondence_distance 0.03 --max_mapping_keyframes ${MAX_MAP_KF:-1000} \
    --keyframe_th 0.84 --overlapped_th2 5e-4 --sparse_weight 1.0 --edge_weight 0.1 --edge_targets 1 --source_cov_norm max --pose_lr_rate 0.5 \
    "${STAGE_ARGS[@]}" > "$LOG" 2>&1
  echo "[$s] exit $?  $(grep ATE_RMSE_CM "$LOG" | tail -1)  $(grep 'System FPS' "$LOG" | tail -1)"
done
echo "[all] done $(date)"
