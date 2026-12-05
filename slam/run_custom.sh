#!/bin/bash
# Template for your own RGB-D capture (no camera poses needed): SLAM with the object map from SAM 2 masks and the online
# physics map. The values below were used for a handheld capture of a room at 960 x 540.
# Data: <CUSTOM_ROOT>/<scene>/images/frame000000.png ... and depth/depth000000.png ... (16 bit, millimetres)
# Camera: configs/custom.txt (set the size, the intrinsics and the depth range of your camera, keep the dataset type "custom")
# Usage: SCENES="my_room" bash run_custom.sh
#   STAGE=geo | lang | physics (default), see utils/stage_args.sh
#   MAX_MAP_KF (default 400): keyframes the mapper keeps
# Paths: CUSTOM_ROOT (default data/Custom), EXP_ROOT (default experiments)
# Outputs: <EXP_ROOT>/<scene>/<geo|lang|physics_sam2>/  (metrics.txt, traj_est.txt, scene.ply, instances/physics_online.json)
set +u
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$CODE_DIR"
DATA="${CUSTOM_ROOT:-$CODE_DIR/data/Custom}"
SAM2_CKPT="${SAM2_CKPT:-$CODE_DIR/weights/sam2.1_hiera_base_plus.pt}"
MASK=sam2; MATERIAL_LOOP="${MATERIAL_LOOP:-1}"
EXP_ROOT="${EXP_ROOT:-$CODE_DIR/experiments}"; LOG_DIR="$EXP_ROOT/logs"; mkdir -p "$LOG_DIR"
source utils/stage_args.sh
for s in ${SCENES:?set SCENES to the folder name of your capture}; do
  stage_args none || continue
  OUT="$EXP_ROOT/$s/$RUN/"; LOG="$LOG_DIR/${s}_$RUN.log"
  echo "[$s] SLAM ($RUN) $(date)"
  python -W ignore physmap_slam.py --dataset_path "$DATA/$s" --config "${CAMINFO:-configs/custom.txt}" --output_path "$OUT" \
    --keyframe_th 0.85 --keyframe_freq 30 --knn_maxd 99999.0 --overlapped_th 0.001 --max_correspondence_distance 0.05 --trackable_opacity_th 0.09 \
    --overlapped_th2 1e-4 --downsample_rate 10 --post_training_iter 0 --save_results --system_fps_limit ${FPS_LIMIT:-15.0} \
    --n_trackable_keyframes 25 --loop_constraint_noise 1e-3 --loopclosing_global_correspondence_distance 0.5 \
    --loopclosing_local_correspondence_distance 0.05 --max_mapping_keyframes ${MAX_MAP_KF:-400} \
    --sparse_weight 1.0 --edge_weight 10.0 --edge_targets 1 --source_cov_norm max --pose_lr_rate 0.5 \
    "${STAGE_ARGS[@]}" > "$LOG" 2>&1
  echo "[$s] exit $?  $(grep 'System FPS' "$LOG" | tail -1)  $(grep -m1 '^PSNR' "$LOG")"
done
echo "[all] done $(date)"
