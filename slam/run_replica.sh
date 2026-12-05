#!/bin/bash
# Replica: SLAM (+ feature map) (+ object map and online physics map).
# Usage: SCENES="room0 room1" STAGE=physics MASK=gt bash run_replica.sh
#   STAGE=geo | lang | physics (default), see utils/stage_args.sh
#   MASK=gt (default)  ground-truth instance maps (built from the vMAP habitat meshes if missing), STAGE=physics only
#   MASK=sam2          SAM 2 masks (needs SAM2_CKPT), computed in the object mapping process
#   MAX_MAP_KF (default 1000, all keyframes): keyframes the mapper keeps. Lower it when GPU memory is short.
# Paths: REPLICA_ROOT (default data/Replica), VMAP_ROOT (default data/vMAP/vmap), EXP_ROOT (default experiments)
# Outputs: <EXP_ROOT>/<scene>/<geo|lang|physics_gt|physics_sam2>/  (metrics.txt, traj_est.txt, scene.ply, instances/physics_online.json)
set +u
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$CODE_DIR"
REPLICA="${REPLICA_ROOT:-$CODE_DIR/data/Replica}"; VMAP="${VMAP_ROOT:-$CODE_DIR/data/vMAP/vmap}"
SAM2_CKPT="${SAM2_CKPT:-$CODE_DIR/weights/sam2.1_hiera_base_plus.pt}"
MASK="${MASK:-gt}"; MATERIAL_LOOP="${MATERIAL_LOOP:-0}"
EXP_ROOT="${EXP_ROOT:-$CODE_DIR/experiments}"; LOG_DIR="$EXP_ROOT/logs"; mkdir -p "$LOG_DIR"
source utils/stage_args.sh
for s in ${SCENES:-room0 room1 room2 office0 office1 office2 office3 office4}; do
  if [ "$STAGE" = physics ] && [ "$MASK" = gt ] && [ ! -f "$REPLICA/$s/gt_instance/info.json" ]; then
    echo "[$s] GT instance maps $(date)"
    python -W ignore utils/make_gt_instance_maps.py --habitat_dir "$VMAP/${s:0:-1}_${s: -1}/habitat" --dataset_path "$REPLICA/$s" \
      --out_dir "$REPLICA/$s/gt_instance" > "$LOG_DIR/${s}_gt_instance.log" 2>&1
    echo "[$s] gt maps exit $?  ($(ls "$REPLICA/$s/gt_instance" | wc -l) files)"
  fi
  stage_args "$REPLICA/$s/gt_instance" || continue
  OUT="$EXP_ROOT/$s/$RUN/"; LOG="$LOG_DIR/${s}_$RUN.log"
  echo "[$s] SLAM ($RUN) $(date)"
  python -W ignore physmap_slam.py --dataset_path "$REPLICA/$s" --config configs/Replica/caminfo.txt --output_path "$OUT" \
    --knn_maxd 99999.0 --max_correspondence_distance 0.02 --trackable_opacity_th 0.05 \
    --downsample_rate 10 --post_training_iter 0 --save_results --system_fps_limit ${FPS_LIMIT:-15.0} \
    --n_trackable_keyframes 100 --loop_constraint_noise 1e-2 --loopclosing_global_correspondence_distance 0.1 \
    --loopclosing_local_correspondence_distance 0.03 --loop_closing_start 10 --max_mapping_keyframes ${MAX_MAP_KF:-1000} \
    --keyframe_th 0.7 --keyframe_freq 15 --overlapped_th 5e-4 --overlapped_th2 5e-5 \
    --sparse_weight 0 --edge_weight 0 --edge_targets 0 --source_cov_norm mid --pose_lr_rate 0 \
    "${STAGE_ARGS[@]}" > "$LOG" 2>&1
  echo "[$s] exit $?  $(grep ATE_RMSE_CM "$LOG" | tail -1)  $(grep 'System FPS' "$LOG" | tail -1)"
done
echo "[all] done $(date)"
