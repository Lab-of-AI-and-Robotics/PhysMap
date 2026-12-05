#!/bin/bash
# ScanNet: SLAM (+ feature map) (+ object map and online physics map).
# Usage: SCENES="scene0059_00 scene0207_00" STAGE=physics MASK=gt bash run_scannet.sh   (default: all 6 scenes)
#   STAGE=geo | lang | physics (default), see utils/stage_args.sh
#   MASK=gt (default)  <scene>/gt_instance must exist (bash utils/prepare_scannet_gt.sh), STAGE=physics only
#   MASK=sam2          SAM 2 masks (needs SAM2_CKPT), computed in the object mapping process
#   MATERIAL_LOOP=1 (default)  coarse loop registration with the material probabilities of the map
#   MAX_MAP_KF (default 1000, all keyframes): keyframes the mapper keeps. Keeping all of them lets the object map be rebuilt
#     with loop-corrected poses from every keyframe and raises the PSNR. scene0000 then peaks at 21.6 GB of GPU memory with
#     SAM 2. On a smaller GPU set e.g. MAX_MAP_KF=50 (the rebuilt object map then uses the last 50 keyframes only).
#   CAMINFO (default configs/ScanNet/caminfo.txt): camera file. caminfo_nodist.txt has k3 = 0 (the k3 of caminfo.txt
#     undistorts the colour image only).
# Paths: SCANNET_ROOT (default data/Scannet), EXP_ROOT (default experiments)
# Outputs: <EXP_ROOT>/<scene>/<geo|lang|physics_gt|physics_sam2>/  (metrics.txt, traj_est.txt, scene.ply, instances/physics_online.json)
set +u
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$CODE_DIR"
SCANNET_PATH="${SCANNET_ROOT:-$CODE_DIR/data/Scannet}"
SAM2_CKPT="${SAM2_CKPT:-$CODE_DIR/weights/sam2.1_hiera_base_plus.pt}"
MASK="${MASK:-gt}"; MATERIAL_LOOP="${MATERIAL_LOOP:-1}"
CAMINFO="${CAMINFO:-configs/ScanNet/caminfo.txt}"
EXP_ROOT="${EXP_ROOT:-$CODE_DIR/experiments}"; LOG_DIR="$EXP_ROOT/logs"; mkdir -p "$LOG_DIR"
source utils/stage_args.sh
for SCENE in ${SCENES:-scene0000_00 scene0059_00 scene0106_00 scene0169_00 scene0181_00 scene0207_00}; do
  stage_args "$SCANNET_PATH/$SCENE/gt_instance" || continue
  OUT="$EXP_ROOT/$SCENE/$RUN/"; LOG="$LOG_DIR/${SCENE}_$RUN.log"
  echo "[$SCENE] SLAM ($RUN) $(date)"
  python -W ignore physmap_slam.py --dataset_path "$SCANNET_PATH/$SCENE" --config "$CAMINFO" --output_path "$OUT" \
    --keyframe_th 0.85 --keyframe_freq 30 --knn_maxd 99999.0 --overlapped_th 0.001 --max_correspondence_distance 0.05 --trackable_opacity_th 0.09 \
    --overlapped_th2 1e-4 --downsample_rate 5 --post_training_iter 0 --save_results --system_fps_limit ${FPS_LIMIT:-15.0} \
    --n_trackable_keyframes 25 --loop_constraint_noise 1e-3 --loopclosing_global_correspondence_distance 0.5 \
    --loopclosing_local_correspondence_distance 0.05 --max_mapping_keyframes ${MAX_MAP_KF:-1000} \
    --sparse_weight 1.0 --edge_weight 10.0 --edge_targets 1 --source_cov_norm max --pose_lr_rate 0.5 \
    "${STAGE_ARGS[@]}" > "$LOG" 2>&1
  echo "[$SCENE] exit $?  $(grep ATE_RMSE_CM "$LOG" | tail -1)  $(grep 'System FPS' "$LOG" | tail -1)"
done
echo "[all] done $(date)"
