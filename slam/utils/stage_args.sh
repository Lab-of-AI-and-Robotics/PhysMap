# Sourced by run_*.sh. Selects how much of the system runs.
#   STAGE=geo      tracking and RGB/depth Gaussian mapping (no DINOv3, geometric pruning, loop detection by projection overlap)
#   STAGE=lang     + DINOv3 feature distillation into the map (loop detection by feature histograms)
#   STAGE=physics  + object mapping process and online physics map (default). MASK=gt|sam2 picks the instance masks
#   LOOP=auto|geo|lang|off  loop detector (auto: geo for STAGE=geo, lang otherwise), off = no loop closing
#   MATERIAL_LOOP=1|0       coarse loop registration with the material probabilities of the map (not with STAGE=geo)
#   EXTRA_ARGS              more physmap_slam.py flags, RUN_SUFFIX is appended to the output folder name
# stage_args <gt_instance_dir> sets the array STAGE_ARGS (physmap_slam.py flags) and RUN (output folder name).
STAGE="${STAGE:-physics}"; LOOP="${LOOP:-auto}"
case $STAGE in geo|lang|physics) ;; *) echo "STAGE must be geo, lang or physics"; exit 1;; esac
case $LOOP in auto|geo|lang|off) ;; *) echo "LOOP must be auto, geo, lang or off"; exit 1;; esac
if [ "$STAGE" = physics ]; then
  case $MASK in gt|sam2) ;; *) echo "MASK must be gt or sam2"; exit 1;; esac
fi
stage_args() {
  if [ "$LOOP" = off ]; then STAGE_ARGS=(--disable_loop_closing); else STAGE_ARGS=(--loop_detector "$LOOP"); fi; RUN="$STAGE"
  [ "$MATERIAL_LOOP" = 1 ] && [ "$STAGE" != geo ] && [ "$LOOP" != off ] && STAGE_ARGS+=(--material_loop)
  case $STAGE in
    geo) STAGE_ARGS+=(--geo_only);;
    physics)
      RUN="physics_$MASK"
      if [ "$MASK" = gt ]; then
        [ -f "$1/info.json" ] || { echo "MASK=gt but $1 is missing"; return 1; }
        STAGE_ARGS+=(--enable_instance_tsdf --physics_online --instance_mask_dir "$1")
      else
        [ -f "$SAM2_CKPT" ] || { echo "SAM 2 checkpoint not found: $SAM2_CKPT"; return 1; }
        STAGE_ARGS+=(--enable_instance_tsdf --physics_online --instance_mask_dir none --sam2_ckpt "$SAM2_CKPT")
      fi;;
  esac
  [ "$LOOP" != auto ] && RUN="${RUN}_loop${LOOP}"
  [ -n "$EXTRA_ARGS" ] && STAGE_ARGS+=($EXTRA_ARGS)
  RUN="${RUN}${RUN_SUFFIX}"
  return 0
}
