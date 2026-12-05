#!/bin/bash
# Build <scene>/gt_instance (per-frame instance id maps for MASK=gt) from the official ScanNet 2D annotations.
# Needs, per scene, <scene>_2d-instance-filt.zip (official ScanNet download) and <scene>.aggregation.json.
# Usage: ZIP_DIR=<folder with the zips (or per-scene subfolders)> bash utils/prepare_scannet_gt.sh [scene ...]
set -e
CODE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCANNET_PATH="${SCANNET_ROOT:-$CODE_DIR/data/Scannet}"; ZIP_DIR="${ZIP_DIR:-$SCANNET_PATH}"; cd "$CODE_DIR"
for s in ${@:-scene0000_00 scene0059_00 scene0106_00 scene0169_00 scene0181_00 scene0207_00}; do
  z=$(find "$ZIP_DIR" -name "${s}_2d-instance-filt.zip" | head -1)
  [ -n "$z" ] || { echo "[$s] ${s}_2d-instance-filt.zip not found under $ZIP_DIR"; continue; }
  tmp=$(mktemp -d); unzip -q "$z" -d "$tmp"
  python utils/make_scannet_gt_instance_maps.py --instance_filt_dir "$tmp/instance-filt" \
    --aggregation_json "$SCANNET_PATH/$s/$s.aggregation.json" --caminfo configs/ScanNet/caminfo.txt --out_dir "$SCANNET_PATH/$s/gt_instance"
  rm -rf "$tmp"; echo "[$s] $(ls "$SCANNET_PATH/$s/gt_instance" | wc -l) files -> $SCANNET_PATH/$s/gt_instance"
done
