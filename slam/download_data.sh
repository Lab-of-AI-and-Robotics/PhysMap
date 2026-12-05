#!/bin/bash
# Downloads Replica (12 GB, the sequences of NICE-SLAM), and the three TUM RGB-D sequences into data/.
# Usage: bash download_data.sh [replica] [tum]     (both without an argument)
set -e
cd "$(dirname "$0")"; mkdir -p data; cd data
WHAT="${@:-replica tum}"
for w in $WHAT; do
  case $w in
    replica)
      wget -c https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip
      unzip -q Replica.zip
      for s in Replica/*/; do              # results/ holds both images: split it into images/ and depth_images/
        [ -d "$s/results" ] || continue
        mkdir -p "$s/images" "$s/depth_images"
        find "$s/results" -name 'frame*.jpg' -exec mv -t "$s/images" {} +
        find "$s/results" -name 'depth*.png' -exec mv -t "$s/depth_images" {} +
        rmdir "$s/results"
      done;;
    tum)
      mkdir -p TUM
      for u in freiburg1/rgbd_dataset_freiburg1_desk freiburg2/rgbd_dataset_freiburg2_xyz freiburg3/rgbd_dataset_freiburg3_long_office_household; do
        wget -c -P TUM "https://cvg.cit.tum.de/rgbd/dataset/$u.tgz"
        tar -xzf "TUM/$(basename $u).tgz" -C TUM
      done;;
    *) echo "unknown dataset: $w (replica or tum)"; exit 1;;
  esac
done
