#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
ARCHIVE=data/raw/tum/rgbd_dataset_freiburg1_xyz.tgz
EXPECTED=a0236d97b8c30cd93b653656d2b6c293ff7c982a4130ef2a1a8beecdb124ef98
mkdir -p data/raw/tum
if ! printf '%s  %s\n' "$EXPECTED" "$ARCHIVE" | sha256sum --check --status 2>/dev/null; then
  curl -fL --retry 3 -C - https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz -o "$ARCHIVE.part"
  printf '%s  %s\n' "$EXPECTED" "$ARCHIVE.part" | sha256sum --check
  mv "$ARCHIVE.part" "$ARCHIVE"
fi
if [[ ! -f data/raw/tum/rgbd_dataset_freiburg1_xyz/groundtruth.txt ]]; then
  tar -xzf "$ARCHIVE" -C data/raw/tum
fi
echo 'TUM freiburg1_xyz is ready (SHA256 verified).'
