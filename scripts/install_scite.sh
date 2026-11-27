#!/usr/bin/env bash
# Build SCITE (Jahn et al. 2016) for the SCITE baselines and the candidate-pool scale experiment.
# Pinned to the commit used for testing this package; output: third_party/SCITE/scite
set -euo pipefail
COMMIT="${SCITE_COMMIT:-2016b31c2d22dd0b678972f8a33aeca17914a967}"
DEST="third_party/SCITE"
mkdir -p third_party
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/cbg-ethz/SCITE.git "$DEST"
fi
git -C "$DEST" fetch --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" checkout -q "$COMMIT"
( cd "$DEST" && g++ -O3 -o scite *.cpp )

echo "SCITE_OK $DEST/scite (commit $COMMIT)"
