#!/usr/bin/env bash
# Download the pre-computed PCA-50 embeddings (GitHub release data-v1) into data/cache/.
# This is all the experiments need; the raw data and the VirtCell pipeline are only required to
# rebuild the cache (data/build_embeddings.py) or for Fig. 5a / 6d (e9_visuals.py bio).
#   bash download_cache.sh            # everything (~3.7 GB)
#   bash download_cache.sh sciplex3   # sci-Plex3 only (156 MB): E1-E6
set -euo pipefail
cd "$(dirname "$0")"
URL=https://github.com/Anya-RB-Chen/Cell-OT-Solvers/releases/download/data-v1
mkdir -p data/cache && cd data/cache
files=(cellot_cache_sciplex3.tar)
if [ "${1:-all}" != "sciplex3" ]; then
  for i in $(seq -w 1 10); do files+=("cellot_cache_tahoe_${i}of10.tar"); done
fi
curl -fsSL -o SHA256SUMS "$URL/SHA256SUMS"
for f in "${files[@]}"; do
  [ -f "$f" ] || curl -fL --retry 5 --progress-bar -o "$f" "$URL/$f"
  grep " $f\$" SHA256SUMS | sha256sum -c -
  tar xf "$f" && rm "$f"
done
echo "cache ready: $(pwd)"
