#!/bin/bash
# Apply each patch to a fresh copy of the released GEAR code and print the md5 of the resulting model/model.py.
# Usage: bash verify.sh /path/to/GEAR   (a checkout of https://github.com/E-qin/GEAR at commit f09d6a7)
set -euo pipefail
GEAR=${1:?path to the GEAR checkout}; HERE=$(cd "$(dirname "$0")" && pwd); TMP=$(mktemp -d)
expect(){ case $1 in 01_*) echo 7db7633c3d12;; 02_*) echo 29bb67416479;; 03_*) echo 042863e22c1a;; 04_*) echo 3434ab65978f;; esac; }
for p in 01_elam_without_similarity 02_elam_discern 03_elam_random_negatives 04_lecardv2_discern; do
  cp -r "$GEAR" "$TMP/$p"; (cd "$TMP/$p" && patch -p1 -s -i "$HERE/patches/$p.patch")
  got=$(python3 -c "import hashlib,sys;print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest()[:12])" "$TMP/$p/model/model.py")
  [ "$got" = "$(expect $p)" ] && echo "$p OK ($got)" || { echo "$p MISMATCH ($got, expected $(expect $p))"; exit 1; }
done
echo "trees in $TMP"
