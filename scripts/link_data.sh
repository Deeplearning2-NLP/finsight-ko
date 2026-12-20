#!/usr/bin/env bash
# Connect an existing data/ and outputs/ (git-ignored) to a fresh clone. Paths come from scripts/local_env.sh:
#   FINSIGHT_DATA=<.../data>   FINSIGHT_OUTPUTS=<.../outputs>
# data/ entries and large outputs (checkpoints, embeddings, score caches) are symlinked; small result files
# (json, jsonl, md, npz, human_test/, addenda/) are COPIED, so re-running a script here does not overwrite the originals.
# data/ is linked: do not run the data-building scripts (README section 2) in a linked clone.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/local_env.sh
: "${FINSIGHT_DATA:?set FINSIGHT_DATA in scripts/local_env.sh}" "${FINSIGHT_OUTPUTS:?set FINSIGHT_OUTPUTS in scripts/local_env.sh}"
for d in "$FINSIGHT_DATA" "$FINSIGHT_OUTPUTS"; do
  [ -d "$d" ] || { echo "not a folder: $d"; exit 1; }
  case "$(realpath "$d")/" in "$(pwd -P)"/*) echo "$d is inside this clone; nothing to link"; exit 1;; esac
done
for p in "$FINSIGHT_DATA"/*; do
  n=$(basename "$p"); [ "$n" = README.md ] || [ -e "data/$n" ] || ln -s "$(realpath "$p")" "data/$n"
done
for s in midterm proposal; do
  mkdir -p "outputs/$s"
  for p in "$FINSIGHT_OUTPUTS/$s"/*; do
    n=$(basename "$p"); [ -e "outputs/$s/$n" ] && continue
    case "$n" in
      *.json|*.jsonl|*.md|*.npz|*.csv|human_test|addenda) cp -r "$p" "outputs/$s/$n";;
      *) ln -s "$(realpath "$p")" "outputs/$s/$n";;
    esac
  done
done
echo "linked data/: $(ls data | tr '\n' ' ')"
echo "outputs/: $(find outputs -maxdepth 2 -type l | wc -l) links, $(du -sh outputs | cut -f1) copied"
