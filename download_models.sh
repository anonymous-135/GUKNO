#!/usr/bin/env bash
# Download the trained models from Zenodo into models/: three seeds per equation
# (KdV, NLS, ZK), as models/<model>_<kdv|nls|zk>_seed<0|1|2>.
set -euo pipefail

REC=25755571
BASE_URL="${GUKNO_MODELS_URL:-https://zenodo.org/records/$REC/files}"
ALL=(gukno fno_stepper hnko kno eno unet_stepper)

usage() {
  echo "Usage: $0 [MODEL ...] | --all"
  echo "  Models: ${ALL[*]} (default: gukno)"
  echo "  Sizes: gukno, eno 0.1 GB; fno_stepper 0.2 GB; hnko, kno < 0.05 GB; unet_stepper 1 GB"
}

models=()
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --all) models=("${ALL[@]}") ;;
    gukno|fno_stepper|hnko|kno|eno|unet_stepper) models+=("$arg") ;;
    *) echo "Unknown model: $arg"; usage; exit 1 ;;
  esac
done
if [ "${#models[@]}" -eq 0 ]; then
  models=(gukno)
fi

cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl -sSL --fail -o "$tmp/md5sums.txt" "$BASE_URL/md5sums.txt"
for model in "${models[@]}"; do
  echo "Downloading $model.zip"
  curl -L --fail --retry 5 --retry-delay 5 -o "$tmp/$model.zip" "$BASE_URL/$model.zip"
  (cd "$tmp" && grep " $model.zip\$" md5sums.txt | md5sum -c -)
  unzip -q -o "$tmp/$model.zip" -d .
  rm -f "$tmp/$model.zip"
done
echo "Saved to models/"
