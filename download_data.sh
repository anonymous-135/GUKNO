#!/usr/bin/env bash
# Download the GUKNO datasets from Zenodo into data/<pde>/.
#
# Version 2 of the record: train/validation are unchanged from version 1; the
# test sets (highdef_test, long_test) were regenerated at full float32 matmul
# precision (seed 20261216). Each PDE has two archives, <pde>_trainval.zip and
# <pde>_test.zip, so the test sets can be updated without the training data.
set -euo pipefail

# Zenodo record of version 2 (pinned, so results are reproducible).
REC=25494720

usage() {
  echo "Usage: $0 [--kdv] [--nls] [--zk] [--all] [--test-only]"
  echo "  --test-only  download only the test sets (replaces old test files)"
}

datasets=()
parts=(trainval test)

for arg in "$@"; do
  case "$arg" in
    --kdv) datasets+=(kdv) ;;
    --nls) datasets+=(nls) ;;
    --zk)  datasets+=(zk) ;;
    --all) datasets=(kdv nls zk) ;;
    --test-only) parts=(test) ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown option: $arg"
      usage
      exit 1
      ;;
  esac
done
if [ "${#datasets[@]}" -eq 0 ]; then
  datasets=(kdv nls zk)
fi

case "$REC" in
  ''|*[!0-9]*) echo "REC is not set to a Zenodo record id in $0"; exit 1 ;;
esac

record=$(curl -sL --fail "https://zenodo.org/api/records/$REC")

mkdir -p data
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for p in "${datasets[@]}"; do
  for part in "${parts[@]}"; do
    filename="${p}_${part}.zip"

    url=$(jq -r --arg filename "$filename" \
      '.files[] | select(.key == $filename) | .links.self' <<<"$record")
    if [ -z "$url" ]; then
      echo "Could not find $filename in Zenodo record $REC"
      exit 1
    fi

    echo "Downloading $filename"
    curl -L --fail --continue-at - --retry 5 --retry-delay 5 \
      -o "$tmp/$filename" "$url"

    if [ "$part" = test ]; then
      # The loader globs <split>*.array_record, so old test shards (e.g. ZK's
      # 10-shard long_test from version 1) must not stay next to the new ones.
      rm -f data/"$p"/highdef_test_* data/"$p"/long_test_*
    fi

    echo "Extracting $filename"
    unzip -q -o "$tmp/$filename" -d .
    rm -f "$tmp/$filename"
  done
done
