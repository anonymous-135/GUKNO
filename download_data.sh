#!/usr/bin/env bash
set -euo pipefail

REC=19974502

datasets=()

if [ "$#" -eq 0 ]; then
  datasets=(kdv nls zk)
else
  for arg in "$@"; do
    case "$arg" in
      --kdv) datasets+=(kdv) ;;
      --nls) datasets+=(nls) ;;
      --zk)  datasets+=(zk) ;;
      --all) datasets=(kdv nls zk) ;;
      *)
        echo "Unknown option: $arg"
        echo "Usage: $0 [--kdv] [--nls] [--zk] [--all]"
        exit 1
        ;;
    esac
  done
fi

mkdir -p data
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for p in "${datasets[@]}"; do
  filename="${p}.zip"

  echo "Finding URL for $filename"

  url=$(curl -sL "https://zenodo.org/api/records/$REC" \
    | jq -r --arg filename "$filename" \
      '.files[] | select(.key == $filename) | .links.self')

  if [ -z "$url" ]; then
    echo "Could not find $filename in Zenodo record $REC"
    exit 1
  fi

  echo "Downloading $filename"
  curl -L --fail --continue-at - --retry 5 --retry-delay 5 \
    -o "$tmp/$filename" "$url"

  echo "Extracting $filename"
  unzip -q -o "$tmp/$filename" -d .
done