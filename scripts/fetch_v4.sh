#!/usr/bin/env bash
# v4 data (restart-safe). DermaCon-IN: Harvard Dataverse doi:10.7910/DVN/W7OUZM (CC BY-NC-SA 4.0) serves ~50 KB/s, so the images come from the Kaggle
# mirror hiro002/dermacon-in-dataset and EVERY file is verified by name+size+CRC-32 against the official zips (ml/data/dermacon_prepare.py).
# C: holds the WSL disk: zips are read in place, shrunk and deleted; nothing starts below 5 GB free on C:.
set -uo pipefail
cd "$(dirname "$0")/.."; set -a; . ./.env; set +a
RAW=~/skinnova-data/data/raw; K=~/.local/bin/kaggle; PY=.venv/bin/python
room() { f=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9); [ "$f" -ge 3 ] || { echo "STOP_LOW_DISK C: ${f}G"; exit 9; }; }
kg() { # dataset dir long_side only skip
  [ -f "$RAW/$2/.done" ] && return 0; room; mkdir -p "$RAW/$2"
  for i in 1 2 3 4 5; do $K datasets download "$1" -p "$RAW/$2" -q && break; sleep 15; done
  for z in "$RAW/$2"/*.zip; do $PY -m ml.data.zip_shrink "$z" "$RAW/$2/x" "$3" "${4:--}" "${5:--}" && rm "$z" || { echo "FAIL $1"; return 1; }; done
  touch "$RAW/$2/.done"; echo "OK $1 $(du -sh "$RAW/$2" | cut -f1)"
}
url() { [ -f "$2.done" ] && return 0; room; mkdir -p "$(dirname "$2")"
  curl -sSL --fail --retry 20 --retry-delay 10 --retry-all-errors -C - -o "$2" "$1" && touch "$2.done" && echo "OK $2" || echo "FAIL $1"; }
HF=https://huggingface.co/datasets
if [ ! -f "$RAW/dermacon_in/.done" ]; then
  [ -f "$RAW/dermacon_kaggle/dermacon-in-dataset.zip" ] || { room; $K datasets download hiro002/dermacon-in-dataset -p $RAW/dermacon_kaggle -q; }
  $PY -m ml.data.dermacon_prepare && touch "$RAW/dermacon_in/.done" && echo "OK dermacon" || { echo "FAIL dermacon"; }
fi
if [ "${1:-all}" != kg ]; then
url $HF/mattmdjaga/human_parsing_dataset/resolve/main/data/train-00000-of-00002-f3a663f7140ee7fd.parquet $RAW/gate/parsing0.parquet
url $HF/dpdl-benchmark/Places365-Validation/resolve/main/data/val-00000-of-00005.parquet $RAW/gate/places.parquet   # csail.mit.edu: ~20 KB/s
url $HF/mcimpoi/minc-2500_split_1/resolve/main/data/test-00000-of-00001-9ca799ad09695eff.parquet $RAW/gate/minc_test.parquet
url $HF/mcimpoi/minc-2500_split_1/resolve/main/data/validation-00000-of-00001-7984726e190ae40b.parquet $RAW/gate/minc_val.parquet
url $HF/mcimpoi/minc-2500_split_1/resolve/main/data/train-00000-of-00005-dbe3fdb3f07f1fda.parquet $RAW/gate/minc_train0.parquet
echo GATE_DATA_DONE
fi
if [ "${1:-all}" != gate ]; then
kg asosenge/fitzpatrick17k fitzpatrick17k 512
kg joydippaul/mpox-skin-lesion-dataset-version-20-msld-v20 msldv2 512 - aug
kg shubhamgoel27/dermnet dermnet 512
kg kelixo25/31-classes-of-skin-disease atlas31 512
kg tiulongchau/sd-198 sd198 1024
echo KG_DONE
fi
