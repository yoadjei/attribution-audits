#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
base=https://raw.githubusercontent.com/huggingface/pytorch-image-models/main
curl -fsSL https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/imagenet_class_index.json -o classes.json
if [ ! -s upstream.py ]; then curl -fsSL "$base/timm/models/resnet.py" -o upstream.py; fi
for task in imagenet sketch imagenetv2-matched-frequency imagenet-r imagenet-a; do
  if [ ! -s "$task.csv" ]; then curl -fsSL "$base/results/results-$task.csv" -o "$task.csv"; fi
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
mkdir -p probes weights
curl -fsSL --retry 3 https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz -o data.tgz
tar xzf data.tgz
for f in FudanPed00054.png astronaut.jpg dog1.jpg dog2.jpg leaning_tower.jpg person1.jpg pottery.jpg;do curl -fsSL https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/$f -o probes/$f;done
sha256sum -c sources.sha256
python fetch.py
mkdir -p recorded
for f in *.npz;do if test -f "$f"; then mv "$f" recorded/;fi;done
python inference.py
python results.py
python sensitivity.py
python stability.py
python check.py
