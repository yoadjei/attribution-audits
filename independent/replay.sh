#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p ../ext
if [ "${1:-}" = train ]; then
 curl -fsSL https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip -o ../ext/air.zip
 curl -fsSL https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip -o ../ext/har.zip
 sha256sum -c inputs.sha256
 python train.py air
 python train.py har
fi
python compare_rules.py
python verify.py
if [ "${1:-}" = train ]; then
 python repeat.py
 (cd reverse && python train.py har)
fi
python exact.py
python margins.py
python curves.py
python sensitivity.py
(cd reverse && python compare_rules.py && PYTHONPATH=../.. python ../verify.py)
python fullcheck.py
python gap.py
