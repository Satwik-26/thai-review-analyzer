#!/usr/bin/env bash
# Downloads the public Wongnai review corpus (LGPL-3.0) into data/.
set -euo pipefail
mkdir -p data
[ -f data/w_review_train.csv ] && exit 0
curl -sL -o data/review_dataset.zip https://github.com/wongnai/wongnai-corpus/raw/master/review/review_dataset.zip
unzip -o -q data/review_dataset.zip -d data -x '__MACOSX/*'
