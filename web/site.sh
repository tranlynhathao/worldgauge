#!/usr/bin/env bash
# Builds the demo in build/site: the page and, for every street in streets.json, its videos, labels and verdicts. The
# streets in 3D take about twenty minutes each to make, so they are copied from STREETS, where streets.yml leaves them.
set -euo pipefail
cd "$(dirname "$0")/.."
site=build/site
mkdir -p "$site/stages"
cp -R web/*.html web/*.css web/*.js web/car.gz web/icon.svg web/fonts "$site/"
jq '[.[] | {name, title, first}]' web/streets.json > "$site/stages/list.json"
jq -r '.[] | [.name, .set, .clip, .chunk] | @tsv' web/streets.json | while read -r name set clip chunk; do
  [ -f "$site/stages/$name/stage.json" ] || ${WORLDGAUGE:-worldgauge} stage --sample "measurements/$set/sample.csv.gz" \
    --found "measurements/$set/found.jsonl.gz" --confirmed "measurements/$set/confirmed.jsonl.gz" \
    --clip "$clip" --chunk "$chunk" --data "${DATA:-data}" --out "$site/stages/$name" < /dev/null
  for file in "${STREETS:-streets}/$name"-*; do cp "$file" "$site/stages/$name/${file##*/"$name"-}"; done
done
du -sh "$site"
