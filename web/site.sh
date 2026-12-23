#!/usr/bin/env bash
# Builds the demo in build/site: the page, and the points and videos of every street in streets.json.
set -euo pipefail
cd "$(dirname "$0")/.."
site=build/site
mkdir -p "$site/stages"
cp -R web/index.html web/app.css web/app.js web/view.js web/icon.svg web/fonts "$site/"
jq '[.[] | {name, title}]' web/streets.json > "$site/stages/list.json"
jq -r '.[] | [.name, .set, .clip, .chunk] | @tsv' web/streets.json | while read -r name set clip chunk; do
  [ -f "$site/stages/$name/stage.json" ] && continue
  ${WORLDGAUGE:-worldgauge} stage --sample "measurements/$set/sample.csv.gz" --judged "measurements/$set/findings.jsonl.gz" \
    --clip "$clip" --chunk "$chunk" --data "${DATA:-data}" --out "$site/stages/$name" < /dev/null
done
du -sh "$site"
