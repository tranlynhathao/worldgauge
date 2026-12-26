#!/usr/bin/env bash
# Builds the demo in build/site: the page and, for every street in streets.json or only for ONE, its videos, labels and
# verdicts, which are kept in STAGES for the next time. The streets in 3D and their films take machines some hours to
# make, so they are copied from STREETS.
set -euo pipefail
cd "$(dirname "$0")/.."
site=build/site stages=${STAGES:-build/stages}
mkdir -p "$site/stages"
cp -R web/*.html web/*.css web/*.js web/car.gz web/people.pack web/icon.svg web/fonts "$site/"
cp measurements/people/weather.json "$site/stages/"
jq -r --arg one "${ONE:-}" '.[] | select($one == "" or .name == $one) | [.name, .set, .clip, .chunk] | @tsv' web/streets.json | while read -r name set clip chunk; do
  [ -f "$stages/$name/stage.json" ] || ${WORLDGAUGE:-worldgauge} stage --sample "measurements/$set/sample.csv.gz" \
    --found measurements/streets/found.jsonl.gz --confirmed measurements/streets/confirmed.jsonl.gz \
    --pasted measurements/streets/pasted.jsonl.gz --cutouts measurements/cutouts.png \
    --clip "$clip" --chunk "$chunk" --data "${DATA:-data}" --out "$stages/$name" < /dev/null
  mkdir -p "$site/stages/$name" && cp "$stages/$name"/* "$site/stages/$name/"
  for file in "${STREETS:-streets}/$name"-*; do cp "$file" "$site/stages/$name/${file##*/"$name"-}"; done
done
# Not every weather has all its films, so the page is told which ones there are. And it is told whether the missing
# people were found once they were put back into the videos, who stands on water in four of five frames, with how
# often the laser scanner hit the ground there, and what the text that Cosmos was given says of people.
find "$site/stages" -name '*.film' -o -name '*.road' | jq -nR --slurpfile streets web/streets.json \
  --slurpfile completed measurements/streets/completed.json \
  --slurpfile ground <(gzip -dc measurements/streets/ground.jsonl.gz) \
  --slurpfile prompts measurements/streets/prompts.json '
  [inputs | split("/")[-2:]] as $files | [$streets[0][] | . as $street | .name as $name
  | {name, title, first, completed: ($completed[0][$name] // {}),
     prompt: ($prompts[0][$name] // {} | map_values(.people)),
     water: (reduce ($ground[] | select((.clip | startswith($street.clip)) and .chunk == $street.chunk
       and .water >= .8 * .frames)) as $row ({}; .[$row.weather][$row.object] = $row.hits)),
     has: ([$files[] | select(.[0] == $name)[1]] | sort)}]' > "$site/stages/list.json"
du -sh "$site"
