# Worldgauge

Checks generated driving worlds against the 3D scenes they were made from, object by object.

[![The viewer. A silver car drives along an avenue at sunset that was rebuilt in 3D from a generated video. A red, see-through car and a red figure marked Missing person, 37 m show who is in the labels and not in the video. Beside it are that video and a table of who was found in each of seven weathers.](docs/viewer.webp)](https://tranlynhathao.github.io/worldgauge/?street=avenue)

**[Walk through three of the streets in the browser](https://tranlynhathao.github.io/worldgauge/)**

World models such as NVIDIA Cosmos turn a labelled 3D scene into video, and that video trains the perception of cars and robots. A pedestrian who is in the labels but not in the picture teaches the wrong thing. Worldgauge finds such cases: for every car and person in the scene it works out where the camera should see them, looks there, and says whether they were drawn and how many metres off.

It runs on [Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams), in which each of 12,000 stretches of road was drawn in seven kinds of weather and light.

## What it found

**Cosmos left out about half of the people it was told to draw, and few of the vehicles.** This is the share of the looks at an object in which it was really in the video:

| | People | in the right place | Vehicles | in the right place |
|---|---|---|---|---|
| In plain view on the real drive, within 30 m | **51 %** (42 to 61) | 34 % (24 to 46) | **93 %** (87 to 100) | 85 % (82 to 94) |
| Everything the labels say can be seen well | 40 % (31 to 52) | 27 % (19 to 37) | 82 % (76 to 87) | 70 % (62 to 80) |

An object that is not in its place but less than its own width beside it counts as drawn. These are 9,408 looks at 180 objects in 140 videos: 20 stretches of road with people in them, from 13 drives, each in seven versions. A detector looked at all of them. A person then judged 200 looks at random without knowing what the detector had said, and the table is corrected by their answers. The ranges hold 95 of 100 results when whole drives are drawn again.

What to keep in mind: one person judged the pictures, and gave the same answer to 12 of the 15 that came twice. The first row was added after the second was known. The videos are those of the dataset, so nothing here is about newer Cosmos models. The judge has become more careful since, as told [below](#how-it-works), and the viewer shows what the new one says. The files in `measurements/people` give the table again as it was measured, and the second row without `--witness`:

```sh
cd measurements/people
uv run worldgauge trust --judged findings.jsonl.gz --cases cases.jsonl --answers answers.jsonl --witness witness.jsonl.gz
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/check.dark.svg">
  <img src="docs/check.light.svg" width="880" alt="Cosmos draws a labelled scene seven times. From the scene's boxes and camera, rays through the lens give the view that is to be expected. A detector finds the road users in the videos. The judge compares the two object by object, asks the real car's LiDAR what was hidden that day, and a viewer shows the street in 3D.">
</picture>

## Use

Needs [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs).

```sh
uv sync
curl -Lo model.onnx https://huggingface.co/onnx-community/dfine_x_obj2coco-ONNX/resolve/main/onnx/model.onnx

uv run worldgauge sample --index index/videos.csv.gz --stretches 2 --seed 7 --out sample.csv.gz
uv run worldgauge detect --sample sample.csv.gz --every 2 --closer --model model.onnx --out found/all.jsonl
uv run worldgauge judge --found found --out findings.jsonl
```

`sample` draws stretches of road, `detect` finds the road users in every second frame of their videos, with a closer look where the scene has somebody small (about a quarter of an hour a video on four CPU cores), and `judge` compares them with the scene. Only the videos in the sample are downloaded.

A second model can be asked as well, so that nobody is called missing on the word of one alone. It takes about half a minute a frame:

```sh
uv pip install torch transformers scipy
uv run --no-sync worldgauge segment --sample sample.csv.gz --every 2 --out segments
uv run worldgauge confirm --found found --segments segments --out confirmed.jsonl.gz
uv run worldgauge judge --found found --confirmed confirmed.jsonl.gz --out findings.jsonl
```

`witness` asks the real car's LiDAR what stood before each object, and `cases` draws looks at random for a person to judge by eye, which tells how often the detector itself is wrong. `trust` turns the answers into a corrected result.

The viewer shows a street of the generated video in 3D, and in red whoever is missing from it. It takes the finished streets from this repository's release and needs [jq](https://jqlang.org) to build:

```sh
gh release download streets --repo tranlynhathao/worldgauge --dir streets
WORLDGAUGE="uv run worldgauge" web/site.sh
python3 -m http.server -d build/site
```

## How it works

**One video out of 713 GB.** The videos lie in a single `.tar.gz` in 17 parts, which can normally be read only from its start. Worldgauge finds where compressed blocks begin at any bit of the stream, reads the tar header behind them and jumps to the next one. That gave an index of all 84,000 videos (`index/`), and each is now one range request.

**What the camera should see.** Rays go through the car's wide-angle lens at every labelled box. This tells which objects are in the picture, how large they are, and which of them another object hides. Only those that can be seen well are asked about.

**What was drawn.** Two models of different kinds look at every second frame of the video: a detector, [D-FINE](https://github.com/Peterande/D-FINE), which finds the road users, and [OneFormer](https://huggingface.co/shi-labs/oneformer_cityscapes_swin_large), which says what every pixel shows. What the detector found is followed from frame to frame, and all objects of the scene are then paired with all figures in the video at once. A figure stands for one road user only, the one whose way it goes, so nobody who walks through somebody's place counts as them, and the one in plain view comes before the one behind. What both models see in a fair share of the frames is there in the others too, as it is the same figure. Somebody is missing when both see nobody in their place in at least three quarters of the frames. Where the models disagree, where something is too faint to be sure of, or where a neighbour could be meant, the answer is that it cannot be told. The bottom edge of whoever was found is followed along its ray to the ground, which gives their distance from where they should stand in metres, with the doubt that three pixels make.

**Whose fault it is.** The same scene exists in seven versions. An object that is clear in six of them and gone in one was lost by the generator, not by the labels. And the labels say nothing of trees and walls, but the LiDAR of the real drive does: its beams tell whether anything stood before the object that day.

**The street in 3D.** [Instant NuRec](https://github.com/NVIDIA/instant-nurec), a network that NVIDIA trained on real drives, guesses from 18 frames of the video where every pixel lies. Worldgauge merges this into about a million Gaussians, lays the road as a flat sheet, and gives each labelled vehicle a closed body in its box, painted by the frame that shows it best. A differentiable rasterizer in Rust then fits them to the video, on four CPU cores without a GPU. The browser draws them with WebGL 2 and adds what the nearest video frames still have in detail, but only where their pixels lie on the same surface. On large screens it also adds finer lines that [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) drew into those frames, which are a guess and nothing that the video shows. In the car, the viewer shows the frames of the video themselves, enlarged and without the bend of the lens. From behind the car, and when somebody turns the camera, much comes into view that the camera in front never saw well. The 3D street is therefore photographed from there, and [Harmonizer](https://github.com/NVIDIA/harmonizer), which NVIDIA trained to turn torn renderings into pictures, repairs the photographs. For every pixel the viewer takes the ones that were made closest by and that saw this very place, as in an [unstructured lumigraph](https://doi.org/10.1145/383259.383309), so nothing swims when the camera moves. Not every weather has these photographs yet. What they show is a guess as well, and `?raw` in the address shows the street without it. From the films from inside and from behind the road is laid as one picture seen from above, a few centimetres to the pixel, so that lanes and arrows stay sharp when the camera turns away or rises. Every picture is joined with the ones before it, as in temporal anti-aliasing, so that edges are smooth and noise fades. `.github/workflows/streets.yml` has all the steps.

**Who is missing.** They walk, ride and drive through the street in red. Where they are and how fast they go comes from the labels, and only how they move their arms and legs is made up.

## Next to other tools

NVIDIA's own [Cosmos Evaluator](https://github.com/NVIDIA/cosmos-evaluator) has an objects check built on the same idea: project the labelled boxes into the video and see whether the object is there, with a segmentation model. It also checks lanes, signs and traffic lights, and runs as a service. [WorldLens](https://arxiv.org/abs/2512.10958) and [Orbia](https://arxiv.org/abs/2610.20693) score whole world models rather than single objects.

Its rule for scoring an object is published, so the same 200 judged looks can tell how the two ways compare. The model here is [OneFormer](https://huggingface.co/shi-labs/oneformer_cityscapes_swin_large) and not NVIDIA's, whose licence does not allow results to be published: **these are not the results of their tool.** An object counts as drawn from a score of 0.3, below which their documentation says it may be missing.

| In the right place | Finds, of what is there | Right, when it says there | Agrees with the person |
|---|---|---|---|
| People, published rule | 85 % (76 to 96) | 80 % (68 to 94) | 90 % (83 to 96) |
| People, Worldgauge | 76 % (57 to 100) | 75 % (56 to 86) | 87 % (78 to 95) |
| Vehicles, published rule | 88 % (74 to 98) | 86 % (75 to 96) | 82 % (68 to 92) |
| Vehicles, Worldgauge | 92 % (85 to 100) | 88 % (76 to 100) | 86 % (73 to 98) |

In the right place, the published rule did a little better on people and Worldgauge on vehicles. When an object just beside its place counts too, the published rule was ahead on both: it agreed with the person in 85 % against 79 % of the looks at people, and in 91 % against 86 % at vehicles. In none of these are 200 looks enough to tell the difference from chance. `overlap` makes the scores and `compare` the table.

What Worldgauge adds is how far such an answer can be trusted. It gives the error in metres with its doubt, compares the seven versions of a scene, asks the LiDAR whether the object stood in plain view, and corrects the result by what a person saw.

## Layout

| Folder | What is in it |
|---|---|
| `crates/core` | The archive reader, the camera and the rasterizer, in Rust without `unsafe` |
| `crates/python` | Their Python bindings |
| `src/worldgauge` | The dataset, the detector, the judge, the LiDAR and the command line |
| `web` | The viewer, in WebGL 2 without libraries |
| `rebuild` | How the two networks run without a GPU, and how the viewer's car was simplified |
| `measurements` | Which videos were looked at and what was found in them |
| `fuzz` | Damaged archives for the reader |

```sh
cargo test --workspace --release
uv run pytest
```

## Licence

Apache 2.0. The dataset is NVIDIA's, under CC BY 4.0, the weights of Instant NuRec and Harmonizer are under the NVIDIA Open Model License, and Real-ESRGAN is under the BSD 3-Clause licence. The viewer's car is simplified from [Car Concept](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept) by Eric Chadwick, © 2024 Darmstadt Graphics Group GmbH, CC BY 4.0, without its logos. The icons in the drawing are [Lucide](https://lucide.dev)'s (ISC) and the typeface is Barlow (OFL). Built on NVIDIA Cosmos.
