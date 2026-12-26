# Worldgauge

Checks AI-made driving videos against the real drives behind them, before self-driving cars learn from them: who is missing, and what is in the wrong place.

[![The viewer at a street corner in the snow. A red figure in a red box, marked A person should be here, 16 m, stands on an empty pavement, and a red cyclist, marked A rider should be here, 31 m, on an empty lane. Beside it are the generated video with boxes around everybody it was asked for, the laser picture of that person from the real drive, the plan that Cosmos was given, and the same place in all seven weathers: nobody is there in five of them, and in two it cannot be told.](docs/viewer.webp)](https://tranlynhathao.github.io/worldgauge/?street=crowd&weather=Golden_hour)

**[Walk through three of the streets in the browser](https://tranlynhathao.github.io/worldgauge/)**

Self-driving cars have to learn from far more rain, snow and night than anybody can film. So world models such as NVIDIA Cosmos draw a real drive again in other weather, and the labels of that drive, which say who was where, are used for the new video too. But the video often leaves people out, and then the labels teach a car to see somebody where nobody is. Worldgauge finds such cases: for every car and person in the scene it works out where the camera should see them, looks there, and says whether they were drawn and how many metres off. Then it writes the labels again so that they fit the video.

It runs on [Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams), in which each of 12,000 stretches of road was drawn in seven kinds of weather and light.

## What it found

**Cosmos leaves out many of the people it is told to draw, and more of them in snow, in rain and at night.** This is what became of the same 91 people in seven kinds of weather and light:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/weather.dark.svg">
  <img src="docs/weather.light.svg" width="830" alt="Of the same 91 people, 49 % are missing in snow, 47 % in rain, 45 % at night, 44 % in fog, 37 % in the golden hour, 36 % in the sun and 31 % in the morning. Found were 33, 25, 31, 41, 35, 41 and 52 %. The others are there at times, or it cannot be told.">
</picture>

Each of 20 stretches of road was drawn seven times from the same labels, so what differs between the bars is the weather. In rain, in snow and at night 47 % of the people are missing, in the morning and in the sun 34 %. That is 14 points more (5 to 20), and most of it is in the distance: beyond 30 m 69 % are missing against 40 %. Videos of bad weather are generated because real drives in it are rare, and they are the ones that most often have a person in their labels whom nobody can see. Two of the 15 drives, which are in the viewer, gave the idea for this comparison. Without them it is 57 % against 45 %, and that difference could still be chance (0 to 21).

**Close to the car, about half of the people and nearly all of the vehicles are there.** This is the share of the looks at an object in which it was really in the video, corrected by a person, who judged 200 of the looks without knowing what the detector had said:

| | People | in the right place | Vehicles | in the right place |
|---|---|---|---|---|
| In plain view on the real drive, within 30 m | **51 %** (42 to 61) | 34 % (24 to 46) | **93 %** (87 to 100) | 85 % (82 to 94) |
| Everything the labels say can be seen well | 40 % (31 to 52) | 27 % (19 to 37) | 82 % (76 to 87) | 70 % (62 to 80) |

An object that is not in its place but less than its own width beside it counts as drawn. These are 9,408 looks at 180 objects in the same 140 videos. The ranges hold 95 of 100 results when whole drives are drawn again.

**Some of them would have to walk on water.** The plan that Cosmos gets says where the road users are, but not where the land ends. One street in the viewer runs beside a marina, and in its golden hour the painted shore has moved up to the road. Five of the seven people who are missing there belong on the strip that has become a lake. Two whom the video does show are on the water as well, one of them on a bicycle. On the real drive the laser scanner hit solid ground around the feet of each of the seven at least 482 times. In rain and at night it is one person each, and in the other weathers of that street and on the two other streets it is nobody.

**Where the text does not say that somebody on foot is there, nobody is seen there more often.** Besides the plan, Cosmos was given a text for each video. In 66 stretches of road, chosen because only some of their seven texts say that somebody on foot is there, two AI readers looked at six stills of each marked place: of 96 labelled, mostly small pedestrians, and for comparison of three other kinds of places in the same 462 videos. Everybody is compared with themselves, and the weather is taken out:

| In the same videos | The readers see nobody in | Where the text does not say that somebody on foot is there |
|---|---|---|
| Labelled pedestrians | 78 % of the stills | **+20 points** (12 to 29) |
| Places beside them, where nobody is labelled | 97 % | −0.4 (−5 to 4) |
| Faint people pasted in there | 32 % | +1.4 (−12 to 14) |
| Labelled vehicles | 5 % (no vehicle) | +0.1 (−4 to 5) |

These texts say that nobody is there, that there is hardly any pedestrian activity, or nothing about it. They were not dealt out at random, so this does not show that the wording is the cause. Choose somebody in the viewer to read what the text says of people.

What to keep in mind: one person judged the pictures, and gave the same answer to 12 of the 15 that came twice. The first row was added after the second was known. The table is from an earlier judge, which had one model and fewer frames, and the chart is from the one that is told [below](#how-it-works). The videos are those of the dataset, so nothing here is about newer Cosmos models. They are better, but people are still their weak spot: in NVIDIA's own check of its newest driving models, how well the drawn objects match the plan is 0.39 for pedestrians and 0.91 for vehicles, where 1 is best (F1, [table 17 of the report](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf)). The files in `measurements/people` give the chart and the first table again, and its second row without `--witness`. Those in `measurements/prompts` give the second table:

```sh
cd measurements/people
uv run worldgauge judge --found found.jsonl.gz --confirmed confirmed.jsonl.gz --out judged.jsonl
uv run worldgauge tally --judged judged.jsonl --looked looked.jsonl.gz
uv run worldgauge trust --judged findings.jsonl.gz --cases cases.jsonl --answers answers.jsonl --witness witness.jsonl.gz
cd ../prompts
uv run worldgauge readers --looked looked.jsonl.gz --prompts prompts.csv.gz
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/check.dark.svg">
  <img src="docs/check.light.svg" width="880" alt="Cosmos draws a labelled scene seven times. From the scene's boxes and camera, rays through the lens give the view that is to be expected. Two AI models look for the road users in the videos. The judge compares the two object by object, asks the real car's LiDAR what was hidden that day, and a viewer shows the street in 3D. Two tests keep the judge honest: made-up people who are added to the labels must not be found, and people pasted into the video must be.">
</picture>

## How far to trust it

A judge that errs now and then is of use only to those who know how often. Worldgauge tests itself with people who are not real, from both sides, and with a person's answers:

| Test | The judge should | It did |
|---|---|---|
| 798 made-up people in the labels | not find them | called 12 of them drawn (**1.5 %**) |
| 441 made-up vehicles in the labels | not find them | called none of them drawn |
| 725 people pasted into the 79 places where somebody is missing | see them | saw **98 %**, and in every place at least three quarters |
| Those 79 people, and 5 who may be missing, put back into the videos | find them | found 81 of the 84 (**96 %**) |
| 200 looks that a person judged without knowing its answer | say the same | did in 143 of 152 (**94 %**), and in 36 it could not tell |
| 89 people in all seven weathers (623 places), looked at by two other models that do not know its answer | agree with them where it decides | where it says missing (260 places) they see nobody in **89 %** and **87 %**, where it says drawn (226) they see somebody in **92 %** and **96 %** |

**Made-up people.** Each is one of the scene's own road users, up to 8 m further along their way or 3 m beside it, where the scene has nobody. The judge does not know which labels are made up, and nobody told Cosmos to draw these, so whoever it finds for one is a mistake. Proteomics counts its false matches this way ([Elias and Gygi, 2007](https://doi.org/10.1038/nmeth1019)).

**Pasted people.** Wherever somebody is missing, people whom Cosmos drew elsewhere are cut out and pasted in, as large as they should be there and in the light and haze of that place, and both models look again. "Missing" stands only if they see at least three quarters of them. Choose a red mark in the viewer to see the empty place next to the same place with somebody in it.

**People put back.** This is the whole way round. The missing people walk and ride through the videos as the viewer's *Put them back* draws them, in the light and the haze of the street and behind what stands in front of them. Both models look at these videos as they looked at the originals, and the judge follows and pairs what they find by the same rules. Three people are still not found: one stands in thick fog, one rides along behind a tree, and one is a child in a rain so blurred that only the detector sees them. Of the 182 verdicts on everybody else in these videos 8 changed as well: figures and labels are paired anew when there are more of them, and a few verdicts are close calls.

**A person's answers.** The looks were drawn at random from all 140 videos, and in 12 of them the person was not sure. The tests with people who are not real are on the 21 videos in the viewer.

**Two other readers.** Claude Sonnet 5.6 and GPT-6.2-sol, the two that looked at the texts' 66 stretches as well, got six stills of each place in these 140 videos, with the corners of the outline marked. Of each still they said whether somebody is inside the outline, right beside it or not there, or that they cannot tell. A reader sees nobody at a place if at least three quarters of the stills it is sure of are empty. Somebody right beside the outline counts as somebody. If only the inside counts, it is 96 and 97 % for missing and 84 and 82 % for drawn. In the other 137 places the judge cannot tell either, or somebody is there at times. The sharpest test is the 24 people who are missing in one weather and drawn in another. Where the judge misses them, the readers see nobody in 56 and 58 of 71 places, and where it says drawn, they see somebody in 50 and 57 of 59. They also point the same way about the weather: in rain, in snow and at night the share of stills in which they see nobody is 12 points higher than in the morning and in the sun (4 to 20). That is the mean of the two, 10 for one alone and 13 for the other.

All of these are about the judge and not about Cosmos. The people who are pasted are ones that both models had been sure of, so somebody whom Cosmos draws badly is harder to see than they are. And how far a figure may stand from its place was settled with the made-up people of these same videos, and with the person's answers known, so in other videos the judge may err more often. How the two readers are asked was chosen with those answers as well.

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

These are the two tests of the judge, and its word after the second:

```sh
uv run worldgauge decoys --found found --confirmed confirmed.jsonl.gz --segments segments --out decoys.jsonl
uv run --no-sync worldgauge paste --sample sample.csv.gz --found found --confirmed confirmed.jsonl.gz --cutouts measurements/cutouts.png --model model.onnx --out pasted.jsonl
uv run worldgauge judge --found found --confirmed confirmed.jsonl.gz --pasted pasted.jsonl --out findings.jsonl
```

`repair` writes the labels again, so that a detector can be trained with the videos and does not learn to see people where there are none:

```sh
uv run worldgauge repair --judged findings.jsonl --out repaired
```

For every video this gives the scene's label files without whoever is missing, and in `boxes.json` the boxes in the picture, in the form of COCO. Each box lies around the figure that was found, which may be a step beside its label. What there is no telling of is marked as a crowd, which COCO's tools neither reward nor punish. In the 21 videos of the viewer, the labels put 5,243 boxes on people who should be in plain view. 2,472 of them go, because Cosmos drew nobody there.

`complete` goes the other way and leaves the labels as they are: it draws the missing people into the video, from pictures that `rebuild/photograph.mjs` takes of the viewer. `.github/workflows/complete.yml` does this for the 21 videos and has the models look again.

`ground` tells who stands on painted water, from the LiDAR of the drive and from what `names` finds in every frame. `witness` asks the real car's LiDAR what stood before each object, and `cases` draws looks at random for a person to judge by eye, which tells how often the detector itself is wrong. `trust` turns the answers into a corrected result.

The viewer plays the generated video from the car, from behind it and from above, and shows in red whoever is missing from it. It takes the finished films from this repository's release and needs [jq](https://jqlang.org) to build:

```sh
gh release download streets --repo tranlynhathao/worldgauge --dir streets
WORLDGAUGE="uv run worldgauge" web/site.sh
python3 -m http.server -d build/site
```

## How it works

**One video out of 713 GB.** The videos lie in a single `.tar.gz` in 17 parts, which can normally be read only from its start. Worldgauge finds where compressed blocks begin at any bit of the stream, reads the tar header behind them and jumps to the next one. That gave an index of all 84,000 videos (`index/`), and each is now one range request.

**What the camera should see.** Rays go through the car's wide-angle lens at every labelled box. This tells which objects are in the picture, how large they are, and which of them another object hides. Only those that can be seen well are asked about.

**What was drawn.** Two models of different kinds look at every second frame of the video: a detector, [D-FINE](https://github.com/Peterande/D-FINE), which finds the road users, and [OneFormer](https://huggingface.co/shi-labs/oneformer_cityscapes_swin_large), which says what every pixel shows. What the detector found is followed from frame to frame, and all objects of the scene are then paired with all figures in the video at once. A figure stands for one road user only, the one whose way it goes, so nobody who walks through somebody's place counts as them, and the one in plain view comes before the one behind. What both models see in a fair share of the frames is there in the others too, as it is the same figure. Somebody is missing when both see nobody in their place in at least three quarters of the frames, and would have seen somebody there, as the [pasted people](#how-far-to-trust-it) show. Where the models disagree, where something is too faint to be sure of, or where a neighbour could be meant, the answer is that it cannot be told. The bottom edge of whoever was found is followed along its ray to the ground, which gives their distance from where they should stand in metres, with the doubt that three pixels make.

**Whose fault it is.** The same scene exists in seven versions. An object that is clear in six of them and gone in one was lost by the generator, not by the labels. And the labels say nothing of trees and walls, but the LiDAR of the real drive does: its beams tell whether anything stood before the object that day.

**The video from behind the car.** What the viewer plays is the video itself and not a model of it. From inside the car it shows the frames as they are, enlarged by [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), whose finer lines are a guess. From behind it shows each frame as a camera 60 cm higher would have seen it. For that Worldgauge has to know how far away everything in the frame is and what it is. [Depth Anything 3](https://github.com/ByteDance-Seed/depth-anything-3) guesses the distances from many frames at once. The road that the LiDAR measured on the real drive corrects them, and so does the way in which trees and houses pass by while the car drives. [EoMT](https://github.com/tue-mps/eomt) names the parts, so that every car and every person keeps its outline and moves as one. What the higher camera sees and the frame does not, like the road below the bonnet, comes from other frames of the same video in the light of this one, and [LaMa](https://github.com/advimman/lama) paints the holes that are left, which is a guess again. All of it runs on machines without a GPU, and `.github/workflows/street.yml` has the steps. The camera turns on the spot and only as far as the video reaches. The silver car is drawn into it, where the car that films comes to a moment later.

**The street in 3D.** A browser that cannot play these films gets a model of the street instead. [Instant NuRec](https://github.com/NVIDIA/instant-nurec), a network that NVIDIA trained on real drives, guesses from 18 frames of the video where every pixel lies. Worldgauge merges this into about a million Gaussians, lays the road as a flat sheet, and gives each labelled vehicle a closed body in its box, painted by the frame that shows it best. A differentiable rasterizer in Rust then fits them to the video, and the browser draws them with WebGL 2.

**The street from above.** One camera sees too little for this view, so it does not come from the video at all. It is the real street: the map of the scene, with every lane, crossing, line and sign, and the road, the houses and the trees as the LiDAR of the drive measured them. Everybody who should be there moves on it, in the colour of what was found. One look shows how far away they are and how close they come to the way of the car, another shows for each of them what all seven weathers made of them.

**How one can tell that somebody was there.** *Real drive* shows the street as the LiDAR measured it, from the place where the video is filmed, with everybody drawn from the points that the laser hit on them. Beside the seven videos of whoever is chosen stand these points and the drawing that Cosmos was given, in which everybody has a box. So for each of them the page shows what was measured, what was asked for and what was drawn.

**Who is missing.** They walk, ride and drive through the street in red. *Put them back* takes the red off the people: then they are in the light and the haze of the street and behind what stands in front of them, as if the video had shown them. Where they are, how tall they are and how fast they go comes from the labels. What they look like does not: they are ready-made people, whose steps are as long as that pace asks for.

## Next to other tools

NVIDIA's own [Cosmos Evaluator](https://github.com/NVIDIA/cosmos-evaluator) has an objects check built on the same idea: project the labelled boxes into the video and see whether the object is there, with a segmentation model. It also checks lanes, signs and traffic lights, and runs as a service. [WorldLens](https://arxiv.org/abs/2512.10958) and [Orbia](https://arxiv.org/abs/2610.20693) score whole world models rather than single objects. [GenLPO](https://arxiv.org/abs/2611.38965) finds whom a model left out with a 3D detector, and trains the model with that.

Its rule for scoring an object is published, so the same 200 judged looks can tell how the two ways compare. The model here is [OneFormer](https://huggingface.co/shi-labs/oneformer_cityscapes_swin_large) and not NVIDIA's, whose licence does not allow results to be published: **these are not the results of their tool.** An object counts as drawn from a score of 0.3, below which their documentation says it may be missing.

| In the right place | Finds, of what is there | Right, when it says there | Agrees with the person |
|---|---|---|---|
| People, published rule | 85 % (76 to 96) | 80 % (68 to 94) | 90 % (83 to 96) |
| People, Worldgauge | 76 % (57 to 100) | 75 % (56 to 86) | 87 % (78 to 95) |
| Vehicles, published rule | 88 % (74 to 98) | 86 % (75 to 96) | 82 % (68 to 92) |
| Vehicles, Worldgauge | 92 % (85 to 100) | 88 % (76 to 100) | 86 % (73 to 98) |

In the right place, the published rule did a little better on people and Worldgauge on vehicles. When an object just beside its place counts too, the published rule was ahead on both: it agreed with the person in 85 % against 79 % of the looks at people, and in 91 % against 86 % at vehicles. In none of these are 200 looks enough to tell the difference from chance. `overlap` makes the scores and `compare` the table.

What Worldgauge adds is how far such an answer can be trusted. It counts its own mistakes with people who are made up and people who are pasted in, gives the error in metres with its doubt, compares the seven versions of a scene, asks the LiDAR whether the object stood in plain view, corrects the result by what a person saw, and repairs the labels.

## Layout

| Folder | What is in it |
|---|---|
| `crates/core` | The archive reader, the camera and the rasterizer, in Rust without `unsafe` |
| `crates/python` | Their Python bindings |
| `src/worldgauge` | The dataset, the detector, the judge, the LiDAR and the command line |
| `web` | The viewer, in WebGL 2 without libraries |
| `rebuild` | How the films and streets are made without a GPU, and how the viewer's car and people were |
| `measurements` | Which videos were looked at and what was found in them |
| `fuzz` | Damaged archives for the reader |

```sh
cargo test --workspace --release
uv run pytest
```

## Licence

Apache 2.0. The dataset is NVIDIA's, under CC BY 4.0. Depth Anything 3 (Base) and LaMa are under Apache 2.0, EoMT is under the MIT licence, Real-ESRGAN under the BSD 3-Clause licence, and the weights of Instant NuRec under the NVIDIA Open Model License. The viewer's car is simplified from [Car Concept](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept) by Eric Chadwick, © 2024 Darmstadt Graphics Group GmbH, CC BY 4.0, without its logos. Its people are from [Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox), © 2020 Microsoft, under the MIT licence. The icons in the drawing are [Lucide](https://lucide.dev)'s (ISC) and the typeface is Barlow (OFL). Built on NVIDIA Cosmos.
