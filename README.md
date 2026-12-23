# Worldgauge

Checks generated driving worlds against the 3D scenes they were made from, object by object.

World models such as NVIDIA Cosmos turn a labelled 3D scene into video, and that video trains the perception of cars and robots. A pedestrian who is in the labels but not in the picture teaches the wrong thing. Worldgauge finds such cases: for every car and person in the scene it works out where the camera should see them, looks there, and says whether they were drawn and how many metres off.

It runs on [Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams), in which each of 12,000 stretches of road was drawn in seven kinds of weather and light.

> [!NOTE]
> Under construction. The measurements are still being made, and none is published yet.

## Use

Needs [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs).

```sh
uv sync
curl -Lo model.onnx https://huggingface.co/onnx-community/dfine_x_obj2coco-ONNX/resolve/main/onnx/model.onnx

uv run worldgauge sample --index index/videos.csv.gz --stretches 2 --seed 7 --out sample.csv.gz
uv run worldgauge detect --sample sample.csv.gz --model model.onnx --out found/all.jsonl
uv run worldgauge judge --found found --out findings.jsonl
```

`sample` draws stretches of road, `detect` finds the road users in their videos (about two minutes a video on two CPU cores), and `judge` compares them with the scene. Only the videos in the sample are downloaded.

## How it works

**One video out of 713 GB.** The videos lie in a single `.tar.gz` in 17 parts, which can normally be read only from its start. Worldgauge finds where compressed blocks begin at any bit of the stream, reads the tar header behind them and jumps to the next one. That gave an index of all 84,000 videos (`index/`), and each is now one range request.

**What the camera should see.** Rays go through the car's wide-angle lens at every labelled box. This tells which objects are in the picture, how large they are, and which of them another object hides. Only those that can be seen well are asked about.

**What was drawn.** A detector ([D-FINE](https://github.com/Peterande/D-FINE)) finds the road users in the video. The bottom edge of each is followed along its ray to the ground, which gives its distance from where it should stand in metres, with the doubt that three pixels make.

**Whose fault it is.** The same scene exists in seven versions. An object that is clear in six of them and gone in one was lost by the generator, not by the labels.

## Layout

| Folder | What is in it |
|---|---|
| `crates/core` | The archive reader and the camera, in Rust without `unsafe` |
| `crates/python` | Their Python bindings |
| `src/worldgauge` | The dataset, the detector, the judge and the command line |
| `fuzz` | Damaged archives for the reader |

```sh
cargo test --workspace --release
uv run pytest
```

## Licence

Apache 2.0. The dataset is NVIDIA's, under CC BY 4.0. Built on NVIDIA Cosmos.
