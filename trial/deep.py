"""How far away everything is in the key frames, after Depth Anything 3, which is told where the camera was: deep.py STREET-WEATHER CODE WEIGHTS OUT [DATA]"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from worldgauge import archive, cosmos, detect, street
from worldgauge.scene import HEIGHT, WIDTH

name, code, weights, out = sys.argv[1], *map(Path, sys.argv[2:5])
row = {r['name']: r for r in json.load(open('web/streets.json'))}[name.rsplit('-', 1)[0]]; weather = name.rsplit('-', 1)[1]
entries = [e for e in archive.load_index(Path(f"measurements/{row['set']}/sample.csv.gz")) if (v := cosmos.Video.named(e.name)).clip.startswith(row['clip']) and v.chunk == row['chunk'] and v.weather == weather]
store = cosmos.Store(Path(sys.argv[5] if len(sys.argv) > 5 else 'data')); [(video, path)] = store.videos(entries).items(); scene = store.scene(video.clip, video.chunk)
frames = dict(detect.frames(path, sorted(map(int, street.KEYS))))
# Two cameras without a bend for every key frame, one to each side.
SIDE, UP, HALF, WIDE, HIGH = np.radians(28.5), np.radians(4), np.radians(33), 504, 518
focal = WIDE / 2 / np.tan(HALF); y, x = np.mgrid[:HIGH, :WIDE] + 0.5; local = np.stack([(x - WIDE / 2) / focal, (y - HIGH / 2) / focal, np.ones_like(x)], -1)
def turned(yaw):  # from this camera to the car's: x right, y down, z ahead
    c, s, a, b = np.cos(yaw), np.sin(yaw), np.cos(UP), np.sin(UP)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])
def look(picture, at):
    x, y = at[..., 0].clip(0.5, WIDTH - 0.501) - 0.5, at[..., 1].clip(0.5, HEIGHT - 0.501) - 0.5; i, j = x.astype(int), y.astype(int); a, b = (x - i)[..., None], (y - j)[..., None]
    p = picture.astype(np.float32); return (p[j, i] * (1 - a) + p[j, i + 1] * a) * (1 - b) + (p[j + 1, i] * (1 - a) + p[j + 1, i + 1] * a) * b
pictures, poses, turns = [], [], [turned(-SIDE), turned(SIDE)]
for f in map(int, street.KEYS):
    for t in turns:
        at = scene.camera.project((local.reshape(-1, 3) @ t.T)).reshape(HIGH, WIDE, 2); pictures.append(look(frames[f], at) / 255)
        pose = scene.camera_pose(f).copy(); pose[:3, :3] = pose[:3, :3] @ t; poses.append(pose)
pictures, poses = np.stack(pictures).astype(np.float32), np.stack(poses)
sys.path.insert(0, str(code / 'src'))
from omegaconf import OmegaConf
from depth_anything_3.cfg import create_object
net = create_object(OmegaConf.create(json.loads((weights / 'config.json').read_text())['config'])).eval()
if (weights / 'model.safetensors').exists():
    from safetensors.torch import load_file
    kept = {k.removeprefix('model.'): v for k, v in load_file(weights / 'model.safetensors').items()}; print(net.load_state_dict(kept, strict=False))
else: pictures, poses = pictures[:4], poses[:4]
to = np.linalg.inv(poses); to = to @ np.linalg.inv(to[0]); spread = np.median(np.linalg.norm(np.linalg.inv(to)[:, :3, 3], axis=1)); to[:, :3, 3] /= max(spread, 1e-1)
bend = np.tile(np.array([[focal, 0, WIDE / 2], [0, focal, HIGH / 2], [0, 0, 1]]), (len(pictures), 1, 1))
light = (torch.from_numpy(pictures).permute(0, 3, 1, 2) - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
started = time.time()
with torch.inference_mode(): said = net(light[None], torch.from_numpy(to)[None].float(), torch.from_numpy(bend)[None].float())
depth, sure = said['depth'][0].float().numpy(), said['depth_conf'][0].float().numpy(); print('depth', depth.shape, np.percentile(depth, [1, 25, 50, 75, 99]).round(3), 'conf', np.percentile(sure, [1, 50, 99]).round(2), round(time.time() - started), 's')
eyes = np.linalg.inv(np.concatenate([said['extrinsics'][0].float().numpy()[:, :3], np.tile([[[0, 0, 0, 1]]], (len(pictures), 1, 1))], 1))[:, :3, 3]; real = poses[:, :3, 3]
scale = np.linalg.norm(real - real.mean(0), axis=1).sum() / np.linalg.norm(eyes - eyes.mean(0), axis=1).sum(); print('scale', scale, 'spread', spread)
# Back to the pixels of the network: along their rays, from the camera that has them closer to its middle.
rays = scene.camera.rays(street._pixels()); away = np.zeros((len(pictures) // 2, street.HIGH, street.WIDE), np.float32); trust = np.zeros_like(away)
sums, weight = np.zeros_like(away), np.zeros_like(away) + 1e-9
for k, t in enumerate(turns):
    v = rays @ t; ahead = v[:, 2] > 0.2; u = np.where(ahead, v[:, 0] / np.where(ahead, v[:, 2], 1) * focal + WIDE / 2, -9); w = np.where(ahead, v[:, 1] / np.where(ahead, v[:, 2], 1) * focal + HIGH / 2, -9)
    inside = (u > 1) & (u < WIDE - 1) & (w > 1) & (w < HIGH - 1); i, j = u[inside].astype(int), w[inside].astype(int)
    edge = np.minimum(np.minimum(u, WIDE - u), np.minimum(w, HIGH - w))[inside].clip(1, 40) / 40
    for n in range(len(away)):
        d = depth[2 * n + k][j, i] * scale / v[inside, 2]; flat, much, c = sums[n].reshape(-1), weight[n].reshape(-1), trust[n].reshape(-1)
        flat[inside] += edge * np.log(d.clip(0.1, 2000)); much[inside] += edge; c[inside] = np.maximum(c[inside], sure[2 * n + k][j, i])
away = np.where(weight > 1e-6, np.exp(sums / weight), np.nan).astype(np.float32)
out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out, away=away.astype(np.float16), sure=trust.astype(np.float16)); print('known', np.isfinite(away).mean().round(3))
# The pictures, what it says, how sure it is, and what the first network said.
from PIL import Image
def paint(v, low=3, high=150):
    t = (np.log(np.nan_to_num(v, nan=high).clip(low, high)) - np.log(low)) / np.log(high / low); return (np.stack([1.5 - abs(4 * t - k) for k in (1, 2, 3)], -1).clip(0, 1) * 255).astype(np.uint8)
u, v = np.minimum(street._pixels().astype(int), (WIDTH - 1, HEIGHT - 1)).T; tiles = []; given = Path(sys.argv[6]) if len(sys.argv) > 6 else None
if given:
    with np.load(given / 'network.npz') as z: place = z['position']
for j in (0, 4, 8, 11, 14, 17)[: len(away)]:
    p = frames[int(street.KEYS[j])][v, u].reshape(street.HIGH, street.WIDE, 3); c = np.repeat((trust[j] / np.nanpercentile(trust, 99) * 255).clip(0, 255).astype(np.uint8)[..., None], 3, 2); parts = [p, paint(away[j]), c]
    if given: eye = (np.linalg.inv(scene.camera_pose(0)) @ scene.camera_pose(int(street.KEYS[j])))[:3, 3]; parts.append(paint(np.linalg.norm(place[j] - eye, axis=-1)))
    tiles.append(np.concatenate(parts))
Image.fromarray(np.concatenate(tiles, 1)[::2, ::2]).save(out.with_suffix('.jpg'), quality=88)
