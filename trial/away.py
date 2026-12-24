"""How far away everything is in every frame, after Depth Anything 3, which is told where the camera was: away.py STREET-WEATHER CODE WEIGHTS PART/PARTS OUT [DATA]"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from worldgauge import archive, cosmos, detect
from worldgauge.scene import HEIGHT, WIDTH

name, code, weights, (part, parts), out = sys.argv[1], *map(Path, sys.argv[2:4]), map(int, sys.argv[4].split('/')), Path(sys.argv[5])
row = {r['name']: r for r in json.load(open('web/streets.json'))}[name.rsplit('-', 1)[0]]; weather = name.rsplit('-', 1)[1]
entries = [e for e in archive.load_index(Path(f"measurements/{row['set']}/sample.csv.gz")) if (v := cosmos.Video.named(e.name)).clip.startswith(row['clip']) and v.chunk == row['chunk'] and v.weather == weather]
store = cosmos.Store(Path(sys.argv[6] if len(sys.argv) > 6 else 'data')); [(video, path)] = store.videos(entries).items(); scene = store.scene(video.clip, video.chunk)
frames = dict(detect.frames(path, range(121)))
# Two cameras without a bend for every frame, one to each side.
SIDE, UP, HALF, WIDE, HIGH = np.radians(28.5), np.radians(4), np.radians(33), 504, 518
focal = WIDE / 2 / np.tan(HALF); y, x = np.mgrid[:HIGH, :WIDE] + 0.5; local = np.stack([(x - WIDE / 2) / focal, (y - HIGH / 2) / focal, np.ones_like(x)], -1)
def turned(yaw):  # from this camera to the car's: x right, y down, z ahead
    c, s, a, b = np.cos(yaw), np.sin(yaw), np.cos(UP), np.sin(UP)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])
def look(picture, at):
    x, y = at[..., 0].clip(0.5, WIDTH - 0.501) - 0.5, at[..., 1].clip(0.5, HEIGHT - 0.501) - 0.5; i, j = x.astype(int), y.astype(int); a, b = (x - i)[..., None], (y - j)[..., None]
    p = picture.astype(np.float32); return (p[j, i] * (1 - a) + p[j, i + 1] * a) * (1 - b) + (p[j + 1, i] * (1 - a) + p[j + 1, i + 1] * a) * b
turns = [turned(-SIDE), turned(SIDE)]; places = [scene.camera.project(local.reshape(-1, 3) @ t.T).reshape(HIGH, WIDE, 2) for t in turns]
sys.path.insert(0, str(code / 'src'))
from omegaconf import OmegaConf
from depth_anything_3.cfg import create_object
net = create_object(OmegaConf.create(json.loads((weights / 'config.json').read_text())['config'])).eval()
if (weights / 'model.safetensors').exists():
    from safetensors.torch import load_file
    print(net.load_state_dict({k.removeprefix('model.'): v for k, v in load_file(weights / 'model.safetensors').items()}, strict=False))
# The pixels of the answer: the frame at three quarters of its size.
ACROSS, DOWN = WIDTH * 3 // 4, HEIGHT * 3 // 4; y, x = (np.mgrid[:DOWN, :ACROSS] + 0.5) * 4 / 3; rays = scene.camera.rays(np.stack([x, y], -1).reshape(-1, 2))
sums = []
for t in turns:
    v = rays @ t; ahead = v[:, 2] > 0.2; u = np.where(ahead, v[:, 0] / np.where(ahead, v[:, 2], 1) * focal + WIDE / 2, -9); w = np.where(ahead, v[:, 1] / np.where(ahead, v[:, 2], 1) * focal + HIGH / 2, -9)
    inside = np.flatnonzero((u > 0.5) & (u < WIDE - 0.5) & (w > 0.5) & (w < HIGH - 0.5)); u, w = u[inside], w[inside]; edge = np.minimum(np.minimum(u, WIDE - u), np.minimum(w, HIGH - w)).clip(1, 60) / 60
    sums.append((inside, u, w, edge.astype(np.float32), v[inside, 2].astype(np.float32)))
from scipy import ndimage
windows = np.array_split(np.arange(121), 10); windows = windows[len(windows) * part // parts:len(windows) * (part + 1) // parts]; said, kept, tell = [], [], []
for window in windows:
    if not (weights / 'model.safetensors').exists(): window = window[:2]
    these = sorted({*window.tolist(), *((0, 24, 48, 72, 96, 120) if len(window) > 2 else ())}); poses, pictures = [], []
    for f in these:
        for t, at in zip(turns, places):
            pose = scene.camera_pose(f).copy(); pose[:3, :3] = pose[:3, :3] @ t; poses.append(pose); pictures.append(look(frames[f], at) / 255)
    pictures, poses = np.stack(pictures).astype(np.float32), np.stack(poses)
    to = np.linalg.inv(poses); to = to @ np.linalg.inv(to[0]); spread = np.median(np.linalg.norm(np.linalg.inv(to)[:, :3, 3], axis=1)); to[:, :3, 3] /= max(spread, 1e-1)
    bend = np.tile(np.array([[focal, 0, WIDE / 2], [0, focal, HIGH / 2], [0, 0, 1]]), (len(pictures), 1, 1))
    light = (torch.from_numpy(pictures).permute(0, 3, 1, 2) - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    started = time.time()
    with torch.inference_mode(): o = net(light[None], torch.from_numpy(to)[None].float(), torch.from_numpy(bend)[None].float())
    depth, sure = o['depth'][0].float().numpy(), o['depth_conf'][0].float().numpy()
    eyes = np.linalg.inv(np.concatenate([o['extrinsics'][0].float().numpy()[:, :3], np.tile([[[0, 0, 0, 1]]], (len(pictures), 1, 1))], 1))[:, :3, 3]; real = poses[:, :3, 3]
    scale = np.linalg.norm(real - real.mean(0), axis=1).sum() / np.linalg.norm(eyes - eyes.mean(0), axis=1).sum(); print(window[0], window[-1], 'views', len(pictures), 'scale', round(float(scale), 3), round(time.time() - started), 's', flush=True)
    for f in window:
        n = these.index(f); all_, much, best = np.zeros(ACROSS * DOWN, np.float32), np.full(ACROSS * DOWN, 1e-9, np.float32), np.zeros(ACROSS * DOWN, np.float32)
        for k, (inside, u, w, edge, along) in enumerate(sums):
            d = np.log((depth[2 * n + k] * scale).clip(0.1, 2000)); all_[inside] += edge * (ndimage.map_coordinates(d, [w - 0.5, u - 0.5], order=1, mode='nearest') - np.log(along)); much[inside] += edge
            best[inside] = np.maximum(best[inside], ndimage.map_coordinates(sure[2 * n + k], [w - 0.5, u - 0.5], order=1, mode='nearest'))
        away = np.where(much > 1e-6, all_ / much, np.nan); code_ = np.where(np.isfinite(away), ((away - np.log(0.5)) / 0.002).round().clip(1, 65535), 0).astype(np.uint16)
        said.append(code_.reshape(DOWN, ACROSS)); kept.append((best.reshape(DOWN, ACROSS)[::2, ::2] * 16).clip(0, 255).astype(np.uint8)); tell.append(int(f))
out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / f'away-{part}.npz', frames=np.array(tell), away=np.stack(said), sure=np.stack(kept))
