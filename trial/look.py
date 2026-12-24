"""Builds a street from what the network and the segmentation said, and draws it: look.py STREET-WEATHER GIVEN OUT [STEPS]"""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from worldgauge import archive, cosmos, detect, lidar, street
from worldgauge.scene import FRAMES
name, given, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 0
row = {r['name']: r for r in json.load(open('web/streets.json'))}[name.rsplit('-', 1)[0]]; weather = name.rsplit('-', 1)[1]
entries = [e for e in archive.load_index(Path(f"measurements/{row['set']}/sample.csv.gz")) if (v := cosmos.Video.named(e.name)).clip.startswith(row['clip']) and v.chunk == row['chunk'] and v.weather == weather]
store = cosmos.Store(Path(sys.argv[5] if len(sys.argv) > 5 else 'data')); [(video, path)] = store.videos(entries).items(); scene = store.scene(video.clip, video.chunk)
UNSEEN = [10, 25, 45, 60, 75, 95, 110]
frames = dict(detect.frames(path, sorted({*map(int, street.KEYS), *UNSEEN, *(range(0, FRAMES, 2) if steps else ())})))
kept = {f: frames.pop(f) for f in UNSEEN}
way = np.stack([scene.camera_pose(f)[:3, 3] for f in range(FRAMES)])
started = time.time(); earth = lidar.Ground.under(np.concatenate([lidar.still(s, scene) for s in lidar.along(scene)]), way); print('ground', round(time.time() - started), 's', flush=True)
raw = np.load(given / 'classes.npz')['classes']; classes = street.outlined(raw, frames)
with np.load(given / 'network.npz') as z: rebuilt = {k: z[k] for k in z.files}
import os
quick = {f: v for f, v in frames.items() if f in set(map(int, street.KEYS))}
away = np.load(os.environ['DEEP'])['away'].astype(np.float32) if os.environ.get('DEEP') else None
def made(which):  # 'network', or 'deep' with switches: deep:floor=.3,only=.15
    kind, _, rest = which.partition(':'); street.TRIAL = dict(part.split('=') for part in rest.split(',') if part)
    begun = time.time(); s = street.build(scene, {k: v.copy() for k, v in rebuilt.items()}, classes, quick, earth, away if kind == 'deep' else None); print(which, len(s.cloud), 'gaussians', round(time.time() - begun), 's', flush=True)
    each = street.likeness(s, kept); print(which, 'before the fit', round(float(np.mean(list(each.values()))), 2), {k: round(float(v), 1) for k, v in each.items()}, flush=True); return s
tries = os.environ.get('TRIES', 'network').split(); lens = street.unbent(1024, 576); started = time.time()
def behind(s, f, turned):
    c = s.camera(f); ahead = c[:3, 2]; yaw = np.arctan2(ahead[1], ahead[0]); a = yaw + turned
    d = np.array([np.cos(.145) * np.cos(a), np.cos(.145) * np.sin(a), -np.sin(.145)])
    aim = c[:3, 3] + [3.5 * np.cos(yaw), 3.5 * np.sin(yaw), -.45]; side = np.array([np.sin(a), -np.cos(a), 0]); up = np.cross(side, d)
    pose = np.eye(4); pose[:3, 3] = aim - 11.5 * d; pose[:3, :3] = np.stack([side, -up, d], 1); return s.draw(f, pose, lens=lens).clip(0, 1)
def sheet(s, end):
    rows = []
    for f in (10, 45, 75, 110):
        seen = np.asarray(Image.fromarray(kept[f]).resize((1024, 563), Image.LANCZOS)) / 255; pad = np.zeros((576, 1024, 3)); pad[6:569] = seen
        rows.append(np.concatenate([pad, behind(s, f, 0), behind(s, f, .7), behind(s, f, -.7)], 1))
    out.mkdir(parents=True, exist_ok=True); Image.fromarray((np.concatenate(rows) * 255).round().astype(np.uint8)).save(out / f'{name}{end}.jpg', quality=88)
for k, which in enumerate(tries): s = made(which); (sheet(s, f'-try{k}') if len(tries) > 1 or not steps else None)
if steps: street.fit(s, frames, steps); print('after it', round(float(np.mean(list(street.likeness(s, kept).values()))), 2), 'at', round(time.time() - started), 's', flush=True)
if steps: sheet(s, '')
# What the segmentation says, over the pictures.
lut = np.full((256, 3), 90, np.uint8); lut[[0, 1, 9]] = [(128, 64, 128), (244, 35, 232), (152, 251, 152)]; lut[[2, 3, 4]] = (70, 70, 70), (102, 102, 156), (190, 153, 153); lut[[5, 6, 7]] = (255, 255, 0), (250, 170, 30), (255, 0, 0); lut[8] = (107, 142, 35); lut[10] = (70, 130, 255); lut[[11, 12, 17, 18]] = (255, 0, 255); lut[[13, 14, 15, 16]] = (0, 0, 200)
x, y = np.minimum(street._pixels().astype(int), (1279, 703)).T; tiles = []
for j in (0, 4, 8, 12, 16): p = frames[int(street.KEYS[j])][y, x].reshape(448, 784, 3); tiles.append(np.concatenate([p, lut[raw[j]] // 2 + p // 2], 0))
Image.fromarray(np.concatenate(tiles, 1).astype(np.uint8)).save(out / f'{name}-classes.jpg', quality=85)
