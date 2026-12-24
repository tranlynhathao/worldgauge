"""What some models call the parts of key frames: kinds.py STREET-WEATHER OUT [DATA]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, EomtForUniversalSegmentation
from worldgauge import archive, cosmos, detect, street
from worldgauge.scene import HEIGHT, WIDTH
name, out = sys.argv[1], Path(sys.argv[2])
row = {r['name']: r for r in json.load(open('web/streets.json'))}[name.rsplit('-', 1)[0]]; weather = name.rsplit('-', 1)[1]
entries = [e for e in archive.load_index(Path(f"measurements/{row['set']}/sample.csv.gz")) if (v := cosmos.Video.named(e.name)).clip.startswith(row['clip']) and v.chunk == row['chunk'] and v.weather == weather]
store = cosmos.Store(Path(sys.argv[3] if len(sys.argv) > 3 else 'data')); [(video, path)] = store.videos(entries).items()
KEYS = [int(street.KEYS[j]) for j in (0, 4, 8, 12, 16)]; frames = dict(detect.frames(path, KEYS))
CITY = 'road sidewalk building wall fence pole light sign vegetation terrain sky person rider car truck bus train motorcycle bicycle'.split()
WORDS = [  # the first that fits a name of ADE20K or COCO
    ('sky', 10), ('stop sign', 7), ('signboard', 7), ('traffic light', 6), ('streetlight', 5), ('street lamp', 5), ('pole', 5), ('sidewalk', 1), ('pavement', 1), ('path', 1), ('road', 0), ('runway', 0),
    ('minibike', 17), ('motor', 17), ('bicycle', 18), ('person', 11), ('bus', 15), ('truck', 14), ('van', 13), ('car', 13), ('train', 16), ('tree', 8), ('palm', 8), ('plant', 8), ('flower', 8), ('grass', 9), ('field', 9), ('earth', 9), ('dirt', 9), ('sand', 9), ('land', 9), ('snow', 9),
    ('fence', 4), ('railing', 4), ('bannister', 4), ('building', 2), ('house', 2), ('skyscraper', 2), ('tower', 2), ('window', 2), ('door', 2), ('roof', 2), ('bridge', 2), ('booth', 2), ('awning', 2), ('wall', 3), ('water', 20), ('sea', 20), ('river', 20), ('lake', 20), ('boat', 21), ('ship', 21), ('mountain', 8), ('hill', 8), ('rock', 9), ('floor', 0)]
def city(label): return next((k for word, k in WORDS if word in label.replace('carpet', '').lower()), 30)
lut = np.full((256, 3), 90, np.uint8); lut[[0, 1, 9]] = [(128, 64, 128), (244, 35, 232), (152, 251, 152)]; lut[[2, 3, 4]] = (70, 70, 70), (102, 102, 156), (190, 153, 153); lut[[5, 6, 7]] = (255, 255, 0), (250, 170, 30), (255, 0, 0); lut[8] = (107, 142, 35); lut[10] = (70, 130, 255); lut[[11, 12, 17, 18]] = (255, 0, 255); lut[[13, 14, 15, 16]] = (0, 0, 200); lut[20] = (0, 200, 200); lut[21] = (255, 200, 200); lut[30] = (255, 255, 255)
rows, kept = [np.concatenate([frames[f][::2, ::2] for f in KEYS], 1)], {}
for model, rev in (('cityscapes_semantic_eomt_large_1024', 'main'), ('ade20k_panoptic_eomt_large_1280', 'main'), ('coco_panoptic_eomt_large_1280', 'main')):
    prepare = AutoImageProcessor.from_pretrained(f'tue-mps/{model}', revision=rev); net = EomtForUniversalSegmentation.from_pretrained(f'tue-mps/{model}', revision=rev).eval()
    names = net.config.id2label; to = np.array([k if 'city' in model else city(names[k]) for k in sorted(names)], np.uint8)
    if 'city' not in model: print(model, {names[k]: CITY[to[k]] if to[k] < 19 else int(to[k]) for k in sorted(names) if to[k] != 30}, flush=True)
    said = []
    for f in KEYS:
        began = time.time()
        with torch.inference_mode():
            if 'semantic' in model:
                given = prepare(images=Image.fromarray(frames[f]), return_tensors='pt'); o = net(**given)
                m = prepare.post_process_semantic_segmentation(o, target_sizes=[(HEIGHT, WIDTH)])[0].numpy()
            else:
                p = torch.zeros(1, 3, 1280, 1280); v = torch.from_numpy(frames[f]).permute(2, 0, 1).float() / 255
                p[0, :, :HEIGHT] = (v - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
                o = net(pixel_values=p); c, q = o.class_queries_logits[0].softmax(-1)[:, :-1], torch.nn.functional.interpolate(o.masks_queries_logits, (1280, 1280), mode='bilinear')[0, :, :HEIGHT].sigmoid()
                m = torch.einsum('qc,qhw->chw', c, q).argmax(0).numpy()
        said.append(to[m]); print(model, f, round(time.time() - began, 1), 's', flush=True)
    kept[model] = np.stack(said); rows.append(np.concatenate([(lut[m] // 2 + frames[f] // 2)[::2, ::2] for f, m in zip(KEYS, said)], 1)); del net
out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / f'{name}.npz', **kept); Image.fromarray(np.concatenate(rows).astype(np.uint8)).save(out / f'{name}.jpg', quality=86)
