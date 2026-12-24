"""What EoMT calls the parts of every frame, and which pixels belong to one thing: names.py STREET-WEATHER PART/PARTS OUT [DATA]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import EomtForUniversalSegmentation
from worldgauge import archive, cosmos, detect
from worldgauge.scene import HEIGHT, WIDTH
name, (part, parts), out = sys.argv[1], map(int, sys.argv[2].split('/')), Path(sys.argv[3])
row = {r['name']: r for r in json.load(open('web/streets.json'))}[name.rsplit('-', 1)[0]]; weather = name.rsplit('-', 1)[1]
entries = [e for e in archive.load_index(Path(f"measurements/{row['set']}/sample.csv.gz")) if (v := cosmos.Video.named(e.name)).clip.startswith(row['clip']) and v.chunk == row['chunk'] and v.weather == weather]
store = cosmos.Store(Path(sys.argv[4] if len(sys.argv) > 4 else 'data')); [(video, path)] = store.videos(entries).items(); these = np.array_split(np.arange(121), parts)[part].tolist(); frames = dict(detect.frames(path, these))
WORDS = [  # the first that fits a name of ADE20K
    ('sky', 10), ('signboard', 7), ('traffic light', 6), ('streetlight', 5), ('street lamp', 5), ('pole', 5), ('sidewalk', 1), ('path', 1), ('road', 0), ('runway', 0),
    ('minibike', 17), ('motor', 17), ('bicycle', 18), ('person', 11), ('bus', 15), ('truck', 14), ('van', 13), ('car', 13), ('tree', 8), ('palm', 8), ('plant', 8), ('flower', 8), ('grass', 9), ('field', 9), ('earth', 9), ('dirt', 9), ('sand', 9), ('land', 9),
    ('fence', 4), ('railing', 4), ('bannister', 4), ('building', 2), ('house', 2), ('skyscraper', 2), ('tower', 2), ('window', 2), ('door', 2), ('bridge', 2), ('booth', 2), ('awning', 2), ('wall', 3), ('water', 20), ('sea', 20), ('river', 20), ('lake', 20), ('boat', 21), ('ship', 21), ('mountain', 8), ('hill', 8), ('rock', 9), ('floor', 0)]
net = EomtForUniversalSegmentation.from_pretrained('tue-mps/ade20k_panoptic_eomt_large_1280', revision=sys.argv[5] if len(sys.argv) > 5 else 'main').eval()
labels = net.config.id2label; to = np.array([next((k for word, k in WORDS if word in labels[i].replace('carpet', '').lower()), 30) for i in sorted(labels)], np.uint8); things = np.isin(to, (5, 6, 7, 11, 13, 14, 15, 17, 18, 21))
net.grid_size = (HEIGHT // 16, WIDTH // 16); net.embeddings.position_ids = torch.arange(HEIGHT // 16 * (WIDTH // 16))[None]  # the picture alone, without the empty rows below it
names, owners, about = [], [], []
for f in these:
    began = time.time(); v = torch.from_numpy(frames[f]).permute(2, 0, 1).float() / 255
    with torch.inference_mode():
        o = net(pixel_values=((v - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None])[None])
        c, q = o.class_queries_logits[0].softmax(-1)[:, :-1], torch.nn.functional.interpolate(o.masks_queries_logits, (HEIGHT // 2, WIDTH // 2), mode='bilinear')[0].sigmoid()
        m = to[torch.einsum('qc,qhw->chw', c, q).argmax(0).numpy()]; best, kind = c.max(-1); few = [k for k in range(len(best)) if best[k] > 0.3 and things[kind[k]]]
        own = np.zeros(m.shape, np.uint8); said = []
        if few:
            share = q[few] * best[few][:, None, None]; top, which = share.max(0); which, seen = which.numpy(), (q[few].numpy() > 0.5)
            for n, k in enumerate(few):
                mine = (which == n) & seen[n]
                if mine.sum() >= 12 and len(said) < 254: said.append([int(to[kind[k]]), round(float(best[k]), 3), int(mine.sum())]); own[mine] = len(said)
    names.append(m); owners.append(own); about.append(said); print(f, len(said), 'things', round(time.time() - began, 1), 's', flush=True)
out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / f'names-{part}.npz', frames=np.array(these), names=np.stack(names), owners=np.stack(owners)); (out / f'names-{part}.json').write_text(json.dumps(about))
