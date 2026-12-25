"""outlines.py STREET GIVEN K/N OUT [FRAMES] [MODEL]: cuts people and vehicles out anew, with SAM 2.1 (Ravi et al. 2024).

EoMT's outlines leave out heads and bags that lie before something as dark as they are. D-FINE's boxes hold the whole
figure, so SAM is asked what stands in each of them. FRAMES (like 0,30,60) draws those frames to look at, and MODEL
is the size of the network. Writes the same files as names.py."""
import gzip, json, sys, time
from pathlib import Path

import numpy as np, torch
from PIL import Image, ImageDraw
from scipy import ndimage
from transformers import Sam2Model, Sam2Processor

HIGH, WIDE, FRAMES = 352, 640, 121
KIND = {"person": 11, "bicycle": 18, "motorcycle": 17, "car": 13, "truck": 14, "bus": 15, "train": 16}
FOLK, CARS = (11, 12, 17, 18), (13, 14, 15, 16)
SIZES = {"large": ("facebook/sam2.1-hiera-large", "665f8e2ad61cf5f53d65644ff27c8ee525124610"), "base": ("facebook/sam2.1-hiera-base-plus", "main")}

street, given, (k, n), out = sys.argv[1], Path(sys.argv[2]), map(int, sys.argv[3].split("/")), Path(sys.argv[4])
look = [int(f) for f in sys.argv[5].split(",")] if len(sys.argv) > 5 and sys.argv[5] else None
model, revision = SIZES[sys.argv[6] if len(sys.argv) > 6 else "large"]
out.mkdir(parents=True, exist_ok=True)
name, weather = street.rsplit("-", 1)
entry = next(s for s in json.loads(Path("web/streets.json").read_text()) if s["name"] == name)
video = f"{entry['clip']}_{entry['chunk']}_{weather}"
found = {r["frame"]: r["found"] for r in map(json.loads, gzip.open("measurements/streets/found.jsonl.gz", "rt")) if r["video"] == video}
parts = [np.load(p) for p in sorted((given / "names").glob("*.npz"))]
order = np.argsort(np.concatenate([p["frames"] for p in parts]))
names, owners = (np.concatenate([p[key] for p in parts])[order] for key in ("names", "owners"))
net, reads = Sam2Model.from_pretrained(model, revision=revision).eval(), Sam2Processor.from_pretrained(model, revision=revision)


def alike(a, b):
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0, wide) * max(0, high)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def boxes(frame):
    """What the detector found; in a frame that it did not look at, what it found before and after, in the middle."""
    if frame in found:
        return [(kind, sure, np.array(box)) for kind, sure, box in found[frame]]
    before, after = found.get(frame - 1), found.get(frame + 1)
    if before is None or after is None:
        return [(kind, sure, np.array(box)) for kind, sure, box in before or after or []]
    out = []
    for kind, sure, box in before:
        best, i = max(((alike(box, o[2]), i) for i, o in enumerate(after) if o[0] == kind), default=(0, 0))
        if best > 0.15:
            out.append((kind, (sure + after[i][1]) / 2, (np.array(box) + after[i][2]) / 2))
    return out


def asked(frame):
    """What SAM is asked for: the kind, the box, the number that EoMT gave it, or 0, and how sure the detector is."""
    whose, what, out, free = owners[frame], names[frame], [], []
    for i in range(1, int(whose.max()) + 1):
        mine = whose == i
        kinds = np.bincount(what[mine], minlength=31) if mine.any() else np.zeros(31)
        if mine.sum() >= 12 and kinds[list(FOLK + CARS)].sum() > 0.5 * mine.sum():
            rows, columns = np.flatnonzero(mine.any(1)), np.flatnonzero(mine.any(0))
            free.append((i, int(kinds.argmax()), np.array([columns[0], rows[0], columns[-1] + 1, rows[-1] + 1]) * 2.0))
    pairs = []
    seen = boxes(frame)
    for a, (_, kind, box) in enumerate(free):
        for b, (word, sure, other) in enumerate(seen):
            if sure > 0.25 and (KIND[word] in CARS) == (kind in CARS) and (KIND[word] == 11) == (kind in (11, 12)) and alike(box, other) > 0.35:
                pairs.append((alike(box, other), a, b))
    mate, taken = {}, set()
    for _, a, b in sorted(pairs, reverse=True):
        if a not in mate and b not in taken:
            mate[a] = b
            taken.add(b)
    for a, (i, kind, box) in enumerate(free):
        out.append((kind, seen[mate[a]][2] if a in mate else box, i, seen[mate[a]][1] if a in mate else 0.0))
    for b, (word, sure, box) in enumerate(seen):
        if b not in taken and sure > 0.5:
            out.append((KIND[word], box, 0, sure))
    return out


def cut(picture, wanted):
    """The outline of everything in the boxes, from squares around them that are about four times as high."""
    left, squares = list(range(len(wanted))), []
    left.sort(key=lambda i: wanted[i][1][3] - wanted[i][1][1])
    while left:
        box = wanted[left[0]][1]
        side = float(np.clip(4 * max(box[3] - box[1], box[2] - box[0]), 224, 704))
        middle = np.array([box[0] + box[2], box[1] + box[3]]) / 2
        x, y = (float(np.clip(m - side / 2, 0, max(0, whole - side))) for m, whole in zip(middle, (1280, 704)))
        inside = [i for i in left if i == left[0] or (wanted[i][1][0] > x + 4 and wanted[i][1][1] > y + 4 and wanted[i][1][2] < x + side - 4 and wanted[i][1][3] < y + side - 4 and wanted[i][1][3] - wanted[i][1][1] > side / 9)]
        left = [i for i in left if i not in inside]
        squares.append((x, y, side, inside))
    # What does not fit into a square is looked at in the whole picture.
    out = {}
    for x, y, side, inside in squares:
        big = [i for i in inside if max(wanted[i][1][2] - wanted[i][1][0], wanted[i][1][3] - wanted[i][1][1]) > 0.95 * side]
        for some, (x_, y_, wide_, high_) in ((big, (0, 0, 1280, 704)), ([i for i in inside if i not in big], (x, y, side, side))):
            if not some:
                continue
            view = picture.crop([round(2 * v) for v in (x_, y_, x_ + wide_, y_ + high_)]).resize((1024, 1024), Image.LANCZOS)
            scale = np.array([1024 / wide_, 1024 / high_] * 2)
            ask = [((wanted[i][1] - np.array([x_, y_] * 2)) * scale).clip(0, 1024).tolist() for i in some]
            with torch.inference_mode():
                said = net(**reads(images=view, input_boxes=[ask], return_tensors="pt"), multimask_output=False)
            masks, sure = said.pred_masks[0, :, 0].float().numpy(), said.iou_scores[0, :, 0].float().numpy()
            rows, columns = ((np.arange(HIGH) * 2 + 1 - y_) * 256 / high_ - 0.5, (np.arange(WIDE) * 2 + 1 - x_) * 256 / wide_ - 0.5)
            place = np.meshgrid(rows, columns, indexing="ij")
            for mask, how, i in zip(masks, sure, some):
                out[i] = ndimage.map_coordinates(mask, place, order=1, cval=-20.0) > 0, float(how)
    return out, len(squares)


def anew(frame, wanted, cuts):
    """The names and the numbers of a frame with the new outlines."""
    whose, what = owners[frame].copy(), names[frame].copy()
    kept, count = [], int(whose.max())
    for i, (kind, box, number, sure) in enumerate(wanted):
        mask, how = cuts[i]
        old = whose == number if number else np.zeros_like(mask)
        both = (mask & old).sum()
        fits = how > 0.5 and mask.sum() >= 12 and (not number or both > 0.45 * (mask | old).sum() or both > 0.75 * old.sum() and mask.sum() < 3 * old.sum())
        if number and not fits:
            mask = old
        if number or fits:
            kept.append((mask, kind, number, box, fits))
    # Somebody found twice is one.
    fresh = [e for e in kept if e[2]]
    for e in kept:
        if not e[2] and all((e[0] & o[0]).sum() < 0.5 * min(e[0].sum(), o[0].sum()) for o in fresh):
            fresh.append(e)
    gone = np.isin(whose, [e[2] for e in fresh if e[2]])
    if gone.any() and not gone.all():
        thing = np.isin(what, FOLK + CARS)
        at = ndimage.distance_transform_edt(gone | thing, return_distances=False, return_indices=True)
        what[gone], whose[gone] = what[tuple(at)][gone], 0
    for mask, kind, number, _, _ in sorted(fresh, key=lambda e: np.flatnonzero(e[0].any(1))[-1] if e[0].any() else 0):
        if not number:
            if count >= 254:
                continue
            number = count = count + 1
        what[mask], whose[mask] = kind, number
    return what, whose, sum(e[4] for e in fresh if e[2]), sum(1 for e in fresh if not e[2])


def edge(mask):
    return mask & ~ndimage.binary_erosion(mask)


mine = look if look is not None else list(range(FRAMES))[k::n]
new_names, new_owners = [], []
for frame in mine:
    start = time.monotonic()
    picture = Image.open(given / "whole" / f"{frame:03}.jpg").convert("RGB")
    wanted = asked(frame)
    cuts, squares = cut(picture, wanted) if wanted else ({}, 0)
    what, whose, better, more = anew(frame, wanted, cuts)
    new_names.append(what)
    new_owners.append(whose)
    print(f"{street} {frame:3}: {len(wanted)} asked for in {squares} squares, {better} cut anew, {more} more, {time.monotonic() - start:.0f} s", flush=True)
    if look is not None:
        folk = [b for kind, b, _, _ in wanted if b[3] - b[1] > 28] or [np.array([480, 300, 800, 480])]
        x0, y0 = min(b[0] for b in folk), min(b[1] for b in folk)
        tiles = []
        for box in sorted(folk, key=lambda b: -(b[3] - b[1]))[:6]:
            side = float(np.clip(1.7 * max(box[3] - box[1], box[2] - box[0]), 90, 420))
            x, y = (float(np.clip((a + b) / 2 - side / 2, 0, whole - side)) for a, b, whole in ((box[0], box[2], 1280), (box[1], box[3], 704)))
            tile = picture.crop([round(2 * v) for v in (x, y, x + side, y + side)]).resize((420, 420), Image.LANCZOS)
            pair = []
            for w in (owners[frame], whose):
                t = np.array(tile)
                rows, columns = (((np.arange(420) + 0.5) * side / 420 + o) / 2 for o in (y, x))
                near = w[rows.astype(int).clip(0, HIGH - 1)][:, columns.astype(int).clip(0, WIDE - 1)]
                group = names[frame] if w is owners[frame] else what
                near = near * np.isin(group[rows.astype(int).clip(0, HIGH - 1)][:, columns.astype(int).clip(0, WIDE - 1)], FOLK + CARS)
                line = (near != np.roll(near, 1, 0)) | (near != np.roll(near, 1, 1))
                t[line] = (255, 230, 0) if w is owners[frame] else (0, 255, 90)
                pair.append(t)
            tiles.append(np.concatenate(pair, 1))
        while len(tiles) % 3:
            tiles.append(np.zeros((420, 840, 3), np.uint8))
        sheet = Image.fromarray(np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)], 0))
        ImageDraw.Draw(sheet).text((6, 6), f"{street} {frame}", fill=(255, 255, 255))
        sheet.save(out / f"{street}-{frame:03}.jpg", quality=85)
np.savez_compressed(out / f"names-{street}-{k}.npz", frames=np.array(mine), names=np.stack(new_names), owners=np.stack(new_owners))
