// Puts the Gaussians of a street in order, the furthest first, for the place they are seen from. Runs in a worker.

const BUCKETS = 1 << 16, CHUNK = 64, counts = new Uint32Array(BUCKETS + 1), streets = new Map();

/** Places in the frame of their thing, out of the packed ones. */
function unpack({ words, chunks }) {
  const total = words.length/4, places = new Float32Array(total*3);
  for (let i = 0; i < total; i++) {
    const v = words[i*4], c = (i/CHUNK | 0)*16, a = [v >>> 21, (v >>> 11) & 1023, v & 2047];
    for (let k = 0; k < 3; k++) places[i*3 + k] = chunks[c + k] + (chunks[c + 4 + k] - chunks[c + k])*a[k]/(k === 1 ? 1023 : 2047);
  }
  return places;
}

/** `poses` has twelve numbers for every thing: where it is now, or NaN where it is not there. */
function sort({ places, chunks, depths }, { eye: [ex, ey, ez], side, up, ahead: [ax, ay, az], wide, tall, poses }) {
  const total = depths.length; let least = Infinity, most = -Infinity;
  for (let first = 0; first < total; first += CHUNK) {
    const at = chunks[first/CHUNK*16 + 3]*12, end = Math.min(total, first + CHUNK);
    if (Number.isNaN(poses[at])) { depths.fill(0, first, end); continue; }
    // The view, turned into the frame of the thing.
    const turn = v => [0, 1, 2].map(k => poses[at + k]*v[0] + poses[at + 4 + k]*v[1] + poses[at + 8 + k]*v[2]);
    const off = [poses[at + 3] - ex, poses[at + 7] - ey, poses[at + 11] - ez], along = v => off[0]*v[0] + off[1]*v[1] + off[2]*v[2];
    const [a, b, c] = turn([ax, ay, az]), d = along([ax, ay, az]), [e, f, g] = turn(side), h = along(side), [j, k, l] = turn(up), m = along(up);
    for (let i = first; i < end; i++) {
      const x = places[i*3], y = places[i*3 + 1], z = places[i*3 + 2], depth = x*a + y*b + z*c + d;
      if (depth < .2 || Math.abs(x*e + y*f + z*g + h) > depth*wide + 1 || Math.abs(x*j + y*k + z*l + m) > depth*tall + 1) { depths[i] = 0; continue; }
      depths[i] = depth; if (depth < least) least = depth; if (depth > most) most = depth;
    }
  }
  // Finer steps close by, where the order matters most.
  const low = 1/most, scale = (BUCKETS - 1)/Math.max(1/least - low, 1e-9), bucket = depth => (1/depth - low)*scale | 0;
  counts.fill(0);
  for (let i = 0; i < total; i++) if (depths[i]) counts[bucket(depths[i]) + 1]++;
  for (let i = 1; i <= BUCKETS; i++) counts[i] += counts[i - 1];
  const order = new Uint32Array(counts[BUCKETS]);
  for (let i = 0; i < total; i++) if (depths[i]) order[counts[bucket(depths[i])]++] = i;
  return order;
}

onmessage = ({ data }) => {
  if (data.words) { const places = unpack(data); streets.set(data.name, { places, chunks: data.chunks, depths: new Float32Array(places.length/3) }); return; }
  const orders = data.names.map(name => sort(streets.get(name), { ...data, poses: data.poses[name] }));
  postMessage({ orders, names: data.names }, orders.map(order => order.buffer));
};
