// Pictures of a street, one for every frame, and where each was taken from: the frames of the video for somebody in
// the car, repaired views for somebody behind it. What the screen shows is put together from the two nearest: every
// place is looked up where it stood in them.
const AHEAD = 9, FOCAL = .5/Math.tan(.5);   // how many pictures are kept ready; focal length of one that is 1 high

/** Gives the bytes of a reply piece by piece while they come: how many each time is up to the caller. */
export function pieces(reply) {
  const reader = reply.body.getReader(); let left = new Uint8Array(0);
  const take = async count => {
    const parts = [left]; let have = left.length; while (have < count) { const { done, value } = await reader.read(); if (done) throw new Error('A file ends too early'); parts.push(value); have += value.length; }
    const all = new Uint8Array(have); let at = 0; for (const part of parts) { all.set(part, at); at += part.length; } left = all.slice(count); return all.slice(0, count);
  };
  return Object.assign(take, { stop: () => reader.cancel() });
}

export class Shots {
  /** `turn` and `away`: from how much, in radians and metres, a camera shows less of the pictures, and from how much none. */
  constructor(gl, changed, { turn, away }) {
    this.gl = gl; this.changed = changed; this.most = { turn, away }; this.shown = 0; this.turn = 0; this.textures = []; this.empty();
  }

  /** Makes room for two pictures. */
  room(width, height) {
    const gl = this.gl; if (this.size?.[0] === width && this.size[1] === height) return; this.size = [width, height]; for (const old of this.textures) gl.deleteTexture(old);
    this.textures = [0, 1].map(() => {
      const texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texture); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, height);
      for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, key, value);
      return texture;
    });
  }

  empty() { for (const map of this.ready?.values() ?? []) map.close(); this.ready = new Map(); this.asked = new Set(); this.held = [-1, -1]; this.parts = this.name = null; }

  /** Fetches the pictures of a street. Each can be shown as soon as it has come. */
  async load(name, url) {
    const mine = ++this.turn; this.empty(); const reply = await fetch(url); if (!reply.ok || mine !== this.turn) return;
    const take = pieces(reply), [count, width, height] = new Uint32Array((await take(12)).buffer), places = new Float32Array((await take(count*48)).buffer), sizes = new Uint32Array((await take(count*4)).buffer);
    if (mine !== this.turn) return take.stop(); this.room(width, height); this.fit = [FOCAL*height/width, FOCAL]; this.name = name; this.parts = [];
    this.stood = Array.from({ length: count }, (_, i) => { const p = places.subarray(i*12, i*12 + 12); return { eye: p.subarray(0, 3), turn: p.subarray(3), ahead: [p[5], p[8], p[11]] }; });
    for (const size of sizes) { const part = await take(size); if (mine !== this.turn) return take.stop(); this.parts.push(new Blob([part])); this.changed(); }
  }

  ask(k) {
    if (!this.parts[k] || this.asked.has(k) || this.ready.has(k) || this.held[k & 1] === k) return; const mine = this.turn; this.asked.add(k);
    createImageBitmap(this.parts[k], { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }).then(map => {
      if (mine !== this.turn) return map.close(); this.asked.delete(k); this.ready.set(k, map); this.changed();
    }, () => {});   // one that cannot be read stays asked for, and is not asked for again
  }

  /** How much of the pictures to show to a camera, from 0 to 1. */
  fits({ stood: [a, b], part }, camera) {
    const less = (v, [from, to]) => { const t = Math.min(1, Math.max(0, (v - from)/(to - from))); return 1 - t*t*(3 - 2*t); };
    const turned = Math.acos(Math.min(1, camera.ahead.reduce((sum, v, i) => sum + v*a.ahead[i], 0))), moved = Math.hypot(...camera.eye.map((v, i) => v - a.eye[i] - (b.eye[i] - a.eye[i])*part));
    return less(turned, this.most.turn)*less(moved, this.most.away);
  }

  /** Whether one or the other picture shows each thing that a camera sees, except what is closer than 3 m or in the `hidden` share of the screen at its lower end. */
  covers({ stood, fit }, { eye, side, up, ahead, focal }, { width, height }, hidden = 0) {
    return [-1, 1].every(x => [2*hidden - 1, 1].every(y => [3, 3000].every(away => stood.some(({ eye: from, turn }) => {
      const to = eye.map((v, i) => v + away*(ahead[i] + x*width/2/focal*side[i] + y*height/2/focal*up[i]) - from[i]), [u, v, w] = [0, 1, 2].map(k => turn[k]*to[0] + turn[3 + k]*to[1] + turn[6 + k]*to[2]);
      return w > 0 && Math.max(Math.abs(u/w*fit[0]), Math.abs(v/w*fit[1])) < .52;
    }))));
  }

  /** The two pictures around a time, or none while they are not there yet. */
  at(time, playing) {
    if (!this.parts) return null; const gl = this.gl, last = this.stood.length - 1, i = Math.min(Math.floor(time), last), j = Math.min(i + 1, last);
    for (let k = i; k <= Math.min(playing ? i + AHEAD : j, last); k++) this.ask(k);
    for (const [k, map] of this.ready) if (k < i || k > i + AHEAD) { map.close(); this.ready.delete(k); }
    for (const k of [i, j]) {
      const map = this.ready.get(k); if (!map || this.held[k & 1] === k) continue;
      gl.bindTexture(gl.TEXTURE_2D, this.textures[k & 1]); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, map); map.close(); this.ready.delete(k); this.held[k & 1] = k;
    }
    const near = this.held.filter(k => k >= 0 && Math.abs(k - time) < (playing ? 12 : 4)).sort((a, b) => a - b); if (!near.length) return null;
    const [a, b] = [near[0], near[near.length - 1]];
    return { pictures: [a, b].map(k => this.textures[k & 1]), stood: [a, b].map(k => this.stood[k]), fit: this.fit, part: a === b ? 0 : Math.min(1, Math.max(0, (time - a)/(b - a))) };
  }
}
