// Pictures of a street, one for every frame, and where each was taken from: the frames of the video for somebody in
// the car, repaired views for somebody behind it. What the screen shows is put together from the two nearest: every
// place is looked up where it stood in them.
const AHEAD = 9, FOCAL = .5/Math.tan(.5);   // how many pictures are kept ready; focal length of one that is 1 high

export class Shots {
  /** `turn` and `away`: from how much, in radians and metres, a camera shows less of the pictures, and from how much none. */
  constructor(gl, changed, { turn, away }) {
    this.gl = gl; this.changed = changed; this.most = { turn, away }; this.shown = 0; this.turn = 0; this.empty();
    this.textures = [0, 1].map(() => {
      const texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texture);
      for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, key, value);
      return texture;
    });
  }

  empty() { for (const map of this.ready?.values() ?? []) map.close(); this.ready = new Map(); this.asked = new Set(); this.held = [-1, -1]; this.parts = this.name = null; }

  async load(name, url) {
    const mine = ++this.turn; this.empty(); const reply = await fetch(url); if (!reply.ok || mine !== this.turn) return;
    const bytes = await reply.arrayBuffer(); if (mine !== this.turn) return;
    const [count, width, height] = new Uint32Array(bytes, 0, 3), sizes = new Uint32Array(bytes, 12 + count*48, count); let at = 12 + count*52;
    this.fit = [FOCAL*height/width, FOCAL];
    this.stood = Array.from({ length: count }, (_, i) => { const p = new Float32Array(bytes, 12 + i*48, 12); return { eye: p.subarray(0, 3), turn: p.subarray(3), ahead: [p[5], p[8], p[11]] }; });
    this.parts = Array.from(sizes, n => new Blob([new Uint8Array(bytes, (at += n) - n, n)])); this.name = name; this.changed();
  }

  ask(k) {
    if (this.asked.has(k) || this.ready.has(k) || this.held[k & 1] === k) return; const mine = this.turn; this.asked.add(k);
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
    if (!this.parts) return null; const gl = this.gl, last = this.parts.length - 1, i = Math.min(Math.floor(time), last), j = Math.min(i + 1, last);
    for (let k = i; k <= Math.min(playing ? i + AHEAD : j, last); k++) this.ask(k);
    for (const [k, map] of this.ready) if (k < i || k > i + AHEAD) { map.close(); this.ready.delete(k); }
    for (const k of [i, j]) {
      const map = this.ready.get(k); if (!map || this.held[k & 1] === k) continue;
      gl.bindTexture(gl.TEXTURE_2D, this.textures[k & 1]); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, map); map.close(); this.ready.delete(k); this.held[k & 1] = k;
    }
    const near = this.held.filter(k => k >= 0 && Math.abs(k - time) < 4).sort((a, b) => a - b); if (!near.length) return null;
    const [a, b] = [near[0], near[near.length - 1]];
    return { pictures: [a, b].map(k => this.textures[k & 1]), stood: [a, b].map(k => this.stood[k]), fit: this.fit, part: a === b ? 0 : Math.min(1, Math.max(0, (time - a)/(b - a))) };
  }
}
