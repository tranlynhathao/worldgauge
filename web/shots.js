// The films of a street: pictures, and with each one when and from where it was taken and how far away everything in it
// is. The screen shows what those saw that were taken closest to it (Buehler et al., Unstructured Lumigraph Rendering,
// 2001). What moves is looked up where it was at the time of the picture.
const FOCAL = .5/Math.tan(.5), SLOTS = 4, EXACT = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };   // focal length of a picture that is 1 high; how many are joined

/** Gives the bytes of a reply piece by piece while they come: how many each time is up to the caller. */
export function pieces(reply) {
  const reader = reply.body.getReader(); let left = new Uint8Array(0);
  const take = async count => {
    const parts = [left]; let have = left.length; while (have < count) { const { done, value } = await reader.read(); if (done) throw new Error('A file ends too early'); parts.push(value); have += value.length; }
    const all = new Uint8Array(have); let at = 0; for (const part of parts) { all.set(part, at); at += part.length; } left = all.slice(count); return all.slice(0, count);
  };
  return Object.assign(take, { stop: () => reader.cancel() });
}

/** A place as something sees it that is itself at a pose of twelve numbers, row by row. */
const from = (m, at, p) => { const d = [0, 1, 2].map(k => p[k] - m[at + 4*k + 3]); return [0, 1, 2].map(i => d[0]*m[at + i] + d[1]*m[at + 4 + i] + d[2]*m[at + 8 + i]); };
const ease = (v, a, b) => { const t = Math.min(1, Math.max(0, (v - a)/(b - a))); return t*t*(3 - 2*t); };

/** The pictures of a film that is a video. Each is decoded after the one before it, in hardware where there is any. */
class Reel {
  static plays({ codec, size: [codedWidth, codedHeight] }) { return globalThis.VideoDecoder ? VideoDecoder.isConfigSupported({ codec, codedWidth, codedHeight }).then(({ supported }) => supported, () => false) : false; }
  constructor({ codec, alone, size: [codedWidth, codedHeight] }, show, lost) { Object.assign(this, { alone, show, lost, config: { codec, codedWidth, codedHeight, optimizeForLatency: true }, parts: [], asked: new Set(), sent: new Set(), failed: 0 }); }

  open() {
    const mine = this.decoder = new VideoDecoder({
      output: frame => { const k = frame.timestamp; this.sent.delete(k); this.failed = 0; if (this.asked.delete(k)) this.show(k, frame); frame.close(); },
      error: () => { if (mine === this.decoder) this.stop(); },   // a browser may take it back while the page is in the background
    });
    mine.configure(this.config); this.next = Infinity;
  }
  stop() { if (this.decoder && this.decoder.state !== 'closed') this.decoder.close(); this.decoder = null; const all = [...this.asked]; this.asked.clear(); this.sent.clear(); this.lost(all, ++this.failed > 3); }

  /** Decodes up to a picture, from where it is or from the last one before it that can be read alone. Says no while too much is waiting. */
  ask(k) {
    if (this.sent.has(k)) { this.asked.add(k); return true; } if (this.sent.size > this.alone) return false; if (!this.decoder) this.open();
    const start = k - k%this.alone; if (k < this.next || start > this.next) this.next = start; this.asked.add(k);
    for (; this.next <= k; this.next++) { this.sent.add(this.next); this.decoder.decode(new EncodedVideoChunk({ type: this.next%this.alone ? 'delta' : 'key', timestamp: this.next, data: this.parts[this.next] })); }
    return true;
  }
}

export class Shots {
  /** `poses(at)` tells where everything is at a time, twelve numbers each, and first what stands still. */
  constructor(gl, layers, poses, changed) {
    const { width, height } = { width: 4*SLOTS, height: poses(0).length/12 };
    Object.assign(this, { gl, poses, changed, layers, turn: 0, shown: 0, rows: height, table: new Float32Array(width*height*4), board: gl.createFramebuffer(), films: [] }); this.empty();
    this.then = this.texture(gl.RGBA32F, [width, height], gl.NEAREST);
  }
  texture(kind, [width, height], filter, layers) {
    const gl = this.gl, target = layers ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D, t = gl.createTexture(); gl.bindTexture(target, t); layers ? gl.texStorage3D(target, 1, kind, width, height, layers) : gl.texStorage2D(target, 1, kind, width, height);
    for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(target, key, value); return t;
  }

  empty() { this.turn++; for (const { maps, reel } of this.films) { this.gl.deleteTexture(maps); if (reel) { reel.lost = () => {}; reel.stop(); } } this.films = []; this.views = []; this.held = Array.from({ length: this.layers }, () => ({ view: null, used: 0 })); this.wanted = 0; }

  /** Makes room for the pictures that are shown or soon will be, and for one on its way there. */
  room(size, map) {
    if (this.size?.join() === size.join()) return; const gl = this.gl; for (const old of [this.pictures, this.far, this.desk]) gl.deleteTexture(old ?? null);
    Object.assign(this, { size, pictures: this.texture(gl.RGBA8, size, gl.LINEAR, this.layers), far: this.texture(gl.R8, map, gl.NEAREST, this.layers), desk: this.texture(gl.RGBA8, size, gl.NEAREST) });
  }

  /** Fetches a film, and says whether it can be shown here. Each picture can be shown as soon as it has come: `came` is told how many there are, and of how many. `less`: by how many metres others are preferred to its pictures. */
  async load(url, less = 0, came = () => {}) {
    const mine = this.turn, gl = this.gl, reply = await fetch(url); if (!reply.ok || mine !== this.turn) return false;
    const take = pieces(reply), [, long] = new Uint32Array((await take(8)).buffer), about = JSON.parse(new TextDecoder().decode(await take(long))), { size, map: [wide, high, bytes], pictures, codec } = about;
    if (codec && !await Reel.plays(about)) { take.stop(); return false; }
    const sheet = await createImageBitmap(new Blob([await take(bytes)]), EXACT); if (mine !== this.turn) { take.stop(); return false; }
    this.room(size, [wide, high]); const maps = this.texture(gl.R8, [sheet.width, sheet.height], gl.NEAREST); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, sheet.width, sheet.height, gl.RED, gl.UNSIGNED_BYTE, sheet); sheet.close();
    const views = pictures.map(([at, bytes, x, y, z, ...axes], i) => ({ i, at, bytes, less, eye: [x, y, z], ahead: axes.slice(6), turn: [0, 1, 2].flatMap(k => [axes[k], axes[3 + k], axes[6 + k]]), maps, spot: [i%8*wide, Math.floor(i/8)*high, wide, high] }));
    const reel = codec && new Reel(about, (k, frame) => this.show(views[k], frame), (asked, over) => { for (const k of asked) views[k].asked = false; if (over) this.views = this.views.filter(view => view.maps !== maps); this.changed(); }); this.films.push({ maps, reel });
    for (const view of views) { const part = await take(view.bytes); if (mine !== this.turn) { take.stop(); return false; } if (reel) { reel.parts.push(part); view.reel = reel; } else view.blob = new Blob([part]); this.views.push(view); came(view.i + 1, views.length); this.changed(); }
    return true;
  }

  async ask(view) {
    if (view.asked) return; view.asked = true; if (view.reel) { if (!view.reel.ask(view.i)) view.asked = false; return; }
    const mine = this.turn, picture = await createImageBitmap(view.blob, EXACT); if (mine === this.turn) this.show(view, picture); picture.close();
  }

  /** Puts a picture into the layer that has not been used for longest, unless all are in use. It goes there by way of a plain texture, which is six times as fast. */
  show(view, picture) {
    const gl = this.gl, k = this.held.reduce((best, { used }, i) => used < this.held[best].used ? i : best, 0), layer = this.held[k]; this.changed(); if (layer.used >= this.wanted) { view.asked = false; return; }
    if (layer.view) layer.view.asked = false; Object.assign(layer, { view, used: this.wanted, since: performance.now(), poses: this.poses(view.at) });
    gl.bindTexture(gl.TEXTURE_2D, this.desk); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ...this.size, gl.RGBA, gl.UNSIGNED_BYTE, picture); this.stamp(this.desk, [0, 0, ...this.size], this.pictures, k); this.stamp(view.maps, view.spot, this.far, k);
  }
  stamp(from, spot, to, layer) {
    const gl = this.gl; gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.board); gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, from, 0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, to); gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layer, ...spot); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
  }

  /** How badly a picture suits a camera, in metres. */
  cost(view, { eye, ahead, at }) { return Math.hypot(eye[0] - view.eye[0], eye[1] - view.eye[1], eye[2] - view.eye[2]) + 4*Math.acos(Math.min(1, ahead[0]*view.ahead[0] + ahead[1]*view.ahead[1] + ahead[2]*view.ahead[2])) + .05*Math.abs(at - view.at) + view.less; }
  best(camera, count) { return this.views.map(view => [this.cost(view, camera), view]).sort((a, b) => a[0] - b[0]).slice(0, count); }

  /** The frame closest to `at` whose picture from the driver's seat is there, or null. */
  seen(at) { return this.held.reduce((best, { view }) => view && !view.less && (best === null || Math.abs(view.at - at) < Math.abs(best - at)) ? view.at : best, null); }

  /** The pictures to show to a camera, or none while they are not there yet. `later` are cameras that are to be expected. */
  near(camera, later) {
    const wanted = new Set(); this.wanted++;
    for (const [camera_, count] of [[camera, SLOTS], ...later.map(c => [c, 2])]) for (const [, view] of this.best(camera_, count).sort((a, b) => a[1].at - b[1].at)) if (wanted.size < this.layers - 1) wanted.add(view);
    for (const layer of this.held) if (wanted.delete(layer.view)) layer.used = this.wanted; wanted.forEach(view => this.ask(view));
    const held = this.held.map((h, layer) => ({ ...h, layer })).filter(h => h.view).map(h => ({ ...h, cost: this.cost(h.view, camera) })).sort((a, b) => a.cost - b.cost); if (!held.length) return null;
    const slots = held.slice(0, SLOTS), end = held[SLOTS]?.cost ?? Infinity, now = this.poses(camera.at), time = performance.now(), table = this.table.fill(0);
    slots.forEach((slot, n) => { slot.age = slot.cost < .02 ? 1 : ease(time - slot.since, 0, 200)*Math.min(1, (end - slot.cost)/(.2*slot.cost + .05)); if (time - slot.since < 200) this.changed(); });
    for (let row = 0; row < this.rows; row++) {
      // Which picture shows a thing as it looks from here: the one whose camera was closest to where this one is, as seen from the thing.
      const own = Number.isNaN(now[row*12]) ? null : from(now, row*12, camera.eye), costs = slots.map(({ view, poses, cost }) => !row ? cost : !own || Number.isNaN(poses[row*12]) ? Infinity : Math.hypot(...from(poses, row*12, view.eye).map((v, i) => v - own[i])) + .02*Math.abs(camera.at - view.at));
      const [least, next = least] = [...costs].sort((a, b) => a - b), step = .09*(least + (next < Infinity ? next : least)) + 1e-4;
      slots.forEach(({ poses, age }, n) => { if (costs[n] === Infinity) return; const at = (row*4*SLOTS + 4*n)*4; for (let k = 0; k < 12; k++) table[at + k] = poses[row*12 + k]; table[at + 12] = age*(Math.exp((least - costs[n])/step) + 1e-3); });
    }
    const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, this.then); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 4*SLOTS, this.rows, gl.RGBA, gl.FLOAT, table);
    const all = [...slots, ...Array(SLOTS - slots.length).fill(slots[0])];
    return { cost: slots[0].cost, slots, layers: all.map(s => s.layer), eyes: all.flatMap(s => s.view.eye), turns: all.flatMap(s => s.view.turn), fit: [FOCAL*this.size[1]/this.size[0], FOCAL], pictures: { array: this.pictures }, distances: { array: this.far }, then: this.then };
  }

  /** Whether one or the other of two pictures shows each thing that a camera sees, except what is closer than 3 m or in the `hidden` share of the screen at its lower end. */
  covers({ slots, fit }, { eye, side, up, ahead, focal }, { width, height }, hidden = 0) {
    return [-1, 1].every(x => [2*hidden - 1, 1].every(y => [3, 3000].every(away => slots.slice(0, 2).some(({ view: { eye: stood, turn } }) => {
      const to = eye.map((v, i) => v + away*(ahead[i] + x*width/2/focal*side[i] + y*height/2/focal*up[i]) - stood[i]), [u, v, w] = [0, 1, 2].map(k => turn[k]*to[0] + turn[3 + k]*to[1] + turn[6 + k]*to[2]);
      return w > 0 && Math.max(Math.abs(u/w*fit[0]), Math.abs(v/w*fit[1])) < .52;
    }))));
  }
}
