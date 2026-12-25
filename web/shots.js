// The films of a street. Every picture of them shows one frame of a generated video, seen by a camera with an upright axis:
// `inside` from the very place where it was filmed, and `behind` from a little above, drawn again by `worldgauge lift`.
// Below each picture four small ones tell what it shows: how far away that is, people, vehicles, and how surely it comes
// from the video. So whatever the screen shows of a moment is what the video shows of it.
const EXACT = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };

/** Gives the bytes of a reply piece by piece while they come: how many each time is up to the caller. */
export function pieces(reply) {
  const reader = reply.body.getReader(); let left = new Uint8Array(0);
  const take = async count => {
    const parts = [left]; let have = left.length; while (have < count) { const { done, value } = await reader.read(); if (done) throw new Error('A file ends too early'); parts.push(value); have += value.length; }
    const all = new Uint8Array(have); let at = 0; for (const part of parts) { all.set(part, at); at += part.length; } left = all.slice(count); return all.slice(0, count);
  };
  return Object.assign(take, { stop: () => reader.cancel() });
}

/** The pictures of a film that is a video. Each is decoded after the one before it, in hardware where there is any. */
export class Reel {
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

/** The films of some weathers, and the pictures that are decoded, as the layers of one texture. */
export class Shots {
  constructor(gl, layers, changed) { Object.assign(this, { gl, layers, changed, films: new Map(), held: Array.from({ length: layers }, () => ({ view: null, used: 0 })), wanted: 0, board: gl.createFramebuffer() }); }

  /** Makes room for the pictures that are shown or soon will be, and for one on its way there. */
  room(size) {
    if (this.size?.join() === size.join()) return; const gl = this.gl, texture = (target, layers) => {
      const t = gl.createTexture(); gl.bindTexture(target, t); layers ? gl.texStorage3D(target, 1, gl.RGBA8, ...size, layers) : gl.texStorage2D(target, 1, gl.RGBA8, ...size);
      for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(target, key, value); return t;
    };
    for (const old of [this.pictures, this.desk]) gl.deleteTexture(old ?? null); for (const layer of this.held) layer.view = null;
    Object.assign(this, { size, pictures: texture(gl.TEXTURE_2D_ARRAY, this.layers), desk: texture(gl.TEXTURE_2D) });
  }

  /** Fetches the film `from` one of the two places in a weather, and says whether it can be shown here. Each picture can be shown as soon as it has come. */
  async load(url, weather, from) {
    const key = `${weather} ${from}`, film = { views: [], began: performance.now() }; this.films.set(key, film); const mine = () => this.films.get(key) === film;
    const reply = await fetch(url); if (!reply.ok) throw new Error(`${url}: ${reply.status}`); const take = pieces(reply), [, long] = new Uint32Array((await take(8)).buffer), about = JSON.parse(new TextDecoder().decode(await take(long)));
    if (!mine() || !await Reel.plays(about)) { take.stop(); if (mine()) this.films.delete(key); return false; }
    this.room(about.size); film.of = about.pictures.length; const [side, top, low] = about.round;
    film.reel = new Reel(about, (k, frame) => mine() && this.show(film.views[k], frame), (asked, over) => { for (const k of asked) film.views[k].asked = false; if (over && mine()) this.films.delete(key); this.changed(); });
    for (const [i, [at, bytes, x, y, z, ...axes]] of about.pictures.entries()) {
      const part = await take(bytes); if (!mine()) { take.stop(); return false; }
      film.reel.parts.push(part); film.views[i] = { i, at, reel: film.reel, eye: [x, y, z], ahead: axes.slice(6), round: [side, top, top - low], turn: [0, 1, 2].flatMap(k => [axes[k], axes[3 + k], axes[6 + k]]) }; this.changed();
    }
    return true;
  }
  /** Forgets the films of a weather. */
  drop(weather) { for (const [key, { reel }] of this.films) if (key.startsWith(weather + ' ')) { this.films.delete(key); if (reel) { reel.lost = () => {}; reel.stop(); } } }
  /** The picture of a frame, if it has come. */
  at(weather, from, frame) { return this.films.get(`${weather} ${from}`)?.views[frame] ?? null; }

  /** The layer of a picture, or -1 while it is not decoded. */
  layer(view) { return this.held.findIndex(held => held.view === view); }

  /** Asks for pictures, the most urgent first. Those that are there already stay. */
  want(views) {
    this.wanted++; const some = [...new Set(views.filter(Boolean))].slice(0, this.layers - 1), there = some.map(view => this.layer(view));
    for (const k of there) if (k >= 0) this.held[k].used = this.wanted;
    some.forEach((view, i) => { if (there[i] < 0 && !view.asked) view.asked = view.reel.ask(view.i); });
  }

  /** Puts a picture into the layer that has not been used for longest, unless all are in use. It goes there by way of a plain texture, which is six times as fast. */
  show(view, picture) {
    const gl = this.gl, k = this.held.reduce((best, { used }, i) => used < this.held[best].used ? i : best, 0), layer = this.held[k]; view.asked = false; this.changed(); if (layer.used >= this.wanted) return;
    Object.assign(layer, { view, used: this.wanted }); gl.bindTexture(gl.TEXTURE_2D, this.desk); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ...this.size, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.board); gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.desk, 0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.pictures); gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, k, 0, 0, ...this.size); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
  }
}

/** Keeps a camera within the edges of a film: the least focal length from `focal` on with which it does not see beyond the upper and the lower one, how far up and down it may look then, and, for an angle `down`, how far to the sides. What lies in the `hidden` share of the screen at its lower end does not count. */
export function within([side, top, high], focal, width, height, hidden = 0) {
  const up = Math.atan(top) - .004, low = Math.atan(high - top) - .004, half = height/2, foot = half*(1 - 2*hidden), over = f => Math.atan(half/f) + Math.atan(foot/f) > up + low;
  if (over(focal)) { let far = 8*focal; for (let i = 0; i < 24; i++) { const middle = Math.sqrt(focal*far); if (over(middle)) focal = middle; else far = middle; } focal = far; }
  return { focal, downs: [Math.atan(half/focal) - up, low - Math.atan(foot/focal)], sides: down => Math.max(0, side - .004 - Math.atan2(width/2/focal, Math.cos(down) - Math.abs(Math.sin(down))*(down > 0 ? foot : half)/focal)) };
}
