// The street of the real drive: its map, and the road, the houses, the trees and everybody on the road as its laser scanner
// measured them. It is also what one sees from above, where the picture of a video falls apart. There the road as the video
// paints it lies on top, and figures and plain cars stand where somebody should be.

import { FAR } from './street.js';
import { body } from './shapes.js';

const DEEP = [1.005, 2.005], HAZE = 'const vec3 HAZE = vec3(.032, .037, .047);';   // how depth is written, for 1 m to 400 m, and the colour of nothing
const KINDS = ['lane', 'crossing', 'white', 'yellow', 'kerb', 'stop', 'pole', 'sign', 'stop sign', 'light'];   // as in chart.py
const PLACED = `uniform mat3 turn; uniform vec3 eye; uniform vec2 screen, deep; uniform float focal; vec4 put(vec3 place) { vec3 p = turn*(place - eye); return vec4(p.xy*focal/screen*2., deep.x*p.z - deep.y, p.z); }`;
// The ground: how high it lies, and how much of it is still shown towards the rim of the chart.
const LAND = `uniform sampler2D heights; uniform vec3 field; vec2 land(vec2 p) { return textureLod(heights, (p - field.xy)/field.z/vec2(textureSize(heights, 0)), 0.).rg; }`;
// The road as the video paints it, where it shows it. While a wave runs, that of the last weather is still there outside of it.
const PAINTED = `uniform sampler2D laid, old; uniform vec4 plot, past, front; uniform float paint;
vec4 one(sampler2D picture, vec4 plot, vec2 p) { vec2 on = (p - plot.xy)*plot.zw, off = max(-on, on - 1.); return texture(picture, on)*step(max(off.x, off.y), 0.); }
vec4 painted(vec3 p) { vec4 now = one(laid, plot, p.xy); return paint*(front.w < 0. || distance(p, front.xyz) < front.w ? now : one(old, past, p.xy)); }`;

const GROUND = [`#version 300 es
precision highp float; precision highp sampler2D; ${PLACED} ${LAND} out vec3 place; out float rim;
void main() {
  int wide = textureSize(heights, 0).x - 1, c = gl_VertexID%6, i = gl_VertexID/6; ivec2 k = ivec2(i%wide + int(c == 1 || c == 4 || c == 5), i/wide + int(c == 2 || c == 3 || c == 5));
  vec2 there = texelFetch(heights, k, 0).rg; place = vec3(field.xy + (vec2(k) + .5)*field.z, there.x); rim = there.y; gl_Position = put(place);
}`, `#version 300 es
precision highp float; in vec3 place; in float rim; out vec4 o; uniform sampler2D road; uniform vec4 extent; uniform vec3 lamp; uniform int look; ${HAZE} ${FAR} ${PAINTED}
void main() {
  vec4 t = texture(road, (place.xy - extent.xy)*extent.zw); float v = smoothstep(.07, .46, t.r/max(t.a, .05)); vec3 c = mix(vec3(.05, .058, .072), vec3(.78, .82, .87), v);
  if (look == 1) c = far(distance(place, lamp))*(.3 + .9*v); else if (look == 2) c *= .62;
  float a = smoothstep(.12, .75, t.a); vec4 shown = painted(place); c = mix(c, shown.rgb/max(shown.a, .01)*(.55 + .75*v), .6*shown.a); a = max(a, shown.a);
  float edge = front.w < 0. ? 0. : 1. - smoothstep(0., 1. + .03*front.w, abs(distance(place, front.xyz) - front.w)); o = vec4(mix(c, vec3(1), .5*edge), 1)*a*rim;
}`];

// What the map has: areas and lines on the ground, and with `solid` the poles, signs and lights that stand on it.
const SHAPE = [`#version 300 es
precision highp float; precision highp sampler2D; layout(location=0) in vec3 spot; layout(location=1) in uint kind; ${PLACED} ${LAND} uniform vec3 low; uniform float grain; uniform vec4 tints[10]; out vec3 place; out vec4 tint;
void main() { place = low + spot*grain; tint = tints[min(kind, 9u)]; tint.a *= land(place.xy).y; gl_Position = put(place); }`, `#version 300 es
precision highp float; in vec3 place; in vec4 tint; out vec4 o; uniform bool solid; ${PAINTED}
void main() {
  if (solid) { vec3 n = normalize(cross(dFdx(place), dFdy(place))); o = vec4(tint.rgb*(.45 + .55*abs(n.z)), 1); return; }
  float a = tint.a*(1. - .25*painted(place).a); o = vec4(tint.rgb*a, a);
}`];

// What the laser scanner measured of houses, trees and all else that stands still.
const POINT = [`#version 300 es
precision highp float; precision highp sampler2D; layout(location=0) in vec3 spot; layout(location=1) in float bright; layout(location=2) in float high; ${PLACED} ${LAND} uniform vec3 low, lamp; uniform float grain, apart; uniform int look; out vec3 colour; out float wide; ${HAZE} ${FAR}
void main() {
  vec3 place = low + spot*grain; float rim = land(place.xy).y, up = high*25.5; gl_Position = put(place); gl_PointSize = wide = clamp(1.45*apart*focal/gl_Position.w, 1.5, 22.); if (rim < .02) gl_Position = vec4(0, 0, 2, 1);
  colour = mix(vec3(.2, .24, .3), vec3(.66, .73, .82), smoothstep(0., 9., up))*(.7 + .55*bright);
  if (look == 1) colour = far(distance(place, lamp))*(.7 + .5*bright); else if (look == 2) colour *= .6;
  colour = mix(HAZE, colour, rim);
}`, `#version 300 es
precision highp float; in vec3 colour; in float wide; out vec4 o; void main() { o = vec4(colour, wide < 2.5 ? 1. : 1. - smoothstep(.5 - 1./wide, .5, length(gl_PointCoord - .5))); }`];

// What it measured of those on the road, where they are now: `rows` take a place from the frame of somebody's box to the street.
const OWN = [`#version 300 es
precision highp float; layout(location=0) in vec3 spot; layout(location=1) in float bright; ${PLACED} uniform vec4 rows[3], tint; uniform vec3 low; uniform float grain; out vec3 colour; out float wide;
void main() { vec4 p = vec4(low + spot*grain, 1); gl_Position = put(vec3(dot(rows[0], p), dot(rows[1], p), dot(rows[2], p))); gl_PointSize = wide = clamp(tint.a*focal/gl_Position.w, 2.5, 26.); colour = tint.rgb*(.5 + .7*bright); }`, POINT[1]];

const LIT = `vec3 lit(vec3 c, vec3 n) { return c*(.5 + .42*max(dot(n, vec3(.36, .22, .91)), 0.) + .16*n.z); }`;
// A car, a truck or a bus: one plain shape for each, as long, wide and high as its box.
const BODY = [`#version 300 es
precision highp float; layout(location=0) in vec3 corner; layout(location=1) in vec3 way; layout(location=2) in float glass; layout(location=3) in vec3 base; layout(location=4) in vec2 heading; layout(location=5) in vec3 size; layout(location=6) in vec4 paint; ${PLACED} out vec3 place, facing; out vec4 tint; out float dark;
vec3 swing(vec3 v) { return vec3(heading.x*v.x - heading.y*v.y, heading.y*v.x + heading.x*v.y, v.z); }
void main() { place = base + swing(corner*size); facing = swing(way/size); tint = paint; dark = glass; gl_Position = put(place); }`, `#version 300 es
precision highp float; in vec3 place, facing; in vec4 tint; in float dark; uniform vec3 eye; out vec4 o; ${LIT}
void main() {
  vec3 n = normalize(facing), v = normalize(place - eye); float rim = pow(1. - max(dot(-v, n), 0.), 4.), sky = pow(max(dot(reflect(v, n), vec3(.36, .22, .91)), 0.), 24.);
  vec3 c = lit(tint.rgb, n) + .14*sky, g = mix(tint.rgb*.12 + vec3(.012, .016, .022), vec3(.5, .56, .63), .06 + .5*rim) + .25*sky; o = vec4(mix(c + .12*rim, g, smoothstep(.4, .6, dark)), 1);
}`];

// People: limbs with a colour, and as much light of their own as `a` says.
const FIGURE = [`#version 300 es
precision highp float; layout(location=0) in vec4 from; layout(location=1) in vec4 to; layout(location=2) in vec4 paint; ${PLACED} out vec3 facing; out vec4 tint;
void main() {
  int c = gl_VertexID%6, ring = gl_VertexID/48, i = gl_VertexID/6%8; ivec2 k = ivec2(c == 1 || c == 4 || c == 5 ? 1 : 0, c == 2 || c == 3 || c == 5 ? 1 : 0);
  float a = float(i + k.x)*.7853982, t = float(ring + k.y); bool top = t > 2.5; float up = (top ? (t - 3.)/2. : t/2. - 1.)*1.5707963;
  vec3 axis = normalize(to.xyz - from.xyz + 1e-6), s = normalize(cross(axis, abs(axis.z) < .9 ? vec3(0, 0, 1) : vec3(1, 0, 0))), q = cross(axis, s); vec4 end = top ? to : from;
  facing = (s*cos(a) + q*sin(a))*cos(up) + axis*sin(up); tint = paint; gl_Position = put(end.xyz + facing*end.w);
}`, `#version 300 es
precision highp float; in vec3 facing; in vec4 tint; out vec4 o; ${LIT} void main() { o = vec4(mix(lit(tint.rgb, normalize(facing)), tint.rgb, tint.a), 1); }`];

// The finished chart. Whatever is close to something nearer gets darker, which shows the shape of what is only points
// (eye-dome lighting, Boucheny and Ribes 2011).
const SHADE = [`#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }`, `#version 300 es
precision highp float; precision highp sampler2D; uniform sampler2D picture, depth; uniform vec2 deep; uniform float amount, reach; out vec4 o;
float away(ivec2 p) { float d = texelFetch(depth, clamp(p, ivec2(0), textureSize(depth, 0) - 1), 0).r; d = d < .1 ? d*10. : (d - .1)/.9; return log2(deep.y/(deep.x + 1. - 2.*d)); }
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy); float mine = away(here), sum = 0.;
  for (int i = 0; i < 8; i++) { float a = float(i)*.7853982 + .3; sum += clamp(mine - away(here + ivec2(round(reach*(i%2 == 0 ? 1. : 1.8)*vec2(cos(a), sin(a))))) - .0012, 0., .02); }
  o = vec4(texelFetch(picture, here, 0).rgb*mix(1., exp(-60.*sum/8.), .8), 1)*amount;
}`];

const TINTS = { picture: [.075, .083, .1, .95, .86, .9, .94, .5, .92, .94, .97, .75, .98, .8, .34, .8, .52, .58, .68, .8, .96, .97, 1, .85], objects: [.085, .1, .125, .95, .8, .87, .95, .55, .93, .95, .98, .9, 1, .8, .3, .95, .5, .62, .8, .95, 1, 1, 1, .95] };
const STANDS = [.42, .47, .54, 1, .5, .62, .74, 1, .95, .2, .17, 1, .95, .76, .25, 1];   // poles, signs, stop signs, lights

export class Chart {
  constructor(scene) {
    const gl = this.gl = scene.gl; Object.assign(this, { scene, shown: 0, ready: false, flat: [], limbs: [], measured: [], cars: { car: [], box: [] } });
    for (const [name, source] of Object.entries({ GROUND, SHAPE, POINT, OWN, BODY, FIGURE, SHADE })) scene.programs[name] = scene.program(source);
    const floats = (sizes, whole, fresh, array = gl.createVertexArray(), first = 0) => {   // a buffer of these floats, for every corner or for every copy
      const buffer = gl.createBuffer(); gl.bindVertexArray(array); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); let at = 0;
      sizes.forEach((n, i) => { gl.enableVertexAttribArray(first + i); gl.vertexAttribPointer(first + i, n, gl.FLOAT, false, whole*4, at); if (fresh) gl.vertexAttribDivisor(first + i, 1); at += n*4; }); return { array, buffer };
    };
    this.plates = floats([3, 4], 7); this.people = floats([4, 4, 4], 12, true);
    this.shapes = Object.fromEntries(['car', 'box'].map(kind => { const list = body(kind), own = floats([3, 3, 1], 7); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.STATIC_DRAW); return [kind, { array: own.array, count: list.length/7, copies: floats([3, 2, 3, 4], 12, true, own.array, 3).buffer }]; }));
    gl.bindVertexArray(null);
  }

  /** Takes the chart of a street. `about` says what is in it, and everything is told from `origin`, where the car was at first. `own` has the points on those who are on the road. */
  load({ corners, points, low, step, ground }, bytes, image, origin, way, own, { low: least, step: fine }) {
    const gl = this.gl, all = Object.values(corners).reduce((a, b) => a + b, 0), [columns, rows] = ground.size, count = all + points.reduce((sum, [n]) => sum + n, 0), raw = new Uint16Array(bytes, count*8, columns*rows), base = low.map((v, i) => v - origin[i]), at = ground.low.map((v, i) => v - origin[i]);
    const land = new Float32Array(columns*rows*2); this.heights = Float32Array.from(raw, v => base[2] + v*step);
    for (let i = 0; i < raw.length; i++) { const x = at[0] + (i%columns + .5)*ground.cell, y = at[1] + (Math.floor(i/columns) + .5)*ground.cell, far = Math.min(...way.map(p => Math.hypot(p[0] - x, p[1] - y))); land[2*i] = this.heights[i]; land[2*i + 1] = Math.min(1, Math.max(0, (68 - far)/16)); }
    const buffer = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bytes, 0, count*8), gl.STATIC_DRAW);
    const array = from => { const one = gl.createVertexArray(); gl.bindVertexArray(one); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, false, 8, from); gl.enableVertexAttribArray(1); return one; };
    this.map = array(0); gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_BYTE, 8, 6); this.cloud = array(all*8); gl.vertexAttribPointer(1, 1, gl.UNSIGNED_BYTE, true, 8, all*8 + 6); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, true, 8, all*8 + 7);
    const others = gl.createBuffer(); this.own = gl.createVertexArray(); gl.bindVertexArray(this.own); gl.bindBuffer(gl.ARRAY_BUFFER, others); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(own), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, false, 8, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.UNSIGNED_BYTE, true, 8, 7);
    this.ownAbout = { low: ['3fv', least], grain: ['1f', fine] }; gl.bindVertexArray(null);
    const smooth = (texture, small) => { gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, small); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); return texture; };
    this.land = smooth(this.scene.texture(gl.RG16F, columns, rows, gl.RG, gl.FLOAT, land), gl.LINEAR); this.road = smooth(this.scene.texture(gl.RGBA8, image.width, image.height, gl.RGBA, gl.UNSIGNED_BYTE, null), gl.LINEAR_MIPMAP_LINEAR);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, image); gl.generateMipmap(gl.TEXTURE_2D); const sharp = gl.getExtension('EXT_texture_filter_anisotropic'); if (sharp) gl.texParameterf(gl.TEXTURE_2D, sharp.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    let from = 0; this.parts = Object.entries(corners).map(([kind, n]) => ({ kind: KINDS.indexOf(kind), from: (from += n) - n, n })); this.standing = this.parts.filter(p => p.kind > 5); this.lying = this.parts.filter(p => p.kind <= 5).sort((a, b) => a.kind - b.kind);
    Object.assign(this, { points, columns, rows, cell: ground.cell, at, ready: true, about: { field: ['3fv', [...at, ground.cell]], low: ['3fv', base], grain: ['1f', step], extent: ['4fv', [...at, 1/(columns*ground.cell), 1/(rows*ground.cell)]] } });
  }

  /** How high the ground is at a place, or what somebody stands on who is not on the ground, as long as `level` says so. */
  ground(x, y) {
    if (this.level !== null) return this.level;
    const u = Math.min(this.columns - 1.001, Math.max(0, (x - this.at[0])/this.cell - .5)), v = Math.min(this.rows - 1.001, Math.max(0, (y - this.at[1])/this.cell - .5)), i = Math.floor(u), j = Math.floor(v), h = (a, b) => this.heights[(j + b)*this.columns + i + a];
    return (h(0, 0)*(1 - u + i) + h(1, 0)*(u - i))*(1 - v + j) + (h(0, 1)*(1 - u + i) + h(1, 1)*(u - i))*(v - j);
  }

  // ------------------------------------------------------------ what lies on the ground and who is on it, anew for every picture

  begin() { Object.assign(this, { level: null, flat: [], limbs: [], measured: [], cars: { car: [], box: [] } }); }
  /** Two lines on the ground with as many places, and what lies between them. Each colour is that of a pair of places. */
  between(left, right, tint, end = tint) {
    const put = ([x, y], k) => { const t = k/(left.length - 1); this.flat.push(x, y, this.ground(x, y) + .02, ...tint.map((v, i) => v + (end[i] - v)*t)); };
    for (let k = 1; k < left.length; k++) { put(left[k - 1], k - 1); put(right[k - 1], k - 1); put(left[k], k); put(left[k], k); put(right[k - 1], k - 1); put(right[k], k); }
  }
  /** A band along places on the ground, which may fade towards its end. */
  band(places, wide, tint, end) {
    const list = places.filter((p, i) => !i || Math.hypot(p[0] - places[i - 1][0], p[1] - places[i - 1][1]) > 1e-3); if (list.length < 2) return;
    const out = list.map((p, i) => { const a = list[Math.max(0, i - 1)], b = list[Math.min(list.length - 1, i + 1)], n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [(a[1] - b[1])/n*wide/2, (b[0] - a[0])/n*wide/2]; });
    this.between(list.map((p, i) => [p[0] + out[i][0], p[1] + out[i][1]]), list.map((p, i) => [p[0] - out[i][0], p[1] - out[i][1]]), tint, end);
  }
  /** A part of a ring, from one angle to another. */
  arc([x, y], inner, outer, from, to, tint) {
    const n = Math.max(2, Math.ceil(Math.abs(to - from)*Math.max(4, 3*Math.sqrt(outer)))), at = r => Array.from({ length: n + 1 }, (_, i) => { const a = from + (to - from)*i/n; return [x + r*Math.cos(a), y + r*Math.sin(a)]; }); this.between(at(inner), at(outer), tint);
  }
  /** What a camera sees, brightest close to it. */
  fan([x, y], heading, half, far, [r, g, b, a]) {
    const steps = 6, ring = k => Array.from({ length: 25 }, (_, i) => { const at = heading - half + 2*half*i/24, d = far*k/steps; return [x + d*Math.cos(at), y + d*Math.sin(at)]; });
    for (let k = 0; k < steps; k++) { const near = ring(k), rim = ring(k + 1), fade = i => a*(1 - i/steps)**1.5; for (let i = 0; i < 24; i++) for (const [p, f] of [[near[i], k], [near[i + 1], k], [rim[i], k + 1], [rim[i], k + 1], [near[i + 1], k], [rim[i + 1], k + 1]]) this.flat.push(p[0], p[1], this.ground(...p) + .02, r, g, b, fade(f)); }
  }
  /** The soft shadow under something. */
  shadow([x, y], [ax, ay], long, wide, dark) {
    const at = (u, v) => [x + ax*u - ay*v, y + ay*u + ax*v], [l, w] = [long/2, wide/2], inner = [[l - .3, w - .3], [-l + .3, w - .3], [-l + .3, -w + .3], [l - .3, -w + .3]], outer = [[l + .35, w + .35], [-l - .35, w + .35], [-l - .35, -w - .35], [l + .35, -w - .35]];
    const put = ([u, v], a) => { const p = at(u, v); this.flat.push(...p, this.ground(...p) + .02, 0, 0, 0, a); }, face = (...list) => list.forEach(([p, a]) => put(p, a));
    face([inner[0], dark], [inner[1], dark], [inner[2], dark], [inner[0], dark], [inner[2], dark], [inner[3], dark]);
    for (let i = 0; i < 4; i++) { const j = (i + 1)%4; face([inner[i], dark], [inner[j], dark], [outer[i], 0], [outer[i], 0], [inner[j], dark], [outer[j], 0]); }
  }
  person(limbs, tint) { for (const [a, b, r, s] of limbs) this.limbs.push(...a, r, ...b, s, ...tint); }
  vehicle(kind, base, heading, size, tint) { this.cars[kind].push(...base, ...heading, ...size, ...tint); }
  /** So many of the points that were measured on somebody, from the one with this number on. `tint` is their colour and how wide they are, in metres. */
  measure(pose, from, count, tint) { this.measured.push({ pose, from, count, tint }); }

  // ------------------------------------------------------------ the picture

  /** Draws the chart over what is there, as strongly as it is `shown`. The third are the streets with the road as the video paints it, now and before the wave, and `more` draws the car. */
  draw(camera, look, [now, before], wave, lamp, more) {
    if (!this.ready || this.shown <= 0) return; const { gl, scene } = this, view = { ...camera, deep: DEEP }, fine = scene.smooth(), { width, height } = scene.canvas, { nothing } = scene, kind = ['1i', Math.max(0, ['picture', 'depth', 'objects'].indexOf(look))];
    const about = { ...this.about, look: kind, lamp: ['3fv', lamp] }, plot = [0, 0, 1e-6, 1e-6], paint = { plot: now?.plot?.plot ?? ['4fv', plot], past: before?.plot?.plot ?? ['4fv', plot], front: ['4fv', wave ? [...wave.middle, wave.radius] : [0, 0, 0, -1]], paint: ['1f', look === 'picture' ? 1 : 0] };
    const pictures = { laid: now?.laid ?? nothing, old: before?.laid ?? nothing }, tints = [...TINTS[look === 'picture' || look === 'real' ? 'picture' : 'objects'], ...STANDS]; if (look === 'depth') for (let i = 0; i < 6; i++) tints[4*i + 3] *= i ? .55 : .9;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fine.many); gl.viewport(0, 0, width, height); gl.clearBufferfv(gl.COLOR, 0, [.032, .037, .047, 1]); gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 1, 0); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.DEPTH_TEST);
    const lying = list => { gl.bindVertexArray(this.map); scene.use('SHAPE', view, { heights: this.land, ...pictures }, { ...about, ...paint, solid: ['1i', 0], 'tints[0]': ['4fv', tints] }); for (const { from, n } of list) gl.drawArrays(gl.TRIANGLES, from, n); };
    gl.depthRange(.1, 1); gl.depthFunc(gl.ALWAYS); gl.depthMask(false); lying(this.lying.filter(p => !p.kind));
    gl.depthMask(true); gl.bindVertexArray(null); scene.use('GROUND', view, { heights: this.land, road: this.road, ...pictures }, { ...about, ...paint }); gl.drawArrays(gl.TRIANGLES, 0, (this.columns - 1)*(this.rows - 1)*6);
    gl.depthMask(false); lying(this.lying.filter(p => p.kind));
    if (this.flat.length) { gl.bindVertexArray(this.plates.array); gl.bindBuffer(gl.ARRAY_BUFFER, this.plates.buffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(this.flat), gl.DYNAMIC_DRAW); scene.use('FACE', view); gl.drawArrays(gl.TRIANGLES, 0, this.flat.length/7); }
    gl.depthFunc(gl.LESS); gl.depthMask(true); gl.disable(gl.BLEND);
    gl.bindVertexArray(this.cloud); scene.use('POINT', view, { heights: this.land }, about); gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE); let from = 0;
    for (const [n, apart] of this.points) { gl.uniform1f(scene.programs.POINT.at.apart, apart); gl.drawArrays(gl.POINTS, from, n); from += n; } gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.bindVertexArray(this.map); scene.use('SHAPE', view, { heights: this.land, ...pictures }, { ...about, ...paint, solid: ['1i', 1], 'tints[0]': ['4fv', tints] }); for (const { from, n } of this.standing) gl.drawArrays(gl.TRIANGLES, from, n);
    gl.depthRange(0, .1);   // whoever is on the road is seen through trees and roofs
    for (const [kind, list] of Object.entries(this.cars)) if (list.length) { const shape = this.shapes[kind]; gl.bindVertexArray(shape.array); gl.bindBuffer(gl.ARRAY_BUFFER, shape.copies); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.DYNAMIC_DRAW); scene.use('BODY', view); gl.drawArraysInstanced(gl.TRIANGLES, 0, shape.count, list.length/12); }
    if (this.limbs.length) { gl.bindVertexArray(this.people.array); gl.bindBuffer(gl.ARRAY_BUFFER, this.people.buffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(this.limbs), gl.DYNAMIC_DRAW); scene.use('FIGURE', view); gl.drawArraysInstanced(gl.TRIANGLES, 0, 240, this.limbs.length/12); }
    if (this.measured.length) {
      gl.bindVertexArray(this.own); scene.use('OWN', view, {}, this.ownAbout); gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE); const { at } = scene.programs.OWN;
      for (const { pose, from, count, tint } of this.measured) { gl.uniform4fv(at['rows[0]'], pose); gl.uniform4fv(at.tint, tint); gl.drawArrays(gl.POINTS, from, count); } gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    }
    gl.enable(gl.BLEND); more(view); gl.depthRange(0, 1); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(null);
    scene.joined(fine, true); gl.bindFramebuffer(gl.FRAMEBUFFER, null); scene.use('SHADE', view, { picture: fine.picture, depth: fine.depth }, { amount: ['1f', this.shown], reach: ['1f', Math.max(1, 1.3*width/scene.canvas.clientWidth)] }); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
