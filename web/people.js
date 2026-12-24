// Those whom a video leaves out, as people with clothes who walk, stand or ride a bicycle.
// `rebuild/people.py` packs them out of the Microsoft Rocketbox library: their shape, and their bones in every frame.

// Where a place is in the picture: as a straight camera sees it, or bent by the lens of the one that filmed the video.
const SEEN = `uniform mat3 turn; uniform vec3 eye, skew; uniform vec2 screen, deep, centre, cropped, size; uniform float focal, scale, most; uniform bool bent; uniform sampler2D bend; out vec3 seen;
vec4 project(vec3 place) {
  seen = turn*(place - eye); vec4 at = vec4(seen.xy*focal/screen*2., deep.x*seen.z - deep.y, seen.z); if (!bent) return at;
  float side = length(seen.xy), last = float(textureSize(bend, 0).x - 1), k = atan(side, seen.z)/most*last; if (seen.z < .1 || k >= last) return vec4(9, 9, 9, 1);
  vec2 r = seen.xy*vec2(1, -1)/max(side, 1e-6)*mix(texelFetch(bend, ivec2(int(k), 0), 0).r, texelFetch(bend, ivec2(int(k) + 1, 0), 0).r, fract(k));
  return vec4((((centre + vec2(skew.x*r.x + skew.y*r.y, skew.z*r.x + r.y))*scale - cropped)/size*2. - 1.)*vec2(1, -1)*seen.z, at.zw);
}`;
// Every corner moves with up to four bones, whose rows of three by four numbers already hold where the person stands.
const VERTEX = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; layout(location=0) in vec3 corner; layout(location=1) in vec3 way; layout(location=2) in vec2 spot; layout(location=3) in uvec4 bones; layout(location=4) in vec4 much;
uniform vec4 pose[66]; uniform vec3 sun; uniform float ground; uniform bool shade; out vec3 place, facing; out vec2 on; ${SEEN}
void main() {
  vec4 p = vec4(corner*3.2767, 1), a = vec4(0), b = vec4(0), c = vec4(0); for (int i = 0; i < 4; i++) { int k = int(bones[i])*3; a += much[i]*pose[k]; b += much[i]*pose[k + 1]; c += much[i]*pose[k + 2]; }
  place = vec3(dot(a, p), dot(b, p), dot(c, p)); facing = vec3(dot(a.xyz, way), dot(b.xyz, way), dot(c.xyz, way)); on = spot;
  if (shade) { float high = max(place.z - ground, 0.); place = vec3(place.xy - sun.xy/sun.z*high, ground + .012); }   // laid on the road, away from the light
  gl_Position = project(place);
}`;
const HIDDEN = `in vec3 seen, place; uniform sampler2D where; uniform vec3 eye; uniform vec2 screen, jitter; uniform float focal, slack, ground; uniform int own; uniform uint before[8], behind[8];
vec2 here() { return .5 + seen.xy/seen.z*focal/screen; }
bool among(uint some[8], int thing) { return thing < 256 && (some[thing >> 5] >> uint(thing & 31) & 1u) == 1u; }
// How much of what is here the street hides: all of it where something stands more than the slack in front. Far away its
// distances are rougher, but the labels tell who stands before this person and who behind, and that the feet are on the
// ground, however high the video may paint it. Most of what lies within some centimetres of here decides, as single places
// float in the air.
float hidden() {
  float sum = 0., away = seen.z; vec2 uv = here() + jitter/2., wide = max(1.5/vec2(textureSize(where, 0)), .09*focal/away/screen);
  for (int i = 0; i < 12; i++) {
    vec4 t = textureLod(where, uv + wide*sqrt((float(i) + .5)/12.)*vec2(cos(float(i)*2.4), sin(float(i)*2.4)), 0.); if (t.w < .5) continue;
    float still = t.y/t.w, d = t.w/max(t.x, 1e-4), least = slack + .06*away; int thing = still > .5 ? 0 : int(abs(t.z/t.w)/(1. - still) + .5);
    if (thing > 0) { if (thing == own || among(behind, thing)) continue; if (among(before, thing)) { sum += 1.; continue; } least = .35*slack; }
    else if (eye.z + (place.z - eye.z)*d/away < ground + .35 + .02*away) continue;
    sum += smoothstep(0., .25*least, away - least - d);
  }
  return smoothstep(.35, .65, sum/12.);
}`;
const PERSON = [VERTEX, `#version 300 es
precision highp float; precision highp sampler2D; in vec3 facing; in vec2 on; uniform vec3 sun; uniform vec2 heading; uniform float day, missing, much, bright, warm, haze; uniform bool shade; uniform sampler2D clothes, around, picture; out vec4 o; ${HIDDEN}
// The street around, blurred. What lies behind the car was never filmed, so what is ahead stands in for it.
vec3 lit(vec3 d, float blur) { vec2 side = vec2(-heading.y, heading.x); d.xy = heading*abs(dot(d.xy, heading)) + side*dot(d.xy, side); vec3 c = textureLod(around, vec2(atan(d.y, d.x)/6.2831853, acos(clamp(d.z, -1., 1.))/3.1415927), blur).rgb; return c*c; }
void main() {
  float gone = hidden(); if (shade) { o = vec4(0, 0, 0, much*(1. - gone)); return; }
  vec4 c = texture(clothes, on); float a = clamp((c.a - .45)/max(fwidth(c.a), .02) + .5, 0., 1.); if (a < .04) discard;
  vec3 n = normalize(facing), v = normalize(place - eye); if (dot(n, v) > 0.) n = normalize(n - 1.02*dot(n, v)*v); vec3 cloth = c.rgb*c.rgb;
  float up = .5 + .5*n.z, open = dot(n, sun), key = clamp((open + .25)/1.25, 0., 1.);
  vec3 sky = lit(normalize(vec3(n.xy, abs(n.z) + .6)), 6.)/day, side = lit(n, 6.5)/day, light = mix(side*.8, sky*1.25 + .04, up*up);
  float mean = dot(light, vec3(.3, .6, .1)); light = mix(vec3(mean), light, .55)*(.5 + .5*up) + key*key*warm*vec3(1.25, 1.12, .95);
  float rim = pow(1. - abs(dot(n, v)), 3.); vec3 seen = cloth*light*bright + rim*sky*.07*bright;
  seen = sqrt(seen/(1. + .28*seen)); if (haze > 0.) seen = mix(textureLod(picture, here(), log2(screen.y/30.)).rgb, seen, exp(-haze*distance(place, eye)));   // in the air the light of the place behind them
  if (missing > 0.) { float grey = dot(seen, vec3(.3, .6, .1)); seen = mix(seen, vec3(1., .2, .15)*(.25 + .95*grey), .34*missing); seen += missing*(.18 + .82*smoothstep(.0, .5, rim))*rim*vec3(1., .16, .1); }
  a *= 1. - gone*mix(1., .72, missing); o = vec4(min(seen, 1.)*a, a);
}`];
// Where the feet are, the road gets less of the sky.
const FOOT = [`#version 300 es
precision highp float; precision highp sampler2D; uniform vec3 at; uniform vec2 sole; uniform float wide; out vec2 to; out vec3 place; ${SEEN}
void main() { to = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2. - 1.; place = at + vec3(sole*to.x + vec2(-sole.y, sole.x)*to.y*wide, 0); gl_Position = project(place); }`, `#version 300 es
precision highp float; precision highp sampler2D; in vec2 to; uniform float much; out vec4 o; ${HIDDEN}
void main() { float far = 1. - min(dot(to, to), 1.); o = vec4(0, 0, 0, much*far*far*(1. - hidden())); }`];

/** Numbers below 256 as bits. */
const bits = some => some.reduce((all, i) => { if (i < 256) all[i >> 5] |= 1 << (i & 31); return all; }, new Uint32Array(8));
const turnOf = ([x, y, z, w]) => [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y), 2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x), 2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)];
/** Two moves after each other, each three rows of four numbers. */
const after = (a, b) => [0, 4, 8].flatMap(r => [0, 1, 2, 3].map(c => a[r]*b[c] + a[r + 1]*b[c + 4] + a[r + 2]*b[c + 8] + (c === 3 ? a[r + 3] : 0)));
const spun = (angle, x, z) => { const c = Math.cos(angle), s = Math.sin(angle); return [c, 0, s, x - c*x - s*z, 0, 1, 0, 0, -s, 0, c, z + s*x - c*z]; };

/** What is in the pack: `about` as `people.py` wrote it, and the numbers of its clips. */
export function open(bytes) {
  const [magic, long] = new Uint32Array(bytes, 0, 2); if (magic !== 0x50504757) throw new Error('these are not people');
  const about = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, long))), part = ([at, size]) => bytes.slice(8 + long + at, 8 + long + at + size);
  for (const clip of Object.values(about.clips)) clip.numbers = Int16Array.from(new Int16Array(part(clip.at)), v => v);
  return { about, part };
}

/** The turns of all bones, four numbers each, and then where the hips are, at some time of a clip that starts again at its end. */
export function sample({ frames, numbers }, at, out = new Float32Array(numbers.length/frames)) {
  const t = (at%1 + 1)%1*frames, i = Math.floor(t)%frames, j = (i + 1)%frames, k = t - Math.floor(t), wide = out.length;
  for (let n = 0; n < wide - 3; n += 4) mixed(numbers, i*wide + n, numbers, j*wide + n, k, out, n);
  for (let n = wide - 3; n < wide; n++) out[n] = (numbers[i*wide + n]*(1 - k) + numbers[j*wide + n]*k)*1e-4;
  return out;
}
function mixed(a, i, b, j, k, out, n) {
  const same = a[i]*b[j] + a[i + 1]*b[j + 1] + a[i + 2]*b[j + 2] + a[i + 3]*b[j + 3] < 0 ? -k : k; let long = 0;
  for (let c = 0; c < 4; c++) { out[n + c] = a[i + c]*(1 - k) + b[j + c]*same; long += out[n + c]**2; }
  for (let c = 0; c < 4; c++) out[n + c] /= Math.sqrt(long);
}
/** Between two of them: `k` 0 is the first. */
export function between(a, b, k, out = new Float32Array(a.length)) {
  for (let n = 0; n < a.length - 3; n += 4) mixed(a, n, b, n, k, out, n);
  for (let n = a.length - 3; n < a.length; n++) out[n] = a[n]*(1 - k) + b[n]*k;
  return out;
}
/** Where every bone is, three rows of four numbers each: the hips at their place, which is lower where the `legs` are shorter, and all others on the bone above. */
export function bones(parents, hang, turns, legs = 1) {
  const out = [];
  parents.forEach((above, i) => {
    const r = turnOf(turns.subarray(4*i, 4*i + 4)), [x, y, z] = above < 0 ? turns.slice(turns.length - 3).map(v => v*legs) : hang.slice(3*i, 3*i + 3), own = [r[0], r[1], r[2], x, r[3], r[4], r[5], y, r[6], r[7], r[8], z];
    out.push(above < 0 ? own : after(out[above], own));
  });
  return out;
}

export class People {
  /** On a `Scene`, whose way to make programs and to set their values it uses. */
  constructor(scene, bytes) {
    const { about, part } = open(bytes), gl = scene.gl, sharp = gl.getExtension('EXT_texture_filter_anisotropic'); Object.assign(this, { scene, about, list: [] });
    Object.assign(scene.programs, { PERSON: scene.program(PERSON), FOOT: scene.program(FOOT) });
    this.shapes = [...about.people, about.bicycle].map(thing => ({ ...thing, ready: this.shape(thing, part) }));
    this.ready = Promise.all(this.shapes.map(async (thing, i) => {
      const picture = i < about.people.length ? await createImageBitmap(new Blob([part(thing.look)], { type: 'image/webp' }), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }) : new ImageData(new Uint8ClampedArray(about.bicycle.colours.flatMap(c => [...c, 255])), about.bicycle.colours.length, 1);
      const mesh = await thing.ready; thing.clothes = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, thing.clothes); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, picture);
      const whole = i < about.people.length; if (whole) gl.generateMipmap(gl.TEXTURE_2D);
      for (const [key, value] of [['MIN_FILTER', whole ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST], ['MAG_FILTER', whole ? gl.LINEAR : gl.NEAREST], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + key], value);
      if (whole && sharp) gl.texParameterf(gl.TEXTURE_2D, sharp.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(sharp.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      picture.close?.(); thing.mesh = mesh;
    }));
  }
  async shape({ corners, count, mesh }, part) {
    const bytes = await new Response(new Blob([part(mesh)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(), gl = this.scene.gl, array = gl.createVertexArray(); gl.bindVertexArray(array);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bytes, 0, corners*24), gl.STATIC_DRAW);
    [[3, gl.SHORT, true, 0], [3, gl.BYTE, true, 8], [2, gl.UNSIGNED_SHORT, true, 12], [4, gl.UNSIGNED_BYTE, false, 16], [4, gl.UNSIGNED_BYTE, true, 20]].forEach(([n, kind, share, at], i) => {
      gl.enableVertexAttribArray(i); if (i === 3) gl.vertexAttribIPointer(i, n, kind, 24, at); else gl.vertexAttribPointer(i, n, kind, share, 24, at);
    });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint8Array(bytes, corners*24, count*2), gl.STATIC_DRAW); gl.bindVertexArray(null);
    return { array, count };
  }

  /**
   * Somebody to draw: `who` of the grown-ups, or the child if they are small. Their feet are at `at`, they go `way` at
   * `speed` and are as tall as `high`. They have made `step` strides of so many metres, and stand when they are slow;
   * `rides` puts them on a bicycle that has gone `far`. `missing` from 0 to 1 is how red they are, and what stands less
   * than the `slack` in front of them does not hide them, nor does what was taken for them, which is the thing `own`. Of the
   * things `before` and `behind` them it is known.
   */
  put({ who, at: [x, y, z], way: [c, s], high, far, step, stride, speed, rides = false, time = 0, missing = 1, slack = .35, own = -1, before = [], behind = [] }) {
    const { clips, parents, bicycle, people } = this.about, grown = people.filter(p => !p.child).length, thing = this.shapes[high < 1.42 && !rides ? people.length - 1 : who%grown], sex = thing.sex, parts = [];
    const clip = name => clips[`${sex} ${name}`], stand = size => [c*size, -s*size, 0, x, s*size, c*size, 0, y, 0, 0, size, z];
    let turns, size;
    if (rides) {
      const { top, size: large } = clip('ride'); size = high/top; const tall = size*large, turn = far/(5.1*tall);
      turns = sample(clip('ride'), turn);
      const wheels = bicycle.axles.map(a => spun(-far/(bicycle.wheel*tall), a, bicycle.wheel)), angle = -2*Math.PI*turn, crank = bicycle.crank, pedal = side => { const a = angle + (side < 0 ? Math.PI : 0); return [1, 0, 0, crank*(Math.cos(a) - side), 0, 1, 0, 0, 0, 0, 1, crank*Math.sin(a)]; };
      parts.push({ thing: this.shapes.at(-1), moves: [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], ...wheels, spun(angle, 0, bicycle.bracket), pedal(1), pedal(-1)].map(m => after(stand(tall), m)) });
    } else {
      const walk = clip('walk'); size = high/thing.tall;   // whose steps are shorter than those of the clip swings less
      turns = between(sample(clip('stand'), time/11 + who*.37), sample(walk, step + who*.29), Math.min(1, speed/.55)*Math.min(1.15, stride/(walk.stride*size)));
    }
    const all = bones(parents, thing.hang, turns, thing.legs), from = all.map((m, i) => after(m, thing.rest.slice(12*i, 12*i + 12))), to = stand(size);
    if (!rides) to[11] -= size*Math.min(...thing.soles.map(([i, a, b, c]) => from[i][8]*a + from[i][9]*b + from[i][10]*c + from[i][11]));   // the lower foot is on the ground
    parts.unshift({ thing, moves: from.map(m => after(to, m)) });
    const feet = rides ? bicycle.axles.map(a => ({ at: [x + c*a*size, y + s*a*size, z], long: [c*.2*size, s*.2*size], high: 0 })) : ['L', 'R'].map(side => {
      const [heel, toe] = ['Foot', 'Toe0'].map(b => after(to, all[this.about.bones.indexOf(`${side} ${b}`)])), middle = [3, 7].map(k => heel[k]*.45 + toe[k]*.55), way = [toe[3] - heel[3], toe[7] - heel[7]], n = Math.hypot(...way) || 1;
      return { at: [...middle, z], long: way.map(v => v/n*.21*size), high: Math.max(0, toe[11] - z) };
    });
    this.list.push({ parts: parts.map(p => ({ ...p, pose: new Float32Array(p.moves.flat()) })), feet, at: [x, y, z], ground: z, size, missing, hides: { ground: ['1f', z], slack: ['1f', slack], own: ['1i', own], 'before[0]': ['1uiv', bits(before)], 'behind[0]': ['1uiv', bits(behind)] } });
  }

  /** Where the light of a street comes from and how bright its sky is, read once from a small copy of the map of what is around. */
  light(street) {
    if (street.sky) return street.sky; const { gl } = this.scene, board = gl.createFramebuffer(), wide = 64, high = 32, all = new Uint8Array(wide*high*4), before = gl.getParameter(gl.FRAMEBUFFER_BINDING), sum = [0, 0, 0]; let day = 0, share = 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, board); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, street.around, Math.max(0, Math.round(Math.log2((street.wide ?? wide)/wide)))); gl.readPixels(0, 0, wide, high, gl.RGBA, gl.UNSIGNED_BYTE, all); gl.bindFramebuffer(gl.FRAMEBUFFER, before); gl.deleteFramebuffer(board);
    for (let row = 0; row < high/2; row++) for (let i = 0; i < wide; i++) {
      const down = (row + .5)/high*Math.PI, a = (i + .5)/wide*2*Math.PI, part = Math.sin(down), [r, g, b] = [0, 1, 2].map(k => (all[(row*wide + i)*4 + k]/255)**2), bright = .3*r + .6*g + .1*b, much = bright**4*part;
      day += bright*part; share += part; [Math.sin(down)*Math.cos(a), Math.sin(down)*Math.sin(a), Math.cos(down)].forEach((v, k) => { sum[k] += v*much; });
    }
    const flat = Math.hypot(sum[0], sum[1]) || 1, tilt = Math.min(1.15, Math.max(.45, Math.atan2(flat, sum[2])));   // never from so low that a shadow has no end
    return street.sky = { day: Math.max(.01, day/share), sun: [sum[0]/flat*Math.sin(tilt), sum[1]/flat*Math.sin(tilt), Math.cos(tilt)] };
  }
  /** Draws those who were put, with their shade. `warm` is how hard the light comes from one side, `bright` how much there is of it all, `haze` what the air takes a metre, for which it needs the `picture` without them, with its smaller sizes. They are `bent` for a picture of the video, seen through its lens. */
  draw(camera, street, where, picture, { warm = 0, bright = 1, haze = 0, heading = [1, 0], bent = false } = {}) {
    const { scene, list } = this, gl = scene.gl, all = list.filter(p => p.parts.every(q => q.thing.mesh)); if (!all.length) return; const { day, sun } = this.light(street), bend = scene.bend ?? scene.nothing, through = { ...scene.film, bent: ['1i', +bent] };
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    for (const { feet, hides } of all) for (const { at, long, high, wide = .55 } of feet) { scene.use('FOOT', camera, { where, bend }, { ...through, ...hides, at: ['3fv', [at[0], at[1], at[2] + .01]], sole: ['2fv', long], wide: ['1f', wide], much: ['1f', .62*Math.max(.25, 1 - high/.16)] }); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
    gl.depthMask(true); gl.disable(gl.BLEND);
    const draw = ({ parts, hides, missing }, shade) => {
      for (const { thing, pose } of parts) {
        gl.bindVertexArray(thing.mesh.array); scene.use('PERSON', camera, { clothes: thing.clothes, around: street.around, picture, where, bend }, { ...through, 'pose[0]': ['4fv', pose], ...hides, shade: ['1i', +shade], sun: ['3fv', sun], much: ['1f', .55*Math.min(1, warm)], missing: ['1f', missing], bright: ['1f', bright], warm: ['1f', warm], haze: ['1f', haze*(1 - .6*missing)], day: ['1f', day], heading: ['2fv', heading] });
        gl.drawElements(gl.TRIANGLES, thing.mesh.count, gl.UNSIGNED_SHORT, 0);
      }
    };
    if (warm > .12) for (const p of all) draw(p, true);
    gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE); for (const p of all) draw(p, false); gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE); gl.bindVertexArray(null);
  }
}
