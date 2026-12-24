// Draws a street made of 3D Gaussians, soft ellipsoids that a worker keeps in order from the furthest to the closest.
// They carry shape and light. The fine detail comes from the video itself: key frames are projected onto that shape.

const WIDTH = 2048, CHUNK = 64, KEYS = 18;   // of the textures, how many Gaussians share a box, and the key frames

const GAUSSIAN = [`#version 300 es
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler2D;
layout(location=0) in uint index;
uniform usampler2D words; uniform sampler2D chunks, things;   // things: five texels each, its pose and its look
uniform mat3 turn; uniform vec3 eye, middle; uniform vec2 screen; uniform float focal, radius, near; uniform bool inside, bare; uniform vec2 way[16]; uniform int look;
out vec4 colour; out vec2 at; out float closeness; flat out vec2 mover;

vec3 open(uint v) { return vec3(v >> 21, (v >> 11) & 1023u, v & 2047u) / vec3(2047, 1023, 2047); }
vec3 far(float d) {   // from close by, light, to far away, dark
  float t = clamp(log(d/3.)/3.2, 0., 1.);
  return t < .4 ? mix(vec3(1, .95, .72), vec3(.98, .52, .38), t/.4) : t < .7 ? mix(vec3(.98, .52, .38), vec3(.5, .16, .5), (t - .4)/.3) : mix(vec3(.5, .16, .5), vec3(.06, .04, .2), (t - .7)/.3);
}
vec4 box(int i) { return texelFetch(chunks, ivec2(i & 2047, i >> 11), 0); }

void main() {
  gl_Position = vec4(0, 0, 2, 1);
  uvec4 v = texelFetch(words, ivec2(index & 2047u, index >> 11), 0);
  int chunk = int(index >> 6) * 4; vec4 low = box(chunk); int thing = int(low.w);
  vec4 a = texelFetch(things, ivec2(0, thing), 0), b = texelFetch(things, ivec2(1, thing), 0), c = texelFetch(things, ivec2(2, thing), 0);
  vec4 tint = texelFetch(things, ivec2(3, thing), 0), shown = texelFetch(things, ivec2(4, thing), 0);
  vec4 own = vec4(mix(low.xyz, box(chunk + 1).xyz, open(v.x)), 1);
  vec3 place = vec3(dot(a, own), dot(b, own), dot(c, own)), seen = turn * (place - eye);
  if (seen.z < .2) return;
  float away = distance(place, middle), front = 0.;
  if (radius >= 0.) { if (inside ? away > radius : away < radius) return; front = 1. - smoothstep(0., 1.2 + .03*radius, abs(away - radius)); }

  vec3 size = exp(mix(box(chunk + 2).xyz, box(chunk + 3).xyz, open(v.z)));
  float clear = near <= 0. || size.z < .005 ? 1. : smoothstep(.5*near, near, seen.z);   // only the ground may be close to the camera
  if (bare && shown.y > .5) {   // from above, only the road and who is on it
    float off = 1e9; for (int i = 0; i < 15; i++) { vec2 b = way[i + 1] - way[i], p = place.xy - way[i]; off = min(off, length(p - b*clamp(dot(p, b)/max(dot(b, b), 1e-6), 0., 1.))); }
    clear = size.z < .005 ? 1. - smoothstep(7., 11.5, off) : 0.;
  }
  if (clear == 0.) return;
  vec3 rest = (vec3((v.y >> 20) & 1023u, (v.y >> 10) & 1023u, v.y & 1023u)/1023. - .5) * sqrt(2.); uint largest = v.y >> 30;
  float big = sqrt(max(0., 1. - dot(rest, rest)));
  vec4 q = largest == 0u ? vec4(big, rest) : largest == 1u ? vec4(rest.x, big, rest.yz) : largest == 2u ? vec4(rest.xy, big, rest.z) : vec4(rest, big);
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 axes = mat3(1.-2.*(y*y+z*z), 2.*(x*y+w*z), 2.*(x*z-w*y), 2.*(x*y-w*z), 1.-2.*(x*x+z*z), 2.*(y*z+w*x), 2.*(x*z+w*y), 2.*(y*z-w*x), 1.-2.*(x*x+y*y));
  mat3 ellipsoid = turn * transpose(mat3(a.xyz, b.xyz, c.xyz)) * axes;
  vec3 xs = (vec3(ellipsoid[0].x, ellipsoid[1].x, ellipsoid[2].x) - seen.x/seen.z*vec3(ellipsoid[0].z, ellipsoid[1].z, ellipsoid[2].z)) * size * focal/seen.z;
  vec3 ys = (vec3(ellipsoid[0].y, ellipsoid[1].y, ellipsoid[2].y) - seen.y/seen.z*vec3(ellipsoid[0].z, ellipsoid[1].z, ellipsoid[2].z)) * size * focal/seen.z;
  float blur = max(.3, .3*focal*focal/4.6e5), xx = dot(xs, xs) + blur, xy = dot(xs, ys), yy = dot(ys, ys) + blur;
  // One over the distance changes evenly across the picture on anything flat, so this is exact for the ground.
  vec3 zs = vec3(ellipsoid[0].z, ellipsoid[1].z, ellipsoid[2].z)*size/(-seen.z*seen.z);
  vec2 slope = vec2(yy*dot(zs, xs) - xy*dot(zs, ys), xx*dot(zs, ys) - xy*dot(zs, xs))/max(xx*yy - xy*xy, 1e-9);
  float mean = (xx + yy)/2., off = length(vec2((xx - yy)/2., xy)), wide = 3.*sqrt(mean + off), narrow = 3.*sqrt(max(mean - off, .05));
  vec2 along = off < 1e-5 ? vec2(1, 0) : normalize(abs(xy) > 1e-5 ? vec2(xy, mean + off - xx) : xx > yy ? vec2(1, 0) : vec2(0, 1));
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2. - 1.; at = corner*3.;
  vec2 off_centre = corner.x*min(wide, 900.)*along + corner.y*min(narrow, 900.)*vec2(-along.y, along.x), pixel = focal*seen.xy/seen.z + off_centre;
  closeness = 1./seen.z + dot(slope, off_centre); mover = shown.yz;
  vec4 paint = vec4((uvec4(v.w) >> uvec4(0, 8, 16, 24)) & 255u)/255.;
  if (look == 1) paint.rgb = far(seen.z); else if (look == 2) paint.rgb = vec3(dot(paint.rgb, vec3(.3, .6, .1))*.62 + .05);
  colour = vec4(mix(mix(paint.rgb, tint.rgb, tint.a), vec3(1), .75*front), paint.a*shown.x*clear);
  gl_Position = vec4(pixel/screen*2., 0, 1);
}`, `#version 300 es
precision highp float; in vec4 colour; in vec2 at; in float closeness; flat in vec2 mover;
layout(location=0) out vec4 o; layout(location=1) out vec4 where;   // where: closeness, the share that stands still, which mover
void main() { float far = dot(at, at); if (far > 9.) discard; float a = colour.a*exp(-.5*far); o = vec4(colour.rgb*a, a); where = vec4(clamp(closeness, 0., 5.), mover, 1)*a; }`];

// What is far away, on a map of all directions.
const AROUND = [`#version 300 es
precision highp float; out vec2 at;
void main() { at = vec2(gl_VertexID & 1, gl_VertexID >> 1)*4. - 1.; gl_Position = vec4(at, 1, 1); }`, `#version 300 es
precision highp float; in vec2 at; layout(location=0) out vec4 o; layout(location=1) out vec4 where;
uniform sampler2D around, next; uniform mat3 turn; uniform vec2 screen; uniform float focal, show; uniform int look; uniform bool bare;
void main() {
  vec3 ray = normalize(vec3(at*screen/2./focal, 1) * turn); vec2 on = vec2(atan(ray.y, ray.x)/6.2831853, acos(ray.z)/3.1415927);
  vec3 sky = mix(textureLod(around, on, 0.).rgb, textureLod(next, on, 0.).rgb, show); where = vec4(0);
  if (bare) sky = vec3(.055, .063, .075); else if (look == 1) sky = vec3(.06, .04, .2); else if (look == 2) sky = vec3(dot(sky, vec3(.3, .6, .1))*.62 + .05);
  o = vec4(sky, 1);
}`];

// Puts the detail of the video on top. A point of the street is looked up in every key frame that saw it: the best is the
// one that saw it from the same side, from close by and well away from the bonnet. A frame in which something else stood
// in front of the point does not count, unless it was filmed from so close to here that the picture would hardly shift.
const DETAIL = [AROUND[0], `#version 300 es
precision highp float; precision highp sampler2DArray; in vec2 at; out vec4 o;
uniform sampler2D picture, where, now, then, bend; uniform sampler2DArray detail, far;
uniform mat3 turn; uniform vec3 eye; uniform vec2 screen, centre, cropped, size; uniform vec3 skew; uniform float focal, scale, most, grain, skies; uniform bool plain;
vec4 row(int thing, int i) { return texelFetch(now, ivec2(i, thing), 0); }
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy); o = vec4(.5, .5, .5, 1); if (plain || texelFetch(picture, here, 0).a == 0.) return;
  vec4 place = texelFetch(where, here, 0); bool open = place.w < .5; int thing = 0;   // nothing but the sky
  if (!open) { place /= place.w; if (place.y < .5) { float which = place.z/(1. - place.y); thing = int(which + .5); if (thing == 0 || abs(which - float(thing)) > .15) { o.a = 0.; return; } } }
  vec3 street = eye + vec3(at*screen/2./focal, 1)*turn/(open ? 1./3000. : max(place.x, 1./3000.));
  vec4 a = row(thing, 0), b = row(thing, 1), c = row(thing, 2); mat3 back = mat3(a.xyz, b.xyz, c.xyz); vec3 origin = vec3(a.w, b.w, c.w);
  vec4 own = vec4(back*(street - origin), 1); vec3 look = own.xyz - back*(eye - origin); float away = length(look); look /= away;   // as the thing itself sees it
  float worth = open ? skies : 1., best[4] = float[4](9., 9., 9., 9.), fits[4] = float[4](0., 0., 0., 0.); vec4 found[4];
  for (int k = 0; k < ${KEYS}; k++) {
    vec4 x = texelFetch(then, ivec2(k*3, thing), 0), y = texelFetch(then, ivec2(k*3 + 1, thing), 0), z = texelFetch(then, ivec2(k*3 + 2, thing), 0); if (z.xyz == vec3(0)) continue;
    vec3 seen = vec3(dot(x, own), dot(y, own), dot(z, own)); float side = length(seen.xy), angle = atan(side, seen.z); if (angle >= most) continue;
    float d = length(seen), step = angle/most*512.; int i = int(step);
    vec2 r = seen.xy/max(side, 1e-6)*mix(texelFetch(bend, ivec2(i, 0), 0).r, texelFetch(bend, ivec2(min(i + 1, 512), 0), 0).r, step - float(i));
    vec2 on = (centre + vec2(skew.x*r.x + skew.y*r.y, skew.z*r.x + r.y))*scale - cropped, edge = min(on, size - on); float inner = min(edge.x, edge.y); if (inner <= 0.) continue;
    float trust = textureLod(far, vec3(on/size, ${KEYS}), 0.).r; if (trust < .02) continue;
    float there = textureLod(far, vec3(on/size, k), 0.).r*255.; if (there < .5 && open) continue;   // the edge of something
    there = there < .5 || there > 254.5 ? 0. : exp((1. - there)/254.*5.9914645);
    vec3 toward = mat3(x.xyz, y.xyz, z.xyz)*seen; float turned = acos(clamp(dot(look, toward)/d, -1., 1.));
    float off = abs(1./d - there), fit = max(1. - smoothstep(.04, .11, off/(max(1./d, there) + 1./150.)), 1. - smoothstep(1.5, 5., off*d*sin(turned)*grain))*smoothstep(0., 40., inner)*smoothstep(.25, .8, trust)*(1. - smoothstep(.9, 1.5, log(d/away))); if (fit < .01) continue;
    float coarse = log(d*focal/(away*grain)), worse = turned + .2*max(0., coarse) + .012*distance(toward, look*away) + .3*(1. - trust); vec4 it = vec4(on/size, k, max(0., -coarse/.6931));
    for (int n = 0; n < 4; n++) if (worse < best[n]) { float w = best[n], f = fits[n]; vec4 t = found[n]; best[n] = worse; fits[n] = fit; found[n] = it; worse = w; fit = f; it = t; }
  }
  vec3 sum = vec3(0); float all = 0., sure = 0.;
  for (int n = 0; n < 3; n++) {
    if (fits[n] == 0.) break; float w = fits[n]*exp((best[0] - best[n])/.015)*(1. - exp((best[n] - best[3])/.015));
    sum += w*(textureLod(detail, found[n].xyz, found[n].w).rgb - .5)*2.; all += w; sure = max(sure, fits[n]*(1. - smoothstep(.45, .9, best[n])));
  }
  o = all > 0. ? vec4(.5 + .5*sum/all*worth, sure) : vec4(.5, .5, .5, 0);
}`];

// Puts the detail on the picture. Where only single pixels found some it would look like noise, so there and in thin gaps
// the mean of what is around has to do, and where there is hardly any it is left out.
const MIX = [AROUND[0], `#version 300 es
precision highp float; out vec4 o; uniform sampler2D picture, found;
vec4 around(ivec2 here, int step) {
  ivec2 last = textureSize(found, 0) - 1; vec4 sum = vec4(0);
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) { vec4 t = texelFetch(found, clamp(here + step*ivec2(x, y), ivec2(0), last), 0); sum += vec4(t.rgb*t.a, t.a); }
  return vec4(sum.rgb/max(sum.a, 1e-3), sum.a/25.);
}
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy); o = texelFetch(picture, here, 0); vec4 own = texelFetch(found, here, 0), near = around(here, 1), wide = around(here, 3);
  vec3 smoothed = mix(wide.rgb, near.rgb, near.a), c = mix(smoothed, own.rgb, own.a*smoothstep(.5, .9, near.a));
  o.rgb = clamp(o.rgb + (c - .5)*2.*o.a*smoothstep(.4, .8, wide.a), 0., 1.);
}`];

// Lines a few pixels wide: each is a quad between two ends.
const LINE = [`#version 300 es
precision highp float; layout(location=0) in vec3 a; layout(location=1) in vec3 b; layout(location=2) in vec4 tint; layout(location=3) in float wide;
uniform mat3 turn; uniform vec3 eye; uniform vec2 screen; uniform float focal; out vec4 colour;
void main() {
  vec3 p = turn*(a - eye), q = turn*(b - eye); colour = tint; gl_Position = vec4(0, 0, 2, 1);
  if (p.z < .2 && q.z < .2) return;
  if (p.z < .2) p = mix(p, q, (.2 - p.z)/(q.z - p.z)); else if (q.z < .2) q = mix(q, p, (.2 - q.z)/(p.z - q.z));
  vec2 from = p.xy/p.z*focal, to = q.xy/q.z*focal, along = normalize(to - from + 1e-6), side = vec2(-along.y, along.x)*wide/2.;
  gl_Position = vec4(((gl_VertexID < 2 ? from : to) + (gl_VertexID % 2 == 0 ? side : -side))/screen*2., 0, 1);
}`, `#version 300 es
precision highp float; in vec4 colour; out vec4 o; void main() { o = vec4(colour.rgb*colour.a, colour.a); }`];

// Plain triangles, each corner with its own colour.
const FACE = [`#version 300 es
precision highp float; layout(location=0) in vec3 place; layout(location=1) in vec4 tint; uniform mat3 turn; uniform vec3 eye; uniform vec2 screen; uniform float focal; out vec4 colour;
void main() { vec3 p = turn*(place - eye); colour = tint; gl_Position = vec4(p.xy*focal/screen*2., 0, p.z); }`, `#version 300 es
precision highp float; in vec4 colour; out vec4 o; void main() { o = vec4(colour.rgb*colour.a, colour.a); }`];

// The car that filmed. Its paint and its windows mirror the street around it, and the whole sky lights it.
const CAR = [`#version 300 es
precision highp float; layout(location=0) in vec3 corner; layout(location=1) in vec3 way; layout(location=2) in uint kind;
uniform mat3 turn; uniform vec3 eye, base; uniform vec2 screen, heading; uniform float focal; out vec3 place, facing; flat out uint material; out float high;
vec3 swing(vec3 v) { return vec3(heading.x*v.x - heading.y*v.y, heading.y*v.x + heading.x*v.y, v.z); }
void main() {
  place = base + swing(corner*3.2767); facing = swing(way); material = kind; high = corner.z*3.2767;
  vec3 p = turn*(place - eye); gl_Position = vec4(p.xy*focal/screen*2., 1.004*p.z - .4008, p.z);
}`, `#version 300 es
precision highp float; in vec3 place, facing; flat in uint material; in float high; uniform vec3 eye; uniform vec2 heading; uniform sampler2D around; out vec4 o;
const vec4 PAINT[9] = vec4[9](vec4(.03, .036, .045, .1), vec4(.012, .013, .015, .07), vec4(.008, .01, .013, .09), vec4(.2, .21, .23, .45), vec4(.012, .012, .013, .01), vec4(.01, .01, .011, .02), vec4(.5, .01, .008, .06), vec4(.8, .8, .78, .1), vec4(.4, .12, .01, .05));
// The street as its paint mirrors it. What lies behind the car was never filmed, so what is ahead stands in for it.
vec3 seen(vec3 d, float blur) {
  vec2 side = vec2(-heading.y, heading.x); d.xy = heading*abs(dot(d.xy, heading)) + side*dot(d.xy, side); float up = max(d.z, .03);
  vec3 c = textureLod(around, vec2(atan(d.y, d.x)/6.2831853, acos(clamp(up, -1., 1.))/3.1415927), blur).rgb; return c*c;
}
vec3 mirrored(vec3 d, float rough) {
  vec3 sky = seen(d, 1.5 + 5.*rough)*mix(.3, 1.25, smoothstep(.04, .45 + rough, d.z)), road = seen(vec3(0, 0, 1), 8.)*.13;
  return mix(road, sky, smoothstep(-.012 - .4*rough, .012 + .4*rough, d.z));
}
void main() {
  vec4 m = PAINT[material]; vec3 n = normalize(facing), v = normalize(place - eye); if (dot(n, v) > 0.) n = -n; vec3 r = reflect(v, n);
  bool dull = material == 4u || material == 5u; float rough = dull ? .8 : material == 3u ? .35 : 0.;
  float open = mix(.3, 1., smoothstep(0., .7, high))*(.6 + .4*n.z), shine = m.a + (1. - m.a)*pow(1. - max(dot(-v, n), 0.), 5.)*(dull ? .1 : .9);
  vec3 light = seen(vec3(0, 0, 1), 8.); light = mix(light, vec3(dot(light, vec3(.3, .6, .1))), .6)*(1.1 + .7*n.z);
  vec3 c = m.rgb*light*open + mirrored(r, rough)*shine*mix(.35, 1., smoothstep(.05, .6, high));
  if (material == 6u) c += vec3(1., .03, .02); else if (material == 7u) c += vec3(.9, .88, .8);
  o = vec4(sqrt(c/(1. + .25*c)), 1);
}`];

// A picture on top of what is there.
const OVER = [AROUND[0], `#version 300 es
precision highp float; out vec4 o; uniform sampler2D picture; void main() { o = texelFetch(picture, ivec2(gl_FragCoord.xy), 0); }`];

// What the LiDAR measured of someone who is missing in the video.
const DOT = [`#version 300 es
precision highp float; layout(location=0) in vec3 place; uniform mat3 turn; uniform vec3 eye; uniform vec2 screen; uniform float focal; out float thick;
void main() {
  vec3 p = turn*(place - eye); gl_Position = vec4(0, 0, 2, 1); gl_PointSize = 1.;
  if (p.z > .2) { gl_Position = vec4(p.xy/p.z*focal/screen*2., 0, 1); gl_PointSize = clamp(.05*focal/p.z, 1.6, 26.); }
  thick = clamp(gl_PointSize/7., .16, .8);
}`, `#version 300 es
precision highp float; in float thick; uniform vec3 tint; out vec4 o;
void main() { float far = length(gl_PointCoord - .5)*2.; if (far > 1.) discard; float a = thick*(1. - far*far); o = vec4(tint*a, a); }`];

/** A packed street: its Gaussians four words each, the box of every 64 of them, and what they belong to. */
export async function load(url, tell = () => {}) {
  const reply = await fetch(url); if (!reply.ok) throw new Error(`${url}: ${reply.status}`);
  const total = +reply.headers.get('content-length') || 1e7; let seen = 0;
  const watched = reply.body.pipeThrough(new TransformStream({ transform(part, out) { seen += part.length; tell(Math.min(1, seen/total)); out.enqueue(part); } }));
  const bytes = await new Response(watched.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const [magic, count, text] = new Uint32Array(bytes, 0, 3); if (magic !== 0x54534757) throw new Error(`${url} is not a street`);
  const about = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 12, text))), at = 12 + text, boxes = count/CHUNK;
  const chunks = new Float32Array(bytes, at, boxes*16), packed = new Uint32Array(bytes, at + boxes*64, count*4), words = new Uint32Array(count*4);
  for (let k = 0; k < 4; k++) for (let i = 0; i < count; i++) words[i*4 + k] = packed[k*count + i];
  return { ...about, words, chunks };
}

export class Scene {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser has no WebGL 2');
    this.canvas = canvas; this.streets = new Map(); this.waiting = false; this.way = new Float32Array(32);
    this.programs = Object.fromEntries(Object.entries({ GAUSSIAN, AROUND, DETAIL, MIX, LINE, FACE, CAR, OVER, DOT }).map(([name, source]) => [name, this.program(source)]));
    this.precise = gl.getExtension('EXT_color_buffer_float') ?? gl.getExtension('EXT_color_buffer_half_float');
    this.lineBuffer = gl.createBuffer(); this.lineArray = gl.createVertexArray(); this.lineCount = 0;
    gl.bindVertexArray(this.lineArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
    [[3, 0], [3, 12], [4, 24], [1, 40]].forEach(([n, at], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 44, at); gl.vertexAttribDivisor(i, 1); });
    this.dotBuffer = gl.createBuffer(); this.dotArray = gl.createVertexArray(); this.dotCount = 0;
    gl.bindVertexArray(this.dotArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.dotBuffer); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.faceBuffer = gl.createBuffer(); this.faceArray = gl.createVertexArray(); this.faceCount = 0;
    gl.bindVertexArray(this.faceArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.faceBuffer); [[3, 0], [4, 12]].forEach(([n, at], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 28, at); });
    gl.bindVertexArray(null);
    this.worker = new Worker(new URL('sort.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }) => {
      this.waiting = false;
      data.names.forEach((name, i) => {
        const street = this.streets.get(name); if (!street) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, street.order); gl.bufferData(gl.ARRAY_BUFFER, data.orders[i], gl.DYNAMIC_DRAW); street.drawn = data.orders[i].length;
      });
      this.onorder?.();
    };
  }

  program([vertex, fragment]) {
    const gl = this.gl, program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind); gl.shaderSource(shader, text); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program); if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    const at = {};
    for (let i = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i--;) { const { name } = gl.getActiveUniform(program, i); at[name] = gl.getUniformLocation(program, name); }
    return { program, at };
  }

  texture(inside, width, height, format, type, data) {
    const gl = this.gl, texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, inside, width, height, 0, format, type, data);
    for (const [name, value] of [['MIN_FILTER', gl.NEAREST], ['MAG_FILTER', gl.NEAREST], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + name], value);
    return texture;
  }

  /** How the car filmed the street: its lens, and for every key frame the way from each thing, row by row, to the camera. */
  filmed({ centre, skew, scale, cropped, most, radius }, size, then) {
    const gl = this.gl, rows = then.length/KEYS/12, steps = radius.length - 1;
    this.film = { centre: ['2fv', centre], skew: ['3fv', skew], scale: ['1f', scale], cropped: ['2fv', cropped], most: ['1f', most], size: ['2fv', size], grain: ['1f', (radius[steps >> 3] - radius[0])/(most/8)*scale] };
    this.bend = this.texture(gl.R32F, steps + 1, 1, gl.RED, gl.FLOAT, new Float32Array(radius));
    this.then = this.texture(gl.RGBA32F, KEYS*3, rows, gl.RGBA, gl.FLOAT, then); this.now = this.texture(gl.RGBA32F, 3, rows, gl.RGBA, gl.FLOAT, new Float32Array(rows*12)); this.rows = rows;
  }
  /** Where everything in those rows is now. */
  moved(poses) { const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, this.now); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 3, this.rows, gl.RGBA, gl.FLOAT, poses); }

  /** Pictures that lie one below the other in a file, as the layers of a texture. */
  stack(image, sharp, count) {
    const gl = this.gl, texture = gl.createTexture(), high = image.height/count; gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, sharp ? 5 : 1, gl.RGBA8, image.width, high, count); gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, image.width, high, count, gl.RGBA, gl.UNSIGNED_BYTE, image);
    if (sharp) gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    for (const [name, value] of [['MIN_FILTER', sharp ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST], ['MAG_FILTER', sharp ? gl.LINEAR : gl.NEAREST], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl['TEXTURE_' + name], value);
    return { array: texture };
  }

  /** Takes a street under a name: its Gaussians, the map of what is far away, and for the key frames their detail and their distances, with how far their picture is to be trusted as a last layer. */
  add(name, pack, image, detail, far) {
    const gl = this.gl, street = { drawn: 0, order: gl.createBuffer(), array: gl.createVertexArray() }; this.remove(name);
    street.around = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, street.around); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    for (const [key, value] of [['MIN_FILTER', gl.LINEAR_MIPMAP_LINEAR], ['MAG_FILTER', gl.LINEAR], ['WRAP_S', gl.REPEAT], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + key], value);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindVertexArray(street.array); gl.bindBuffer(gl.ARRAY_BUFFER, street.order);
    gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(0, 1); gl.bindVertexArray(null);
    if (detail && this.precise) { street.detail = this.stack(detail, true, KEYS); street.far = this.stack(far, false, KEYS + 1); }
    this.streets.set(name, street); this.fill(name, pack);
  }
  fill(name, { things, words, chunks }) {
    const gl = this.gl, street = this.streets.get(name), whole = (array, rows, Kind) => { const all = new Kind(WIDTH*rows*4); all.set(array); return all; };
    for (const key of ['words', 'chunks', 'table']) gl.deleteTexture(street[key] ?? null);
    const rows = Math.ceil(words.length/4/WIDTH), boxes = Math.ceil(chunks.length/4/WIDTH);
    Object.assign(street, { pack: { things, words, chunks }, things, poses: null, looks: new Float32Array(things.length*20) });
    street.words = this.texture(gl.RGBA32UI, WIDTH, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, whole(words, rows, Uint32Array));
    street.chunks = this.texture(gl.RGBA32F, WIDTH, boxes, gl.RGBA, gl.FLOAT, whole(chunks, boxes, Float32Array));
    street.table = this.texture(gl.RGBA32F, 5, things.length, gl.RGBA, gl.FLOAT, street.looks); this.worker.postMessage({ name, words, chunks });
  }
  remove(name) {
    const gl = this.gl, street = this.streets.get(name); if (!street) return;
    for (const key of ['words', 'chunks', 'table', 'around', 'detail', 'far']) gl.deleteTexture(street[key]?.array ?? street[key] ?? null);
    gl.deleteBuffer(street.order); gl.deleteVertexArray(street.array); this.streets.delete(name);
  }

  /** Where every thing of a street is and how it looks: `at(thing)` gives { pose, tint, show, row }, or nothing if it is away. The row is that in `filmed`, 0 for what stands still. */
  arrange(name, at) {
    const gl = this.gl, street = this.streets.get(name); if (!street) return;
    street.poses = new Float32Array(street.things.length*12);
    street.things.forEach((thing, i) => {
      const { pose = null, tint = [0, 0, 0, 0], show = 1, row = 0 } = at(thing) ?? {};
      if (pose) { street.poses.set(pose, i*12); street.looks.set(pose, i*20); } else street.poses[i*12] = NaN;
      street.looks.set(tint, i*20 + 12); street.looks.set([pose ? show : 0, row ? 0 : 1, Math.max(row, 0)], i*20 + 16);
    });
    gl.bindTexture(gl.TEXTURE_2D, street.table); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 5, street.things.length, gl.RGBA, gl.FLOAT, street.looks);
  }

  /** Lines as [from, to, colour with alpha, pixels wide]. */
  lines(list) {
    const gl = this.gl; this.lineCount = list.length; gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list.flatMap(([a, b, tint, wide]) => [...a, ...b, ...tint, wide])), gl.DYNAMIC_DRAW);
  }
  /** The shape of the car: from rebuild/car.py, whose places are tenths of a millimetre. */
  async wheels(url) {
    const reply = await fetch(url); if (!reply.ok) throw new Error(`${url}: ${reply.status}`);
    const bytes = await new Response(reply.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(), gl = this.gl;
    const [corners, count] = new Uint32Array(bytes, 0, 2), small = corners < 65536, array = gl.createVertexArray(); gl.bindVertexArray(array);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bytes, 8, corners*14), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.SHORT, true, 14, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.SHORT, true, 14, 6); gl.enableVertexAttribArray(2); gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_SHORT, 14, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint8Array(bytes, 8 + corners*14), gl.STATIC_DRAW); gl.bindVertexArray(null);
    this.car = { array, count, kind: small ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT };
  }
  /** A board with smooth edges for the car: several samples a pixel, and the picture they are joined in. */
  smooth() {
    const gl = this.gl, { width, height } = this.canvas, old = this.fine; if (old?.width === width && old.height === height) return old;
    if (old) { old.stores.forEach(s => gl.deleteRenderbuffer(s)); gl.deleteTexture(old.picture); gl.deleteFramebuffer(old.many); gl.deleteFramebuffer(old.one); }
    const many = gl.createFramebuffer(), one = gl.createFramebuffer(), picture = this.texture(gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, null), samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    gl.bindFramebuffer(gl.FRAMEBUFFER, many);
    const stores = [[gl.RGBA8, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]].map(([kind, at]) => { const s = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, s); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, kind, width, height); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, s); return s; });
    gl.bindFramebuffer(gl.FRAMEBUFFER, one); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, picture, 0);
    return this.fine = { width, height, many, one, picture, stores };
  }

  /** Triangles in the order in which they cover each other, seven numbers a corner: place, colour, alpha. */
  faces(list) { const gl = this.gl; this.faceCount = list.length/7; gl.bindBuffer(gl.ARRAY_BUFFER, this.faceBuffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.DYNAMIC_DRAW); }
  dots(places) { const gl = this.gl; this.dotCount = places.length/3; gl.bindBuffer(gl.ARRAY_BUFFER, this.dotBuffer); gl.bufferData(gl.ARRAY_BUFFER, places, gl.DYNAMIC_DRAW); }

  use(name, camera, textures = {}, more = {}) {
    const gl = this.gl, { program, at } = this.programs[name]; gl.useProgram(program);
    Object.entries(textures).forEach(([key, texture], unit) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(texture.array ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D, texture.array ?? texture); gl.uniform1i(at[key], unit); });
    const { side, up, ahead, eye, focal } = camera, set = (key, kind, value) => at[key] && gl['uniform' + kind](at[key], value);
    if (at.turn) gl.uniformMatrix3fv(at.turn, false, [0, 1, 2].flatMap(k => [side[k], up[k], ahead[k]]));
    set('eye', '3fv', eye); set('screen', '2fv', [this.canvas.width, this.canvas.height]); set('focal', '1f', focal);
    for (const [key, [kind, value]] of Object.entries(more)) set(key, kind, value);
  }

  /** Asks for a new order, unless the last one is still being made. */
  order(names, camera) {
    if (this.waiting) return false;
    names = names.filter(name => this.streets.get(name)?.poses); if (!names.length) return false;
    this.waiting = true; const { width, height } = this.canvas, { side, up, ahead, eye, focal } = camera;
    this.worker.postMessage({ names, poses: Object.fromEntries(names.map(name => [name, this.streets.get(name).poses])), side, up, ahead, eye, wide: width/2/focal, tall: height/2/focal });
    return true;
  }

  /** Where the Gaussians are drawn before the detail goes on top: their colours, and what is where. */
  board() {
    const gl = this.gl, { width, height } = this.canvas, old = this.drawn; if (old?.width === width && old.height === height) return old;
    if (old) { [old.picture, old.where, old.found].forEach(t => gl.deleteTexture(t)); [old.frame, old.second].forEach(f => gl.deleteFramebuffer(f)); }
    const picture = this.texture(gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, null), where = this.texture(gl.RGBA16F, width, height, gl.RGBA, gl.HALF_FLOAT, null), frame = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame); [picture, where].forEach((texture, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, texture, 0)); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    const found = this.texture(gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, null), second = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, second); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, found, 0);
    return this.drawn = { width, height, picture, where, frame, found, second };
  }

  /** Draws one street, or while a wave runs from `middle` the old one outside of `radius` and the new one inside. */
  draw(camera, now, wave = null, look = 'picture') {
    const gl = this.gl; gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.bindVertexArray(null);
    const kind = ['1i', ['picture', 'depth', 'objects'].indexOf(look)], parts = (wave ? [[wave.from, false], [now, true]] : [[now, true]]).filter(([name]) => this.streets.has(name)), show = wave ? Math.min(1, wave.done*1.4) : 0;
    parts.forEach(([name, inside], i) => {
      const street = this.streets.get(name), board = street.detail && this.film ? this.board() : null;
      gl.bindFramebuffer(gl.FRAMEBUFFER, board?.frame ?? null); if (board) { gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]); }
      if (!i) { gl.bindVertexArray(null); this.use('AROUND', camera, { around: street.around, next: this.streets.get(now).around }, { look: kind, show: ['1f', show], bare: ['1i', +!!this.bare] }); gl.drawArrays(gl.TRIANGLES, 0, 3); }
      if (street.drawn) {
        gl.bindVertexArray(street.array);
        this.use('GAUSSIAN', camera, { words: street.words, chunks: street.chunks, things: street.table }, { look: kind, near: ['1f', camera.near ?? 0], radius: ['1f', wave ? wave.radius : -1], middle: ['3fv', wave?.middle ?? camera.eye], inside: ['1i', +inside], 'way[0]': ['2fv', this.way], bare: ['1i', +!!this.bare] });
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, street.drawn);
      }
      if (!board) return;
      gl.bindFramebuffer(gl.FRAMEBUFFER, board.second); gl.bindVertexArray(null); gl.disable(gl.BLEND);
      this.use('DETAIL', camera, { picture: board.picture, where: board.where, now: this.now, then: this.then, bend: this.bend, detail: street.detail, far: street.far }, { ...this.film, skies: ['1f', 1 - show], plain: ['1i', +(look !== 'picture' || !!this.plain)] }); gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.enable(gl.BLEND); this.use('MIX', camera, { picture: board.picture, found: board.found }); gl.drawArrays(gl.TRIANGLES, 0, 3);
    });
    if (this.lineCount) { gl.bindVertexArray(this.lineArray); this.use('LINE', camera); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.lineCount); }
    if (this.dotCount) { gl.bindVertexArray(this.dotArray); this.use('DOT', camera, {}, { tint: ['3fv', [1, .2, .15]] }); gl.drawArrays(gl.POINTS, 0, this.dotCount); }
    if (this.faceCount) { gl.bindVertexArray(this.faceArray); this.use('FACE', camera); gl.drawArrays(gl.TRIANGLES, 0, this.faceCount); }
    if (this.car && this.parked && this.streets.has(now)) {
      const { width, height } = this.canvas, fine = this.smooth(); gl.bindFramebuffer(gl.FRAMEBUFFER, fine.many); gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 1, 0);
      gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.bindVertexArray(this.car.array);
      this.use('CAR', camera, { around: this.streets.get(now).around }, { base: ['3fv', this.parked.at], heading: ['2fv', this.parked.heading] }); gl.drawElements(gl.TRIANGLES, this.car.count, this.car.kind, 0);
      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.bindVertexArray(null);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fine.many); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fine.one); gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); this.use('OVER', camera, { picture: fine.picture }); gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindVertexArray(null);
  }
}
