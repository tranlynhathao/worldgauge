// Draws a street made of 3D Gaussians, soft ellipsoids that a worker keeps in order from the furthest to the closest.
// They carry shape and light. The fine detail comes from the video itself: key frames are projected onto that shape.

export const FAR = `vec3 far(float d) {   // from close by, light, to far away, dark
  float t = clamp(log(max(d, 1e-3)/3.)/3.2, 0., 1.);
  return t < .4 ? mix(vec3(1, .95, .72), vec3(.98, .52, .38), t/.4) : t < .7 ? mix(vec3(.98, .52, .38), vec3(.5, .16, .5), (t - .4)/.3) : mix(vec3(.5, .16, .5), vec3(.06, .04, .2), (t - .7)/.3);
}`;
const WIDTH = 2048, CHUNK = 64, KEYS = 18;   // of the textures, how many Gaussians share a box, and the key frames

const GAUSSIAN = [`#version 300 es
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler2D;
layout(location=0) in uint index;
uniform usampler2D words; uniform sampler2D chunks, things;   // things: four texels each, its pose and how it is shown
uniform mat3 turn; uniform vec3 eye, middle; uniform vec2 screen, jitter; uniform float focal, radius, near; uniform bool inside;
out vec4 colour; out vec2 at; out float closeness; flat out vec2 mover;

vec3 open(uint v) { return vec3(v >> 21, (v >> 11) & 1023u, v & 2047u) / vec3(2047, 1023, 2047); }
vec4 box(int i) { return texelFetch(chunks, ivec2(i & 2047, i >> 11), 0); }

void main() {
  gl_Position = vec4(0, 0, 2, 1);
  uvec4 v = texelFetch(words, ivec2(index & 2047u, index >> 11), 0);
  int chunk = int(index >> 6) * 4; vec4 low = box(chunk); int thing = int(low.w);
  vec4 a = texelFetch(things, ivec2(0, thing), 0), b = texelFetch(things, ivec2(1, thing), 0), c = texelFetch(things, ivec2(2, thing), 0);
  vec4 shown = texelFetch(things, ivec2(3, thing), 0), own = vec4(mix(low.xyz, box(chunk + 1).xyz, open(v.x)), 1);
  vec3 place = vec3(dot(a, own), dot(b, own), dot(c, own)), seen = turn * (place - eye);
  if (seen.z < .2) return;
  float away = distance(place, middle), front = 0.;
  if (radius >= 0.) { if (inside ? away > radius : away < radius) return; front = 1. - smoothstep(0., 1.2 + .03*radius, abs(away - radius)); }

  vec3 size = exp(mix(box(chunk + 2).xyz, box(chunk + 3).xyz, open(v.z)));
  float clear = near <= 0. || size.z < .005 ? 1. : smoothstep(.5*near, near, seen.z);   // only the ground may be close to the camera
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
  colour = vec4(mix(paint.rgb, vec3(1), .75*front), paint.a*shown.x*clear);
  gl_Position = vec4(pixel/screen*2. + jitter, 0, 1);
}`, `#version 300 es
precision highp float; in vec4 colour; in vec2 at; in float closeness; flat in vec2 mover;
layout(location=0) out vec4 o; layout(location=1) out vec4 where;   // where: closeness, the share that stands still, which mover
void main() { float far = dot(at, at); if (far > 9.) discard; float a = colour.a*exp(-.5*far); o = vec4(colour.rgb*a, a); where = vec4(clamp(closeness, 0., 5.), mover, 1)*a; }`];

// What is far away, on a map of all directions.
const AROUND = [`#version 300 es
precision highp float; out vec2 at;
void main() { at = vec2(gl_VertexID & 1, gl_VertexID >> 1)*4. - 1.; gl_Position = vec4(at, 1, 1); }`, `#version 300 es
precision highp float; in vec2 at; layout(location=0) out vec4 o; layout(location=1) out vec4 where;
uniform sampler2D around, next; uniform mat3 turn; uniform vec2 screen, jitter; uniform float focal, show;
void main() {
  vec3 ray = normalize(vec3((at - jitter)*screen/2./focal, 1) * turn); vec2 on = vec2(atan(ray.y, ray.x)/6.2831853, acos(ray.z)/3.1415927);
  vec3 sky = mix(textureLod(around, on, 0.).rgb, textureLod(next, on, 0.).rgb, show); where = vec4(0);
  o = vec4(sky, 1);
}`];

// Puts the detail of the video on top. A point of the street is looked up in every key frame that saw it: the best is the
// one that saw it from the same side, from close by and well away from the bonnet. A frame in which something else stood
// in front of the point does not count, unless it was filmed from so close to here that the picture would hardly shift.
const detail = every => [AROUND[0], `#version 300 es
precision highp float; precision highp sampler2D; precision highp sampler2DArray; in vec2 at; out vec4 o;
uniform sampler2D picture, where, now, then, bend, chosen; uniform sampler2DArray detail, far, finer;
uniform mat3 turn; uniform vec3 eye; uniform vec2 screen, jitter, centre, cropped, size; uniform vec3 skew; uniform float focal, usual, scale, most, grain, skies, sharp[${KEYS}]; uniform bool plain;
vec4 row(int thing, int i) { return texelFetch(now, ivec2(i, thing), 0); }
vec2 uv() { return gl_FragCoord.xy/screen${every ? '' : ' + jitter/2.'}; }   // on the board
vec4 placed() {   // the board is coarser than the screen: between its pixels, the mean of those on the surface of the closest one
  vec2 whole = vec2(textureSize(where, 0)), q = uv()*whole - .5, f = fract(q); ivec2 i = ivec2(floor(q)), last = ivec2(whole) - 1;
  vec4 own = texelFetch(where, clamp(i + ivec2(step(.5, f)), ivec2(0), last), 0), sum = vec4(0); float all = 0.;
  for (int k = 0; k < 4; k++) {
    ivec2 c = ivec2(k & 1, k >> 1); vec4 t = texelFetch(where, clamp(i + c, ivec2(0), last), 0); vec2 w = mix(1. - f, f, vec2(c));
    if (abs(t.w - own.w) < .3 && distance(t.yz, own.yz) < .1 && abs(t.x - own.x) <= .04*own.x) { sum += t*w.x*w.y; all += w.x*w.y; }
  }
  return all > 0. ? sum/all : own;
}
void main() {
  o = vec4(.5, .5, .5, 1); if (plain || textureLod(picture, uv(), 0.).a == 0.) return;
  vec4 place = placed(); bool open = place.w < .5; int thing = 0;   // nothing but the sky
  if (!open) { place /= place.w; if (place.y < .5) { float which = place.z/(1. - place.y); thing = int(which + .5); if (thing == 0 || abs(which - float(thing)) > .15) { o.a = 0.; return; } } }
  vec3 street = eye + vec3((at${every ? ' - jitter' : ''})*screen/2./focal, 1)*turn/(open ? 1./3000. : max(place.x, 1./3000.));
  vec4 a = row(thing, 0), b = row(thing, 1), c = row(thing, 2); mat3 back = mat3(a.xyz, b.xyz, c.xyz); vec3 origin = vec3(a.w, b.w, c.w);
  vec4 own = vec4(back*(street - origin), 1); vec3 look = own.xyz - back*(eye - origin); float away = length(look); look /= away;   // as the thing itself sees it
  float worth = open ? skies : 1., best[4] = float[4](9., 9., 9., 9.), fits[4] = float[4](0., 0., 0., 0.); vec4 found[4];
  ${every ? '' : 'vec4 few = texelFetch(chosen, ivec2(clamp(uv(), 0., .9999)*vec2(textureSize(chosen, 0))), 0)*255. + .5;'}
  for (int j = 0; j < ${every ? KEYS : 4}; j++) {
    int k = ${every ? 'j' : 'int(few[j])'}; if (k >= ${KEYS}) continue;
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
    float coarse = log(d*usual/(away*grain)), worse = turned + .2*max(0., coarse) + .012*distance(toward, look*away) + .3*(1. - trust); vec4 it = vec4(on/size, k, -log2(d*focal/(away*grain)));
    for (int n = 0; n < 4; n++) if (worse < best[n]) { float w = best[n], f = fits[n]; vec4 t = found[n]; best[n] = worse; fits[n] = fit; found[n] = it; worse = w; fit = f; it = t; }
  }
  ${every ? 'o = vec4(fits[0] > 0. ? found[0].z : 255., fits[1] > 0. ? found[1].z : 255., fits[2] > 0. ? found[2].z : 255., fits[3] > 0. ? found[3].z : 255.)/255.; return;' : ''}
  vec3 sum = vec3(0); float all = 0., sure = 0.;
  for (int n = 0; n < 3; n++) {
    if (fits[n] == 0.) break; float w = fits[n]*exp((best[0] - best[n])/.015)*(1. - exp((best[n] - best[3])/.015));
    sum += w*((textureLod(detail, found[n].xyz, max(0., found[n].w)).rgb - .5)*2. + sharp[int(found[n].z + .5)]*(textureLod(finer, found[n].xyz, max(0., found[n].w + 1.)).r - .5)); all += w; sure = max(sure, fits[n]*(1. - smoothstep(.45, .9, best[n])));
  }
  o = all > 0. ? vec4(.5 + .5*sum/all*worth, sure) : vec4(.5, .5, .5, 0);
}`];
// First the four key frames that show a place best, on the coarse board, and then their detail for every pixel of the screen.
const CHOOSE = detail(true), DETAIL = detail(false);

// Puts the detail on the picture. Where only single pixels found some it would look like noise, so there and in thin gaps
// the mean of what is around has to do, and where there is hardly any it is left out.
// The road is taken from one sharp picture of it from above (road.py), wherever what is seen is no higher than a kerb above it and stands still.
const MIX = [AROUND[0], `#version 300 es
precision highp float; in vec2 at; out vec4 o; uniform sampler2D picture, found, where, laid, level; uniform vec2 screen, jitter, rise; uniform int grid;
uniform mat3 turn; uniform vec3 eye; uniform vec4 plot, front; uniform vec2 band; uniform float focal, paved;
float ground(vec2 p) { return textureLod(level, (p - plot.xy)*rise, 0.).r; }
void pave() {
  vec3 ray = vec3(at*screen/2./focal, 1)*turn; if (ray.z > -1e-3) return;
  vec2 whole = vec2(textureSize(where, 0)), q = (gl_FragCoord.xy/screen + jitter/2.)*whole - .5, f = fract(q); ivec2 last = ivec2(whole) - 1; vec3 spots[4]; float some = 0.;
  for (int k = 0; k < 4; k++) {   // between the pixels of the board, so that the edges of what stands on the road stay smooth
    ivec2 c = ivec2(k & 1, k >> 1); vec4 t = texelFetch(where, clamp(ivec2(floor(q)) + c, ivec2(0), last), 0); spots[k] = vec3(0); if (t.w < .5) continue;
    vec3 seen = eye + ray*t.w/max(t.x, 1e-4); vec2 w = mix(1. - f, f, vec2(c));
    spots[k] = vec3(w.x*w.y*t.w*smoothstep(.6, .95, t.y/t.w), abs(seen.z - ground(seen.xy)), seen.z); if (spots[k].y < .18) some += spots[k].x;
  }
  if (some == 0.) return;
  float near = max((eye.z - band.y)/-ray.z, 0.), far = min((eye.z - band.x)/-ray.z, 150.);
  for (int i = 0; i < 10; i++) { float mid = (near + far)/2.; vec3 p = eye + ray*mid; if (p.z > ground(p.xy)) near = mid; else far = mid; }   // where the ray meets the ground
  vec3 a = eye + ray*near, b = eye + ray*far; float over = a.z - ground(a.xy), under = ground(b.xy) - b.z, away = mix(near, far, clamp(over/max(over + under, 1e-5), 0., 1.));
  vec3 p = eye + ray*away, x = vec3(1, 0, 0)*turn/focal, y = vec3(0, 1, 0)*turn/focal; vec2 on = (p.xy - plot.xy)*plot.zw;
  vec4 road = textureGrad(laid, on, away*(x.xy - ray.xy*x.z/ray.z)*plot.zw, away*(y.xy - ray.xy*y.z/ray.z)*plot.zw); float fit = 0.;
  for (int k = 0; k < 4; k++) fit += spots[k].x*(1. - smoothstep(.08, .18, max(spots[k].y, .7*abs(spots[k].z - p.z))));
  float edge = front.w < 0. ? 0. : 1. - smoothstep(0., 1.2 + .03*front.w, abs(distance(p, front.xyz) - front.w));
  o.rgb = mix(o.rgb, mix(road.rgb, vec3(1), .75*edge)*o.a, fit*road.a*paved);
}
vec4 around(ivec2 here, int step) {
  ivec2 last = textureSize(found, 0) - 1; vec4 sum = vec4(0);
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) { vec4 t = texelFetch(found, clamp(here + step*ivec2(x, y), ivec2(0), last), 0); sum += vec4(t.rgb*t.a, t.a); }
  return vec4(sum.rgb/max(sum.a, 1e-3), sum.a/25.);
}
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy); o = textureLod(picture, gl_FragCoord.xy/screen + jitter/2., 0.); vec4 own = texelFetch(found, here, 0), near = around(here, 1), wide = around(here, 2*grid + 1);
  vec3 smoothed = mix(wide.rgb, near.rgb, near.a), c = mix(smoothed, own.rgb, own.a*smoothstep(.5, .9, near.a));
  o.rgb = clamp(o.rgb + (c - .5)*2.*o.a*smoothstep(.4, .8, wide.a), 0., 1.);
  if (paved > 0.) pave();
}`];

// Joins a picture with what the last ones showed of the same places. Each is drawn from a slightly different spot within a
// pixel, so together they show more than one of them could, and what only one of them shows fades. As in temporal anti-aliasing
// (Karis 2014), a colour from before counts only within the range of the colours that are around it now.
const SETTLE = [AROUND[0], `#version 300 es
precision highp float; precision highp sampler2D; in vec2 at; out vec4 o; uniform sampler2D picture, where, before;
uniform mat3 turn, turned; uniform vec3 eye, stood; uniform vec2 screen, jitter; uniform float focal, zoomed, most; uniform bool still;
vec3 T(float x, float y) { return textureLod(before, vec2(x, y)/screen, 0.).rgb; }
vec3 old(vec2 q) {   // Catmull-Rom, with five looks instead of sixteen (Jimenez 2016)
  vec2 c = floor(q - .5) + .5, f = q - c, w0 = f*(-.5 + f*(1. - .5*f)), w1 = 1. + f*f*(-2.5 + 1.5*f), w2 = f*(.5 + f*(2. - 1.5*f)), w3 = f*f*(-.5 + .5*f), w = w1 + w2, m = c + w2/w, a = c - 1., b = c + 2.;
  vec4 sum = vec4(T(m.x, m.y), 1)*w.x*w.y + vec4(T(m.x, a.y), 1)*w.x*w0.y + vec4(T(a.x, m.y), 1)*w0.x*w.y + vec4(T(b.x, m.y), 1)*w3.x*w.y + vec4(T(m.x, b.y), 1)*w.x*w3.y; return max(sum.rgb/sum.a, 0.);
}
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy), last = textureSize(picture, 0) - 1; vec3 c = texelFetch(picture, here, 0).rgb; o = vec4(c, 1); if (most < 1.) return;
  vec2 uv = gl_FragCoord.xy/screen + jitter/2., wide = 1./vec2(textureSize(where, 0)); vec4 t = textureLod(where, uv, 0.);
  for (int i = 0; i < 4; i++) { vec4 u = textureLod(where, uv + wide*(vec2(i & 1, i >> 1)*2. - 1.), 0.); if (u.w > .5 && (t.w < .5 || u.x*t.w > t.x*u.w)) t = u; }   // the closest thing around leads the way
  vec3 ray = vec3(at*screen/2./focal, 1)*turn, p = turned*(t.w < .5 ? ray : eye + ray*t.w/max(t.x, 1e-4) - stood); if (p.z < .1) return;
  vec2 q = p.xy/p.z*zoomed + screen/2.; if (any(lessThan(q, vec2(1))) || any(greaterThan(q, screen - 1.))) return;
  vec3 h = old(q);
  if (!still) {
    vec3 mean = vec3(0), square = vec3(0); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec3 s = texelFetch(picture, clamp(here + ivec2(x, y), ivec2(0), last), 0).rgb; mean += s; square += s*s; }
    mean /= 9.; vec3 range = 1.2*sqrt(max(square/9. - mean*mean, 0.)) + .008; h = clamp(h, mean - range, mean + range);
  }
  float n = min(texelFetch(before, ivec2(q), 0).a, still || t.w < .5 || t.y > .5*t.w ? most : min(most, 3.)); o = vec4(mix(h, c, 1./(n + 1.)), n + 1.);
}`];

// The pictures of the films that show this very moment, up to four, `rises` metres higher than the camera. From left to right
// they go by the angle, and from top to bottom by the slope, so a camera that goes up or down moves what it sees only along
// the columns. Each picture takes the upper four fifths of a layer, and below it lie the small ones that tell what it shows.
// While a wave runs, the first `fresh` ones show the new weather, inside of a `radius`, and the others the last one.
const FILMS = `uniform sampler2DArray shots; uniform float layers[4], rises[4], shares[4], radius; uniform vec3 rounds[4]; uniform mat3 turns[4]; uniform int count, fresh;
float close(float code) { return code > 248. ? 0. : exp((1. - code)/254.*5.9914645); }   // how near that is: 1 at 1 m, and 0 in the sky
float told(vec2 on, int n) { vec2 half_ = vec2(2.5, 3.1)/vec2(textureSize(shots, 0).xy); return textureLod(shots, vec3(clamp(on.x, 0., 1.)/4., .8 + .2*clamp(on.y, half_.y, 1. - half_.y), layers[n]), 0.).r*255.; }
// Where picture n shows what lies along a ray, from its upper left corner, and how near that is along the ground.
vec3 reach(vec3 ray, int n) {
  vec3 q = turns[n]*ray; vec2 on = vec2(.5 + atan(q.x, q.z)/2./rounds[n].x, (rounds[n].y - q.y/length(q.xz))/rounds[n].z); if (abs(rises[n]) < 1e-3) return vec3(on, close(told(on, n)));
  float by = rises[n]/rounds[n].z, last = .4, over = 1.;   // from near to far, until something is there
  for (int i = 1; i <= 20; i++) {
    float k = .4*(1. - float(i)/20.), more = k - close(told(on + vec2(0, by*k), n));
    if (more <= 0.) { k = mix(last, k, over/max(over - more, 1e-5)); on.y += by*k; break; } last = k; over = more;
  }
  return vec3(on, close(told(on, n)));
}
// How much a picture counts for what it shows there: nothing beyond its edges, and in a wave less and less across its front.
// The sky changes with what is furthest, or lines would show where it meets something.
float worth(vec3 on, int n) {
  vec2 off = max(-on.xy, on.xy - 1.); float w = shares[n]*(1.002 - smoothstep(-.01, .001, max(off.x, off.y))); if (radius < 0.) return w;
  float inside = 1. - smoothstep(.5, 1.5, 1./(max(on.z, 1./150.)*radius + 1e-6)); return w*(n < fresh ? inside : 1. - inside) + 1e-5;
}`;

// The same, coarser, for all that has to know what is where: the car, the people and the looks. What a place of a small
// picture tells goes as far as the picture itself looks the same.
const FILM = [AROUND[0], `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp sampler2DArray; in vec2 at; layout(location=0) out vec4 o; layout(location=1) out vec4 place;
uniform mat3 turn; uniform vec2 screen; uniform float focal; uniform sampler2D named; uniform int names; ${FILMS}
void main() {
  vec3 ray = vec3(at*screen/2./focal, 1)*turn, spot = vec3(.5, .5, 0); float most = -1.; int n = 0; for (int i = 0; i < count; i++) { vec3 on = reach(ray, i); float w = worth(on, i); if (w > most) { most = w; n = i; spot = on; } }
  ivec2 size = textureSize(shots, 0).xy/ivec2(4, 5), low; vec2 on = clamp(spot.xy, 0., 1.), m = on*vec2(size) - .5, f = fract(m); low = ivec2(floor(m)); int layer = int(layers[n]);
  o = vec4(textureLod(shots, vec3(on.x, .8*min(on.y, .998), layer), 0.).rgb, 1); vec4 sum = vec4(0); float all = 0.;
  for (int i = 0; i < 4; i++) {
    ivec2 k = ivec2(i & 1, i >> 1), c = clamp(low + k, ivec2(0), size - 1); vec3 off = texelFetch(shots, ivec3(4*c + 2, layer), 0).rgb - o.rgb; vec2 b = mix(1. - f, f, vec2(k)); c.y += 4*size.y;
    float w = (b.x*b.y + .03)*exp(-40.*dot(off, off)) + 1e-4, there = close(texelFetch(shots, ivec3(c, layer), 0).r*255.);
    sum += w*vec4(there > 0. ? 1. : 0., there, texelFetch(shots, ivec3(c.x + size.x, c.y, layer), 0).r, texelFetch(shots, ivec3(c.x + 2*size.x, c.y, layer), 0).r); all += w;
  }
  vec2 out_ = max(-spot.xy, spot.xy - 1.); place = vec4(0); if (sum.x < .5*all || max(out_.x, out_.y) > .002) return;
  vec3 q = turns[n]*ray; float flat_ = length(q.xz), there = abs(rises[n]) < 1e-3 ? sum.y/sum.x : max(spot.z, 1e-3), person = sum.z/all, vehicle = sum.w/all, moves = max(person, vehicle); int thing = 0;
  if (moves > .1) {   // who that is: whose box is there, as seen from the camera, and about as far away
    float a = atan(q.x, q.z), slope = q.y/flat_, far = -log(there), least = .4; int kind = person > vehicle ? 1 : 2;
    for (int i = 0; i < names; i++) {
      vec4 box = texelFetch(named, ivec2(0, i), 0), more = texelFetch(named, ivec2(1, i), 0); if ((int(more.z) & kind) == 0 || a < box.x || slope < box.y || a > box.z || slope > box.w) continue;
      float off = max(max(more.x - far, far - more.y), 0.) + .05*abs(a - .5*(box.x + box.z))/(box.z - box.x); if (off < least) { least = off; thing = int(more.w); }
    }
  }
  place = vec4(there*flat_, 1. - moves, moves*float(thing), 1);
}`];

// The finished picture: that of the films, or the street in 3D made sharper (contrast adaptive sharpening, after AMD
// FidelityFX CAS) with a glow around its lamps, and on it the shade and the beams of the car.
const LAST = [AROUND[0], `#version 300 es
precision highp float; precision highp sampler2D; precision highp sampler2DArray; in vec2 at; out vec4 o; uniform sampler2D picture, where; uniform mat3 turn; uniform vec3 eye, lamp; uniform vec2 screen, jitter, heading; uniform float focal, glow, beam, crisp, parked;
uniform sampler2D inks; uniform int look; ${FAR} ${FILMS}
// A place in a picture of a film, sharper than plain filtering (Catmull-Rom, with five looks).
vec3 taken(vec2 on, float layer) {
  vec2 whole = vec2(textureSize(shots, 0).xy), size = whole*vec2(1, .8), x = clamp(on*size, vec2(1.5), size - 2.5), m = floor(x - .5) + .5, f = x - m;
  vec2 a = f*(-.5 + f*(1. - .5*f)), b = 1. + f*f*(-2.5 + 1.5*f), d = f*(.5 + f*(2. - 1.5*f)), e = f*f*(-.5 + .5*f), g = b + d, mid = (m + d/g)/whole, low = (m - 1.)/whole, high = (m + 2.)/whole;
  vec4 sum = vec4(textureLod(shots, vec3(mid.x, low.y, layer), 0.).rgb, 1)*g.x*a.y + vec4(textureLod(shots, vec3(low.x, mid.y, layer), 0.).rgb, 1)*a.x*g.y + vec4(textureLod(shots, vec3(mid, layer), 0.).rgb, 1)*g.x*g.y
    + vec4(textureLod(shots, vec3(high.x, mid.y, layer), 0.).rgb, 1)*e.x*g.y + vec4(textureLod(shots, vec3(mid.x, high.y, layer), 0.).rgb, 1)*g.x*e.y;
  return clamp(sum.rgb/sum.a, 0., 1.);
}
// What the films show along a ray.
vec3 filmed(vec3 ray) {
  vec3 on[4], sum = vec3(0); float w[4], most = 0., all = 0.; for (int n = 0; n < count; n++) { on[n] = reach(ray, n); w[n] = worth(on[n], n); most = max(most, w[n]); }
  for (int n = 0; n < count; n++) if (w[n] > .02*most) { sum += w[n]*taken(on[n].xy, layers[n])*(1. - .85*smoothstep(0., .25, on[n].y - 1.)); all += w[n]; }
  return sum/max(all, 1e-9);
}
#define P(x, y) texelFetch(picture, clamp(here + ivec2(x, y), ivec2(0), last), 0).rgb
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy), last = textureSize(picture, 0) - 1; vec2 uv = gl_FragCoord.xy/screen;
  vec3 c = P(0, 0), n = P(0, 1), s = P(0, -1), e = P(1, 0), w = P(-1, 0), low = min(c, min(min(n, s), min(e, w))), high = max(c, max(max(n, s), max(e, w)));
  vec3 k = -crisp*sqrt(clamp(min(low, 1. - high)/max(high, 1e-4), 0., 1.)); c = clamp((c + (n + s + e + w)*k)/(1. + 4.*k), 0., 1.);
  if (count > 0) c = filmed(vec3(at*screen/2./focal, 1)*turn);
  if (parked > 0.) {
    vec4 t = textureLod(where, uv + jitter/2., 0.); vec3 p = eye + vec3(at*screen/2./focal, 1)*turn*t.w/max(t.x, 1e-4) - lamp; vec2 q = vec2(dot(p.xy, heading), dot(p.xy, vec2(-heading.y, heading.x)));
    if (t.w > .5) {
      vec3 ray = vec3(at*screen/2./focal, 1)*turn, g = eye + ray*(lamp.z - eye.z)/min(ray.z, -1e-3) - lamp; q = mix(vec2(dot(g.xy, heading), dot(g.xy, vec2(-heading.y, heading.x))), q, smoothstep(.25, .5, p.z));   // the road is flat there, whatever its picture tells
      float edge = length(max(abs(q) - vec2(1.75, .55), 0.)) - .35, dim = 1. - smoothstep(-.4, 1., edge); c *= 1. - .88*parked*dim*dim*(1. - smoothstep(.25, .6, p.z));
      float cone = 1. - smoothstep(.16, .5, abs(q.y - clamp(q.y, -.7, .7))/max(q.x - 1.5, .2)); vec2 back = (q + vec2(3.3, 0))/vec2(1.3, 1.1);
      vec3 more = (c + .02)*vec3(1., .96, .86)*cone*smoothstep(2., 5., q.x)*exp(-q.x/18.)*(1. - .7*smoothstep(.25, .6, p.z))*(1. - smoothstep(.6, 2.6, p.z)) + vec3(.2, .012, .01)*exp(-dot(back, back))*(1. - smoothstep(.25, .5, p.z)); c += beam*more*(1. - c);
    }
  }
  if (look > 0) {   // laid over the picture, so that both stay as sharp as it is: of the places around, those count that look like this one
    vec2 size = vec2(textureSize(where, 0)), unit = 1.35/min(size, screen); ivec2 end = ivec2(size) - 1; float light = dot(c, vec3(.3, .6, .1)), all = 0., near = 0., open = 0., share = 0., least = 1., most = 0.; int thing = 0;
    for (int i = 0; i < 14; i++) {
      float a = float(i)*2.4; vec2 on = uv + jitter/2. + sqrt(float(i))*unit*vec2(cos(a), sin(a)); vec4 u = texelFetch(where, clamp(ivec2(on*size), ivec2(0), end), 0); vec3 off = textureLod(picture, on, 0.).rgb - c;
      float alike = exp(-.09*float(i) - 45.*dot(off, off)) + 1e-3, moves = u.w < .3 ? 0. : clamp(1. - u.y/u.w, 0., 1.); all += alike; if (u.w < .5) open += alike; else near += alike*u.x/u.w;
      share += alike*moves; least = min(least, moves); if (moves*alike > most) { most = moves*alike; thing = int(abs(u.z)/max(u.w - u.y, 1e-3) + .5); }
    }
    share /= all; near /= max(all - open, 1e-4); vec3 p = eye + vec3(at*screen/2./focal, 1)*turn/max(near, 1e-4);
    if (look == 1) c = mix(far(distance(p, lamp)), vec3(.06, .04, .2), smoothstep(.45, .7, open/all))*(.28 + 1.15*light);
    else {
      vec4 ink = most > 0. ? texelFetch(inks, ivec2(thing, 0), 0) : vec4(0); float inner = smoothstep(.3, .5, share), rim = (1. - smoothstep(.1, .3, abs(share - .42)))*(1. - smoothstep(.02, .2, least));
      c = mix(vec3(light*.62 + .015), ink.rgb*(.24 + 1.1*light), .85*inner*ink.a); c = mix(c, ink.rgb, .9*rim*ink.a);
    }
  }
  if (glow > 0.) { vec3 sum = vec3(0); for (int i = 0; i < 10; i++) { float a = float(i)*2.4, r = .004 + .0045*float(i); sum += max(textureLod(picture, uv + r*vec2(cos(a)*screen.y/screen.x, sin(a)), 3. + .3*float(i)).rgb - .55, 0.); } c += glow*sum/10.*(1. - c); }
  o = vec4(c, 1);
}`];

// How somebody who is missing shines: more at the rim, in lines that rise, and less where something stands in front.
const SHINE = `uniform sampler2D where; uniform vec2 screen, jitter; uniform float time;
vec4 shine(vec3 place, vec3 n, vec3 v, float much) {
  float rim = 1. - abs(dot(n, v)), a = much*(.4 + .6*rim*rim)*(.84 + .16*sin(place.z*95. - time*6.)); vec4 t = textureLod(where, gl_FragCoord.xy/screen + jitter/2., 0.);
  if (t.w > .5 && t.x > 1.07*t.w*gl_FragCoord.w) a *= .5;
  return vec4(mix(vec3(1., .13, .09), vec3(1., .74, .68), rim*rim*rim)*a, a);
}`;

// Limbs: tubes with round ends, each from one ball to another.
const LIMB = [`#version 300 es
precision highp float; layout(location=0) in vec4 from; layout(location=1) in vec4 to; uniform mat3 turn; uniform vec3 eye; uniform vec2 screen, deep; uniform float focal; out vec3 place, facing;
void main() {
  int c = gl_VertexID%6, ring = gl_VertexID/72, i = gl_VertexID/6%12; ivec2 k = ivec2(c == 1 || c == 4 || c == 5 ? 1 : 0, c == 2 || c == 3 || c == 5 ? 1 : 0);
  float a = float(i + k.x)*.5235988, t = float(ring + k.y); bool top = t > 3.5; float up = (top ? (t - 4.)/3. : t/3. - 1.)*1.5707963;
  vec3 axis = normalize(to.xyz - from.xyz + 1e-6), s = normalize(cross(axis, abs(axis.z) < .9 ? vec3(0, 0, 1) : vec3(1, 0, 0))), q = cross(axis, s); vec4 end = top ? to : from;
  facing = (s*cos(a) + q*sin(a))*cos(up) + axis*sin(up); place = end.xyz + facing*end.w; vec3 p = turn*(place - eye); gl_Position = vec4(p.xy*focal/screen*2., deep.x*p.z - deep.y, p.z);
}`, `#version 300 es
precision highp float; precision highp sampler2D; in vec3 place, facing; uniform vec3 eye; out vec4 o; ${SHINE}
void main() { o = shine(place, normalize(facing), normalize(place - eye), .95); }`];

// Snow or rain in the air around the camera, hidden by what stands in front of it.
const FALL = [`#version 300 es
precision highp float; precision highp sampler2D; uniform mat3 turn; uniform vec3 eye, wind; uniform vec2 screen, span; uniform float focal, time; uniform bool snow; uniform sampler2D where; out vec2 spot; out float thick;
void main() {
  uvec3 h = uvec3(gl_InstanceID, gl_InstanceID + 7919, gl_InstanceID + 104729)*1664525u + 1013904223u;   // pcg3d, Jarzynski and Olano 2020
  h.x += h.y*h.z; h.y += h.z*h.x; h.z += h.x*h.y; h ^= h >> 16u; h.x += h.y*h.z; h.y += h.z*h.x; h.z += h.x*h.y;
  vec3 r = vec3(h)/4294967295., box = vec3(26, 26, 11), fall = vec3(wind.xy, -wind.z*(.8 + .4*r.x)), p = (fract(r + (fall*time - eye)/box) - .5)*box; if (snow) p.xy += .12*vec2(sin(time*1.7 + 40.*r.x), cos(time*1.3 + 40.*r.y));
  vec3 a = turn*p; spot = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2. - 1.; thick = 0.; gl_Position = vec4(0, 0, 2, 1); if (a.z < span.x || a.z > span.y) return;
  vec2 on = a.xy/a.z*focal, along = vec2(0, 1); float big = max((snow ? .017 : .004)*focal/a.z, 1.), longer = 0.;
  if (!snow) { vec3 b = turn*(p - fall*.04); vec2 to = b.xy/max(b.z, .5)*focal; longer = distance(to, on)/2.; along = normalize(to - on + 1e-5); on = (on + to)/2.; }
  vec4 t = textureLod(where, on/screen + .5, 0.); if (t.w > .5 && t.x*a.z > t.w) return;
  gl_Position = vec4((on + spot.x*big*vec2(along.y, -along.x) + spot.y*(big + longer)*along)/screen*2., 0, 1); thick = smoothstep(.8, 2.5, a.z)*(1. - smoothstep(8., 13., a.z));
}`, `#version 300 es
precision highp float; in vec2 spot; in float thick; uniform bool snow; uniform vec3 tint; out vec4 o;
void main() { float a = thick*(snow ? .8*(1. - smoothstep(.15, 1., length(spot))) : .34*(1. - abs(spot.x))*(1. - spot.y*spot.y)); o = vec4(tint*a, a); }`];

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
uniform mat3 turn; uniform vec3 eye, base, grow, axle; uniform vec2 screen, deep, heading, tip; uniform float focal, spin, steer; out vec3 place, facing; flat out uint material; out float high, lit; out vec2 ring;
vec3 swing(vec3 v) { return vec3(heading.x*v.x - heading.y*v.y, heading.y*v.x + heading.x*v.y, v.z); }
void main() {
  uint sort = kind & 255u; vec3 q = corner*3.2767, n = way; float x = q.x > 0. ? axle.x : axle.y; vec2 r = vec2(q.x - x, q.z - axle.z); ring = abs(q.y) > .55 && length(r) < 1.06*axle.z ? r/axle.z : vec2(9);
  if ((sort == 3u || sort == 4u) && abs(q.y) > .55 && length(r) < 1.06*axle.z) {   // the wheels roll, and those in front steer
    float s = sin(spin), c = cos(spin); q.xz = vec2(x, axle.z) + vec2(c*r.x + s*r.y, c*r.y - s*r.x); n.xz = vec2(c*n.x + s*n.z, c*n.z - s*n.x);
    if (x > 0.) { vec2 hub = vec2(x, sign(q.y)*.82), p = q.xy - hub; s = sin(steer); c = cos(steer); q.xy = hub + vec2(c*p.x - s*p.y, s*p.x + c*p.y); n.xy = vec2(c*n.x - s*n.y, s*n.x + c*n.y); }
  } else q.z += (q.y*tip.y - q.x*tip.x)*smoothstep(.12, .5, q.z);   // the body leans on its springs
  high = q.z; place = base + swing(q*grow); facing = swing(n/grow); material = sort; lit = float(kind >> 8)/255.;
  vec3 p = turn*(place - eye); gl_Position = vec4(p.xy*focal/screen*2., deep.x*p.z - deep.y, p.z);
}`, `#version 300 es
precision highp float; precision highp sampler2D; in vec3 place, facing; flat in uint material; in float high, lit; in vec2 ring; uniform vec3 eye; uniform vec2 heading; uniform sampler2D around; uniform float ghost, brake, rush, much; out vec4 o; ${SHINE}
const vec4 PAINT[9] = vec4[9](vec4(.5, .52, .55, .07), vec4(.03, .032, .036, .06), vec4(.008, .01, .013, .09), vec4(.2, .21, .23, .45), vec4(.012, .012, .013, .01), vec4(.01, .01, .011, .02), vec4(.5, .01, .008, .06), vec4(.8, .8, .78, .1), vec4(.4, .12, .01, .05));
// The street as its paint mirrors it. What lies behind the car was never filmed, so what is ahead stands in for it.
vec3 seen(vec3 d, float blur) {
  vec2 side = vec2(-heading.y, heading.x); d.xy = heading*abs(dot(d.xy, heading)) + side*dot(d.xy, side); float up = max(d.z, .03);
  vec3 c = textureLod(around, vec2(atan(d.y, d.x)/6.2831853, acos(clamp(up, -1., 1.))/3.1415927), blur).rgb; c *= c; float y = dot(c, vec3(.3, .6, .1)); return mix(c, vec3(y), .55)*(1. + 2.*y);   // a sky is brighter than its picture
}
vec3 mirrored(vec3 d, float rough) {
  vec3 sky = seen(d, .5 + 6.*rough)*mix(.3, 1.25, smoothstep(.04, .45 + rough, d.z)), road = seen(vec3(0, 0, 1), 8.)*.13;
  return mix(road, sky, smoothstep(-.012 - .4*rough, .012 + .4*rough, d.z));
}
void main() {
  vec4 m = PAINT[material]; vec3 n = normalize(facing), v = normalize(place - eye); if (ghost > 0.) { o = shine(place, n, v, ghost); return; } if (dot(n, v) > 0.) n = -n; vec3 r = reflect(v, n);
  bool dull = material == 4u || material == 5u, flake = material < 2u; float rough = dull ? .8 : material == 3u ? .35 : 0.;
  float open = lit*(.6 + .4*n.z), shine = m.a + (1. - m.a)*pow(1. - max(dot(-v, n), 0.), 5.)*(dull ? .1 : .9);
  vec3 light = seen(vec3(0, 0, 1), 8.); float day = dot(light, vec3(.3, .6, .1)), lift = clamp(.2/(day + .02), 1., 4.); light = mix(light, vec3(day), .6)*lift*(1.1 + .7*n.z);
  vec3 c = m.rgb*light*open; if (flake) c = .55*c + m.rgb*lift*lit*.7*mirrored(r, .4);   // flakes of metal under a clear coat
  c += mirrored(r, rough)*sqrt(lift)*shine*(flake ? 1.5 : 1.)*mix(.25, 1., lit);
  if (material == 6u) c += vec3(1., .03, .02)*(.7 + 2.*brake); else if (material == 7u) c += vec3(.9, .88, .8);
  float far = length(ring); if (rush > 0. && far < .78) {   // the eye cannot follow the spokes of a fast wheel: it sees their mean
    vec3 side = vec2(-heading.y, heading.x).xyx*vec3(1, 1, 0); if (dot(side, v) > 0.) side = -side; float metal = max(1. - smoothstep(.17, .24, far), max(.42, smoothstep(.66, .7, far)));
    c = mix(c, metal*(PAINT[3].rgb*light*.55 + mirrored(reflect(v, side), .5)*sqrt(lift)*.32) + (1. - metal)*vec3(.012)*light, rush);
  }
  o = vec4(sqrt(c/(1. + .25*c)), 1)*much;
}`];

// A picture on top of what is there.
const OVER = [AROUND[0], `#version 300 es
precision highp float; out vec4 o; uniform sampler2D picture; void main() { o = texelFetch(picture, ivec2(gl_FragCoord.xy), 0); }`];

// What the LiDAR measured of someone who is missing in the video.
const DOT = [`#version 300 es
precision highp float; layout(location=0) in vec3 place; uniform mat3 turn; uniform vec3 eye; uniform vec2 screen; uniform float focal; out float thick;
void main() {
  vec3 p = turn*(place - eye); gl_Position = vec4(0, 0, 2, 1); gl_PointSize = 1.;
  if (p.z > .2) { gl_Position = vec4(p.xy/p.z*focal/screen*2., 0, 1); gl_PointSize = clamp(.022*focal/p.z, 1.2, 9.); }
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
    this.canvas = canvas; this.streets = new Map(); this.waiting = false; this.coarse = 1; this.ghosts = []; this.count = 0; this.jitter = [0, 0];
    this.programs = Object.fromEntries(Object.entries({ GAUSSIAN, AROUND, CHOOSE, DETAIL, MIX, SETTLE, FILM, LAST, LINE, FACE, LIMB, CAR, OVER, DOT, FALL }).map(([name, source]) => [name, this.program(source)]));
    this.precise = gl.getExtension('EXT_color_buffer_float') ?? gl.getExtension('EXT_color_buffer_half_float');
    this.lineBuffer = gl.createBuffer(); this.lineArray = gl.createVertexArray(); this.lineCount = 0;
    gl.bindVertexArray(this.lineArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
    [[3, 0], [3, 12], [4, 24], [1, 40]].forEach(([n, at], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 44, at); gl.vertexAttribDivisor(i, 1); });
    this.dotBuffer = gl.createBuffer(); this.dotArray = gl.createVertexArray(); this.dotCount = 0;
    gl.bindVertexArray(this.dotArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.dotBuffer); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.faceBuffer = gl.createBuffer(); this.faceArray = gl.createVertexArray(); this.faceCount = 0;
    gl.bindVertexArray(this.faceArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.faceBuffer); [[3, 0], [4, 12]].forEach(([n, at], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 28, at); });
    this.limbBuffer = gl.createBuffer(); this.limbArray = gl.createVertexArray(); this.limbCount = 0;
    gl.bindVertexArray(this.limbArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.limbBuffer); [0, 1].forEach(i => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, 16*i); gl.vertexAttribDivisor(i, 1); });
    gl.bindVertexArray(null); this.nothing = this.texture(gl.RGBA8, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); this.none = this.layers(1, 1, 1, 1);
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

  /** Empty layers of brightness, all of one size. */
  layers(width, height, count, levels) {
    const gl = this.gl, array = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D_ARRAY, array); gl.texStorage3D(gl.TEXTURE_2D_ARRAY, levels, gl.R8, width, height, count);
    for (const [name, value] of [['MIN_FILTER', gl.LINEAR], ['MAG_FILTER', gl.LINEAR], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl['TEXTURE_' + name], value);
    return { array };
  }
  /** What a network drew into a key frame at twice its size. It comes frame by frame, and the street gets sharper meanwhile. */
  sharpen(name, key, image) {
    const gl = this.gl, street = this.streets.get(name); if (!street) return false; const { width, height } = image;
    if (!street.finer) Object.assign(street, { finer: this.layers(width, height, KEYS, 3), sharp: new Float32Array(KEYS), got: new Set() });
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, street.finer.array); gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, key, width, height, 1, gl.RED, gl.UNSIGNED_BYTE, image);
    if (street.got.add(key).size === KEYS) { gl.generateMipmap(gl.TEXTURE_2D_ARRAY); gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); }
    return true;
  }

  /** The road as a picture from above, which `road.py` packs: eight numbers, how high it lies and the picture. */
  async pave(name, bytes) {
    const [wide, high, x, y, cell, columns, rows, step] = new Float32Array(bytes, 0, 8), gl = this.gl, sharp = gl.getExtension('EXT_texture_filter_anisotropic');
    const image = await createImageBitmap(new Blob([new Uint8Array(bytes, 32 + 4*columns*rows)], { type: 'image/avif' }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }), street = this.streets.get(name); if (!street) return image.close();
    const heights = new Float32Array(bytes, 32, columns*rows), laid = this.texture(gl.RGBA8, wide, high, gl.RGBA, gl.UNSIGNED_BYTE, null), level = this.texture(gl.R16F, columns, rows, gl.RED, gl.FLOAT, heights);
    for (const key of ['MIN_FILTER', 'MAG_FILTER']) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + key], gl.LINEAR);
    gl.bindTexture(gl.TEXTURE_2D, laid); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, image); gl.generateMipmap(gl.TEXTURE_2D); image.close();
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    if (sharp) gl.texParameterf(gl.TEXTURE_2D, sharp.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, gl.getParameter(sharp.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    Object.assign(street, { laid, level, plot: { plot: ['4fv', [x, y, 1/(wide*cell), 1/(high*cell)]], rise: ['2fv', [1/(columns*step), 1/(rows*step)]], band: ['2fv', [heights.reduce((a, b) => Math.min(a, b)) - .01, heights.reduce((a, b) => Math.max(a, b)) + .01]] } });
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

  /** The colour of everything in those rows where the look is that of objects, four numbers each, and 0 as the last where it has none. */
  inked(colours) { const gl = this.gl; gl.deleteTexture(this.inks ?? null); this.inks = this.texture(gl.RGBA32F, colours.length/4, 1, gl.RGBA, gl.FLOAT, colours); }

  /** Pictures that lie one below the other in a file, as the layers of a texture. */
  stack(image, sharp, count) {
    const gl = this.gl, texture = gl.createTexture(), high = image.height/count; gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, sharp ? 5 : 1, gl.RGBA8, image.width, high, count); gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, image.width, high, count, gl.RGBA, gl.UNSIGNED_BYTE, image);
    if (sharp) gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    for (const [name, value] of [['MIN_FILTER', sharp ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST], ['MAG_FILTER', sharp ? gl.LINEAR : gl.NEAREST], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl['TEXTURE_' + name], value);
    return { array: texture };
  }

  /** Takes a street under a name, first of all the map of what is far away. */
  add(name, image) {
    const gl = this.gl, street = { drawn: 0, order: gl.createBuffer(), array: gl.createVertexArray() }; this.remove(name);
    street.around = gl.createTexture(); street.wide = image.width; gl.bindTexture(gl.TEXTURE_2D, street.around); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    for (const [key, value] of [['MIN_FILTER', gl.LINEAR_MIPMAP_LINEAR], ['MAG_FILTER', gl.LINEAR], ['WRAP_S', gl.REPEAT], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + key], value);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindVertexArray(street.array); gl.bindBuffer(gl.ARRAY_BUFFER, street.order);
    gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(0, 1); gl.bindVertexArray(null);
    this.streets.set(name, street);
  }
  /** Its Gaussians, and for the key frames their detail and their distances, with how far their picture is to be trusted as a last layer. */
  fill(name, { things, words, chunks }, detail, far) {
    const gl = this.gl, street = this.streets.get(name); if (!street) return; if (detail && this.precise) { street.detail = this.stack(detail, true, KEYS); street.far = this.stack(far, false, KEYS + 1); }
    const whole = (array, rows, Kind) => { const all = new Kind(WIDTH*rows*4); all.set(array); return all; };
    for (const key of ['words', 'chunks', 'table']) gl.deleteTexture(street[key] ?? null);
    const rows = Math.ceil(words.length/4/WIDTH), boxes = Math.ceil(chunks.length/4/WIDTH);
    Object.assign(street, { pack: { things, words, chunks }, things, poses: null, looks: new Float32Array(things.length*16) });
    street.words = this.texture(gl.RGBA32UI, WIDTH, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, whole(words, rows, Uint32Array));
    street.chunks = this.texture(gl.RGBA32F, WIDTH, boxes, gl.RGBA, gl.FLOAT, whole(chunks, boxes, Float32Array));
    street.table = this.texture(gl.RGBA32F, 4, things.length, gl.RGBA, gl.FLOAT, street.looks); this.worker.postMessage({ name, words, chunks });
  }
  remove(name) {
    const gl = this.gl, street = this.streets.get(name); if (!street) return;
    for (const key of ['words', 'chunks', 'table', 'around', 'detail', 'far', 'finer', 'laid', 'level']) gl.deleteTexture(street[key]?.array ?? street[key] ?? null);
    gl.deleteBuffer(street.order); gl.deleteVertexArray(street.array); this.streets.delete(name);
  }

  /** Where every thing of a street is and how it looks: `at(thing)` gives { pose, show, row }, or nothing if it is away. The row is that in `filmed`, 0 for what stands still, and negative for what the video has no detail for. */
  arrange(name, at) {
    const gl = this.gl, street = this.streets.get(name); if (!street?.things) return;
    street.poses = new Float32Array(street.things.length*12);
    street.things.forEach((thing, i) => {
      const { pose = null, show = 1, row = 0 } = at(thing) ?? {};
      if (pose) { street.poses.set(pose, i*12); street.looks.set(pose, i*16); } else street.poses[i*12] = NaN;
      street.looks.set([pose ? show : 0, row ? 0 : 1, row], i*16 + 12);
    });
    gl.bindTexture(gl.TEXTURE_2D, street.table); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 4, street.things.length, gl.RGBA, gl.FLOAT, street.looks);
  }

  /** The boxes of all road users as the camera sees them, eight numbers each: from the left to the right by the angle, and from low to high by the slope, how far away they begin and end as logarithms, whether that is a person (1), a vehicle (2) or both (3), and the row. */
  name(list) {
    const gl = this.gl, all = new Float32Array(64*8); this.names = Math.min(64, list.length); list.slice(0, 64).forEach((box, i) => all.set(box, 8*i));
    this.named ??= this.texture(gl.RGBA32F, 2, 64, gl.RGBA, gl.FLOAT, null); gl.bindTexture(gl.TEXTURE_2D, this.named); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 2, 64, gl.RGBA, gl.FLOAT, all);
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
    const raw = new Int16Array(bytes, 8, corners*7), ends = [[1e9, -1e9], [1e9, -1e9]]; let tall = 0;   // where the tyres are
    for (let i = 0; i < raw.length; i += 7) if ((raw[i + 6] & 255) === 4 && Math.abs(raw[i + 1]) > 6000 && raw[i + 2] < 7800) { const end = ends[raw[i] > 0 ? 0 : 1]; end[0] = Math.min(end[0], raw[i]); end[1] = Math.max(end[1], raw[i]); tall = Math.max(tall, raw[i + 2]); }
    this.car = { array, count, kind: small ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT, axle: [...ends.map(([a, b]) => (a + b)/2*1e-4), tall/2*1e-4] };
  }
  /** A board with smooth edges for the car: several samples a pixel, and the picture they are joined in. */
  smooth() {
    const gl = this.gl, { width, height } = this.canvas, old = this.fine; if (old?.width === width && old.height === height) return old;
    if (old) { old.stores.forEach(s => gl.deleteRenderbuffer(s)); gl.deleteTexture(old.picture); gl.deleteTexture(old.depth); gl.deleteFramebuffer(old.many); gl.deleteFramebuffer(old.one); }
    const many = gl.createFramebuffer(), one = gl.createFramebuffer(), picture = this.texture(gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, null), depth = this.texture(gl.DEPTH_COMPONENT24, width, height, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null), samples = Math.min(width*height > 2.5e6 ? 2 : 4, gl.getParameter(gl.MAX_SAMPLES));
    gl.bindFramebuffer(gl.FRAMEBUFFER, many);
    const stores = [[gl.RGBA8, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]].map(([kind, at]) => { const s = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, s); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, kind, width, height); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, s); return s; });
    gl.bindFramebuffer(gl.FRAMEBUFFER, one); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, picture, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
    return this.fine = { width, height, many, one, picture, depth, stores };
  }
  /** Joins the samples of that board, and with `deep` its depth. */
  joined({ many, one, width, height }, deep) {
    const gl = this.gl; gl.bindFramebuffer(gl.READ_FRAMEBUFFER, many); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, one); gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT | (deep ? gl.DEPTH_BUFFER_BIT : 0), gl.NEAREST);
  }

  /** Triangles in the order in which they cover each other, seven numbers a corner: place, colour, alpha. */
  faces(list) { const gl = this.gl; this.faceCount = list.length/7; gl.bindBuffer(gl.ARRAY_BUFFER, this.faceBuffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.DYNAMIC_DRAW); }
  /** Limbs, eight numbers each: a ball's middle and radius, and those of the ball at the other end. */
  limbs(list) { const gl = this.gl; this.limbCount = list.length/8; gl.bindBuffer(gl.ARRAY_BUFFER, this.limbBuffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.DYNAMIC_DRAW); }
  dots(places) { const gl = this.gl; this.dotCount = places.length/3; gl.bindBuffer(gl.ARRAY_BUFFER, this.dotBuffer); gl.bufferData(gl.ARRAY_BUFFER, places, gl.DYNAMIC_DRAW); }

  /** Draws the car, or a ghost of one, as the street of this name lights it. */
  drive(camera, now, { at, heading, grow = [1, 1, 1], tip = [0, 0], spin = 0, steer = 0, brake = 0, rush = 0, ghost = 0, much = 1 }, where = this.nothing, time = 0) {
    const gl = this.gl, street = this.streets.get(now); if (!street || !this.car) return; gl.bindVertexArray(this.car.array);
    this.use('CAR', camera, { around: street.around, where }, { base: ['3fv', at], heading: ['2fv', heading], grow: ['3fv', grow], axle: ['3fv', this.car.axle], tip: ['2fv', tip], spin: ['1f', spin], steer: ['1f', steer], brake: ['1f', brake], rush: ['1f', rush], ghost: ['1f', ghost], much: ['1f', much], time: ['1f', time] }); gl.drawElements(gl.TRIANGLES, this.car.count, this.car.kind, 0);
  }

  use(name, camera, textures = {}, more = {}) {
    const gl = this.gl, { program, at } = this.programs[name]; gl.useProgram(program);
    Object.entries(textures).forEach(([key, texture], unit) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(texture.array ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D, texture.array ?? texture); gl.uniform1i(at[key], unit); });
    const { side, up, ahead, eye, focal } = camera, set = (key, kind, value) => at[key] && (kind[0] === 'M' ? gl.uniformMatrix3fv(at[key], false, value) : gl['uniform' + kind](at[key], value));
    if (at.turn) gl.uniformMatrix3fv(at.turn, false, [0, 1, 2].flatMap(k => [side[k], up[k], ahead[k]]));
    set('eye', '3fv', eye); set('screen', '2fv', camera.screen ?? [this.canvas.width, this.canvas.height]); set('focal', '1f', focal); set('deep', '2fv', camera.deep ?? [1.004, .4008]); set('jitter', '2fv', this.jitter);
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

  /** Where a street is drawn step by step: its Gaussians on a coarse board, and the rest at the resolution of the screen. */
  board() {
    const gl = this.gl, { width, height } = this.canvas, wide = Math.max(2, Math.round(width*this.coarse)), tall = Math.max(2, Math.round(height*this.coarse)), old = this.drawn;
    if (old?.width === width && old.height === height && old.wide === wide) return old;
    if (old) { old.textures.forEach(t => gl.deleteTexture(t)); old.frames.forEach(f => gl.deleteFramebuffer(f)); }
    const plain = (w, h) => { const t = this.texture(gl.RGBA8, w, h, gl.RGBA, gl.UNSIGNED_BYTE, null); return t; }, even = t => { gl.bindTexture(gl.TEXTURE_2D, t); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); return t; };
    const picture = even(plain(wide, tall)), where = this.texture(gl.RGBA16F, wide, tall, gl.RGBA, gl.HALF_FLOAT, null), chosen = plain(wide, tall), found = plain(width, height), last = even(plain(width, height));
    const past = [0, 1].map(() => even(this.texture(gl.RGBA16F, width, height, gl.RGBA, gl.HALF_FLOAT, null))); this.seen = null;
    const frames = [[picture, where], [chosen], [found], [last], [past[0]], [past[1]]].map(textures => {
      const frame = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, frame); textures.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
      gl.drawBuffers(textures.map((_, i) => gl.COLOR_ATTACHMENT0 + i)); return frame;
    });
    return this.drawn = { width, height, wide, tall, picture, where, chosen, found, last, past, textures: [picture, where, chosen, found, last, ...past], frames };
  }

  /** How far away what was drawn last is, for squares of `grid` pixels, row by row from the top: 1 to 254 for 1 m to 400 m in even steps of its logarithm, 255 for the sky, and 0 where both sides of an edge are in one square. The size of this map, and the map as base64. */
  far(grid) {
    const gl = this.gl, { wide, tall, frames } = this.drawn, all = new Float32Array(wide*tall*4), columns = Math.floor(wide/grid), rows = Math.floor(tall/grid); let out = '';
    gl.bindFramebuffer(gl.FRAMEBUFFER, frames[0]); gl.readBuffer(gl.COLOR_ATTACHMENT1); gl.readPixels(0, 0, wide, tall, gl.RGBA, gl.FLOAT, all); gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (let row = rows; row--;) for (let column = 0; column < columns; column++) {
      let low = 9, high = 0, sum = 0; for (let y = row*grid; y < (row + 1)*grid; y++) for (let x = column*grid; x < (column + 1)*grid; x++) { const i = (y*wide + x)*4, near = all[i + 3] > .5 ? all[i]/all[i + 3] : 0; low = Math.min(low, near); high = Math.max(high, near); sum += near; }
      out += String.fromCharCode(high < 1/400 ? 255 : high > 1.15*low + .001 ? 0 : Math.max(1, Math.min(254, Math.round(1 - Math.log(sum/grid/grid)/Math.log(400)*254))));
    }
    return { map: [columns, rows], far: btoa(out) };
  }

  /** Those who were put, as the car's camera saw them through its lens, on nothing, at half the size of the canvas and in rows from the bottom. The street has to be drawn from there before, without them. */
  layer(camera, now, light) {
    const { gl, drawn } = this, fine = this.smooth(), width = fine.width/2, height = fine.height/2, all = new Uint8Array(width*height*4);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, drawn.shown); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fine.many); gl.viewport(0, 0, fine.width, fine.height); gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 1, 0); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    this.people.draw(camera, this.streets.get(now), drawn.where, drawn.shown, { ...light, bent: true }); gl.disable(gl.DEPTH_TEST); this.joined(fine);
    const small = this.half ??= (() => { const frame = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, frame); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.texture(gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, null), 0); return frame; })();
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fine.one); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, small); gl.blitFramebuffer(0, 0, fine.width, fine.height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, small); gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, all); gl.bindFramebuffer(gl.FRAMEBUFFER, null); return all;
  }

  /** Draws one street, or while a wave runs from `middle` the old one outside of `radius` and the new one inside. `films` are the pictures of the films that show this moment, and without them the street is drawn in 3D. `air` says what is in it: the time, a glow, beams, snow or rain, and whether nothing has moved since the last picture. */
  draw(camera, now, wave = null, look = 'picture', { films = null, time = 0, glow = 0, beam = 0, snow = false, rain = false, still = false, light = {} } = {}) {
    const gl = this.gl, { width, height } = this.canvas, board = this.precise && (films || this.film && this.streets.get(now)?.detail) ? this.board() : null, real = look === 'picture';
    const part = (i, base) => { let sum = 0; for (let f = 1/base; i; i = Math.floor(i/base), f /= base) sum += f*(i%base); return sum - .5; }, n = ++this.count%32 + 1;
    this.jitter = board && !films ? [2*part(n, 2)/board.wide, 2*part(n, 3)/board.tall] : [0, 0];   // after Halton
    const low = board ? { ...camera, focal: camera.focal*board.wide/width, screen: [board.wide, board.tall] } : camera, whole = () => gl.drawArrays(gl.TRIANGLES, 0, 3), show = wave ? Math.min(1, wave.done*1.4) : 0;
    gl.viewport(0, 0, width, height); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(null); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const pictures = films && { count: ['1i', films.layers.length], fresh: ['1i', films.fresh], 'layers[0]': ['1fv', films.layers], 'rises[0]': ['1fv', films.rises], 'shares[0]': ['1fv', films.shares], 'rounds[0]': ['3fv', films.rounds], 'turns[0]': ['Matrix3fv', films.turns], radius: ['1f', wave ? wave.radius : -1] };
    if (films) {
      gl.disable(gl.BLEND); gl.bindFramebuffer(gl.FRAMEBUFFER, board.frames[0]); gl.viewport(0, 0, board.wide, board.tall);
      this.use('FILM', low, { shots: films.pictures, named: this.named ?? this.nothing }, { ...pictures, names: ['1i', this.names ?? 0] }); whole(); gl.viewport(0, 0, width, height); gl.enable(gl.BLEND);
    } else this.built(camera, low, now, wave, show, board);
    const folk = this.people?.list.length, hazy = folk && light.haze > 0; let shown = this.nothing;
    const where = board?.where ?? this.nothing, far = this.parked ? Math.hypot(...this.parked.at.map((v, i) => v - camera.eye[i])) : 0;
    if (board) {
      const seen = this.seen, known = seen && !wave && seen.now === now, to = this.count & 1, picture = films ? board.picture : board.past[to]; gl.disable(gl.BLEND); this.seen = null;
      if (!films) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, board.frames[4 + to]); this.use('SETTLE', camera, { picture: board.last, where, before: board.past[1 - to] }, { most: ['1f', known ? still ? 63 : 9 : 0], still: ['1i', +still], stood: ['3fv', seen?.eye ?? camera.eye], zoomed: ['1f', seen?.focal ?? camera.focal], turned: ['Matrix3fv', seen?.turn ?? new Float32Array(9)] }); whole();
        this.seen = { now, eye: [...camera.eye], focal: camera.focal, turn: [0, 1, 2].flatMap(k => [camera.side[k], camera.up[k], camera.ahead[k]]) };
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, width, height); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, picture); if (glow || hazy) gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, glow || hazy ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR); shown = board.shown = picture;
      this.use('LAST', camera, { picture, where, inks: this.inks ?? this.nothing, shots: films?.pictures ?? this.none }, { count: ['1i', 0], ...pictures, look: ['1i', ['picture', 'depth', 'objects'].indexOf(look)],
        parked: ['1f', this.parked?.much ?? 0], glow: ['1f', real ? glow : 0], beam: ['1f', real && this.parked ? beam*this.parked.much : 0], crisp: ['1f', .17], lamp: ['3fv', this.parked?.at ?? camera.eye], heading: ['2fv', this.parked?.heading ?? [1, 0]] }); whole(); gl.enable(gl.BLEND);
    }
    const fall = (from, to) => {
      if (!real || wave || !(snow || rain)) return; gl.bindVertexArray(null);
      this.use('FALL', camera, { where }, { time: ['1f', time], snow: ['1i', +snow], wind: ['3fv', snow ? [.5, .25, 1.3] : [.9, .4, 8.5]], span: ['2fv', [from, to]], tint: ['3fv', snow ? [.95, .96, 1] : [.8, .84, .9]] }); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, snow ? 7000 : 5000);
    };
    if (far > 1) fall(far, 13);
    if (this.lineCount) { gl.bindVertexArray(this.lineArray); this.use('LINE', camera); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.lineCount); }
    if (this.dotCount) { gl.bindVertexArray(this.dotArray); this.use('DOT', camera, {}, { tint: ['3fv', [1, .2, .15]] }); gl.drawArrays(gl.POINTS, 0, this.dotCount); }
    if (this.faceCount) { gl.bindVertexArray(this.faceArray); this.use('FACE', camera); gl.drawArrays(gl.TRIANGLES, 0, this.faceCount); }
    const cars = this.car ? [...this.ghosts.map(g => ({ ...g, ghost: .9 })), ...(this.parked ? [this.parked] : [])] : [];
    if (this.streets.has(now) && (cars.length || this.limbCount || folk)) {
      const fine = this.smooth(); gl.bindFramebuffer(gl.FRAMEBUFFER, fine.many); gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 1, 0); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
      if (this.limbCount) { gl.bindVertexArray(this.limbArray); this.use('LIMB', camera, { where }, { time: ['1f', time] }); gl.drawArraysInstanced(gl.TRIANGLES, 0, 504, this.limbCount); }
      if (folk) this.people.draw(camera, this.streets.get(now), where, shown, { ...light, heading: this.parked?.heading ?? light.heading });
      for (const car of cars) this.drive(camera, now, car, where, time);
      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.bindVertexArray(null);
      this.joined(fine);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); this.use('OVER', camera, { picture: fine.picture }); whole();
    }
    fall(.8, far > 1 ? far - 2 : 13); gl.bindVertexArray(null);
  }

  /** The streets as they were built in 3D, step by step: their Gaussians, and on them the detail of the key frames. */
  built(camera, low, now, wave, show, board) {
    const gl = this.gl, { width, height } = this.canvas, usual = ['1f', camera.focal*this.canvas.clientWidth/width], whole = () => gl.drawArrays(gl.TRIANGLES, 0, 3); gl.enable(gl.BLEND);
    (wave ? [[wave.from, false], [now, true]] : [[now, true]]).filter(([name]) => this.streets.has(name)).forEach(([name, inside], i) => {
      const street = this.streets.get(name); gl.bindFramebuffer(gl.FRAMEBUFFER, board?.frames[0] ?? null);
      if (board) { gl.viewport(0, 0, board.wide, board.tall); gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]); }
      if (!i) { gl.bindVertexArray(null); this.use('AROUND', low, { around: street.around, next: this.streets.get(now).around }, { show: ['1f', show] }); whole(); }
      if (street.drawn) {
        gl.bindVertexArray(street.array);
        this.use('GAUSSIAN', low, { words: street.words, chunks: street.chunks, things: street.table }, { near: ['1f', camera.near ?? 0], radius: ['1f', wave ? wave.radius : -1], middle: ['3fv', wave?.middle ?? camera.eye], inside: ['1i', +inside] });
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, street.drawn);
      }
      if (!board || !street.detail) return;
      if (street.finer) for (const k of street.got) if (street.sharp[k] < 1) { street.sharp[k] = Math.min(1, street.sharp[k] + .08); this.onorder?.(true); }
      const textures = { picture: board.picture, where: board.where, now: this.now, then: this.then, bend: this.bend, far: street.far }, more = { ...this.film, usual, skies: ['1f', 1 - show], plain: ['1i', +!!this.plain] };
      gl.bindVertexArray(null); gl.disable(gl.BLEND); gl.bindFramebuffer(gl.FRAMEBUFFER, board.frames[1]); this.use('CHOOSE', low, textures, more); whole();
      gl.viewport(0, 0, width, height); gl.bindFramebuffer(gl.FRAMEBUFFER, board.frames[2]);
      this.use('DETAIL', camera, { ...textures, chosen: board.chosen, detail: street.detail, finer: street.finer ?? this.none }, { ...more, 'sharp[0]': ['1fv', street.sharp ?? new Float32Array(KEYS)] }); whole();
      gl.enable(gl.BLEND); gl.bindFramebuffer(gl.FRAMEBUFFER, board.frames[3]); this.use('MIX', camera, { picture: board.picture, found: board.found, where: board.where, laid: street.laid ?? this.nothing, level: street.level ?? this.nothing },
        { ...street.plot, grid: ['1i', Math.max(1, Math.round(width/board.wide))], paved: ['1f', +(!this.plain && !!street.laid)], front: ['4fv', wave ? [...wave.middle, wave.radius] : [0, 0, 0, -1]] }); whole();
    });
  }
}
