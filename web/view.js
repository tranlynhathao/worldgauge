// Draws a stretch of road from its LiDAR points and paints them with the generated video: every point is sent
// through the car's lens into the picture and takes the colour it finds there, unless something stands before it.

const SHARED = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp usampler2D;
uniform sampler2D poses, radii;   // a row per object, three texels a frame; pixels from the centre by angle
uniform int frame;
uniform vec3 low; uniform float grain;
uniform vec2 centre, cropped, size; uniform vec3 skew; uniform float scale, most;

vec3 place(int thing, vec3 p) {
  vec4 q = vec4(p, 1);
  return vec3(dot(texelFetch(poses, ivec2(frame*3, thing), 0), q), dot(texelFetch(poses, ivec2(frame*3+1, thing), 0), q),
              dot(texelFetch(poses, ivec2(frame*3+2, thing), 0), q));
}
bool labelled(int thing) { return texelFetch(poses, ivec2(frame*3, thing), 0).w < 1e8; }
vec3 world(uvec3 steps, uint thing) {
  vec3 p = low + grain * vec3(steps);
  return thing == 0u ? p : place(int(thing), p);
}
vec3 toCamera(vec3 p) {
  vec4 a = texelFetch(poses, ivec2(frame*3, 0), 0), b = texelFetch(poses, ivec2(frame*3+1, 0), 0), c = texelFetch(poses, ivec2(frame*3+2, 0), 0);
  vec3 d = p - vec3(a.w, b.w, c.w);
  return d.x*a.xyz + d.y*b.xyz + d.z*c.xyz;
}
// The place in the picture, from 0 to 1; outside of it when the lens does not reach that far.
vec2 picture(vec3 c) {
  float side = length(c.xy), angle = atan(side, c.z);
  if (angle >= most) return vec2(-1);
  float at = angle / most * float(textureSize(radii, 0).x - 1); int i = int(at);
  float r = mix(texelFetch(radii, ivec2(i, 0), 0).r, texelFetch(radii, ivec2(i+1, 0), 0).r, at - float(i));
  vec2 v = side > 0. ? c.xy / side * r : vec2(0);
  return ((centre + vec2(skew.x*v.x + skew.y*v.y, skew.z*v.x + v.y)) * scale - cropped) / size;
}`;

const POINT = `
layout(location=0) in uvec3 steps; layout(location=1) in uvec2 more; layout(location=2) in uint paint;`;

const DEPTH = [`${SHARED}${POINT}
void main() {
  gl_Position = vec4(2, 2, 2, 1); gl_PointSize = 1.;
  if (more.x > 0u && !labelled(int(more.x))) return;
  vec3 c = toCamera(world(steps, more.x)); vec2 p = picture(c); float far = length(c);
  if (p.x < 0.) return;
  gl_Position = vec4(p*2.-1., far/60.-1., 1); gl_PointSize = clamp(60./far, 1.5, 14.);
}`, `#version 300 es
precision highp float; void main() {}`];

const PAINT = [`${SHARED}${POINT}
uniform sampler2D video, depth; uniform bool fresh;
flat out uint painted;
void main() {
  painted = fresh ? 0u : paint;
  if (more.x > 0u && !labelled(int(more.x))) return;
  vec3 c = toCamera(world(steps, more.x)); vec2 p = picture(c); float far = length(c);
  if (p.x < 0. || p.y < 0. || p.x > 1. || p.y > 1.) return;
  if (far < 6.) return;   // the car's own bonnet is in the picture there
  if (far > (textureLod(depth, p, 0.).r * 2.) * 60. + .25 + .02*far) return;
  uvec3 c8 = uvec3(textureLod(video, p, 0.).rgb*255. + .5); painted = c8.r | c8.g << 8 | c8.b << 16 | 255u << 24;
}`, `#version 300 es
precision highp float; void main() {}`];

const CLOUD = [`${SHARED}${POINT}
uniform mat4 view; uniform float dot_; uniform usampler2D marks; uniform vec3 bare, missing;
out vec3 colour;
void main() {
  gl_Position = vec4(2, 2, 2, 1); gl_PointSize = 1.;
  if (more.x > 0u && !labelled(int(more.x))) return;
  gl_Position = view * vec4(world(steps, more.x), 1);
  uint mark = texelFetch(marks, ivec2(int(more.x), 0), 0).r;
  vec4 p = vec4(uvec4(paint, paint >> 8, paint >> 16, paint >> 24) & 255u)/255.; float bright = float(more.y)/255.;
  colour = p.a > 0. ? p.rgb : bare * (.55 + .6*bright);
  if (mark == 1u) colour = missing * (.75 + .5*bright);
  gl_PointSize = clamp(dot_ * (mark == 1u ? 1.5 : 1.) / gl_Position.w, 1.2, 40.);
}`, `#version 300 es
precision highp float; in vec3 colour; out vec4 o;
void main() { vec2 d = gl_PointCoord - .5; if (dot(d, d) > .25) discard; o = vec4(colour, 1); }`];

// Lines a few pixels wide: each is a quad between two ends.
const LINES = [`${SHARED}
layout(location=0) in vec3 a; layout(location=1) in vec3 b; layout(location=2) in vec4 tint; layout(location=3) in vec2 kind;
uniform mat4 view; uniform vec2 screen;
out vec4 colour;
void main() {
  colour = tint; gl_Position = vec4(2, 2, 2, 1); int thing = int(kind.x);
  if (thing > 0 && !labelled(thing)) return;
  vec4 p = view * vec4(thing > 0 ? place(thing, a) : a, 1), q = view * vec4(thing > 0 ? place(thing, b) : b, 1);
  if (p.w < .2 && q.w < .2) return;
  if (p.w < .2) p = mix(p, q, (.2-p.w)/(q.w-p.w)); else if (q.w < .2) q = mix(q, p, (.2-q.w)/(p.w-q.w));
  vec2 along = normalize((q.xy/q.w - p.xy/p.w) * screen + 1e-6), side = vec2(-along.y, along.x) * kind.y / screen;
  vec4 end = gl_VertexID < 2 ? p : q; end.xy += (gl_VertexID % 2 == 0 ? side : -side) * end.w; end.z -= .0004*end.w;
  gl_Position = end;
}`, `#version 300 es
precision highp float; in vec4 colour; out vec4 o; void main() { o = colour; }`];

// The sky, and the colour of the road where no point was measured.
const GROUND = [`#version 300 es
precision highp float; out vec2 at;
void main() { at = vec2(gl_VertexID & 1, gl_VertexID >> 1)*4. - 1.; gl_Position = vec4(at, 1, 1); }`, `#version 300 es
precision highp float; in vec2 at; uniform vec3 ahead, right, up, sky, road; out vec4 o;
void main() { float rise = normalize(ahead + at.x*right + at.y*up).z; o = vec4(mix(road, sky, smoothstep(-.12, .01, rise)), 1); }`];

const EDGES = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
export const corners = ([l, w, h]) => [...Array(8)].map((_, i) => [(i & 1 ? .5 : -.5)*l, (i & 2 ? .5 : -.5)*w, (i & 4 ? .5 : -.5)*h]);
export const edges = size => { const c = corners(size); return EDGES.map(([i, j]) => [c[i], c[j]]); };

const ANGLE = .85;   // from the bottom of the view to its top
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const unit = a => { const n = Math.hypot(...a); return a.map(v => v/n); };

/** A column-major matrix that looks from `eye` to `target` with the world's z up. */
export function look(eye, target, aspect, angle = ANGLE, near = .2, far = 400) {
  const f = unit(target.map((v, i) => v - eye[i])), r = unit(cross(f, [0, 0, 1])), u = cross(r, f), k = 1/Math.tan(angle/2);
  const rows = [[...r, -dot(r, eye)].map(v => v*k/aspect), [...u, -dot(u, eye)].map(v => v*k)];
  const d = [...f, -dot(f, eye)], z = d.map(v => v*(far+near)/(far-near)); z[3] -= 2*far*near/(far-near);
  rows.push(z, d);
  return new Float32Array([0, 1, 2, 3].flatMap(c => rows.map(row => row[c])));
}

/** The same lens as in the shaders, for what is drawn over the video. */
export class Lens {
  constructor(lens, size) { Object.assign(this, lens); this.size = size; }
  project([x, y, z]) {
    const side = Math.hypot(x, y), angle = Math.atan2(side, z);
    if (angle >= this.most) return null;
    const at = angle/this.most*(this.radius.length - 1), i = Math.floor(at), r = this.radius[i] + (this.radius[i+1] - this.radius[i])*(at - i);
    const [u, v] = side ? [x/side*r, y/side*r] : [0, 0], [c, d, e] = this.skew;
    return [(this.centre[0] + c*u + d*v)*this.scale - this.cropped[0], (this.centre[1] + e*u + v)*this.scale - this.cropped[1]];
  }
}

export class View {
  constructor(canvas, stage, points, poses) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser has no WebGL 2');
    this.canvas = canvas; this.stage = stage; this.count = stage.points.count; this.fresh = true;
    this.programs = {
      depth: this.program(DEPTH), paint: this.program(PAINT, ['painted']), cloud: this.program(CLOUD), lines: this.program(LINES), ground: this.program(GROUND),
    };
    const plain = Float32Array.from(poses, v => Number.isNaN(v) ? 1e9 : v);
    this.poses = this.texture(gl.RGBA32F, stage.frames*3, stage.objects.length + 1, gl.RGBA, gl.FLOAT, plain);
    this.radii = this.texture(gl.R32F, stage.lens.radius.length, 1, gl.RED, gl.FLOAT, new Float32Array(stage.lens.radius));
    this.marks = this.texture(gl.R8UI, 256, 1, gl.RED_INTEGER, gl.UNSIGNED_BYTE, new Uint8Array(256));
    this.video = this.texture(gl.RGBA8, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4), gl.LINEAR);
    this.depth = this.texture(gl.DEPTH_COMPONENT32F, 640, 352, gl.DEPTH_COMPONENT, gl.FLOAT, null);
    this.target = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depth, 0); gl.drawBuffers([gl.NONE]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const cloud = this.buffer(points, gl.STATIC_DRAW);
    this.paints = [0, 1].map(() => this.buffer(this.count*4, gl.DYNAMIC_COPY));
    this.clouds = this.paints.map(paint => {
      const array = gl.createVertexArray(); gl.bindVertexArray(array);
      gl.bindBuffer(gl.ARRAY_BUFFER, cloud);
      gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 3, gl.UNSIGNED_SHORT, 8, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribIPointer(1, 2, gl.UNSIGNED_BYTE, 8, 6);
      gl.bindBuffer(gl.ARRAY_BUFFER, paint); gl.enableVertexAttribArray(2); gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 4, 0);
      return array;
    });
    this.feedback = gl.createTransformFeedback();
    this.lineBuffer = gl.createBuffer(); this.lineArray = gl.createVertexArray(); this.lineCount = 0;
    gl.bindVertexArray(this.lineArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
    [[3, 0], [3, 12], [4, 24], [2, 40]].forEach(([n, at], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 48, at); gl.vertexAttribDivisor(i, 1); });
    gl.bindVertexArray(null);
  }

  program([vertex, fragment], captured) {
    const gl = this.gl, program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind); gl.shaderSource(shader, text); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    if (captured) gl.transformFeedbackVaryings(program, captured, gl.INTERLEAVED_ATTRIBS);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    const at = {};
    for (let i = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i--;) { const { name } = gl.getActiveUniform(program, i); at[name] = gl.getUniformLocation(program, name); }
    return { program, at };
  }

  texture(inside, width, height, format, type, data, filter = this.gl.NEAREST) {
    const gl = this.gl, texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texImage2D(gl.TEXTURE_2D, 0, inside, width, height, 0, format, type, data);
    for (const [name, value] of [['MIN_FILTER', filter], ['MAG_FILTER', filter], ['WRAP_S', gl.CLAMP_TO_EDGE], ['WRAP_T', gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + name], value);
    return texture;
  }

  buffer(data, usage) { const gl = this.gl, buffer = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data, usage); return buffer; }

  use(name, frame, more = {}) {
    const gl = this.gl, { program, at } = this.programs[name], { lens, points, size } = this.stage; gl.useProgram(program);
    [['poses', this.poses], ['radii', this.radii], ['video', this.video], ['depth', this.depth], ['marks', this.marks]].forEach(([key, texture], unit) => {
      if (at[key] === undefined) return;
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, texture); gl.uniform1i(at[key], unit);
    });
    const set = (key, kind, value) => at[key] !== undefined && (kind.startsWith('Matrix') ? gl['uniform' + kind](at[key], false, value) : gl['uniform' + kind](at[key], value));
    set('frame', '1i', frame); set('low', '3fv', points.low); set('grain', '1f', points.step);
    set('centre', '2fv', lens.centre); set('cropped', '2fv', lens.cropped); set('size', '2fv', size); set('skew', '3fv', lens.skew);
    set('scale', '1f', lens.scale); set('most', '1f', lens.most);
    for (const [key, [kind, value]] of Object.entries(more)) set(key, kind, value);
    return at;
  }

  /** Which objects are shown as missing: a number for each, 1 if it is. */
  mark(marks) { const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, this.marks); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, marks.length, 1, gl.RED_INTEGER, gl.UNSIGNED_BYTE, marks); }

  /** Lines as [from, to, colour with alpha, object or 0, pixels wide]. */
  lines(list) {
    const gl = this.gl; this.lineCount = list.length; gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list.flatMap(([a, b, tint, thing, width]) => [...a, ...b, ...tint, thing, width])), gl.DYNAMIC_DRAW);
  }

  /** Takes the colours of this frame of the video. */
  paint(picture, frame) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.video); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    gl.bindVertexArray(this.clouds[0]); gl.bindFramebuffer(gl.FRAMEBUFFER, this.target); gl.viewport(0, 0, 640, 352);
    gl.enable(gl.DEPTH_TEST); gl.clear(gl.DEPTH_BUFFER_BIT); this.use('depth', frame); gl.drawArrays(gl.POINTS, 0, this.count);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.use('paint', frame, { fresh: ['1i', +this.fresh] }); this.fresh = false;
    gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this.feedback); gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, this.paints[1]);
    gl.enable(gl.RASTERIZER_DISCARD); gl.beginTransformFeedback(gl.POINTS); gl.drawArrays(gl.POINTS, 0, this.count); gl.endTransformFeedback(); gl.disable(gl.RASTERIZER_DISCARD);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null); gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    this.paints.reverse(); this.clouds.reverse();
  }

  draw(frame, eye, target, sky, road, missing) {
    const gl = this.gl, { width, height } = this.canvas, view = look(eye, target, width/height), tall = Math.tan(ANGLE/2);
    const ahead = unit(target.map((v, i) => v - eye[i])), right = unit(cross(ahead, [0, 0, 1])), up = cross(right, ahead);
    gl.viewport(0, 0, width, height); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(null);
    this.use('ground', frame, { ahead: ['3fv', ahead], right: ['3fv', right.map(v => v*tall*width/height)], up: ['3fv', up.map(v => v*tall)], sky: ['3fv', sky], road: ['3fv', road] });
    gl.drawArrays(gl.TRIANGLES, 0, 3); gl.enable(gl.DEPTH_TEST); gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.bindVertexArray(this.clouds[0]); this.use('cloud', frame, { view: ['Matrix4fv', view], dot_: ['1f', height*.16], bare: ['3fv', road.map(v => .12 + v)], missing: ['3fv', missing] });
    gl.drawArrays(gl.POINTS, 0, this.count);
    if (this.lineCount) {
      gl.bindVertexArray(this.lineArray); this.use('lines', frame, { view: ['Matrix4fv', view], screen: ['2fv', [width, height]] });
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.lineCount); gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
  }
}
