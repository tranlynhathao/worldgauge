import { Scene, load } from './street.js';
import { Chart } from './chart.js';
import { Shots, pieces } from './shots.js';
import { Lens, corners, edges, walker, rider } from './shapes.js';
import { People } from './people.js';

const $ = id => document.getElementById(id);
const NAMES = { Foggy: 'Fog', Golden_hour: 'Golden', Morning: 'Morning', Night: 'Night', Rainy: 'Rain', Snowy: 'Snow', Sunny: 'Sun' };
const KINDS = { Person: 'Person', Rider: 'Rider', Automobile: 'Car', Heavy_truck: 'Truck', Bus: 'Bus', Trailer: 'Trailer', Other_vehicle: 'Vehicle', Train_or_tram_car: 'Tram', Trolley_bus: 'Trolley bus' };
const WHEN = { Foggy: 'in fog', Golden_hour: 'in golden light', Morning: 'in the morning', Night: 'at night', Rainy: 'in the rain', Snowy: 'in the snow', Sunny: 'in the sun' };
const STATES = { drawn: 'found', 'at times': 'partly', missing: 'gone', unclear: 'unclear' }, LEVELS = { found: 'found', partly: 'there at times', gone: 'missing', either: 'one of two is missing', unclear: 'cannot be told' }, KEYS = Array.from({ length: 18 }, (_, i) => Math.round(i*120/17));
const level = look => look?.either ? 'either' : STATES[look?.state] ?? 'found', INKS = { found: '#2fd576', partly: '#ffb52e', gone: '#ff4136', unclear: '#fff' };
const PAPER = { found: [.2, .86, .48], partly: [1, .71, .2], gone: [1, .2, .15], unclear: [.74, .78, .85] };   // the same for what lies in the street
const alive = o => o.kind === 'Person' || o.kind === 'Rider';
const clamp = (v, low, high) => Math.min(high, Math.max(low, v)), smooth = t => { t = clamp(t, 0, 1); return t*t*(3 - 2*t); };
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, small = matchMedia('(max-width: 860px)').matches;
// How each camera hangs: metres behind what it looks at, how far that is ahead of the car, and the angle down. The one that
// follows stays low, close to where the video was filmed from. The driver looks up as far as the video needs to fill the view.
const CAMERAS = { follow: { away: 11.5, ahead: 3.5, pitch: .145, low: -.45 }, drive: { away: 0, ahead: 0, pitch: -.175, low: 0 }, above: { away: 56, ahead: 13, pitch: .96, low: -1.5 } };

// What the viewer adds to a weather: a glow around its lamps, the beams of the car, and what falls.
// How the people who are put into a street are lit: how much light there is, how hard it comes from one side, and what the air takes of them a metre.
const LIGHT = { Sunny: { bright: .95, warm: .8 }, Morning: { bright: .85, warm: .4 }, Golden_hour: { bright: .85, warm: .5 }, Foggy: { bright: .85, haze: .02 }, Rainy: { bright: .7, haze: .004 }, Snowy: { bright: .75, haze: .008 }, Night: { bright: .6, warm: .06 } };
const AIR = { Night: { glow: .9, beam: 1 }, Foggy: { glow: .25, beam: .3 }, Rainy: { glow: .35, beam: .4, rain: true }, Snowy: { glow: .3, beam: .3, snow: true } };

const percent = share => `${(100*share).toFixed(0)}\u202f%`;

async function get(url, kind) { const reply = await fetch(url); if (!reply.ok) throw new Error(`${url}: ${reply.status}`); return reply[kind](); }

async function start() {
  const [streets, tally] = await Promise.all(['list', 'weather'].map(name => get(`stages/${name}.json`, 'json'))), wanted = new URLSearchParams(location.search);
  const street = streets.find(s => s.name === wanted.get('street')) ?? streets[0], folder = `stages/${street.name}/`;
  for (const { name, title } of streets) $('street').append(new Option(title, name, false, name === street.name));
  $('street').onchange = e => { location.search = '?street=' + e.target.value; };
  const [stage, packed] = await Promise.all([get(folder + 'stage.json', 'json'), get(folder + 'poses.bin', 'arrayBuffer')]);
  const poses = new Float32Array(packed), origin = [poses[3], poses[7], poses[11]], last = stage.frames - 1;
  for (let i = 0; i < poses.length; i += 12) for (let k = 0; k < 3; k++) poses[i + 4*k + 3] -= origin[k];

  /** Where a thing is between two frames, as a 3 x 4 matrix, or null while it has no label. Row 0 is the camera. */
  function pose(row, at = state.at) {
    const i = Math.min(last, Math.floor(at)), t = at - i, a = (row*stage.frames + i)*12, b = i < last ? a + 12 : a;
    if (Number.isNaN(poses[a])) return null; if (!t || Number.isNaN(poses[b])) return poses.slice(a, a + 12);
    return Float32Array.from({ length: 12 }, (_, k) => poses[a + k] + (poses[b + k] - poses[a + k])*t);
  }
  const put = (m, p) => [0, 1, 2].map(i => m[4*i]*p[0] + m[4*i + 1]*p[1] + m[4*i + 2]*p[2] + m[4*i + 3]);

  const scene = new Scene($('world')), alone = wanted.has('photograph'), raw = alone || wanted.has('raw'), lens = new Lens(stage.lens, stage.size);
  scene.wheels('car.gz').then(() => { dirty = true; }, () => {});   // without it the street is still there
  const dressed = (!raw || wanted.get('photograph') === 'people') && get('people.pack', 'arrayBuffer').then(async bytes => { const people = new People(scene, bytes); await people.ready; scene.people = people; refresh(); }).catch(() => {});   // until then, figures of tubes
  const way = Array.from({ length: 14 }, (_, i) => { const m = pose(0, i*last/13); return [m[3], m[7]]; });
  const rows = new Map(stage.objects.map((o, i) => [o.id, i + 1]));
  const asked = stage.objects.map((o, i) => ({ ...o, row: i + 1, edges: edges(o.size), corners: corners(o.size) })).filter(o => o.asked).sort((a, b) => a.near - b.near);
  const folk = asked.filter(alive);   // everybody has their own clothes
  // Where the only figure is that of a neighbour, one of the two is missing.
  for (const o of asked) for (const [w, a] of Object.entries(o.asked)) a.either = a.state === 'unclear' && asked.find(n => n.id === a.rival)?.asked[w]?.state === 'drawn';
  const state = { weather: null, at: 0, playing: false, pace: 1, mode: 'drive', pull: 5, look: 'picture', chosen: null, yaw: 0, tilt: 0, zoom: 1, side: 0, lean: 0, back: false, red: 1, keys: new Set() };   // `red` from 1 to 0: how much those who are missing look it
  scene.filmed(stage.lens, stage.size, Float32Array.from({ length: (stage.objects.length + 1)*KEYS.length*12 }, (_, n) => {   // from a thing to the camera at a key frame
    const row = n/KEYS.length/12 | 0, key = KEYS[(n/12 | 0) % KEYS.length], i = (n/4 | 0) % 3, k = n % 4, eye = pose(0, key), m = row ? pose(row, key) : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    return m ? [0, 1, 2].reduce((sum, j) => sum + eye[4*j + i]*(m[4*j + k] - (k === 3 ? eye[4*j + 3] : 0)), 0) : 0;
  }));
  /** Where everything is at a time, in the same rows, and NaN for what has no label then. */
  const places = at => { const all = new Float32Array((stage.objects.length + 1)*12).fill(NaN); all.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]); for (let row = 1; row <= stage.objects.length; row++) { const m = pose(row, at); if (m) all.set(m, row*12); } return all; };
  // The films of a weather: what the driver sees, which is the video, and repaired views from behind the car and from both sides of there.
  const shots = new Shots(scene.gl, small ? 8 : 12, places, () => { dirty = true; });
  const gone = o => level(o.asked[state.weather]) === 'gone', either = o => level(o.asked[state.weather]) === 'either';
  /** How many should be in the video of a weather and are not. Of two who go side by side one can be missing. */
  const lost = weather => asked.filter(o => ['gone', 'either'].includes(level(o.asked[weather])));
  // The way of the car, and on from its end straight ahead. How close somebody comes to it counts only where the car has not been yet.
  const road = Array.from({ length: stage.frames + 12 }, (_, i) => { const m = pose(0, Math.min(i, last)), n = Math.hypot(m[2], m[6]), on = 3*Math.max(0, i - last); return [m[3] + m[2]/n*on, m[7] + m[6]/n*on]; });
  function beyond(o, at = state.at) {   // the place on the way of the car that is closest to somebody, and how far that is
    const m = pose(o.row, at); let best = null; if (!m) return best;
    for (let i = Math.floor(at); i < road.length - 1; i++) {
      const [a, b] = [road[i], road[i + 1]], d = [b[0] - a[0], b[1] - a[1]], t = clamp(((m[3] - a[0])*d[0] + (m[7] - a[1])*d[1])/Math.max(d[0]**2 + d[1]**2, 1e-9), 0, 1), place = [a[0] + d[0]*t, a[1] + d[1]*t], away = Math.hypot(m[3] - place[0], m[7] - place[1]);
      if (!best || away < best.away) best = { away, place };
    }
    return best;
  }
  for (const o of asked) o.beside = Math.min(...Array.from({ length: Math.ceil(stage.frames/4) }, (_, i) => beyond(o, 4*i)?.away ?? Infinity));
  let wave = null, dirty = true, camera = null;
  let pace = 34, going = false;   // milliseconds from one picture of the screen to the next, measured while nothing is drawn yet
  requestAnimationFrame(function tick(last) { if (!going) requestAnimationFrame(time => { pace = Math.min(pace, time - last); tick(time); }); });

  // The points that the real car's LiDAR measured on every road user, in the frame of its box.
  const dots = new Map();
  get(folder + 'points.bin', 'arrayBuffer').then(bytes => {
    const view = new DataView(bytes), lists = new Map();
    for (let i = 0; i < stage.points.count; i++) {
      const row = view.getUint8(i*8 + 6), list = lists.get(row) ?? lists.set(row, []).get(row);
      for (let k = 0; k < 3; k++) list.push(stage.points.low[k] + view.getUint16(i*8 + 2*k, true)*stage.points.step);
    }
    for (const [row, list] of lists) dots.set(row, list); say(); dirty = true;
  }).catch(error => console.warn(error));

  // ------------------------------------------------------------ the video

  // The browser plays it by itself, so that it runs evenly even when this page is busy, and only the outlines are drawn here.
  const paper = $('marks').getContext('2d'), videos = {};
  let screen = null, leads = null;   // the video to show, and the same while it keeps the time: it cannot be moved without a jerk
  const video = weather => videos[weather] ??= (async () => {
    const element = document.createElement('video');
    Object.assign(element, { muted: true, playsInline: true, loop: true, preload: 'auto', src: URL.createObjectURL(await get(folder + weather + '.mp4', 'blob')) }); element.setAttribute('aria-label', 'The generated video, with a green box around each road user who was found and a red one where somebody is missing');
    await new Promise((done, fail) => { element.onloadeddata = done; element.onerror = () => fail(new Error(`The ${weather} video cannot be played`)); });
    return element;
  })();
  /** The look taken closest to this frame, if it is close enough to say anything about it. */
  const nearest = (looks, frame) => { const far = looks.map(([at]) => Math.abs(at - frame)), least = Math.min(...far); return least <= 2 ? far.indexOf(least) : -1; };
  /** How far what was found lies from where it should be, between the frames that were looked at. */
  function offset(a, frame) {
    const known = a.looks.map(([at], i) => [at, a.boxes[i]]).filter(([, box]) => box), before = known.findLast(([at]) => at <= frame) ?? known[0], after = known.find(([at]) => at >= frame) ?? known.at(-1);
    const t = after[0] > before[0] ? (frame - before[0])/(after[0] - before[0]) : 0; return before[1].map((v, k) => v + (after[1][k] - v)*t);
  }
  const moment = () => (Math.min(state.at, last) + .5)/stage.rate;
  async function show(next) {
    const goes = () => Math.abs(next.currentTime - moment()) > .02 && new Promise(done => { next.onseeked = done; next.currentTime = moment(); });
    await goes(); screen?.pause(); $('video').replaceChildren(next); screen = next; dirty = true;
  }
  function film() {
    if (!screen) return; const off = Math.abs(screen.currentTime - moment());
    if (!state.playing || leads !== screen) { if (off > (state.playing ? .3 : .02) && !screen.seeking) screen.currentTime = moment(); leads = state.playing && off <= .3 ? screen : null; }
    if (state.playing === screen.paused) state.playing ? screen.play().catch(() => {}) : screen.pause();
    if (screen.playbackRate !== state.pace) screen.playbackRate = state.pace;
    const frame = clamp(Math.floor(screen.currentTime*stage.rate), 0, last), eye = pose(0, frame);
    paper.clearRect(0, 0, 1280, 704); paper.lineJoin = 'round';
    for (const o of asked) {   // only while the road user should be in plain view: around whoever is there, or where nobody is
      const m = pose(o.row, frame), chosen = state.chosen === o, a = o.asked[state.weather], i = a ? nearest(a.looks, frame) : -1; if (!m || i < 0) continue;
      const there = a.looks[i][1], ink = there ? 'found' : there === false && a.state !== 'drawn' ? STATES[a.state] : 'unclear'; if (ink === 'unclear' && !chosen) continue;
      const seen = p => { const d = put(m, p).map((v, k) => v - eye[4*k + 3]); return [0, 1, 2].map(i => d[0]*eye[i] + d[1]*eye[4 + i] + d[2]*eye[8 + i]); };
      const at = o.edges.flatMap(([a, b]) => Array.from({ length: 7 }, (_, i) => lens.project(seen(a.map((v, k) => v + (b[k] - v)*i/6))))).filter(Boolean); if (!at.length) continue;
      const [x, y] = [0, 1].map(k => at.map(p => p[k])), box = [Math.min(...x), Math.min(...y), Math.max(...x), Math.max(...y)], tall = box[3] - box[1];
      const [left, top, right, bottom] = there ? box.map((v, k) => v + offset(a, frame)[k]*tall) : box;
      paper.strokeStyle = INKS[ink]; paper.lineWidth = chosen ? 7 : 4; paper.setLineDash(ink === 'unclear' ? [12, 9] : []); paper.strokeRect(left, top, right - left, bottom - top);
    }
  }

  // ------------------------------------------------------------ the camera

  const view = { ...CAMERAS[state.mode], yaw: 0, tilt: 0, aim: null, off: [0, 0, 0], to: null, drop: 0 };
  /** The car, moved sideways if somebody steers it. */
  function car() {
    const c = pose(0), heading = Math.atan2(c[6], c[2]);
    return { heading, pitch: Math.asin(clamp(-c[10], -1, 1)), at: [c[3] + Math.sin(heading)*state.side, c[7] - Math.cos(heading)*state.side, c[11]] };
  }
  function move(seconds) {
    const goal = CAMERAS[state.mode], near = 1 - Math.exp(-seconds*state.pull), me = car(), chosen = state.chosen && pose(state.chosen.row);
    const steer = (state.keys.has('right') ? 1 : 0) - (state.keys.has('left') ? 1 : 0);
    state.lean += (steer*.16 - state.lean)*(1 - Math.exp(-seconds*4)); state.side = clamp(state.side + state.lean*seconds*18, -3.4, 3.4);
    for (const key of ['away', 'ahead', 'pitch', 'low']) view[key] += (goal[key]*(key === 'away' ? state.zoom : 1) - (state.mode === 'above' && key === 'ahead' && canvas.clientWidth < 700 ? 9 : 0) - view[key])*near;
    if (chosen && state.mode !== 'drive') { view.away += ((state.mode === 'above' ? 17 : 8)*state.zoom - view.away)*near; view.ahead += (0 - view.ahead)*near; }
    view.yaw += (state.yaw - view.yaw)*(1 - Math.exp(-seconds*14)); view.tilt += (state.tilt - view.tilt)*(1 - Math.exp(-seconds*14));
    const ahead = [Math.cos(me.heading), Math.sin(me.heading)];
    const aim = chosen && state.mode !== 'drive' ? [chosen[3], chosen[7], chosen[11]] : [me.at[0] + ahead[0]*view.ahead, me.at[1] + ahead[1]*view.ahead, me.at[2] + view.low];
    // Where the camera looks goes over to something else step by step, but stays with what it follows, however fast that moves.
    const to = state.mode === 'drive' ? 'drive' : state.chosen ? state.chosen.row : 'car'; view.off = !view.aim || to === 'drive' ? [0, 0, 0] : to === view.to ? view.off.map(v => v*Math.exp(-seconds*9)) : view.aim.map((v, i) => v - aim[i]);
    view.to = to; view.aim = aim.map((v, i) => v + view.off[i]);
    let yaw = me.heading - view.yaw - state.lean*(state.mode === 'drive' ? .9 : .4);
    if (chosen && state.mode === 'drive') yaw = Math.atan2(chosen[7] - me.at[1], chosen[3] - me.at[0]) - view.yaw;
    // On a phone the buttons cover the lower part of the picture, so the camera looks further down, from the same place.
    view.drop += ((canvas.clientWidth < 700 ? { follow: chosen ? 0 : .11, drive: .17 }[state.mode] ?? 0 : 0) - view.drop)*near;
    const pitch = clamp(view.pitch + view.tilt + (state.mode === 'drive' ? me.pitch : 0), -.5, 1.45), toward = down => [Math.cos(down)*Math.cos(yaw), Math.cos(down)*Math.sin(yaw), -Math.sin(down)];
    const dir = toward(pitch + view.drop), back = toward(pitch), side = [Math.sin(yaw), -Math.cos(yaw), 0];
    const up = [side[1]*dir[2] - side[2]*dir[1], side[2]*dir[0] - side[0]*dir[2], side[0]*dir[1] - side[1]*dir[0]];
    const { width, height } = scene.canvas;
    return { side, up, ahead: dir, eye: view.aim.map((v, i) => v - back[i]*view.away), near: view.away*(chosen ? .8 : .55), focal: 1.025*Math.max(height/2/Math.tan(.5), width/2/Math.tan(.78)) };   // a little closer than the pictures, so that these reach over the rim
  }
  /** Where the camera will probably be during the next frames, if it goes on with what it follows. After the last comes the first. */
  function soon(count) {
    const row = state.mode !== 'drive' && state.chosen ? state.chosen.row : 0, a = pose(row);
    return !a ? [] : Array.from({ length: count }, (_, k) => {
      const at = (state.at + k + 1)%last, b = pose(row, at) ?? a, by = Math.atan2(b[6], b[2]) - Math.atan2(a[6], a[2]), spun = ([x, y, z]) => row ? [x, y, z] : [x*Math.cos(by) - y*Math.sin(by), x*Math.sin(by) + y*Math.cos(by), z];
      return { at, eye: spun([3, 7, 11].map((n, i) => camera.eye[i] - a[n])).map((v, i) => v + b[4*i + 3]), ahead: spun(camera.ahead) };
    });
  }
  const onScreen = p => {
    const d = p.map((v, i) => v - camera.eye[i]), along = v => d[0]*v[0] + d[1]*v[1] + d[2]*v[2], z = along(camera.ahead); if (z < .3) return null;
    const k = scene.canvas.clientWidth/scene.canvas.width; return [(along(camera.side)/z*camera.focal + scene.canvas.width/2)*k, (scene.canvas.height/2 - along(camera.up)/z*camera.focal)*k, z];
  };

  // ------------------------------------------------------------ what is drawn

  function arrange(name) {
    let i = KEYS.findIndex(k => k > state.at) - 1; if (i < 0) i = KEYS.length - 2;
    const turned = smooth(((state.at - KEYS[i])/(KEYS[i + 1] - KEYS[i]) - .35)/.3);
    scene.arrange(name, ({ object, key }) => {
      const show = key < 0 ? 1 : key === i ? 1 - turned : key === i + 1 ? turned : 0; if (!show) return null;
      if (!object) return { pose: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], show };
      const row = rows.get(object), m = row && pose(row); if (!m) return null;
      return { pose: m, show, row: key < 0 ? row : -row };
    });
  }
  // How somebody walks or rides: found once, from the way their box goes.
  const gaits = new Map();
  function gait(o) {
    if (!gaits.has(o)) {
      const list = []; let step = 0, far = 0, way = null;
      for (let i = 0; i <= last; i++) {
        const m = pose(o.row, i), a = pose(o.row, Math.max(0, i - 6)) ?? m, b = pose(o.row, Math.min(last, i + 6)) ?? m, dt = (Math.min(last, i + 6) - Math.max(0, i - 6))/stage.rate, go = m ? [b[3] - a[3], b[7] - a[7]] : [0, 0], long = Math.hypot(...go), speed = long/dt;
        if (speed > .35) way = go.map(v => v/long); else if (!way && m) { const n = Math.hypot(m[0], m[4]) || 1; way = [m[0]/n, m[4]/n]; }
        const stride = o.size[2]*(.4 + .36*Math.min(1.8, speed/1.3)); list.push({ speed, step, stride, far, way }); step += speed/stage.rate/stride; far += speed/stage.rate;
      }
      gaits.set(o, list);
    }
    const list = gaits.get(o), i = Math.min(last - 1, Math.floor(state.at)), t = state.at - i, a = list[i], b = list[i + 1]; return { ...a, step: a.step + (b.step - a.step)*t, far: a.far + (b.far - a.far)*t };
  }
  // What the springs of the car feel at every frame: how fast it is, how it brakes and how it turns.
  const ride = Array.from({ length: stage.frames }, (_, i) => {
    const from = Math.max(0, i - 4), to = Math.min(last, i + 4), a = pose(0, from), b = pose(0, to), dt = (to - from)/stage.rate;
    return { speed: Math.hypot(b[3] - a[3], b[7] - a[7])/dt, yaw: Math.atan2(a[2]*b[6] - a[6]*b[2], a[2]*b[2] + a[6]*b[6])/dt, far: 0 };
  });
  ride.forEach((r, i) => { r.push = (ride[Math.min(last, i + 5)].speed - ride[Math.max(0, i - 5)].speed)*stage.rate/10; if (i) r.far = ride[i - 1].far + r.speed/stage.rate; });
  const springs = [[0, 0], [0, 0]];
  function bounce(seconds) {
    const r = ride[Math.round(state.at)], t = Math.min(seconds, .033);
    [clamp(-r.push*.012, -.03, .03), clamp(r.speed*r.yaw*.012 - state.lean*.14, -.05, .05)].forEach((goal, k) => { const s = springs[k]; s[1] += ((goal - s[0])*70 - s[1]*8)*t; s[0] += s[1]*t; if (Math.abs(s[1]) > 2e-3) dirty = true; });
  }
  const FLOOR = 1.5;   // how high the camera sits over the road
  function drawCar(me, ax, ay) {
    const at = ([x, y, z]) => [me.at[0] + ax*x + ay*y, me.at[1] + ay*x - ax*y, me.at[2] - FLOOR + z];
    const i = Math.min(last - 1, Math.floor(state.at)), r = ride[i], gone = r.far + (ride[i + 1].far - r.far)*(state.at - i);
    scene.parked = { at: at([-.58, 0, 0]), heading: [ax, ay], tip: springs.map(s => s[0]), spin: gone/(scene.car?.axle[2] ?? .39), rush: state.playing ? .94*smooth((r.speed - 3)/5) : 0, steer: clamp(Math.atan(2.7*(r.yaw + (ride[i + 1].yaw - r.yaw)*(state.at - i))/Math.max(r.speed, 1)), -.5, .5) - state.lean, brake: smooth((-r.push - .5)/1.5) };
  }
  function marks() {
    const list = [], ghosts = [], limbs = [], cars = [], me = car(), [ax, ay] = [Math.cos(me.heading - state.lean), Math.sin(me.heading - state.lean)];
    scene.parked = null; if (view.away >= 5) drawCar(me, ax, ay); if (scene.people) scene.people.list = [];
    if (state.mode !== 'drive') for (let f = Math.ceil(state.at/3)*3; f + 3 <= last; f += 3) for (const y of [-.8, .8]) {
      const [a, b] = [f, f + 3].map(k => { const m = pose(0, k), h = Math.atan2(m[6], m[2]); return [m[3] + Math.sin(h)*y, m[7] - Math.cos(h)*y, m[11] - FLOOR]; });
      list.push([a, b, [1, 1, 1, .5*(1 - (f - state.at)/last)], 2]);
    }
    for (const o of asked) {
      const m = pose(o.row), lost = gone(o) || state.back && state.red < .5 && either(o) && alive(o), chosen = state.chosen === o; if (!m) continue;
      const shaped = lost && (alive(o) || KINDS[o.kind] === 'Car');
      const how = o.asked[state.weather] && level(o.asked[state.weather]), ink = state.look === 'objects' && how ? PAPER[how === 'either' ? 'found' : how] : [1, 1, 1];
      if (lost && !shaped || chosen || state.look === 'objects') for (const [a, b] of o.edges) list.push([put(m, a), put(m, b), lost ? [1, .25, .2, chosen ? 1 : .55] : [...ink, chosen ? 1 : .5], chosen ? 2.5 : 1.2]);
      if (!lost) continue;
      if (alive(o)) {
        const g = gait(o), [x, y] = g.way, stand = [x, -y, 0, m[3], y, x, 0, m[7], 0, 0, 1, m[11]], off = n => { const k = pose(n.row); return k ? Math.hypot(k[3] - camera.eye[0], k[7] - camera.eye[1]) : 0; }, away = off(o), others = folk.filter(n => n !== o && off(n)).map(n => [n.row, off(n) < away]);
        if (scene.people) scene.people.put({ ...g, who: folk.indexOf(o), at: [m[3], m[7], m[11] - o.size[2]/2], high: Math.min(2, o.size[2]), rides: o.kind === 'Rider', time: state.at/stage.rate, missing: state.red, slack: chosen ? 4 : .35, own: o.row, before: others.filter(n => n[1]).map(n => n[0]), behind: others.filter(n => !n[1]).map(n => n[0]) });
        else for (const [a, b, r, s] of o.kind === 'Rider' ? rider(o.size, g.far) : walker(o.size, g.step, g.stride, g.speed)) limbs.push(...put(stand, a), r, ...put(stand, b), s);
      } else if (shaped) { const n = Math.hypot(m[0], m[4]); cars.push({ at: [m[3], m[7], m[11] - o.size[2]/2], heading: [m[0]/n, m[4]/n], grow: [o.size[0]/4.36, o.size[1]/2.05, o.size[2]/1.15] }); }
      if (scene.people && alive(o) && !chosen) continue;   // what the LiDAR measured of them, where that does not cover them
      const own = dots.get(o.row) ?? []; for (let i = 0; i < Math.min(own.length, 2400); i += 3) ghosts.push(...put(m, [own[i], own[i + 1], own[i + 2]]));
    }
    const k = scene.canvas.width/scene.canvas.clientWidth; for (const line of list) line[3] *= k;
    scene.lines(list); scene.dots(new Float32Array(ghosts)); scene.limbs(limbs); scene.ghosts = cars;
  }

  // ------------------------------------------------------------ the street from above

  const chart = alone || !stage.map ? null : new Chart(scene);
  let charted = null;   // the map and what the laser scanner measured are fetched before they are needed, but after all that is seen first
  const survey = () => charted ??= chart && Promise.all([get(folder + 'map.bin', 'arrayBuffer'), get(folder + 'road.webp', 'blob').then(blob => createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'premultiply' }))])
    .then(([bytes, image]) => { chart.load(stage.map, bytes, image, origin, way); image.close(); dirty = true; }, error => { console.warn(error); charted = null; });
  const every = stage.objects.map((o, i) => asked.find(a => a.row === i + 1) ?? { ...o, row: i + 1 }).filter(o => KINDS[o.kind]);
  const ways = new Map(asked.map(o => [o, Array.from({ length: Math.floor(last/5) + 1 }, (_, i) => pose(o.row, i*5)).filter(Boolean).map(m => [m[3], m[7]])]));
  function plan() {
    const me = car(), [ax, ay] = [Math.cos(me.heading - state.lean), Math.sin(me.heading - state.lean)], up = Math.atan2(camera.ahead[1], camera.ahead[0]), beat = state.at/stage.rate*.8%1, name = state.weather, objects = state.look === 'objects';
    chart.begin(); drawCar(me, ax, ay); chart.fan(me.at, me.heading, 1.04, 46, [.6, .76, 1, .24]);
    chart.band(Array.from({ length: 12 }, (_, i) => pose(0, state.at + (last - state.at)*i/11)).map(m => [m[3], m[7]]), 1.9, [1, 1, 1, .3], [1, 1, 1, .05]); chart.shadow([me.at[0] - .58*ax, me.at[1] - .58*ay], [ax, ay], 4.5, 1.9, .6);
    if (state.look === 'depth') {
      for (const far of RINGS) chart.arc(me.at, far - .07, far + .07, 0, 2*Math.PI, [1, 1, 1, .42]);
      for (const o of asked) { const a = o.asked[name], near = a && alive(o) && beyond(o), m = near && pose(o.row); if (near && near.away < 30) chart.band([[m[3], m[7]], near.place], .16, [...PAPER[level(a) === 'either' ? 'gone' : level(a)], .95]); }
    }
    for (const o of every) {
      const m = pose(o.row); if (!m) continue; const a = o.asked?.[name], how = a ? level(a) : null, back = how === 'gone' && state.back && alive(o), ink = back ? [1, 1, 1] : PAPER[how === 'either' ? 'gone' : how], at = [m[3], m[7]], n = Math.hypot(m[0], m[4]) || 1, heading = [m[0]/n, m[4]/n], [long, wide, high] = o.size, person = alive(o), reach = person ? .5*long + .55 : Math.hypot(long, wide)/2 + .35, foot = m[11] - high/2; if (how && person) chart.band(ways.get(o), .14, [...ink, .5]); if (Math.abs(foot - chart.ground(...at)) > .4) chart.level = foot;
      if (objects && o.asked) stage.weathers.forEach((w, i) => { const b = o.asked[w], now = w === name, part = 2*Math.PI/stage.weathers.length, from = up - i*part - .05; if (b) chart.arc(at, reach, reach + (now ? .85 : .5), from, from - part + .1, [...PAPER[level(b) === 'either' ? 'gone' : level(b)], now ? 1 : .8]); });
      else if (how && (person || how === 'gone')) {
        if (how === 'gone' && !back) { chart.arc(at, 0, reach, 0, 2*Math.PI, [...ink, .3]); chart.arc(at, reach + 2.2*beat, reach + 2.2*beat + .16, 0, 2*Math.PI, [...ink, .9*(1 - beat)]); }
        if (how === 'either') { chart.arc(at, reach, reach + .2, up, up + Math.PI, [...PAPER.gone, 1]); chart.arc(at, reach, reach + .2, up + Math.PI, up + 2*Math.PI, [...PAPER.found, 1]); }
        else if (how === 'unclear') for (let i = 0; i < 8; i++) chart.arc(at, reach, reach + .16, i*Math.PI/4, i*Math.PI/4 + .5, [...ink, .9]); else chart.arc(at, reach, reach + (how === 'gone' ? .24 : .16), 0, 2*Math.PI, [...ink, 1]);
      }
      const pale = (c, much) => c.map(v => v + (.86 - v)*much);
      if (person) {
        const g = gait(o), [x, y] = g.way, stand = [x, -y, 0, m[3], y, x, 0, m[7], 0, 0, 1, m[11]], tint = back ? [.93, .82, .7, .1] : how === 'gone' ? [...ink, .75] : how ? [...pale(ink, .55), .15] : [.42, .46, .53, 0];
        chart.person((o.kind === 'Rider' ? rider(o.size, g.far) : walker(o.size, g.step, g.stride, g.speed)).map(([a, b, r, s]) => [put(stand, a), put(stand, b), r, s]), tint);
      } else {
        chart.shadow(at, heading, long, wide, .55);
        chart.vehicle(o.kind === 'Automobile' ? 'car' : 'box', [...at, foot], heading, o.size, [...(how === 'gone' ? ink : objects && how ? pale(ink, .3) : how ? [.62, .66, .72] : [.27, .3, .36]), 0]);
      }
      chart.level = null;
    }
  }

  // How far the rings around the car are, and how close somebody who is missing comes to its way.
  const RINGS = [10, 20, 30, 40, 50], metres = Array.from({ length: RINGS.length + 6 }, () => $('tags').appendChild(document.createElement('span')));
  function measure() {
    const shown = state.mode === 'above' && state.look === 'depth' && chart?.shown > .5, me = car(), head = document.querySelector('header').getBoundingClientRect(), list = !shown ? [] : [...RINGS.map(far => [[me.at[0] + far*Math.cos(me.heading + .5), me.at[1] + far*Math.sin(me.heading + .5), me.at[2] - FLOOR], `${far} m`]),
      ...asked.filter(o => gone(o) && alive(o)).map(o => { const near = beyond(o), m = near && pose(o.row); return near && near.away > 2 && near.away < 30 && [[(m[3] + near.place[0])/2, (m[7] + near.place[1])/2, me.at[2] - FLOOR], `${near.away.toFixed(1)} m`, true]; }).filter(Boolean).slice(0, 6)];
    const taken = []; metres.forEach((e, i) => { const t = list[i], at = t && onScreen(t[0]), free = at && at[1] > 20 && at[0] > 20 && at[0] < scene.canvas.clientWidth - 30 && !(at[0] < head.right && at[1] < head.bottom - 50) && !taken.some(p => Math.hypot(p[0] - at[0], p[1] - at[1]) < 26); e.hidden = !free; if (!free) return; taken.push(at); e.textContent = t[1]; e.className = t[2] ? 'close' : ''; e.style.transform = `translate(${at[0].toFixed(1)}px, ${at[1].toFixed(1)}px) translate(-50%, -50%)`; });
  }

  // Short labels over the ones who are missing, the closest first.
  const tags = Array.from({ length: small ? 2 : 4 }, () => $('tags').appendChild(document.createElement('button')));
  tags.forEach(tag => { tag.type = 'button'; tag.hidden = true; tag.onclick = () => choose(tag.thing); });
  function label() {
    const me = car().at, wide = scene.canvas.clientWidth, above = state.mode === 'above', [head, arrows] = [document.querySelector('header'), $('steer')].map(e => e.getBoundingClientRect()), taken = [], edge = y => y > arrows.top && y < arrows.bottom + 30 ? 116 : 60;
    const list = asked.filter(o => gone(o) || state.chosen === o).map(o => { const m = pose(o.row); return m && { o, away: Math.hypot(m[3] - me[0], m[7] - me[1]), at: onScreen(put(m, [0, 0, o.size[2]/2 + .15])) }; })
      .filter(t => t?.at && t.away < 60 && t.at[0] > edge(t.at[1]) && t.at[0] < wide - (above ? 250 : edge(t.at[1])) && t.at[1] > 90 && !(t.at[0] < head.right + 80 && t.at[1] < head.bottom + 40)).sort((a, b) => (b.o === state.chosen) - (a.o === state.chosen) || a.away - b.away)
      .filter(t => !taken.some(([x, y]) => Math.abs(x - t.at[0]) < (above ? 230 : 150) && Math.abs(y - t.at[1]) < 34) && taken.push(t.at));
    tags.forEach((tag, i) => {
      const t = list[i]; tag.hidden = !t; if (!t) return;
      const back = state.back && alive(t.o); tag.thing = t.o; tag.className = gone(t.o) && !back ? 'gone' : ''; tag.textContent = !gone(t.o) ? `${KINDS[t.o.kind]}, ${t.away.toFixed(0)} m` : back ? `Put back, ${t.away.toFixed(0)} m` : `A ${KINDS[t.o.kind].toLowerCase()} should be here, ${t.away.toFixed(0)} m`;
      tag.style.transform = `translate(${t.at[0].toFixed(1)}px, ${t.at[1].toFixed(1)}px) translate(${above ? '26px, -50%' : '-50%, -100%'})`;
    });
  }

  // ------------------------------------------------------------ words and the table

  /** What the real drive tells of a road user. The points were thinned out, so there were at least as many. */
  function real(o) {
    const them = alive(o) ? 'them' : 'it', points = (dots.get(o.row)?.length ?? 0)/3, view = o.free === undefined ? '' : o.free >= .7 ? ' in plain view' : o.free >= .3 ? ' partly in view' : ' mostly behind something without a label';
    return ` The real car had ${them}${view} ${o.near.toFixed(0)} m away${points ? `, and its laser scanner measured at least ${points} points on ${them}` : ''}.`;
  }
  /** How far beside its place the video shows a road user. Less than a hand's breadth or two cannot be told from none. */
  function beside(o, a) {
    const right = a.shift?.[0] ?? 0;
    return Math.abs(right) < .3 ? '' : `, about ${Math.abs(right).toFixed(1)} m to the ${right > 0 ? 'right' : 'left'} of where ${alive(o) ? 'they' : 'it'} should be`;
  }
  function say() {
    const o = state.chosen; $('more').hidden = !!o; compare(o ?? telling());
    if (o) {
      const kind = 'A ' + KINDS[o.kind].toLowerCase(), a = o.asked[state.weather], [seen, none] = [true, false].map(which => a?.looks.filter(([, there]) => there === which).length), of = `of the ${a?.looks.length} frames looked at`, them = alive(o) ? 'them' : 'it';
      const [hit, tries] = a?.pasted ?? [], blind = tries && 4*hit < 3*tries;
      proof(tries && level(a) === 'gone' ? `${folder}${state.weather}.${o.row - 1}.webp` : '', `${hit} of ${tries}`);
      $('said').textContent = { gone: `${kind} should be here, but this video does not show ${them}: there is ${alive(o) ? 'nobody' : 'nothing'} in ${none} ${of}.`, found: `${kind}, found in ${seen} ${of}${a ? beside(o, a) : ''}.`, partly: `${kind} ${alive(o) ? 'who' : 'that'} comes and goes: found in ${seen} ${of}, missing in ${none}.`,
        either: `Two ${alive(o) ? 'people' : 'vehicles'} should be here, this one and one right beside ${them}, but the video shows only one. One of the two is missing, and it cannot be told which.`,
        unclear: blind ? `${kind} who may be missing: ${of.replace('of', 'in')} nobody is found here, but others who were pasted into this place were overlooked as well in ${tries - hit} of ${tries} frames.`
          : `${kind}, and it cannot be told whether this video shows ${them}: what stands here may be a neighbour, or is too unclear.` }[a ? level(a) : 'unclear'] + real(o);
    } else {
      proof('');
      const out = lost(state.weather), people = out.filter(alive), many = asked.length, are = n => n === 1 ? 'is' : 'are', [there, unsure] = [['found', 'partly'], ['unclear']].map(some => asked.filter(o => some.includes(level(o.asked[state.weather]))).length);
      const who = !people.length ? '' : out.length === 1 ? ', a person' : people.length === out.length ? ', all of them people' : `, ${people.length} of them ${people.length === 1 ? 'a person' : 'people'}`, close = people.length > 1 ? Math.min(...people.map(o => o.beside)) : 0;
      const counts = stage.weathers.map(w => [w, lost(w).length]), [low, high] = [Math.min, Math.max].map(pick => pick(...counts.map(([, n]) => n))), those = n => { const names = counts.filter(([, k]) => k === n).map(([w]) => WHEN[w]); return names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names.at(-1)}` : names[0]; };
      $('said').textContent = [out.length ? `${out.length} of the ${many} road users that the real car had in plain view ${are(out.length)} not in this video${who}.` : `${there === many ? `All ${many}` : `${there} of the ${many}`} road users that the real car had in plain view ${are(there)} in this video.`,
        close && `The closest of them should be ${close.toFixed(0)} m from the way of the car.`].filter(Boolean).join(' ');
      if (state.back && people.length) {
        $('said').textContent = `${people.length === 1 ? 'The person who is' : `The ${people.length} people who are`} missing in this video ${people.length === 1 ? 'is' : 'are'} back where the real car saw them.`;
        $('more').textContent = 'The real drive tells where everybody was, how tall they are, which way they went and how fast. It does not tell what they looked like: these are ready-made 3D people in the light of this street.'; return;
      }
      $('more').textContent = [high > low && `The seven videos differ only in the weather, but ${low || 'nobody'} ${are(low || 1)} missing ${those(low)}, and ${high} ${those(high)}.`, unsure && `For ${unsure} more it cannot be told.`, `In all ${tally.videos} videos that were checked, rain, snow and night leave out ${percent(tally.all.hard)} of the people, the morning and the sun ${percent(tally.all.easy)}.`].filter(Boolean).join(' ');
    }
  }
  /** Who shows best what the weather does: somebody large who was found in some of the videos and is missing in others, if possible in this one. */
  function telling() {
    const placed = ({ looks, boxes }, frame) => { const k = looks.findIndex(([at]) => at === frame); return k >= 0 && looks[k][1] ? Math.max(0, 1 - Math.abs(boxes[k][0] + boxes[k][2])/1.2) : 0; };
    const worth = ({ asked, moment }) => {
      const all = Object.values(asked), there = all.reduce((sum, a) => sum + ({ found: placed(a, moment.frame), either: .5 }[level(a)] ?? 0), 0);
      return Math.sqrt(moment.high)*there*all.filter(a => level(a) === 'gone').length*({ gone: 1.5, found: 1 }[asked[state.weather] && level(asked[state.weather])] ?? .8);
    };
    const [best] = asked.filter(o => alive(o) && o.moment).map(o => [worth(o), o]).sort(([a], [b]) => b - a); return best?.[0] > 0 ? best[1] : null;
  }
  // One road user at the same moment in all the videos, side by side: where they were found, or where they should be.
  const seven = stage.weathers.map(w => { const tile = option(NAMES[w], () => { play(false); state.at = tile.of.moment.frame; choose(tile.of, w); }, { weather: w }), shown = document.createElement('span'); shown.append(document.createElement('i')); tile.prepend(shown); $('seven').append(tile); return tile; });
  function compare(o) {
    const at = o?.moment; $('moment').hidden = !at; if (!at) return;
    const [left, top, right, bottom] = at.box, tall = bottom - top, picture = `url("${folder}${o.row - 1}.webp")`;
    seven.forEach((tile, i) => {
      const w = stage.weathers[i], a = o.asked[w], how = a ? level(a) : 'unclear', k = a ? a.looks.findIndex(([frame]) => frame === at.frame) : -1, there = a?.looks[k]?.[1], off = there ? a.boxes[k] : [0, 0, 0, 0], shown = tile.firstChild;
      const [l, t, r, b] = [left + off[0]*tall/at.wide, top + off[1]*tall, right + off[2]*tall/at.wide, bottom + off[3]*tall].map(v => 100*clamp(v, .01, .99)), ink = how === 'either' ? [INKS.found, INKS.gone, INKS.gone, INKS.found].join(' ') : INKS[how];
      tile.of = o; tile.setAttribute('aria-label', `${NAMES[w]}: ${LEVELS[how]}`); shown.style.aspectRatio = at.wide; shown.style.background = `${picture} ${100*i/(seven.length - 1)}% 0/${100*seven.length}% 100%`;
      shown.firstChild.style.cssText = `left: ${l}%; top: ${t}%; width: ${r - l}%; height: ${b - t}%; border: 2px ${{ found: true, gone: false }[how] === there ? 'solid' : 'dashed'}; border-color: ${ink}`;
    });
    $('moment').firstElementChild.textContent = `The same ${KINDS[o.kind].toLowerCase()} at the same moment in all seven videos`;
  }
  // The place of somebody who is missing, and the same with somebody pasted into it.
  function proof(picture, seen) {
    $('proof').hidden = !picture; if (!picture) return;
    $('proof').firstElementChild.src = picture;
    $('proof').lastElementChild.textContent = `Left: this place in the video. Right: the same with somebody pasted in, to test the two AIs. They saw the people pasted here in ${seen} frames.`;
  }
  function table() {
    const cell = (tag, text = '') => Object.assign(document.createElement(tag), { textContent: text }), top = cell('tr');
    top.append(cell('th', 'Closest'), ...stage.weathers.map(w => { const th = cell('th', NAMES[w]); th.dataset.weather = w; return th; }));
    const sum = cell('tr'); sum.append(cell('th', 'Missing'), ...stage.weathers.map(w => { const n = lost(w).length, th = cell('th', n); th.dataset.weather = w; if (n) th.className = 'many'; return th; }));
    // The same for the people in all videos that were checked, as small bars that stand on the table.
    const all = cell('tr'); all.className = 'all'; all.append(cell('th', `People missing in ${tally.videos} videos`), ...stage.weathers.map(w => {
      const th = cell('th', percent(tally.weathers[w].share[0])), { missing, drawn, unclear, 'at times': some, share: [, low, high] } = tally.weathers[w]; th.dataset.weather = w; th.style.setProperty('--share', tally.weathers[w].share[0]);
      th.title = `${NAMES[w]}: ${missing} of ${missing + drawn + unclear + some} people are missing, ${drawn} were found, ${some} at times, and of ${unclear} it cannot be told. On other drives it may be between ${percent(low)} and ${percent(high)}.`; return th;
    })); document.querySelector('thead').append(top, sum, all);
    for (const o of asked) {
      const row = cell('tr'), name = cell('td', KINDS[o.kind]); name.append(cell('small', `${o.near.toFixed(0)} m`)); row.append(name); row.tabIndex = 0;
      for (const w of stage.weathers) {
        const td = cell('td'), a = o.asked[w]; td.dataset.weather = w;
        if (a) { const mark = cell('i', level(a) === 'unclear' ? '?' : ''); mark.className = level(a); mark.title = `${NAMES[w]}: ${LEVELS[level(a)]}`; mark.setAttribute('role', 'img'); mark.setAttribute('aria-label', mark.title); td.append(mark); }
        row.append(td);
      }
      row.onclick = e => { const w = e.target.closest('[data-weather]')?.dataset.weather ?? state.weather; choose(state.chosen === o && w === state.weather ? null : o, w); };
      row.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); row.click(); } };
      o.line = row; document.querySelector('tbody').append(row);
    }
    for (const w of stage.weathers) {
      const n = lost(w).length, button = option(NAMES[w], () => change(w), { weather: w }); if (n) { const mark = cell('b', n); mark.title = `${n} missing`; button.append(mark); button.setAttribute('aria-label', `${NAMES[w]}, ${n} missing`); }
      $('weathers').append(button);
    }
    for (const [name, title] of [['follow', 'Follow'], ['drive', 'Drive'], ['above', 'Above']]) $('cameras').append(option(title, () => { Object.assign(state, { mode: name, pull: 5, yaw: 0, tilt: 0, zoom: 1 }); if (name === 'above') survey(); refresh(); }, { mode: name }));
    for (const [name, title] of [['picture', 'Picture'], ['depth', 'Distance'], ['objects', 'Objects']]) $('looks').append(option(title, () => { state.look = name; refresh(); }, { look: name }));
  }
  function option(text, act, data) { const button = Object.assign(document.createElement('button'), { type: 'button', textContent: text, onclick: act }); button.setAttribute('role', 'radio'); Object.assign(button.dataset, data); return button; }
  function refresh() {
    say(); dirty = true;
    for (const key of ['weather', 'mode', 'look']) for (const e of document.querySelectorAll(`[data-${key}]`)) { const on = e.dataset[key] === state[key]; e.tagName === 'BUTTON' ? e.setAttribute('aria-checked', on) : e.classList.toggle('now', on); }
    for (const o of asked) o.line.setAttribute('aria-selected', state.chosen === o);
    $('steer').hidden = state.mode === 'above'; $('back').hidden = !scene.people || !lost(state.weather).some(alive); $('back').setAttribute('aria-pressed', state.back);
    scene.inked(new Float32Array([0, 0, 0, 0, ...stage.objects.flatMap((o, i) => { const a = o.asked && asked.find(p => p.row === i + 1).asked[state.weather]; return a ? [...PAPER[level(a) === 'either' ? 'found' : level(a)], 1] : KINDS[o.kind] ? [.5, .55, .64, .8] : [0, 0, 0, 0]; })]));
  }
  /** Turns to a road user, at a moment at which it should be in plain view. */
  async function choose(o, weather = state.weather) {
    Object.assign(state, { chosen: o, yaw: 0, tilt: 0, zoom: 1 }); const looks = o?.asked[weather]?.looks.map(([frame]) => frame);
    if (looks && (state.at < looks[0] || state.at > looks.at(-1))) { play(false); state.at = looks[looks.length >> 1]; }
    refresh(); if (weather !== state.weather) await change(weather);
  }

  // ------------------------------------------------------------ another weather sweeps through the street

  let turn = 0, coming = {}, shot = false;   // `shot`: whether a picture of this weather has been shown
  async function change(weather) {
    const mine = ++turn, first = !state.weather; if (first && !raw) coming = films(weather);
    const wait = part => { $('wait').textContent = `Loading ${NAMES[weather].toLowerCase()}, ${Math.round(part*100)}%`; };
    try {
      if (!scene.streets.has(weather)) {
        const exact = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }, image = (end, options) => get(folder + weather + end, 'blob').then(blob => createImageBitmap(blob, options));
        wait(0); const [pack, sky, detail, far, road] = await Promise.all([load(folder + weather + '.street', part => mine === turn && wait(part)), image('.webp'), image('.detail.webp', exact).catch(() => null), image('.far.webp', exact).catch(() => null), raw && !alone || !street.has.includes(weather + '.road') ? null : get(folder + weather + '.road', 'arrayBuffer')]);
        if (mine !== turn) return; scene.add(weather, pack, sky, detail, far); if (road) await scene.pave(weather, road);
      }
    } catch (error) { console.error(error); if (mine === turn) $('wait').textContent = 'This weather could not be loaded.'; return; }
    $('wait').textContent = ''; if (weather === state.weather) return;
    const from = state.weather; state.weather = weather; if (raw) coming = {}; else if (!first) coming = films(weather); shot = false; wave = from && !calm && state.mode !== 'drive' ? { from, began: null, radius: 0, done: 0, middle: car().at } : null;
    for (const name of [...scene.streets.keys()].slice(0, small ? -2 : -4)) if (name !== weather && name !== from) scene.remove(name);
    refresh(); const next = await video(weather); if (mine === turn) await show(next);
  }

  /** Fetches the films of a weather. `began` is kept once the first second is there, and `behind` once the camera can draw back. */
  function films(weather) {
    const own = turn, film = async (from, less, came) => { const file = `${weather}.${from}.film`; return street.has.includes(file) && shots.load(folder + file, less, came).catch(error => { console.warn(error); return false; }); }; shots.empty();
    const all = { some: street.has.includes(`${weather}.inside.film`) }, began = new Promise(done => { film('inside', 0, (n, of) => { if (n === Math.min(of, 25)) done(); }).then(fine => { all.some = fine; done(); }); }), behind = began.then(() => film('behind', .1)); behind.then(() => own === turn && film('around', .2)).then(survey);
    return Object.assign(all, { began, behind });
  }

  /** Fetches the finer layer of a street, frame by frame: first the size of each, then the pictures. */
  async function sharpen(weather) {
    const reply = await fetch(folder + weather + '.fine'); if (!reply.ok) return;
    const take = pieces(reply), sizes = new Uint32Array((await take(4*KEYS.length)).buffer);
    for (let k = 0; k < KEYS.length; k++) {
      const image = await createImageBitmap(new Blob([await take(sizes[k])], { type: 'image/webp' }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }), there = scene.sharpen(weather, k, image);
      image.close(); if (!there) return take.stop(); dirty = true;
    }
  }

  // ------------------------------------------------------------ hands

  function play(on) { state.playing = on; $('play').classList.toggle('on', on); $('play').setAttribute('aria-label', on ? 'Pause' : 'Play'); dirty = true; }
  const canvas = scene.canvas, fingers = new Map(); let pressed = null;
  const spin = (x, y) => { const wide = state.chosen ? 3.2 : state.mode === 'drive' ? .6 : 1; state.yaw = clamp(state.yaw + x, -wide, wide); state.tilt = clamp(state.tilt + y, state.mode === 'above' ? -.6 : -.14, .6); dirty = true; };
  const zoom = by => { state.zoom = clamp(state.zoom*by, .45, 2); dirty = true; };
  canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); pressed = fingers.size === 1 ? [e.clientX, e.clientY] : null; };
  canvas.onpointercancel = e => fingers.delete(e.pointerId);
  canvas.onpointerup = e => {
    fingers.delete(e.pointerId); if (!pressed || Math.hypot(e.clientX - pressed[0], e.clientY - pressed[1]) > 6) return;
    const box = canvas.getBoundingClientRect(), [x, y] = [e.clientX - box.left, e.clientY - box.top]; let best = null;
    for (const o of asked) {
      const m = pose(o.row), seen = m && o.corners.map(p => onScreen(put(m, p))); if (!seen || seen.includes(null)) continue;
      const [xs, ys] = [0, 1].map(k => seen.map(p => p[k])), away = Math.min(...seen.map(p => p[2]));
      if (x > Math.min(...xs) - 8 && x < Math.max(...xs) + 8 && y > Math.min(...ys) - 8 && y < Math.max(...ys) + 8 && !(best?.away < away)) best = { o, away };
    }
    choose(best && best.o !== state.chosen ? best.o : null);
  };
  canvas.onpointermove = e => {
    const old = fingers.get(e.pointerId); if (!old) return;
    const apart = () => { const [a, b] = [...fingers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); }, before = fingers.size === 2 && apart();
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (before) zoom(before/Math.max(1, apart())); else if (fingers.size === 1) spin((e.clientX - old[0])*.004, (e.clientY - old[1])*.003);
  };
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(clamp(e.deltaY, -60, 60)*.002)); }, { passive: false });
  const STEER = { ArrowLeft: 'left', a: 'left', ArrowRight: 'right', d: 'right' };
  addEventListener('keydown', e => {
    if (e.target.closest('input, select, tr') || e.metaKey || e.ctrlKey || e.altKey) return;
    if (STEER[e.key]) { state.keys.add(STEER[e.key]); e.preventDefault(); dirty = true; } else if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); play(!state.playing); }
    else if (e.key === 'Escape') choose(null); else if (e.key === '+' || e.key === '=') zoom(.85); else if (e.key === '-') zoom(1.18);
  });
  addEventListener('keyup', e => state.keys.delete(STEER[e.key])); addEventListener('blur', () => state.keys.clear());
  for (const button of $('steer').children) {
    button.onpointerdown = e => { button.setPointerCapture(e.pointerId); state.keys.add(button.value); dirty = true; };
    button.onpointerup = button.onpointercancel = () => state.keys.delete(button.value); button.oncontextmenu = e => e.preventDefault();
  }
  $('back').onclick = () => { state.back = !state.back; refresh(); };
  $('play').onclick = () => play(!state.playing); $('pace').onclick = () => { state.pace = state.pace === 1 ? .5 : 1; $('pace').setAttribute('aria-pressed', state.pace !== 1); }; $('time').oninput = e => { play(false); state.at = +e.target.value; dirty = true; };
  // The screen in its own pixels, and the Gaussians, which are soft anyway, in about those of the page.
  const pixels = Math.min(devicePixelRatio || 1, small ? 1.75 : 2), soft = small ? .9 : 1.1;
  // How sharp a device can draw while things move: a street of repaired pictures (lean), and one in 3D, which takes three times as long. What stands still is drawn as sharp as it can be.
  const able = { lean: { sharp: 1, wait: 90 }, full: { sharp: 1, wait: 90 } }; let now = able.full, rests = false;
  const fit = () => { const sharp = rests ? 1 : now.sharp, most = Math.max(.8, pixels*sharp); canvas.width = Math.round(canvas.clientWidth*most); canvas.height = Math.round(canvas.clientHeight*most); scene.coarse = Math.min(1, soft*sharp/most); dirty = true; };
  new ResizeObserver(fit).observe(canvas);
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); $('wait').textContent = 'The graphics card stopped answering. Reload the page.'; });
  let late = false, fresh = false;   // whether to ask for the order of the Gaussians again, and whether one has just come
  scene.onorder = again => { if (late || again) dirty = true; late = false; fresh = true; };

  // ------------------------------------------------------------ photographs

  /** For rebuild/photograph.mjs: the street alone, without the car and all else that the viewer adds, as the camera of a mode sees it when it is turned by `yaw` or follows a road user, or one at `stood` (its place, right, up and ahead). */
  async function photograph({ at, mode = 'follow', yaw = 0, thing, stood, joined = 16, focal }) {
    const name = state.weather, street = scene.streets.get(name), { height } = scene.canvas; Object.assign(state, { at, mode, yaw, chosen: asked.find(o => o.id === thing) ?? null }); view.aim = null; camera = move(1e3);
    if (stood) Object.assign(camera, { eye: stood.slice(0, 3), side: stood.slice(3, 6), up: stood.slice(6, 9), ahead: stood.slice(9), near: 0, focal: focal ?? height/2/Math.tan(.5) });
    if (!street.sharp) await sharpen(name).catch(() => {}); street.sharp?.fill(1);
    arrange(name); scene.moved(places(at)); scene.seen = null; await new Promise(done => { scene.onorder = done; scene.order([name], camera); });
    for (let i = 0; i < joined; i++) scene.draw(camera, name, null, 'picture', { still: i > 0 });
    return { stood: [...camera.eye, ...camera.side, ...camera.up, ...camera.ahead], picture: scene.canvas.toDataURL('image/png'), ...scene.far(4) };
  }

  /** For the same: only those who are missing, as the camera that filmed frame `at` would have seen them, as a picture of the size of the video that shows nothing else. */
  async function missing({ at }) {
    const m = pose(0, at), { width, height } = scene.canvas, n = Math.hypot(m[2], m[6]), half = document.createElement('canvas'), paper = half.getContext('2d'); await dressed; scene.people.list = [];
    await photograph({ at, stood: [3, 0, 1, 2].flatMap(k => [0, 4, 8].map(i => m[i + k]*(k === 1 ? -1 : 1))), joined: 4, focal: width/3.2 });
    Object.assign(state, { back: true, red: 0 }); marks(); const all = scene.layer(camera, state.weather, { ...LIGHT[state.weather], heading: [m[2]/n, m[6]/n] }); half.width = width/2; half.height = height/2;
    const image = paper.createImageData(half.width, half.height); for (let i = 0; i < all.length; i += 4) { const a = all[i + 3], to = (half.height - 1 - (i/4/half.width | 0))*half.width*4 + i%(half.width*4); if (a) { for (let k = 0; k < 3; k++) image.data[to + k] = Math.round(all[i + k]*255/a); image.data[to + 3] = a; } }
    paper.putImageData(image, 0, 0); return { picture: half.toDataURL('image/png'), count: scene.people.list.length };
  }

  // ------------------------------------------------------------ frame by frame

  table(); fit(); const first = wanted.get('weather'); await change(stage.weathers.includes(first) ? first : street.first ?? stage.weathers[0]);
  if (alone) { Object.assign(globalThis, { photograph, missing }); globalThis.looks = asked.map(o => { const frames = Object.values(o.asked).flatMap(a => a.looks.map(([frame]) => frame)); return [o.id, Math.min(...frames), Math.max(...frames)]; }); return; }
  if (coming.some) $('wait').textContent = 'Loading the video'; await coming.began; if (!calm) play(true);
  let before = performance.now(), slow = 0, quick = 0, still = 0, bare = 0, sorted = 0, owed = false, kept = null; going = true;
  requestAnimationFrame(function loop(time) {
    requestAnimationFrame(loop); const passed = time - before, seconds = clamp(passed/1000, 0, .1); before = time;
    const next = scene.shot?.whole ? able.lean : able.full, quiet = !state.playing && still > 8, was = rests ? 1 : now.sharp; if (next !== now) { now = next; slow = quick = 0; }
    // A device that cannot keep up gets fewer pixels, not fewer pictures, and gets them back once it can.
    if (state.playing && passed < 500) {
      slow = passed > Math.max(36, 1.3*pace) ? slow + 1 : Math.max(0, slow - .5); quick = passed < Math.max(20, 1.1*pace) ? quick + 1 : Math.max(0, quick - 10);
      if (slow > 25 && now.sharp > .55) { now.sharp *= .82; now.wait *= 2; slow = quick = 0; } else if (quick > now.wait && now.sharp < 1) { now.sharp = Math.min(1, now.sharp/.82); slow = quick = 0; }
    }
    rests = quiet; if ((rests ? 1 : now.sharp) !== was) { const moves = dirty; fit(); dirty = moves || !rests; }
    if (state.playing) {   // the page follows the clock of the video, which starts again by itself
      const old = state.at, on = Math.min(passed, 1000)/1000*stage.rate*state.pace, there = leads && !leads.seeking && !leads.paused ? leads.currentTime*stage.rate - .5 : old + on, ahead = (there - old - on + 1.5*stage.frames)%stage.frames - stage.frames/2;
      state.at = Math.max(0, Math.abs(ahead) > 12 ? there : old + on + ahead*(1 - Math.exp(-seconds*3)));
      if (state.at >= last || state.at < old - last/2) { if (state.at >= last) state.at = 0; state.side = 0; view.aim = null; kept?.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, easing: 'ease-out' }); kept = null; }
      $('time').value = state.at; dirty = true;
    }
    const red = state.back ? 0 : 1; if (state.red !== red) { state.red += (red - state.red)*(1 - Math.exp(-seconds*7)); if (calm || Math.abs(red - state.red) < .01) state.red = red; dirty = true; }
    if (wave) { wave.began ??= time; const t = (time - wave.began)/2600; wave.radius = 150*t*t*t + 14*t; wave.done = t; if (t >= 1) wave = null; dirty = true; }
    // From the driver's seat the big picture is the video itself: it waits for its next frame, and nothing else takes its place.
    const clock = state.at, goal = Math.round(Math.min(clock, last)), filmed = state.mode === 'drive' && !wave && coming.some, held = filmed ? shots.seen(goal) : null, waits = filmed && (held === null || !shot && Math.abs(held - goal) > 3); if (held !== null) state.at = held;
    const old = camera; camera = move(seconds); bounce(seconds);
    if (old && camera.eye.concat(camera.ahead).some((v, i) => Math.abs(v - old.eye.concat(old.ahead)[i]) > 2e-4)) dirty = true;
    // Once nothing moves any more, some more pictures are joined to a better one.
    const names = wave ? [wave.from, state.weather] : [state.weather], moved = dirty; still = moved ? 0 : fresh ? Math.min(still, 24) : still + 1; if (still > 48) { state.at = clock; return; } dirty = fresh = false;
    if (moved) { names.forEach(arrange); scene.moved(places(state.at)); owed = true; }
    // Where repaired pictures show everything, the Gaussians only tell how far away it is, and an order that is a little old will do.
    if (owed && (!moved || !scene.shot?.whole || time - sorted > 300)) { owed = false; sorted = time; late = !scene.order(names, camera); }
    // The finer layer of a street comes once the street itself is seen, and not while the camera only draws back from the driver's seat.
    bare = scene.shot?.whole ? 0 : bare + seconds; const street = scene.streets.get(state.weather);
    if (!small && street && !street.finest && bare > (state.pull < 2 ? 4 : .5)) { street.finest = true; sharpen(state.weather).catch(error => console.warn(error)); }
    // The pictures are shown as far as they were taken from close by, and elsewhere the street in 3D itself.
    const many = state.playing ? small ? 4 : 7 : 0, seat = k => { const at = (goal + k)%(last + 1), m = pose(0, at); return { at, eye: [m[3], m[7], m[11]], ahead: camera.ahead }; };
    const near = state.mode !== 'above' && !wave ? shots.near({ ...camera, at: state.at }, filmed ? Array.from({ length: many + 1 }, (_, k) => seat(k)) : soon(many)) : null, want = near ? 1 - smooth((near.cost - 5)/6) : 0;
    if (waits) { state.at = clock; dirty = true; if (!shot) $('wait').textContent ||= 'Loading the video'; film(); return; } if (filmed && !shot) { shot = true; shots.shown = 1; $('wait').textContent = ''; }
    shots.shown += (want - shots.shown)*(1 - Math.exp(-seconds*8)); if (Math.abs(want - shots.shown) > .004) dirty = true; else shots.shown = want;
    scene.shot = near && shots.shown ? { ...near, amount: shots.shown, whole: shots.shown === 1 && near.cost < 1.2 && shots.covers(near, camera, canvas, canvas.clientWidth < 700 ? .12 : 0) } : null;
    const air = { ...AIR[state.weather] }; if (air.glow && scene.shot && view.away < 3) air.glow *= 1 - shots.shown;   // the video has its own
    const high = chart?.ready && (state.mode === 'above' || view.away > 18) ? 1 : 0; if (chart && chart.shown !== high) { chart.shown += (high - chart.shown)*(1 - Math.exp(-seconds*9)); if (Math.abs(high - chart.shown) < .01) chart.shown = high; dirty = true; }
    if (!chart?.shown || chart.shown < 1) { marks(); scene.draw(camera, state.weather, wave, state.look, { time: state.at/stage.rate, still: !moved, light: LIGHT[state.weather], ...air, ...(calm || state.mode === 'above') && { snow: false, rain: false } }); }
    if (chart?.shown) { plan(); chart.draw(camera, state.look, [scene.streets.get(state.weather), scene.streets.get(wave?.from)], wave, car().at, from => scene.drive(from, state.weather, scene.parked)); }
    label(); measure(); state.at = clock; film();
    if (state.playing && state.at > last - 2 && !kept) { kept = $('end'); Object.assign(kept, { width: canvas.width, height: canvas.height }); kept.getContext('2d').drawImage(canvas, 0, 0); }   // the end fades into the beginning
  });
}
start().catch(error => { console.error(error); $('wait').textContent = 'The street could not be shown here. It needs a recent browser with WebGL 2.'; });
