import { View, Lens, edges } from './view.js';

const $ = id => document.getElementById(id);
const NAMES = { Foggy: 'Fog', Golden_hour: 'Golden', Morning: 'Morning', Night: 'Night', Rainy: 'Rain', Snowy: 'Snow', Sunny: 'Sun' };
const KINDS = { Person: 'Person', Rider: 'Rider', Automobile: 'Car', Heavy_truck: 'Truck', Bus: 'Bus', Trailer: 'Trailer', Other_vehicle: 'Vehicle', Train_or_tram_car: 'Tram', Trolley_bus: 'Trolley bus' };
const MISSING = [.925, .184, .145], NORMAL = [1, 1, 1];
const level = drawn => drawn >= .75 ? 'found' : drawn <= .25 ? 'gone' : 'partly';
const LEVELS = { found: 'found', partly: 'found now and then', gone: 'not found' };
const get = async (url, kind) => { const reply = await fetch(url); if (!reply.ok) throw new Error(`${url}: ${reply.status}`); return reply[kind](); };

async function start() {
  const streets = await get('stages/list.json', 'json'), wanted = new URLSearchParams(location.search).get('street');
  const street = streets.find(s => s.name === wanted) ?? streets[0], folder = `stages/${street.name}/`;
  for (const { name, title } of streets) $('street').append(new Option(title, name, false, name === street.name));
  $('street').onchange = e => { location.search = '?street=' + e.target.value; };
  const [stage, points, packed] = await Promise.all([get(folder + 'stage.json', 'json'), get(folder + 'points.bin', 'arrayBuffer'), get(folder + 'poses.bin', 'arrayBuffer')]);
  const poses = new Float32Array(packed), pose = (thing, frame) => poses.subarray((thing*stage.frames + frame)*12, (thing*stage.frames + frame + 1)*12);
  const view = new View($('cloud'), stage, points, poses), lens = new Lens(stage.lens, stage.size);
  const asked = stage.objects.map((o, i) => ({ ...o, row: i + 1, edges: edges(o.size) })).filter(o => o.asked).sort((a, b) => a.near - b.near);
  const state = { weather: null, frame: 0, chosen: null, playing: false, yaw: 0, pitch: .42, away: 21, aim: null, sky: [.55, .58, .6], road: [.3, .3, .3] };
  let dirty = true, painted = '';

  // The seven videos, each a file of its own that is fetched whole, so that every moment is at hand.
  const videos = {};
  const video = weather => videos[weather] ??= (async () => {
    const element = document.createElement('video');
    Object.assign(element, { muted: true, playsInline: true, loop: true, preload: 'auto', src: URL.createObjectURL(await get(folder + weather + '.mp4', 'blob')) });
    await new Promise((done, fail) => { element.onloadeddata = done; element.onerror = () => fail(new Error(`The ${weather} video cannot be played`)); });
    return element;
  })();
  let screen = null;
  const seek = (element, frame) => new Promise(done => { element.onseeked = () => { element.onseeked = null; done(); }; element.currentTime = (frame + .5)/stage.rate; });

  function redraw() { dirty = true; }
  function take() {
    if (!screen || screen.readyState < 2 || screen.seeking) return;
    const frame = Math.min(stage.frames - 1, Math.max(0, Math.floor(screen.currentTime*stage.rate + .01))), key = state.weather + frame;
    if (key === painted) return;
    painted = key; state.frame = frame; $('time').value = frame;
    overlay(); view.paint(screen, frame); lines(); dirty = true;
  }

  const paper = $('video').getContext('2d', { willReadFrequently: false }), small = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  small.canvas.width = 16; small.canvas.height = 4;
  const inCamera = p => { const c = pose(0, state.frame), d = [p[0] - c[3], p[1] - c[7], p[2] - c[11]]; return [0, 1, 2].map(i => d[0]*c[i] + d[1]*c[4 + i] + d[2]*c[8 + i]); };
  const inWorld = (thing, p) => { const m = pose(thing, state.frame); return [0, 1, 2].map(i => m[4*i]*p[0] + m[4*i + 1]*p[1] + m[4*i + 2]*p[2] + m[4*i + 3]); };
  const there = thing => !Number.isNaN(pose(thing, state.frame)[0]);

  function overlay() {
    paper.drawImage(screen, 0, 0, 1280, 704);
    small.drawImage(screen, 0, 0, 1280, 60, 0, 0, 16, 2); small.drawImage(screen, 300, 470, 680, 70, 0, 2, 16, 2);
    const seen = small.getImageData(0, 0, 16, 4).data, sums = [[0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < seen.length; i++) if (i % 4 < 3) sums[+(i >= 128)][i % 4] += seen[i]/255/32;
    [state.sky, state.road] = sums;
    paper.lineJoin = 'round';
    for (const o of asked) {
      if (!there(o.row)) continue;
      const gone = level(o.asked[state.weather]?.drawn ?? 1) === 'gone', chosen = state.chosen === o;
      if (!gone && !chosen) continue;
      paper.beginPath();
      for (const [a, b] of o.edges) for (let i = 0, on = false; i <= 6; i++) {
        const at = lens.project(inCamera(inWorld(o.row, a.map((v, k) => v + (b[k] - v)*i/6))));
        if (at) on ? paper.lineTo(...at) : paper.moveTo(...at);
        on = !!at;
      }
      paper.strokeStyle = gone ? '#ec2f25' : '#fff'; paper.lineWidth = chosen ? 4 : 2; paper.stroke();
    }
  }

  function lines() {
    const list = [], c = pose(0, state.frame), eye = [c[3], c[7], c[11]];
    for (let i = 0; i + 1 < stage.frames; i += 2) {
      const [a, b] = [pose(0, i), pose(0, Math.min(i + 2, stage.frames - 1))].map(m => [m[3], m[7], m[11] - 1.25]);
      list.push([a, b, [1, 1, 1, i < state.frame ? .9 : .35], 0, 3]);
    }
    const far = [[-1, -.55], [1, -.55], [1, .55], [-1, .55]].map(([x, y]) => [0, 1, 2].map(i => eye[i] + 1.6*(c[4*i]*x + c[4*i + 1]*y + c[4*i + 2])));
    far.forEach((p, i) => list.push([eye, p, [1, 1, 1, .9], 0, 2], [p, far[(i + 1) % 4], [1, 1, 1, .9], 0, 2]));
    for (const o of asked) {
      const gone = level(o.asked[state.weather]?.drawn ?? 1) === 'gone', chosen = state.chosen === o;
      for (const [a, b] of o.edges) list.push([a, b, [...(gone ? MISSING : NORMAL), chosen || gone ? 1 : .5], o.row, chosen ? 5 : gone ? 3 : 1.5]);
    }
    view.lines(list);
  }

  // What the real car's LiDAR says about it: trees and walls hide people too, and have no label.
  const freely = o => o.free === undefined ? '' : o.free >= .7 ? ' On the real drive it stood in plain view.' : o.free >= .3 ? ' On the real drive something hid a part of it.' : ' On the real drive something without a label hid most of it.';

  function say() {
    const o = state.chosen, here = asked.filter(x => level(x.asked[state.weather]?.drawn ?? 1) === 'gone');
    if (o) {
      const gone = Object.entries(o.asked).filter(([, a]) => level(a.drawn) === 'gone').length;
      const a = o.asked[state.weather], seen = a.looks.filter(([, found]) => found).length;
      $('said').textContent = `${KINDS[o.kind]}, ${o.near.toFixed(0)} m away at the closest: found in ${seen} of the ${a.looks.length} frames looked at here, and not found in ${gone} of the ${Object.keys(o.asked).length} videos.${freely(o)}`;
    } else {
      const people = here.filter(x => x.kind === 'Person' || x.kind === 'Rider').length;
      $('said').textContent = here.length ? `${here.length} of the ${asked.length} road users that should be in plain view were not found in this video${people ? `, ${people} of them people` : ''}.` : `All ${asked.length} road users that should be in plain view were found in this video.`;
    }
  }

  function table() {
    const weathers = stage.weathers, [head, body] = [document.querySelector('thead'), document.querySelector('tbody')];
    const cell = (tag, text = '') => Object.assign(document.createElement(tag), { textContent: text });
    const top = cell('tr'); top.append(cell('th', 'Closest it comes'), ...weathers.map(w => { const th = cell('th', NAMES[w]); th.dataset.weather = w; return th; })); head.append(top);
    for (const o of asked) {
      const row = cell('tr'), name = cell('td', KINDS[o.kind]); name.append(cell('small', `${o.near.toFixed(0)} m`)); row.append(name); row.tabIndex = 0;
      for (const w of weathers) {
        const td = cell('td'), a = o.asked[w]; td.dataset.weather = w;
        if (a) { const mark = cell('i'); mark.className = level(a.drawn); mark.title = `${NAMES[w]}: ${LEVELS[level(a.drawn)]}`; mark.setAttribute('role', 'img'); mark.setAttribute('aria-label', mark.title); td.append(mark); }
        row.append(td);
      }
      row.onclick = e => { const w = e.target.closest('[data-weather]')?.dataset.weather ?? state.weather; choose(state.chosen === o && w === state.weather ? null : o, w); };
      row.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); row.click(); } };
      o.line = row; body.append(row);
    }
    for (const w of weathers) {
      const button = cell('button', NAMES[w]); button.type = 'button'; button.setAttribute('role', 'radio'); button.dataset.weather = w; button.onclick = () => change(w); $('weathers').append(button);
    }
  }

  function refresh() {
    const marks = new Uint8Array(stage.objects.length + 1);
    for (const o of asked) marks[o.row] = +(level(o.asked[state.weather]?.drawn ?? 1) === 'gone');
    view.mark(marks); lines(); say();
    for (const e of document.querySelectorAll('[data-weather]')) { const on = e.dataset.weather === state.weather; if (e.tagName === 'BUTTON') e.setAttribute('aria-checked', on); else e.classList.toggle('now', on); }
    for (const o of asked) o.line.setAttribute('aria-selected', state.chosen === o);
  }

  // Goes to a moment at which the object should be in plain view.
  async function choose(o, weather = state.weather) {
    state.chosen = o; state.aim = null; state.away = o ? 12 : 21; state.pitch = o ? .3 : .42; state.yaw = 0;
    const looks = o?.asked[weather]?.looks.map(([frame]) => frame);
    if (looks && (state.frame < looks[0] || state.frame > looks.at(-1))) { play(false); state.frame = looks[looks.length >> 1]; }
    if (weather !== state.weather) await change(weather); else if (looks) await jump(state.frame);
    refresh(); if (screen) overlay(); redraw();
  }

  let turn = 0;
  async function change(weather) {
    const mine = ++turn, next = await video(weather); if (mine !== turn) return;
    screen?.pause(); await seek(next, state.frame); if (mine !== turn) return;
    screen = next; state.weather = weather; view.fresh = true; painted = ''; take(); refresh(); if (state.playing) screen.play();
  }
  async function jump(frame) { if (screen) { await seek(screen, frame); take(); } }
  function play(on) { state.playing = on; $('play').classList.toggle('on', on); $('play').setAttribute('aria-label', on ? 'Pause' : 'Play'); if (screen) on ? screen.play().catch(() => play(false)) : screen.pause(); }

  // The view hangs behind the car, or beside the chosen object, and turns with the pointer.
  function place() {
    const c = pose(0, state.frame), heading = Math.atan2(c[6], c[2]), car = [c[3], c[7], c[11]];
    let aim = [car[0] + 9*Math.cos(heading), car[1] + 9*Math.sin(heading), car[2] - .6];
    if (state.chosen && there(state.chosen.row)) aim = inWorld(state.chosen.row, [0, 0, 0]);
    state.aim = state.aim ? state.aim.map((v, i) => v + (aim[i] - v)*.18) : aim;
    if (Math.hypot(...aim.map((v, i) => v - state.aim[i])) > .01) dirty = true;
    const yaw = heading + Math.PI + state.yaw, flat = Math.cos(state.pitch)*state.away;
    return [[state.aim[0] + flat*Math.cos(yaw), state.aim[1] + flat*Math.sin(yaw), state.aim[2] + Math.sin(state.pitch)*state.away], state.aim];
  }
  const canvas = $('cloud'), fingers = new Map();
  canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); };
  canvas.onpointerup = canvas.onpointercancel = e => fingers.delete(e.pointerId);
  const zoom = by => { state.away = Math.min(90, Math.max(3, state.away*by)); redraw(); }, spin = (x, y) => { state.yaw -= x; state.pitch = Math.min(1.5, Math.max(.04, state.pitch + y)); redraw(); };
  canvas.onpointermove = e => {
    const old = fingers.get(e.pointerId); if (!old) return;
    const apart = () => { const [a, b] = [...fingers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); }, before = fingers.size === 2 && apart();
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (before) zoom(before/Math.max(1, apart())); else if (fingers.size === 1) spin((e.clientX - old[0])*.006, (e.clientY - old[1])*.005);
  };
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY))*.0025)); }, { passive: false });
  canvas.onkeydown = e => { const move = { ArrowLeft: () => spin(-.12, 0), ArrowRight: () => spin(.12, 0), ArrowUp: () => spin(0, .08), ArrowDown: () => spin(0, -.08), '+': () => zoom(.85), '=': () => zoom(.85), '-': () => zoom(1.18), ' ': () => play(!state.playing) }[e.key]; if (move) { e.preventDefault(); move(); } };
  $('play').onclick = () => play(!state.playing);
  $('time').oninput = e => { play(false); jump(+e.target.value); };
  $('reset').onclick = () => choose(null);
  new ResizeObserver(() => { const k = Math.min(devicePixelRatio, 2); canvas.width = canvas.clientWidth*k; canvas.height = canvas.clientHeight*k; dirty = true; }).observe(canvas);
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); $('wait').textContent = 'The graphics card stopped answering. Reload the page.'; });

  table();
  await change(stage.weathers.includes('Sunny') ? 'Sunny' : stage.weathers[0]);
  $('wait').textContent = '';
  (function loop() {
    take();
    if (dirty) { dirty = false; const [eye, aim] = place(); view.draw(state.frame, eye, aim, state.sky, state.road, MISSING); }
    requestAnimationFrame(loop);
  })();
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) play(true);
  for (const weather of stage.weathers) await video(weather);
}
start().catch(error => { console.error(error); $('wait').textContent = 'The street could not be shown here. It needs a recent browser with WebGL 2.'; });
