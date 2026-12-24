// Photographs streets in 3D with the viewer, for `repair.py`, and writes down with every picture how far away things are,
// so that the viewer knows what each one shows and what was hidden.
//
//     node rebuild/photograph.mjs SITE STREET-WEATHER WHAT OUT [STOOD]
//
// WHAT is `behind`, every frame from behind the car; `around`, some from where the camera goes when somebody turns it or
// chooses a road user; `inside`, only the distances for the frames of the video, which were taken from where STOOD of
// `worldgauge frames` says; or `people`, for every frame of the video nothing but those who are missing in it, for
// `worldgauge complete`. Needs playwright-core and Chrome, or another Chromium as BROWSER.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const [, , site, name, what, out, stood] = process.argv, [street, weather] = name.split(/-(?=[^-]*$)/), FRAMES = 121, EVERY = 8;
const range = (from, to, step = 1) => Array.from({ length: Math.floor((to - from)/step) + 1 }, (_, i) => from + i*step);
const list = {
  inside: () => JSON.parse(readFileSync(stood)).map((stood, at) => ({ at, stood, joined: 1 })),
  behind: () => range(0, FRAMES - 1).map(at => ({ at })),
  people: () => range(0, FRAMES - 1).map(at => ({ at })),
  // Turned to both sides, from behind the car and from the driver's seat, and from behind each road user that can be chosen.
  around: looks => [...range(0, FRAMES - 1, EVERY).flatMap(at => [...[-.8, -.35, .35, .8].map(yaw => ({ at, yaw })), ...[-.55, .55].map(yaw => ({ at, yaw, mode: 'drive' }))]), ...looks.flatMap(([thing, from, to]) => range(from, to, 2*EVERY).map(at => ({ at, thing })))],
}[what];
const graphics = process.platform === 'darwin' ? ['--use-angle=metal'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const browser = await chromium.launch({ ...(process.env.BROWSER ? { executablePath: process.env.BROWSER } : { channel: 'chrome' }), args: [...graphics, '--ignore-gpu-blocklist'] });
const people = what === 'people', page = await browser.newPage(people ? { viewport: { width: 1280, height: 704 }, deviceScaleFactor: 2 } : { viewport: { width: 1024, height: 576 }, deviceScaleFactor: 1 }), started = Date.now();
page.on('pageerror', error => { console.error(error); process.exit(1); });
await page.goto(`${site}?street=${street}&weather=${weather}&photograph=${what}`);
await page.addStyleTag({ content: '#world { position: fixed !important; inset: 0 !important; width: 100vw !important; height: 100vh !important; max-width: none !important; max-height: none !important; }' });
await page.waitForFunction(() => globalThis.photograph, null, { timeout: 300000 });
mkdirSync(out, { recursive: true }); const views = list(await page.evaluate(() => globalThis.looks)), pictures = [], far = []; let map;
for (const [i, view] of views.entries()) {
  const taken = await page.evaluate(([view, people]) => people ? globalThis.missing(view) : globalThis.photograph(view), [view, people]);
  if (!people) { map = taken.map; pictures.push({ at: view.at, stood: taken.stood }); far.push(Buffer.from(taken.far, 'base64')); }
  if (what !== 'inside') writeFileSync(`${out}/${String(i).padStart(3, '0')}.png`, Buffer.from(taken.picture.split(',')[1], 'base64'));
}
if (!people) { writeFileSync(`${out}/views.json`, JSON.stringify({ map, pictures })); writeFileSync(`${out}/far.bin`, Buffer.concat(far)); }
console.log(`${name} ${what}: ${views.length} views in ${((Date.now() - started)/1000).toFixed(0)} s`); await browser.close();
