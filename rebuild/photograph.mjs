// Photographs streets in 3D with the viewer, for `repair.py`: from behind the car and from both sides of there. With every
// picture, and with every frame of the video, goes how far away things are, so that the viewer knows what each one shows.
//
//     node rebuild/photograph.mjs SITE STREET-WEATHER OUT [LIST]
//
// The list has one entry for each picture, { at, yaw } or { at, stood }. Needs playwright-core and Chrome.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const [, , site, name, out, list] = process.argv, [street, weather] = name.split(/-(?=[^-]*$)/);
const wanted = list ? JSON.parse(readFileSync(list)) : Array.from({ length: 121 }, (_, at) => ({ at, yaw: 0 }));
const graphics = process.platform === 'darwin' && !process.env.SLOW ? ['--use-angle=metal'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const browser = await chromium.launch({ ...(process.env.BROWSER ? { executablePath: process.env.BROWSER } : { channel: 'chrome' }), args: [...graphics, '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1024, height: 576 }, deviceScaleFactor: 1 }), started = Date.now();
page.on('pageerror', error => { console.error(error); process.exit(1); });
await page.goto(`${site}?street=${street}&weather=${weather}&photograph`);
await page.addStyleTag({ content: '#world { position: fixed !important; inset: 0 !important; width: 100vw !important; height: 100vh !important; max-width: none !important; max-height: none !important; }' });
await page.waitForFunction(() => globalThis.photograph, null, { timeout: 300000 });
console.log(await page.evaluate(() => { const gl = document.createElement('canvas').getContext('webgl2'); return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL); }), `${(Date.now() - started)/1000} s`);
mkdirSync(out, { recursive: true }); const stood = [], far = [];
for (const [i, one] of wanted.entries()) {
  const start = Date.now(), taken = await page.evaluate(one => globalThis.photograph(one), one);
  writeFileSync(`${out}/${String(i).padStart(3, '0')}.png`, Buffer.from(taken.picture.split(',')[1], 'base64'));
  stood.push(taken.stood); far.push(Buffer.from(taken.far, 'base64')); console.log(i, JSON.stringify(one), `${(Date.now() - start)/1000} s`);
}
writeFileSync(`${out}/stood.json`, JSON.stringify(stood)); writeFileSync(`${out}/far.bin`, Buffer.concat(far));
await browser.close();
