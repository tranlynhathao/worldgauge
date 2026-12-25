// Draws those whom a video leaves out, for every one of its frames and nothing else, as the viewer puts them back: for
// `worldgauge complete`. Needs playwright-core and Chrome, or another Chromium as BROWSER.
//
//     node rebuild/photograph.mjs SITE STREET-WEATHER OUT
import { mkdirSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const [, , site, name, out] = process.argv, [street, weather] = name.split(/-(?=[^-]*$)/), FRAMES = 121, started = Date.now();
const graphics = process.platform === 'darwin' ? ['--use-angle=metal'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const browser = await chromium.launch({ ...(process.env.BROWSER ? { executablePath: process.env.BROWSER } : { channel: 'chrome' }), args: [...graphics, '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 704 }, deviceScaleFactor: 2 });   // twice a frame
page.on('pageerror', error => { console.error(error); process.exit(1); });
await page.goto(`${site}?street=${street}&weather=${weather}&photograph=people`);
await page.addStyleTag({ content: '#world { position: fixed !important; inset: 0 !important; width: 100vw !important; height: 100vh !important; max-width: none !important; max-height: none !important; }' });
await page.waitForFunction(() => globalThis.missing, null, { timeout: 300000 }); mkdirSync(out, { recursive: true });
for (let at = 0; at < FRAMES; at++) {
  const { picture } = await page.evaluate(at => globalThis.missing({ at }), at);
  writeFileSync(`${out}/${String(at).padStart(3, '0')}.png`, Buffer.from(picture.split(',')[1], 'base64'));
}
console.log(`${name}: ${FRAMES} pictures in ${((Date.now() - started)/1000).toFixed(0)} s`); await browser.close();
