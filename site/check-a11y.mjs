import { preview } from 'astro';
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import config from './astro.config.mjs';

const server = await preview({ server: { host: '127.0.0.1', port: 0 } });
let browser;
try {
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--disable-gpu'] });
  const page = await browser.newPage({ viewport: { width: 320, height: 760 }, colorScheme: 'light' });
  const files = readdirSync('dist', { recursive: true }).filter(f => f.endsWith('index.html'));
  assert.ok(files.length > 1);
  for (const file of files) {
    const path = file.replaceAll('\\','/').slice(0, -10);
    const res = await page.goto('http://127.0.0.1:' + server.port + config.base + '/' + path);
    assert.equal(res.status(), 200);
    assert.doesNotMatch(await page.title(), /my-package/);
    assert.equal(await page.locator('h1').count(), 1, path);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320, path);
    if (path) {
      assert.ok(await page.locator('site-search button > kbd[aria-hidden="true"]').count(), path);
      const ratios = await page.evaluate(() => {
        const style = getComputedStyle(document.documentElement);
        function light(name) {
          const probe = document.createElement('span');
          probe.style.color = style.getPropertyValue(name);
          document.body.append(probe);
          const color = getComputedStyle(probe).color;
          probe.remove();
          const [r,g,b] = color.match(/[0-9.]+/g).slice(0,3).map(x => Number(x)/255)
            .map(v => v <= .04045 ? v/12.92 : ((v+.055)/1.055)**2.4);
          return .2126*r + .7152*g + .0722*b;
        }
        return ['--sl-color-text','--sl-color-text-accent','--control-border']
          .map(key => (light('--sl-color-bg')+.05)/(light(key)+.05));
      });
      assert.ok(ratios[0] >= 4.5 && ratios[1] >= 4.5 && ratios[2] >= 3, path + ratios);
      console.log(path, ratios.map(n => n.toFixed(2)));
    }
    const blocked = await page.evaluate(() => [...document.querySelectorAll('pre,table,[data-copy-card] pre')]
      .filter(e => e.scrollWidth > e.clientWidth + 1 && e.clientWidth && !e.closest('[tabindex="0"]')).map(e => e.tagName));
    assert.deepEqual(blocked, [], path);
    await page.keyboard.press('Tab');
    assert.ok(await page.evaluate(() => getComputedStyle(document.activeElement).outlineStyle !== 'none'), path);
  }
  console.log(files.length, 'pages passed');
} finally {
  await browser?.close();
  await server.stop();
}
