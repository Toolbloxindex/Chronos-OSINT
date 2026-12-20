'use strict';
// Optional browser checks against a running instance with examples/mini.grid.
const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');
const AxeBuilder = require('@axe-core/playwright').default;

async function check() {
  const port = Number(process.argv[2] || 8787);
  const base = new URL('http://127.0.0.1:' + port);
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const errors = [];
  try {
    const context = await browser.newContext({ reducedMotion: 'reduce' });
    const page = await context.newPage();
    page.on('pageerror', e => errors.push(e.message));
    await context.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin === base.origin || url.protocol === 'data:') return route.continue();
      errors.push('Unexpected request to ' + url.origin);
      return route.abort();
    });
    const get = selector => page.locator(selector);
    async function layout(name, widths) {
      for (const width of widths) {
        await page.setViewportSize({ width, height: 860 });
        const content = await page.evaluate(() => document.documentElement.scrollWidth);
        assert.equal(content, width, name + ' overflow at ' + width);
      }
      const { violations } = await new AxeBuilder({ page }).analyze();
      assert.deepEqual(violations.map(v => [v.id, v.nodes.map(n => n.target)]), []);
      console.log(name, 'passed');
    }
    await page.goto(base.href);
    await get('#service').getByText(/Starter archive/).waitFor({ timeout: 8000 });
    await page.evaluate(() => document.fonts.ready);
    await layout('Analyzer', [320, 390, 768, 1280]);

    await get('[data-month="2019-05"]').first().click();
    assert.match(await get('#month-detail').innerText(), /May 2019/);
    await get('#heat button[aria-pressed=true]').focus();
    await page.keyboard.press('ArrowRight');
    assert.match(await get('#month-detail').innerText(), /June 2019/);
    await page.keyboard.press('ArrowLeft');
    await page.keyboard.press('Tab');
    assert.equal(await page.evaluate(() => document.activeElement.innerText), 'Search month');
    await page.keyboard.press('Enter');
    assert.equal(await get('#from').inputValue(), '2019-05-01');
    assert.equal(await get('#to').inputValue(), '2019-05-31');
    await get('#reset').click();

    await get('.example-open').click();
    for (const kind of ['video', 'audio']) {
      const player = get('#examples ' + kind);
      await player.evaluate(element => { element.muted = true; });
      await page.waitForFunction(tag => document.querySelector('#examples ' + tag).readyState >= 1, kind);
      await player.evaluate(element => element.play());
      await player.evaluate(element => element.pause());
    }
    await get('[data-demo=film]').click();
    await get('#results').waitFor();
    assert.match(await get('#outcome').textContent(), /8 May 2019/);
    assert.match(await get('#demo-note').textContent(), /light alone/);
    await get('#difference').click();
    await get('#chart').focus();
    await page.keyboard.press('End');
    assert.match(await get('#chart').getAttribute('aria-label'), /Difference/);
    await get('#overlay').click();
    assert.equal(await get('#overlay').getAttribute('aria-pressed'), 'true');
    await layout('Reading', [1280, 960, 390, 320]);

    await get('#new').click();
    await get('.example-open').click();
    await get('[data-demo=pub]').click();
    await get('#results').waitFor();
    assert.match(await get('#outcome').textContent(), /12 March 2018/);
    await page.goto(new URL('/benchmarks', base).href);
    await get('#explorer').waitFor();
    assert.equal(await get('#groups button[aria-pressed=true]').getAttribute('data-panel'), 'mic');
    assert.equal(await get('#groups button').last().getAttribute('data-panel'), 'field');
    await page.goto(new URL('/benchmarks#crowd', base).href);
    await get('#takeaway').getByText(/55 of 88/).waitFor();
    for (const panel of ['crowd', 'mic', 'phone', 'field']) {
      await get('[data-panel=' + panel + ']').click();
      await get('[data-panel=' + panel + '][aria-pressed=true]').waitFor();
      await layout(panel, [320, 390, 768, 1360]);
      const rows = await get('.data-row').evaluateAll(nodes => nodes.map(node => [
        Number(node.querySelector('.value').textContent.split('/')[1]),
        node.querySelectorAll('.track i').length
      ]));
      assert.ok(rows.length && rows.every(([count, marks]) => count === marks && count > 0));
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

check().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
