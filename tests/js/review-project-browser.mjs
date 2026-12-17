import assert from 'node:assert/strict';
import {mkdir} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {join} from 'node:path';

async function run(list, covers, shots) {
  const puppeteer = createRequire(import.meta.url)(process.env.YAP_STUDIO_PUPPETEER);
  const browser = await puppeteer.launch({executablePath: process.env.YAP_STUDIO_CHROME,
    pipe: true, headless: true, args: ['--no-sandbox']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const shot = async (name) => {
      if (!shots) return;
      await mkdir(shots, {recursive: true});
      await page.screenshot({path: join(shots, name + '.png'), fullPage: true});
    };
    const ready = (selector) => page.waitForSelector(selector, {visible: true, timeout: 10000});
    const click = async (selector) => { await ready(selector); await page.click(selector); };
    const step = (name) => page.waitForFunction((value) =>
      document.querySelector('[aria-current=step] span')?.textContent === value, {}, name);
    const summary = () => page.$$eval('.project-step.done span', (rows) => rows.map((r) => r.textContent));
    await page.setViewport({width: 1200, height: 900, hasTouch: true});
    await page.goto(list);
    await page.waitForFunction(() => [...document.querySelectorAll('.review-thumbnail')]
      .every((image) => image.naturalWidth > 0));
    await shot('0-list');
    await click('#start-reviewing');
    await step('Video');
    await page.waitForFunction(() => document.querySelector('video').readyState >= 2);
    await shot('1-video');
    await click('#file-approve');
    await step('Text hook');
    assert.equal(await page.$eval('#text-hook-text', (n) => n.value), 'Look closer');
    await shot('2-hook');
    await page.type('#hook-note', 'Still typing');
    await click('[aria-label="Review Cover"]');
    assert.equal(await page.$eval('#hook-note', (node) => node.value), 'Still typing');
    await page.$eval('#hook-note', (node) => {
      node.value = '';
      node.dispatchEvent(new Event('input'));
    });
    await page.type('#text-hook-text', ' now');
    await click('[aria-label="Review Cover"]');
    assert.equal(await page.$eval('#text-hook-text', (node) => node.value), 'Look closer now');
    await click('.text-hook-ideas button:nth-child(2)');
    await click('#hook-editor .primary');
    await step('Cover');
    await click('#project-covers button:last-child');
    await page.waitForFunction(() => document.querySelector('#cover-image').src.includes('/v/4/'));
    await page.waitForFunction(() => [...document.querySelectorAll('#project-covers img, #cover-image')]
      .every((image) => image.naturalWidth > 0));
    await shot('3-cover');
    await click('.offline-save');
    await page.waitForFunction(() => /Ready offline/.test(document.querySelector('.offline-status').textContent));
    const standalone = await page.$eval('#cover-image', (image) => image.src.replace('/media?', '/?'));
    const copy = await browser.newPage();
    await copy.setOfflineMode(true);
    await copy.goto(standalone);
    await copy.waitForFunction(() => document.querySelector('#cover-image')?.naturalWidth > 0);
    await copy.close();
    await click('#file-approve');
    await page.waitForFunction(() => document.querySelectorAll('.project-step.done').length === 3);
    const expected = ['Video: Approved', 'Hook: Start here', 'Cover: option 3 picked'];
    assert.deepEqual(await summary(), expected);
    await shot('4-decided');
    await page.waitForFunction(() => location.pathname === '/v/5/');
    await step('Video');
    await page.waitForFunction(() => document.querySelector('video').readyState >= 2);
    await shot('5-next');
    await click('#new-comment');
    await page.type('#compose-text', 'Keep this draft');
    await click('#compose-submit');
    await ready('#file-send:enabled');
    await click('[aria-label="Review Hook"]');
    await click('#hook-editor .primary');
    await step('Video');
    assert.deepEqual(await summary(), ['Hook: Look closer']);
    await ready('#file-send:enabled');
    await page.goto(list);
    await click('.review-approved summary');
    await click('.review-approved li a');
    await ready('.project-step.done');
    await page.reload();
    await ready('.project-step.done');
    assert.deepEqual(await summary(), expected);
    await click('[aria-label="Change Hook"]');
    await page.$eval('#text-hook-text', (n) => { n.value = ''; });
    await page.type('#text-hook-text', 'My  own words');
    await click('#hook-editor .primary');
    await page.waitForFunction(() => document.querySelector('#project-steps').textContent.includes('My  own words'));
    await page.setViewport({width: 390, height: 844, isMobile: true, hasTouch: true});
    await page.goto(covers);
    await click('#start-reviewing');
    await click('#new-comment');
    await page.type('#compose-text', 'Move the title');
    assert.ok(await page.$eval('#file-approve', (n) => n.disabled));
    await click('#compose-submit');
    await click('#file-send:enabled');
    await page.waitForFunction(() => location.pathname === '/v/2/');
    await click('#file-approve');
    await page.waitForFunction(() => location.pathname === '/v/3/');
    await click('#file-scrap');
    await ready('#start-reviewing');
    assert.match(await page.$eval('#start-reviewing', (n) => n.textContent), /All done here/);
    assert.equal(await page.$eval('.header-actions a.primary', (n) => n.href), list);
    await click('.cover-grid a');
    await click('.project-step.done button');
    await ready('#cover-image');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

if (process.argv[2]) await run(...process.argv.slice(2));
