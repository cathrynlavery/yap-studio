import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {join} from 'node:path';

async function run(mobileUrl, desktopUrl, coverUrl, resultFile, shots) {
  const puppeteer = createRequire(import.meta.url)(process.env.YAP_STUDIO_PUPPETEER);
  const browser = await puppeteer.launch({
    executablePath: process.env.YAP_STUDIO_CHROME,
    pipe: true,
    headless: true,
    args: ['--no-sandbox'],
    ...(process.env.YAP_STUDIO_BROWSER_PROFILE ? {userDataDir: process.env.YAP_STUDIO_BROWSER_PROFILE} : {}),
  });
  const results = [];
  try {
    await mkdir(shots, {recursive: true});
    for (const {name, mobile, url} of [
      {name: 'mobile', mobile: true, url: mobileUrl},
      {name: 'desktop', mobile: false, url: desktopUrl},
    ]) {
      const page = await browser.newPage();
      const errors = [];
      page.on('pageerror', (error) => errors.push(error.message));
      const width = mobile ? 390 : 1440;
      const height = mobile ? 844 : 900;
      await page.setViewport({width, height, isMobile: mobile, hasTouch: mobile});
      await page.goto(url);
      await page.waitForFunction(() => document.getElementById('video').videoWidth > 0
        && document.getElementById('video').readyState >= 2);
      await page.waitForSelector('.comment.ask');

      const settle = () => page.evaluate(() => new Promise((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const show = async (selector) => {
        await page.$eval(selector, (element) => element.scrollIntoView({block: 'center'}));
        await settle();
      };
      const tap = async (selector) => {
        await show(selector);
        if (mobile) await page.tap(selector);
        else await page.click(selector);
      };

      assert.equal(await page.$eval('#comment-count', (node) => node.textContent), '2');
      const askInfo = await page.$eval('.comment.ask', (row) => ({
        text: row.textContent,
        hasKind: Boolean(row.querySelector('.kind-button')),
        hasTarget: Boolean(row.querySelector('.target-select')),
      }));
      assert.match(askInfo.text, /From Claude Code/u);
      assert.match(askInfo.text, /Should we keep this opening take/u);
      assert.equal(askInfo.hasKind, false);
      assert.equal(askInfo.hasTarget, false);

      const markerLabel = await page.$eval('#markers .marker.ask', (node) =>
        node.getAttribute('aria-label'));
      assert.match(markerLabel, /Claude Code/u);

      const clipSide = () => page.$eval('.comment.ask .ask-clip-video', (video) =>
        new URL(video.src).searchParams.get('side'));
      const pressed = (side) => page.$eval(`.comment.ask .ask-clip-toggle button[data-side="${side}"]`,
        (button) => button.getAttribute('aria-pressed'));

      assert.equal(await clipSide(), 'before');
      assert.equal(await pressed('before'), 'true');
      assert.equal(await pressed('after'), 'false');

      const nextClipFrame = (selector) => page.evaluate((sel) => new Promise((resolve) => {
        const video = document.querySelector(sel);
        video.addEventListener('loadeddata', () => resolve(), {once: true});
      }), selector);
      const waitForClipFrame = async (selector) => {
        await page.waitForFunction((sel) => {
          const video = document.querySelector(sel);
          return video && video.videoWidth > 0 && video.readyState >= 2;
        }, {}, selector);
        // Chromium's native video controls run a 1.33s minimum hide cycle on its loading spinner.
        await new Promise((resolve) => setTimeout(resolve, 1500));
        await settle();
      };

      const afterLoaded = nextClipFrame('.comment.ask .ask-clip-video');
      await tap('.comment.ask .ask-clip-toggle button[data-side="after"]');
      await afterLoaded;
      assert.equal(await clipSide(), 'after');
      assert.equal(await pressed('after'), 'true');
      assert.equal(await pressed('before'), 'false');

      const beforeLoaded = nextClipFrame('.comment.ask .ask-clip-video');
      await tap('.comment.ask .ask-clip-toggle button[data-side="before"]');
      await beforeLoaded;
      assert.equal(await clipSide(), 'before');
      assert.equal(await pressed('before'), 'true');
      assert.equal(await pressed('after'), 'false');
      await waitForClipFrame('.comment.ask .ask-clip-video');

      const optionBoxes = await page.$$eval('.comment.ask .question-options button', (buttons) =>
        buttons.map((button) => {
          const {width: w, height: h} = button.getBoundingClientRect();
          return {text: button.textContent, width: w, height: h};
        }));
      assert.deepEqual(optionBoxes.map((item) => item.text), ['Keep', 'Use the other take']);
      for (const box of optionBoxes) {
        assert.ok(box.width >= 44 && box.height >= 44, JSON.stringify(box));
      }

      const scrollBefore = await page.evaluate(() => document.scrollingElement.scrollWidth);
      if (mobile) assert.ok(scrollBefore <= 390, `overflow before answer: ${scrollBefore}`);

      const askShot = join(shots, `${name}-ask.png`);
      await show('.comment.ask');
      await page.screenshot({path: askShot});

      const answeredPatch = page.waitForResponse((response) =>
        response.url().includes('/api/comments/') && response.request().method() === 'PATCH');
      await tap('.comment.ask .question-options button:first-child');
      const patchResponse = await answeredPatch;
      assert.equal(patchResponse.status(), 200);

      await page.waitForFunction(() => document.getElementById('comment-count')?.textContent === '1');
      assert.equal(await page.$('#comment-list .comment.ask'), null);
      assert.equal(await page.$eval('#done-toggle', (node) => node.textContent), 'Show 1 done');
      assert.ok(await page.$('#done-list .comment.ask'));

      await tap('#done-toggle');
      await page.waitForFunction(() => !document.getElementById('done-list').hidden);
      await waitForClipFrame('#done-list .comment.ask .ask-clip-video');
      const answeredText = await page.$eval('#done-list .comment.ask', (row) => row.textContent);
      assert.match(answeredText, /Answered: Keep/u);
      assert.match(answeredText, /Change answer/u);

      const scrollAfter = await page.evaluate(() => document.scrollingElement.scrollWidth);
      if (mobile) assert.ok(scrollAfter <= 390, `overflow after answer: ${scrollAfter}`);

      const answeredShot = join(shots, `${name}-answered.png`);
      await show('#done-list .comment.ask');
      await page.screenshot({path: answeredShot});

      assert.deepEqual(errors, []);
      results.push({
        name, mobile, scrollBefore, scrollAfter,
        askShot, answeredShot,
      });
      await page.close();
    }

    // Cover ask case at 390x844 mobile viewport.
    {
      const page = await browser.newPage();
      const errors = [];
      page.on('pageerror', (error) => errors.push(error.message));
      await page.setViewport({width: 390, height: 844, isMobile: true, hasTouch: true});
      await page.goto(coverUrl);
      await page.waitForFunction(() => {
        const img = document.getElementById('cover-image');
        return img && !img.hidden && img.complete && img.naturalWidth > 0;
      });
      await page.waitForSelector('#cover-pins:not([hidden]) .cover-pin-marker.ask');
      await page.waitForSelector('.comment.ask');

      const settle = () => page.evaluate(() => new Promise((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const show = async (selector) => {
        await page.$eval(selector, (element) => element.scrollIntoView({block: 'center'}));
        await settle();
      };

      const pinBox = await page.$eval('.cover-pin-marker.ask', (marker) => {
        const {width: w, height: h} = marker.getBoundingClientRect();
        return {width: w, height: h, label: marker.getAttribute('aria-label')};
      });
      assert.ok(pinBox.width >= 44 && pinBox.height >= 44, JSON.stringify(pinBox));
      assert.match(pinBox.label, /Claude Code/u);

      const coverAskText = await page.$eval('.comment.ask', (row) => row.textContent);
      assert.match(coverAskText, /From Claude Code/u);
      assert.match(coverAskText, /Does the headline sit clearly above the face/u);

      const scrollWidth = await page.evaluate(() => document.scrollingElement.scrollWidth);
      assert.ok(scrollWidth <= 390, `cover overflow: ${scrollWidth}`);

      const coverShot = join(shots, 'mobile-cover-ask.png');
      await show('.cover-pin-marker.ask');
      await page.screenshot({path: coverShot});

      const answeredPatch = page.waitForResponse((response) =>
        response.url().includes('/api/comments/') && response.request().method() === 'PATCH');
      await show('.comment.ask .question-options button:first-child');
      await page.tap('.comment.ask .question-options button:first-child');
      const patchResponse = await answeredPatch;
      assert.equal(patchResponse.status(), 200);

      await page.waitForFunction(() => document.getElementById('comment-count')?.textContent === '0');
      await page.waitForFunction(() => !document.querySelector('.cover-pin-marker.ask')
        && document.getElementById('cover-pins').hidden);
      assert.deepEqual(errors, []);
      results.push({name: 'mobile-cover', mobile: true, scrollWidth, coverShot});
      await page.close();
    }

    await writeFile(resultFile, JSON.stringify(results, null, 2));
  } finally {
    await browser.close();
  }
}

// The broad Node gate can load this file without starting a browser.
if (process.argv[2]) await run(...process.argv.slice(2));
