import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {join} from 'node:path';

async function run(mobileUrl, desktopUrl, coverUrl, conflictUrl, resultFile, shots) {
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

      // Query and measure in one step so renderPin() cannot detach the handle in between.
      const pinBox = await page.evaluate(() => {
        const marker = document.querySelector('#cover-pins .cover-pin-marker.ask');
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

    // Two-device conflict case on one server: slow-clock phone (390x844) + desktop (1440x900).
    // Two separate browsers model two devices so neither tab backgrounds the other or shares IndexedDB.
    {
      const phoneBrowser = await puppeteer.launch({
        executablePath: process.env.YAP_STUDIO_CHROME,
        pipe: true,
        headless: true,
        args: ['--no-sandbox'],
      });
      const desktopContext = await browser.createBrowserContext();
      try {
        const phoneErrors = [];
        const desktopErrors = [];
        const openDevice = async (owner, {mobile, shiftMs = 0, errors}) => {
          const page = await owner.newPage();
          page.on('pageerror', (error) => errors.push(error.message));
          if (shiftMs) {
            await page.evaluateOnNewDocument((ms) => {
              const RealDate = globalThis.Date;
              const ShiftedDate = new Proxy(RealDate, {
                construct(Target, args, newTarget) {
                  return args.length
                    ? Reflect.construct(Target, args, newTarget)
                    : Reflect.construct(Target, [RealDate.now() - ms], newTarget);
                },
                apply() {
                  return new RealDate(RealDate.now() - ms).toString();
                },
                get(Target, prop, receiver) {
                  if (prop === 'now') return () => RealDate.now() - ms;
                  return Reflect.get(Target, prop, receiver);
                },
              });
              globalThis.Date = ShiftedDate;
            }, shiftMs);
          }
          await page.setViewport(mobile
            ? {width: 390, height: 844, isMobile: true, hasTouch: true}
            : {width: 1440, height: 900, isMobile: false, hasTouch: false});
          return page;
        };

        let phonePage = await openDevice(phoneBrowser,
          {mobile: true, shiftMs: 10 * 60 * 1000, errors: phoneErrors});
        let desktopPage = await openDevice(desktopContext,
          {mobile: false, errors: desktopErrors});

        const loadReady = async (page, askId) => {
          await page.goto(conflictUrl);
          await page.waitForFunction(() => document.getElementById('video').videoWidth > 0
            && document.getElementById('video').readyState >= 2);
          await page.waitForSelector(`#comment-list .comment.ask[data-comment-id="${askId}"]`);
        };
        const settle = (page) => page.evaluate(() => new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve))));
        const show = async (page, selector) => {
          await page.$eval(selector, (element) => element.scrollIntoView({block: 'center'}));
          await settle(page);
        };
        const press = async (page, selector, mobile) => {
          await show(page, selector);
          if (mobile) await page.tap(selector);
          else await page.click(selector);
        };
        const waitPatch = (page) => {
          const pending = page.waitForResponse((response) =>
            response.url().includes('/api/comments/') && response.request().method() === 'PATCH');
          pending.catch(() => {});
          return pending;
        };
        // A device whose refresh is still in flight answers from the state it loaded.
        const holdRefreshes = async (page) => {
          const client = await page.createCDPSession();
          const held = [];
          let holding = true;
          const onPaused = (event) => {
            if (holding && event.request.method === 'GET'
              && new URL(event.request.url).pathname === '/api/review') {
              held.push(event.requestId);
              return;
            }
            client.send('Fetch.continueRequest', {requestId: event.requestId}).catch(() => {});
          };
          client.on('Fetch.requestPaused', onPaused);
          await client.send('Fetch.enable', {patterns: [{urlPattern: '*/api/review*'}]});
          return async () => {
            holding = false;
            for (const requestId of held.splice(0)) {
              await client.send('Fetch.continueRequest', {requestId}).catch(() => {});
            }
            await client.send('Fetch.disable').catch(() => {});
            client.off('Fetch.requestPaused', onPaused);
            await client.detach().catch(() => {});
          };
        };

        // Load both devices before either answers (sequentially so the loopback listen backlog stays clear).
        await loadReady(phonePage, 'c2');
        await loadReady(desktopPage, 'c2');
        const sendBefore = await phonePage.evaluate(() => ({
          barHidden: document.getElementById('send-bar').hidden,
          disabled: document.getElementById('send-notes').disabled,
          blockedHidden: document.getElementById('send-blocked').hidden,
        }));
        assert.deepEqual(sendBefore, {barHidden: false, disabled: false, blockedHidden: true});
        const [phoneNow, desktopNow] = await Promise.all([
          phonePage.evaluate(() => Date.now()),
          desktopPage.evaluate(() => Date.now()),
        ]);
        assert.ok(desktopNow - phoneNow > 9 * 60 * 1000,
          `phone clock must be ~10m behind desktop (${desktopNow - phoneNow} ms)`);
        const releasePhone = await holdRefreshes(phonePage);

        // Desktop answers "Keep" first on c2.
        const desktopFirstPatch = waitPatch(desktopPage);
        await press(desktopPage,
          '#comment-list .comment.ask[data-comment-id="c2"] .question-options button:nth-child(1)',
          false);
        assert.equal((await desktopFirstPatch).status(), 200);
        await desktopPage.waitForFunction(() =>
          !document.querySelector('#comment-list .comment.ask[data-comment-id="c2"]'));

        // Slow-clock phone taps "Use the other take" next: server must 409 and phone shows conflict.
        const phoneConflictPatch = waitPatch(phonePage);
        await press(phonePage,
          '#comment-list .comment.ask[data-comment-id="c2"] .question-options button:nth-child(2)',
          true);
        assert.equal((await phoneConflictPatch).status(), 409);
        await releasePhone();

        await phonePage.waitForSelector(
          '#comment-list .comment.ask[data-comment-id="c2"] .ask-conflict-use:not(:disabled)');
        assert.equal(
          await phonePage.$('#done-list .comment.ask[data-comment-id="c2"]'),
          null,
          'conflicting ask must remain open, not folded',
        );
        const conflictText = await phonePage.$eval(
          '#comment-list .comment.ask[data-comment-id="c2"] .ask-conflict',
          (node) => node.textContent,
        );
        assert.equal(conflictText, 'Answered on another device: Keep. Change it?');

        const conflictButtons = await phonePage.$$eval(
          '#comment-list .comment.ask[data-comment-id="c2"] .ask-conflict-actions button',
          (buttons) => buttons.map((button) => {
            const {width: w, height: h} = button.getBoundingClientRect();
            return {text: button.textContent, width: w, height: h};
          }),
        );
        assert.deepEqual(
          conflictButtons.map((item) => item.text),
          ['Change to: Use the other take', 'Keep theirs'],
        );
        for (const box of conflictButtons) {
          assert.ok(box.width >= 44 && box.height >= 44, JSON.stringify(box));
        }

        const phoneScrollWidth = await phonePage.evaluate(() =>
          document.scrollingElement.scrollWidth);
        assert.ok(phoneScrollWidth <= 390, `conflict overflow: ${phoneScrollWidth}`);

        const sendDuring = await phonePage.evaluate(() => ({
          disabled: document.getElementById('send-notes').disabled,
          blockedHidden: document.getElementById('send-blocked').hidden,
          blockedText: document.getElementById('send-blocked').textContent,
        }));
        assert.deepEqual(sendDuring, {
          disabled: true,
          blockedHidden: false,
          blockedText: 'Settle the answer from another device first.',
        });

        const sendBlockedShot = join(shots, 'phone-send-blocked.png');
        await show(phonePage, '#send-bar');
        await phonePage.screenshot({path: sendBlockedShot});

        await phonePage.waitForFunction(() => {
          const video = document.querySelector(
            '#comment-list .comment.ask[data-comment-id="c2"] .ask-clip-video');
          return video && video.videoWidth > 0 && video.readyState >= 2;
        });
        await new Promise((resolve) => setTimeout(resolve, 1500));
        await settle(phonePage);

        const conflictShot = join(shots, 'phone-conflict.png');
        await show(phonePage, '#comment-list .comment.ask[data-comment-id="c2"]');
        await phonePage.screenshot({path: conflictShot});

        // Phone taps "Change to: Use the other take" -> applies on rev 1 -> stored as rev 2.
        const phoneResolvePatch = waitPatch(phonePage);
        await press(phonePage,
          '#comment-list .comment.ask[data-comment-id="c2"] .ask-conflict-use',
          true);
        assert.equal((await phoneResolvePatch).status(), 200);
        await phonePage.waitForFunction(() =>
          !document.querySelector('#comment-list .comment.ask[data-comment-id="c2"]')
          && Boolean(document.querySelector('#done-list .comment.ask[data-comment-id="c2"]'))
          && !document.getElementById('send-notes').disabled
          && document.getElementById('send-blocked').hidden);

        // Reverse order on c3: fresh pages on both devices before either answers, phone first, desktop second.
        await Promise.all([phonePage.close(), desktopPage.close()]);
        phonePage = await openDevice(phoneBrowser,
          {mobile: true, shiftMs: 10 * 60 * 1000, errors: phoneErrors});
        desktopPage = await openDevice(desktopContext,
          {mobile: false, errors: desktopErrors});
        await loadReady(phonePage, 'c3');
        await loadReady(desktopPage, 'c3');
        const releaseDesktop = await holdRefreshes(desktopPage);

        const phoneFirstPatch = waitPatch(phonePage);
        await press(phonePage,
          '#comment-list .comment.ask[data-comment-id="c3"] .question-options button:nth-child(1)',
          true);
        assert.equal((await phoneFirstPatch).status(), 200);
        await phonePage.waitForFunction(() =>
          !document.querySelector('#comment-list .comment.ask[data-comment-id="c3"]'));

        const desktopConflictPatch = waitPatch(desktopPage);
        await press(desktopPage,
          '#comment-list .comment.ask[data-comment-id="c3"] .question-options button:nth-child(2)',
          false);
        assert.equal((await desktopConflictPatch).status(), 409);
        await releaseDesktop();

        await desktopPage.waitForSelector(
          '#comment-list .comment.ask[data-comment-id="c3"] .ask-conflict-use:not(:disabled)');
        const desktopConflictText = await desktopPage.$eval(
          '#comment-list .comment.ask[data-comment-id="c3"] .ask-conflict',
          (node) => node.textContent,
        );
        assert.equal(desktopConflictText, 'Answered on another device: Keep. Change it?');

        const desktopResolvePatch = waitPatch(desktopPage);
        await press(desktopPage,
          '#comment-list .comment.ask[data-comment-id="c3"] .ask-conflict-use',
          false);
        assert.equal((await desktopResolvePatch).status(), 200);
        await desktopPage.waitForFunction(() =>
          !document.querySelector('#comment-list .comment.ask[data-comment-id="c3"]')
          && Boolean(document.querySelector('#done-list .comment.ask[data-comment-id="c3"]')));

        assert.deepEqual(phoneErrors, []);
        assert.deepEqual(desktopErrors, []);
        results.push({
          name: 'two-device-conflict',
          mobile: true,
          phoneScrollWidth,
          conflictShot,
          sendBlockedShot,
        });
      } finally {
        await phoneBrowser.close();
        await desktopContext.close();
      }
    }

    await writeFile(resultFile, JSON.stringify(results, null, 2));
  } finally {
    await browser.close();
  }
}

// The broad Node gate can load this file without starting a browser.
if (process.argv[2]) await run(...process.argv.slice(2));
