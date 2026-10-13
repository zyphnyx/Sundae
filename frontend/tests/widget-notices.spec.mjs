// Offline browser integration of the real embeddable widget.
import { chromium } from 'playwright';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
const script = readFileSync('../backend/static/widget.js', 'utf8');
const notice = { code: 'source_quality_degraded', message: 'Source text has extraction errors.' };
const answer = 'Invoice total cannot be confirmed: the final digit is unreadable.';
const browser = await chromium.launch({ headless: true, channel: 'msedge' });
try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', async route => {
        const url = new URL(route.request().url());
        let body; let contentType = 'application/json';
        if (url.pathname === '/') {
            contentType = 'text/html';
            body = '<body><script src="/widget.js" data-org-id="org" data-server="http://notice.test"></script></body>';
        } else if (url.pathname === '/widget.js') {
            contentType = 'application/javascript'; body = script;
        } else if (url.pathname === '/api/widget/bots') {
            body = JSON.stringify([{ id: 'bot', name: 'Synthetic printer manual' }]);
        } else if (url.pathname.startsWith('/api/widget/chat/')) {
            assert.equal(route.request().postDataJSON().supports_notices, true);
            contentType = 'text/event-stream';
            const events = [{ type: 'metadata', notices: [notice] }, ...Array.from({ length: 25 }, () => ({ type: 'token', content: 'Temporary token. ' })), { type: 'replace', content: answer }, { type: 'done', session_id: 'session', session_token: 'signed', session_status: 'active' }];
            body = events.map(event => 'data: ' + JSON.stringify(event) + '\n\n').join('');
        } else if (url.pathname.startsWith('/api/widget/history/')) {
            assert.equal(url.searchParams.get('supports_notices'), 'true');
            body = JSON.stringify([{ id: 'm', role: 'assistant', content: answer, notices: [notice], created_at: '2026-01-01' }]);
        } else {
            body = JSON.stringify({ messages: [], session_status: 'active' });
        }
        await route.fulfill({ status: 200, contentType: contentType + '; charset=utf-8', body });
    });
    await page.goto('http://notice.test/');
    await page.locator('.sw-fab').click();
    await page.locator('.sw-bot-btn').click();
    await page.locator('#sw-input').fill('What does the invoice say?');
    await page.locator('#sw-send').click();
    await page.waitForFunction(() => document.querySelector('.sw-content')?.textContent?.includes('Invoice total'));
    assert.equal(await page.locator('.sw-notices').innerText(), '⚠ ' + notice.message);
    assert.equal(await page.locator('.sw-content').innerText(), answer);
    await page.reload();
    await page.locator('.sw-fab').click();
    await page.locator('.sw-bot-btn').click();
    await page.waitForFunction(() => document.querySelector('.sw-notices')?.textContent?.includes('extraction errors'));
    assert.equal(await page.locator('.sw-notices').count(), 1);
    assert.equal(await page.locator('.sw-content').innerText(), answer);
    assert.deepEqual(errors, []);
    console.log('PASS: widget notice survives tokens, replace, and history reload; caveat preserved.');
} finally {
    await browser.close();
}
