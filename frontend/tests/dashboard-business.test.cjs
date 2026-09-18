const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const source = fs.readFileSync(path.join(__dirname, '../src/pages/DashboardBusinessOverview.tsx'), 'utf8');
const compiled = ts.transpileModule(source, {
    compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
}).outputText;
const summary = {
    days: Array.from({ length: 30 }, (_, i) => ({ date: `2026-08-${String(i + 1).padStart(2, '0')}`, count: 1 })),
    waiting_count: 2, unknown_wait_count: 0, oldest_waiting_since: '2026-09-07T00:00:00Z',
    updated_at: '2026-09-07T02:15:00Z',
};
function render(props = {}, period = 7) {
    const exports = {};
    vm.runInNewContext(compiled, { exports, require(name) {
        if (name === 'react') return { ...React, useState: () => [period, () => {}] };
        if (name === 'react-router-dom') return { useNavigate: () => () => {} };
        if (name === 'recharts') return new Proxy({}, { get: () => () => null });
        return require(name);
    } });
    return renderToStaticMarkup(React.createElement(exports.default, { data: summary, failed: false, line: 'enabled', locale: 'en', ...props }));
}
for (const period of [7, 30]) test(`${period}-day range uses the correct total and daily rows`, () => {
    const html = render({}, period);
    assert.ok(html.includes(`>${period} <span>conversations</span>`));
    assert.equal((html.match(/<tr>/g) || []).length, period + 1);
    assert.ok(html.includes('2 h 15 min'));
});
test('all LINE states distinguish configuration from verified delivery', () => {
    for (const [line, label] of Object.entries({ enabled: 'Enabled', disabled: 'Disabled', setup: 'Setup required', error: 'Unable to check', loading: 'Checking' })) {
        assert.ok(render({ line }).includes(label));
    }
    assert.ok(render().includes('Verify the webhook in LINE Developers'));
});
test('unknown historical timestamps and fetch errors do not show a false wait', () => {
    assert.ok(render({ data: { ...summary, unknown_wait_count: 1 } }).includes('oldest wait is unavailable'));
    const failed = render({ failed: true });
    assert.ok(failed.includes('Statistics unavailable'));
    assert.ok(!failed.includes('2 h 15 min'));
});
test('empty queue, loading, and Thai copy render', () => {
    assert.ok(render({ data: { ...summary, waiting_count: 0, oldest_waiting_since: null } }).includes('No chats waiting'));
    assert.ok(render({ data: null }).includes('Loading statistics'));
    assert.ok(render({ locale: 'th' }).includes('แนวโน้มแชท'));
});
