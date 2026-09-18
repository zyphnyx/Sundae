const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

// Exercise the actual dashboard render and mount effects without cloud credentials.
const source = fs.readFileSync(path.join(__dirname, '../src/pages/DashboardPageRedesign.tsx'), 'utf8')
    .replaceAll('import.meta.env.VITE_DEFAULT_ORG_ID', 'undefined');
const compiled = ts.transpileModule(source, {
    compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
}).outputText;

async function dashboard(role, slug) {
    const effects = [];
    const requests = [];
    const org = { id: 'test-org', name: 'Test Organization', slug };
    const list = (name, data) => async () => { requests.push(name); return { data }; };
    const exports = {};
    vm.runInNewContext(compiled, {
        exports, setTimeout, clearTimeout, setInterval, clearInterval,
        require(name) {
            if (name === 'react') return { ...React, useEffect: fn => effects.push(fn) };
            if (name === '../store/authStore') return { useAuthStore: fn => fn({ user: { role, is_approved: true } }) };
            if (name === '../store/orgStore') return { useOrgStore: fn => fn({ activeOrgId: org.id, activeOrgRole: 'admin', orgs: [org] }) };
            if (name === './DashboardBusinessOverview') return { default: () => React.createElement('div', null, 'Chat trend · Chats awaiting staff · LINE connection') };
            if (name === '../i18n') return { useT: () => key => key, useLocaleStore: fn => fn({ locale: 'en' }) };
            if (name === 'react-router-dom') return { useNavigate: () => () => {} };
            if (name === '../api/axios') return { default: { get: async url => { requests.push(url); return { data: { services: {} } }; } } };
            if (name === '../api/endpoints') return {
                documentsApi: { list: list('documents', []) }, botsApi: { list: list('bots', []) },
                inboxApi: { dashboard: list('summary', { days: [], today_count: 0, waiting_count: 0 }) },
                orgApi: { getLineConfig: list('line-config', {}) },
            };
            if (name.endsWith('.css')) return {};
            if (name === 'recharts') return new Proxy({}, { get: () => () => null });
            return require(name);
        },
    });
    const html = renderToStaticMarkup(React.createElement(exports.default));
    const cleanups = effects.map(effect => effect());
    try { await new Promise(resolve => setTimeout(resolve, 30)); }
    finally { cleanups.forEach(cleanup => cleanup?.()); }
    return { html, requests };
}

for (const [role, slug, technical] of [
    ['user', 'acme', false], ['admin', 'acme', false], ['support', 'acme', false],
    ['user', 'sundae', false], ['admin', 'sundae', true], ['support', 'sundae', true],
]) {
    test(`${role} viewing ${slug}: technical dashboard ${technical ? 'visible' : 'hidden'}`, async () => {
        const { html, requests } = await dashboard(role, slug);
        for (const text of ['Ollama', 'Embedding', 'RAG Pipeline', 'Supabase DB', 'dashboard-health-layout', 'dashboard-attention']) {
            assert.equal(html.includes(text), technical, text);
        }
        for (const request of ['/health', '/health/metrics']) {
            assert.equal(requests.includes(request), technical, request);
        }
        for (const key of ['totalDocs', 'activeBots', 'chatsToday', 'chatsWaiting']) {
            assert.ok(html.includes(`dashboard.${key}`), key);
        }
        for (const request of ['documents', 'bots', 'summary', 'line-config']) assert.ok(requests.includes(request), request);
    });
}
