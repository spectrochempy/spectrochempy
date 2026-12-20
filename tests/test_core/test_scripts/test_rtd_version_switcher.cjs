const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {test} = require('node:test');
const vm = require('node:vm');
const script = readFileSync('docs/_static/js/rtd-version-switcher.js', 'utf8');
function setup({early = false, config = null} = {}) {
  const listeners = new Map(), classes = new Set(), navigations = [];
  const select = {disabled: true, options: [], replaceChildren(o) { this.options = [o]; },
    add(o) { this.options.push(o); }};
  const container = {dataset: {buildLabel: '1.3.1'}, querySelector: () => select};
  const document = {documentElement: {classList: {add: x => classes.add(x), remove: x => classes.delete(x)}},
    querySelectorAll: () => [container], querySelector: () => null,
    addEventListener: (name, fn) => listeners.set(name, fn)};
  const data = {data: () => config};
  const sandbox = {document, URL, window: {location: {assign: x => navigations.push(x)}},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } }};
  if (early) sandbox.ReadTheDocsEventData = data;
  vm.runInNewContext(script, sandbox);
  return {select, classes, navigations, dispatch: () => listeners.get('readthedocs-addons-data-ready')({detail: data})};
}
const config = {versions: {current: {slug: '1.3.1'}, active: [
  {slug: '1.3.1', built: true, hidden: false, urls: {documentation: 'https://docs.example/1.3.1/'}},
  {slug: 'latest', built: true, hidden: false, urls: {documentation: 'https://docs.example/latest/'}},
  {slug: 'hidden', built: true, hidden: true, urls: {documentation: 'https://docs.example/hidden/'}},
  {slug: 'invalid', built: true, hidden: false, urls: {documentation: 'javascript:alert(1)'}},
]}};
for (const early of [false, true]) test(`RTD data ${early ? 'before' : 'after'} script enables navigation`, () => {
  const {select, classes, navigations, dispatch} = setup({early, config});
  if (!early) dispatch();
  assert.equal(select.disabled, false);
  assert.deepEqual(select.options.map(o => o.value), ['', 'https://docs.example/latest/']);
  assert.ok(classes.has('scp-version-switcher-ready'));
  select.value = select.options[1].value;
  select.onchange();
  assert.deepEqual(navigations, ['https://docs.example/latest/']);
});
test('missing or unavailable versions leave the RTD fallback enabled', () => {
  for (const config of [null, {versions: {current: {slug: 'x'}, active: []}}]) {
    const {select, classes, dispatch} = setup({config});
    dispatch();
    assert.equal(select.disabled, true);
    assert.equal(classes.has('scp-version-switcher-ready'), false);
  }
});

for (const early of [false, true]) test(`current-only RTD data ${early ? 'before' : 'after'} script keeps fallback`, () => {
  const onlyCurrent = {versions: {current: {slug: '1.3.1'}, active: [
    config.versions.active[0], config.versions.active[2], config.versions.active[3],
  ]}};
  const {select, classes, dispatch} = setup({early, config: onlyCurrent});
  if (!early) dispatch();
  assert.equal(select.disabled, true);
  assert.equal(select.onchange, null);
  assert.deepEqual(select.options.map(o => o.value), ['']);
  assert.equal(classes.has('scp-version-switcher-ready'), false);
});
test('removing the last alternative restores the RTD fallback', () => {
  const mutable = {versions: {current: {slug: '1.3.1'}, active: [...config.versions.active]}};
  const {select, classes, dispatch} = setup({early: true, config: mutable});
  assert.equal(select.disabled, false);
  mutable.versions.active = [config.versions.active[0]];
  dispatch();
  assert.equal(select.disabled, true);
  assert.equal(select.onchange, null);
  assert.equal(classes.has('scp-version-switcher-ready'), false);
});
