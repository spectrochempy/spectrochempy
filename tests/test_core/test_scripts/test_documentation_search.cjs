const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {test} = require('node:test');
const vm = require('node:vm');

const script = readFileSync('docs/_static/js/rtd-search.js', 'utf8');
const plugins = JSON.parse(readFileSync('docs/documentation-search.json', 'utf8'));

function setup({version = 'latest', registry = plugins, enabled = true, late = false,
                component = true} = {}) {
  const listeners = new Map();
  const calls = [];
  const shown = [];
  const config = {
    projects: {current: {slug: 'spectrochempy'}},
    versions: {current: {slug: version}},
    addons: {search: {enabled, filters: [], default_filter: `project:spectrochempy/${version}`}},
  };
  const search = {loadConfig: value => calls.push(value)};
  const document = {
    querySelector: () => component ? search : null,
    getElementById: () => registry === null ? null : {textContent: JSON.stringify(registry)},
    addEventListener(name, callback) {
      const callbacks = listeners.get(name) || [];
      callbacks.push(callback);
      listeners.set(name, callbacks);
    },
    dispatchEvent(event) {
      if (event.type === 'readthedocs-search-show') shown.push(event);
      for (const listener of listeners.get(event.type) || []) listener(event);
    },
  };
  const data = {data: () => config};
  const sandbox = {document, window: document, CustomEvent: class {
    constructor(type) { this.type = type; }
  }};
  if (late) sandbox.ReadTheDocsEventData = data;
  vm.runInNewContext(script, sandbox);
  if (!late) document.dispatchEvent({type: 'readthedocs-addons-data-ready', detail: data});
  const event = (type, extra = {}) => {
    const e = {type, prevented: false, stopped: false,
      preventDefault() { this.prevented = true; },
      stopImmediatePropagation() { this.stopped = true; }, ...extra};
    document.dispatchEvent(e);
    return e;
  };
  return {calls, shown, config, event};
}

for (const [version, nmrVersion] of [
  ['latest', 'latest'], ['stable', 'stable'], ['1.4.0', 'stable'],
  ['prerelease', 'prerelease'],
]) {
  test(`Search includes Core and NMR with explicit ${version} versions`, () => {
    const {calls, config} = setup({version});
    const search = calls[0].addons.search;
    assert.equal(search.default_filter,
      `project:spectrochempy/${version} project:spectrochempy-nmr/${nmrVersion}`);
    assert.deepEqual(Array.from(search.filters, f => f[0]), ['Core', 'NMR']);
    assert.ok(search.filters.every(f => f[2] === false));
    assert.equal(config.addons.search.filters.length, 0);
  });
}

test('unmapped archive versions keep their native search', () => {
  assert.equal(setup({version: '1.3.1'}).calls.length, 0);
});

test('additional registered external projects are included without script changes', () => {
  const {calls} = setup({registry: [...plugins, {
    label: 'Example plugin', project: 'example-plugin', versions: {latest: 'dev'},
  }]});
  assert.match(calls[0].addons.search.default_filter, /project:example-plugin\/dev$/);
});

test('normal button and keyboard open the same global search without resetting filters', () => {
  const {event, shown, calls} = setup();
  const click = event('click', {target: {closest: () => true}});
  assert.ok(click.prevented && click.stopped);
  for (const key of [{ctrlKey: true}, {metaKey: true}]) {
    assert.ok(event('keydown', {...key, key: 'k'}).prevented);
  }
  assert.equal(shown.length, 3);
  assert.equal(calls.length, 1);
  assert.equal(event('keydown', {ctrlKey: true, shiftKey: true, key: 'k'}).prevented, false);
});

test('flyout and slash can open an already configured global search', () => {
  const {event, calls} = setup();
  event('readthedocs-search-show');
  assert.equal(calls.length, 1);
});

test('disabled or absent RTD preserves the theme search fallback', () => {
  for (const options of [{enabled: false}, {component: false}]) {
    const {event, calls} = setup(options);
    assert.equal(event('click', {target: {closest: () => true}}).prevented, false);
    assert.equal(calls.length, 0);
  }
});

test('late script loading uses the versioned RTD data already available', () => {
  assert.equal(setup({late: true}).calls.length, 1);
});

test('missing or malformed registry preserves native RTD search', () => {
  for (const registry of [null, {}, [{label: 'Incomplete'}]]) {
    assert.equal(setup({registry}).calls.length, 0);
  }
});
