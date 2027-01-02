'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');
const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');
const helpers = require('../web/ui_helpers.js');

function fn(name) {
  const start = source.search(new RegExp(`^(?:async )?function ${name}\\(`, 'm'));
  assert.ok(start >= 0, `missing ${name}`);
  const rest = source.slice(start);
  const end = rest.slice(1).search(/\n(?:(?:async )?function |const \$|init\(\))/);
  return end < 0 ? rest : rest.slice(0, end + 1);
}

function context(overrides = {}) {
  const elements = {};
  const $ = id => elements[id] ||= {value: '', checked: false, textContent: '', style: {}, classList: {toggle() {}, remove() {}}};
  const c = {$, elements, setPathLabel() {}, saveSettings() {}, attachEvents() {},
    state: {architecture: '', workflowMode: 'normalize', normLoras: [{path: '/loras/My.safetensors'}], loras: [], formats: new Set()}};
  Object.assign(c.state, overrides.state || {});
  c.log = text => { c.logged = (c.logged || '') + text; };
  return c;
}

async function start(c) {
  let call;
  c.api = async (url, opts) => { call = {url, body: JSON.parse(opts.body)}; return {job_id: 'job'}; };
  await vm.runInNewContext(`${fn('startLoraNormalize')}\nstartLoraNormalize()`, c);
  return call;
}

test('normalize mode is registered with panel controls and visible control set', () => {
  assert.match(html, /data-mode="normalize"[^>]*>Normalize LoRA<\/button>/);
  assert.match(html, /id="norm-side-panel"/);
  assert.match(html, /id="norm-pick-lora"/);
  assert.match(html, /id="norm-energy"/);
  assert.match(html, /id="norm-max-rank"/);
  assert.match(html, /id="norm-diff-energy"/);
  assert.deepEqual(helpers.WORKFLOW_CONTROLS.normalize, ['architecture', 'dry-run']);
});

test('generic architectures post to /api/lora/normalize with auto-detect and lossless defaults', async () => {
  const c = context();
  c.state.normLoras = [{path: '/loras/My.safetensors'}, {path: '/loras/Other.safetensors'}];
  const call = await start(c);
  assert.equal(call.url, '/api/lora/normalize');
  assert.deepEqual(call.body.input_paths, ['/loras/My.safetensors', '/loras/Other.safetensors']);
  assert.ok(!('output_name' in call.body), 'multi-input derives one output name per item server-side');
  assert.equal(call.body.architecture, '', 'unset architecture means auto-detect');
  assert.equal(call.body.diff_to_lora_energy, 0, '0 keeps .diff patches');
  assert.equal(call.body.lokr_to_lora_energy, 0, '0 keeps LoKr lossless');
});

test('MOSS Image routes to the fused converter with svd fields, no diff energy', async () => {
  const c = context({state: {architecture: 'MOSS Image'}});
  c.elements['norm-energy'] = {value: '0.995'};
  c.elements['norm-max-rank'] = {value: '32'};
  const call = await start(c);
  assert.equal(call.url, '/api/moss/convert-lora');
  assert.equal(call.body.svd_energy, 0.995);
  assert.equal(call.body.svd_max_rank, 32);
  assert.ok(!('diff_to_lora_energy' in call.body));
  assert.ok(!('architecture' in call.body));
});

test('normalize never sends an explicit output name (input name + suffix is server-side)', async () => {
  const c = context();
  c.elements['model-name'] = {value: 'Mixed Pack'};
  const call = await start(c);
  assert.ok(!('output_name' in call.body), 'Display & Output Name must not override adapter naming');
  assert.deepEqual(call.body.input_paths, ['/loras/My.safetensors']);
});

test('normalize refuses to start without an adapter and rejects out-of-range energies', async () => {
  const c = context({state: {normLoras: []}});
  const call = await start(c);
  assert.equal(call, undefined);
  assert.match(c.logged, /Select at least one adapter to normalize/);
  const c2 = context();
  c2.elements['norm-energy'] = {value: '0.2'};
  assert.equal(await start(c2), undefined);
  assert.match(c2.logged, /energy targets/);
});

test('normalize visibility note distinguishes MOSS and hides diff energy for it', () => {
  const c = context({state: {architecture: 'MOSS Image'}});
  vm.runInNewContext(`${fn('updateNormalizeVisibility')}\nupdateNormalizeVisibility()`, c);
  assert.equal(c.elements['norm-diff-energy-label'].style.display, 'none');
  assert.match(c.elements['norm-mode-note'].textContent, /fused QKV exactly/);
  const c2 = context({state: {architecture: 'WAN 2.2'}});
  vm.runInNewContext(`${fn('updateNormalizeVisibility')}\nupdateNormalizeVisibility()`, c2);
  assert.equal(c2.elements['norm-diff-energy-label'].style.display, '');
  assert.match(c2.elements['norm-mode-note'].textContent, /auto-detected/);
});

test('MOSS text part is off by default, sent when checked, explained and persisted', async () => {
  const off = await start(context({state: {architecture: 'MOSS Image'}}));
  assert.equal(off.body.keep_text_part, false);
  const c = context({state: {architecture: 'MOSS Image'}});
  c.elements['norm-keep-text'] = {checked: true};
  assert.equal((await start(c)).body.keep_text_part, true);
  assert.ok(!('keep_text_part' in (await start(context())).body), 'MOSS only');
  const input = html.match(/<input id="norm-keep-text"[^>]*>/)[0];
  assert.ok(!/ checked/.test(input.replace(/title="[^"]*"/, '')));
  assert.match(input, /title="[^"]*trigger words/);
  assert.match(source, /keepText: \$\("norm-keep-text"\)\.checked/);
  assert.match(source, /\$\("norm-keep-text"\)\.checked = Boolean\(normalize\.keepText\)/);
  assert.match(source, /"norm-diff-energy", "norm-keep-text"\]\.forEach/);
});
