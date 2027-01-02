'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const UI = require('../web/ui_helpers.js');
const source = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');
function fn(name) {
  const rest = source.slice(source.search(new RegExp(`^(?:async )?function ${name}\\(`, 'm')));
  const end = rest.slice(1).search(/\n(?:(?:async )?function |const \$|init\(\))/);
  return end < 0 ? rest : rest.slice(0, end + 1);
}
function context(architecture) {
  const elements = {};
  const $ = (id) => elements[id] ||= {value: '', checked: false, style: {}, textContent: '', classList: {toggle(k, on) { this[k] = on; }}};
  return {$, QuantStationUI: UI, MAX_EFFECTIVE_LORA_STRENGTH: 3, log() {}, setStatus() {}, attachEvents() {}, shortPath: (p) => p,
    defaultLoraStrategy: () => 'Balanced',
    state: {architecture, sourcePath: '/base.safetensors', loras: ['/a', '/b'].map((p) => ({path: p, strength: 1, strategy: 'Balanced', enabled: true}))}};
}
const visible = (c, id) => c.$(id).style.display === '';

test('only the options a method uses are shown', () => {
  for (const [method, arch, shown, hidden] of [
    ['comfyui', 'MiniMax H3', [], ['lora-adaptive-label', 'h3-turbo-complete-label', 'lora-strict-label']],
    ['additive', 'MiniMax H3', ['lora-adaptive-label', 'h3-turbo-complete-label'], ['krea2-unchain-label']],
    ['comfyui', 'Krea 2', ['krea2-unchain-label'], ['lora-adaptive-label']],
    ['consensus', 'Krea 2', ['lora-strict-label'], ['krea2-unchain-label', 'lora-adaptive-label']],
  ]) {
    const c = context(arch);
    c.$('lora-merge-algorithm').value = method; c.$('compose-merge-algorithm').value = method;
    vm.runInNewContext(`${fn('updateMergeMethodUI')}\nupdateMergeMethodUI()`, c);
    shown.forEach((id) => assert.ok(visible(c, id), `${method}/${arch} shows ${id}`));
    hidden.forEach((id) => assert.ok(!visible(c, id), `${method}/${arch} hides ${id}`));
    assert.equal(visible(c, 'compose-output-rank-field'), method !== 'comfyui');
    assert.ok(c.$('lora-method-note').textContent && c.$('compose-method-note').textContent);
  }
});

test('the ComfyUI note says when a setting breaks parity', () => {
  const plain = [{strategy: 'Balanced'}, {strategy: 'All'}];
  assert.equal(UI.mergeMethodNote('lora', 'comfyui', {loras: plain}).warn, false);
  for (const extra of [{loras: [{strategy: 'Motion'}]}, {loras: plain, protectRefiner: true}, {loras: plain, unchain: true}]) {
    const note = UI.mergeMethodNote('lora', 'comfyui', extra);
    assert.ok(note.warn && note.text.startsWith('Not the same'));
  }
});

test('stale hidden options are not sent', async () => {
  const c = context('Krea 2');
  c.$('lora-global-strength').value = '1'; c.$('model-name').value = 'out';
  for (const id of ['lora-adaptive', 'krea2-unchain', 'h3-turbo-complete', 'moss-turbo-complete']) c.$(id).checked = true;
  for (const [method, adaptive, unchain] of [['comfyui', false, true], ['additive', true, true], ['consensus', false, false]]) {
    c.$('lora-merge-algorithm').value = method;
    let body;
    c.api = async (url, options) => { body = JSON.parse(options.body); return {job_id: 'x'}; };
    await vm.runInNewContext(`${fn('startLoraMerge')}\nstartLoraMerge()`, c);
    assert.deepEqual([body.merge_algorithm, body.adaptive, body.krea2_unchain, body.h3_turbo_complete], [method, adaptive, unchain, false]);
  }
});

test('old defaults move to ComfyUI once; explicit and new choices stay', () => {
  const block = source.slice(source.indexOf('  const oldBakeDefault'), source.indexOf('  $("lora-adaptive").checked = lora'));
  const pick = (s) => {
    const c = {...context('Krea 2'), s, lora: s.lora || {}};
    vm.runInNewContext(block, c);
    return c.$('lora-merge-algorithm').value;
  };
  assert.equal(pick({}), 'comfyui');
  assert.equal(pick({lora: {mergeAlgorithm: 'additive'}}), 'comfyui');
  assert.equal(pick({lora: {mergeAlgorithm: 'additive', adaptive: true}}), 'additive');
  assert.equal(pick({lora: {mergeAlgorithm: 'consensus'}}), 'consensus');
  assert.equal(pick({mergeMethods: 2, lora: {mergeAlgorithm: 'graviton'}}), 'additive');
  assert.equal(pick({mergeMethods: 2, lora: {mergeAlgorithm: 'additive'}}), 'additive');
});
