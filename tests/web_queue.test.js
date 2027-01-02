'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');
const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');

function region(start, endRe) {
  const i = source.search(new RegExp(start.source, 'm'));
  assert.ok(i >= 0, `missing ${start}`);
  const rest = source.slice(i);
  const end = rest.slice(1).search(endRe);
  return end < 0 ? rest : rest.slice(0, end + 1);
}
const apiSource = region(/^async function api\(/, /\n(?:(?:async )?function |const )/);
const labelSource = region(/^function queueLabel\(/, /\n(?:async )?function /);
const baseSource = region(/^function baseName\(/, /\n(?:async )?function /);
const routeSource = source.match(/const ROUTE_MODE = Object\.freeze\(\{[\s\S]*?\}\);/)[0];

test('queue UI elements exist in index.html', () => {
  for (const id of ['queue-add', 'queue-open', 'queue-count', 'queue-dialog', 'queue-list', 'queue-detail', 'queue-run', 'queue-stop', 'queue-clear', 'norm-list', 'norm-results']) {
    assert.match(html, new RegExp(`id="${id}"`), `missing #${id}`);
  }
});

function apiContext(queueCapture) {
  const posts = [];
  const c = {posts,
    state: {queueCapture, queueCaptured: null},
    fetch: async (url, opts) => {
      posts.push({url, body: opts.body ? JSON.parse(opts.body) : undefined});
      return {ok: true, json: async () => ({job_id: 'j1'})};
    }};
  vm.runInNewContext(`${routeSource}\n${baseSource}\n${labelSource}\n${apiSource}`, c);
  return c;
}

test('queue capture redirects a workflow POST into /api/queue with mode and label', async () => {
  const c = apiContext(true);
  const payload = JSON.stringify({model_name: 'Mix', formats: ['NVFP4'], loras: []});
  await assert.rejects(
    c.api('/api/quantize', {method: 'POST', body: payload}),
    err => err.queued === true);
  assert.equal(c.posts.length, 1);
  assert.equal(c.posts[0].url, '/api/queue');
  assert.equal(c.posts[0].body.mode, 'quantize');
  assert.match(c.posts[0].body.label, /Quantize Mix \(NVFP4\)/);
  assert.deepEqual(c.posts[0].body.payload, JSON.parse(payload));
  assert.equal(c.state.queueCaptured.mode, 'quantize');
});

test('queue capture leaves non-workflow and GET requests untouched', async () => {
  const c = apiContext(true);
  await c.api('/api/ping');
  assert.equal(c.posts.length, 1);
  assert.equal(c.posts[0].url, '/api/ping');
});

test('normalizer batch labels count adapters, bake labels list adapters', () => {
  const c = apiContext(false);
  assert.match(c.queueLabel('lora-normalize', {input_paths: ['/a.safetensors', '/b.safetensors']}), /Normalize 2 adapter\(s\)/);
  assert.match(c.queueLabel('moss-lora-convert', {input_path: '/x/y.safetensors'}), /MOSS\u2192fused 1 adapter\(s\)/);
  assert.match(c.queueLabel('lora-merge', {loras: [1, 2], output_name: 'Baked'}), /Bake 2 adapter\(s\) \u2192 Baked/);
  assert.match(c.queueLabel('lora-extract', {base_path: '/m/base.safetensors', model_name: 'New', recipe: 'generic'}), /Extract \(generic\) base\.safetensors \u2192 New/);
});

test('queue modes match server-registered routes', () => {
  const go = fs.readFileSync(path.join(__dirname, '../internal/app/server.go'), 'utf8');
  const routes = Object.keys(vm.runInNewContext(`${routeSource}\nROUTE_MODE`));
  assert.ok(routes.length >= 10);
  for (const route of routes) {
    assert.ok(go.includes(`"POST ${route}"`), `route ${route} not registered in Go`);
  }
});
