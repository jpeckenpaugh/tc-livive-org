import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');

test('required static files exist', () => {
  for (const file of ['index.html', 'app.js', 'style.css', 'onnx.js', 'onnx-data.js']) {
    assert.ok(fs.existsSync(path.join(ROOT, file)), `Missing ${file}`);
  }
});

test('config/default.json is valid and has server port', () => {
  const cfg = JSON.parse(fs.readFileSync(path.join(ROOT, 'config/default.json'), 'utf8'));
  assert.equal(typeof cfg.server.port, 'number');
  assert.ok(fs.existsSync(path.join(ROOT, cfg.models.onnx)), 'Missing ONNX model');
  assert.ok(fs.existsSync(path.join(ROOT, cfg.models.vocab)), 'Missing vocab JSON');
  assert.ok(fs.existsSync(path.join(ROOT, cfg.models.reference)), 'Missing reference JSON');
});

test('trot-vocab.json and trot-ref.json are well-formed', () => {
  const vocab = JSON.parse(fs.readFileSync(path.join(ROOT, 'models/trot-vocab.json'), 'utf8'));
  const ref = JSON.parse(fs.readFileSync(path.join(ROOT, 'models/trot-ref.json'), 'utf8'));
  assert.ok(Array.isArray(vocab) || typeof vocab === 'object');
  assert.ok(Array.isArray(ref) || typeof ref === 'object');
});
