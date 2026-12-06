// Эталон: те же тики в чистом node (без DOM и планировщика) → отпечатки состояния на тех же тиках.
// node reference.js <seed> <maxTick> [путь к html с Colony]  → JSON {tick: hash}
'use strict';
const fs = require('fs'), path = require('path');
const load = (file) => {
  const html = fs.readFileSync(file, 'utf8');
  const core = html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
  return new Function(core + ';return {Colony,stateHash:typeof stateHash==="function"?stateHash:null};')();
};
exports.reference = (seed, maxTick, file, every = 250) => {
  const cur = load(path.join(__dirname, '..', '..', 'anim', 'ants_arch4.html'));
  const { Colony } = file ? load(file) : cur; // Colony — из file (например, из исходной версии), отпечаток — всегда из текущей
  // те же опции, что у newColony() в UI по умолчанию
  const c = new Colony(seed, { control: false, adaptive: true, pedalDead: false, reg4c: true, path: true, contrast: true });
  const h = {};
  for (let t = 1; t <= maxTick; t++) { c.step(); if (c.t % every === 0) h[c.t] = cur.stateHash(c); }
  return h;
};
if (require.main === module) {
  const [seed, maxTick, file] = process.argv.slice(2);
  console.log(JSON.stringify(exports.reference(+seed, +maxTick, file)));
}
