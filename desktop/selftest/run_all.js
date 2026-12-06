// Полная автопроверка «модель корректно идёт в фоне» (Linux; нужны Xvfb и оконный менеджер xfwm4 — для настоящего сворачивания).
//   npm run selftest            (из desktop/)       — по умолчанию 60 с в фоне
//   HIDDEN_FOR=20 npm run selftest                   — короче
// Сценарии: окно видно всё время; окно свёрнуто (настоящий minimize через WM); окно скрыто (hide);
// «как браузер» (троттлинг включён) — свёрнуто; контроль: старая версия страницы (шаги в requestAnimationFrame) — скрыто.
// Для каждого: скорость тиков до/в фоне/после и совпадение отпечатков состояния с эталоном из чистого node.
'use strict';
const { spawn, spawnSync, execFileSync } = require('child_process');
const fs = require('fs'), path = require('path'), os = require('os');
const { reference } = require('./reference.js');

const ROOT = path.join(__dirname, '..');
const OUT = path.join(__dirname, 'out'); fs.mkdirSync(OUT, { recursive: true });
const HIDDEN_FOR = +(process.env.HIDDEN_FOR || 60), SPEED = +(process.env.SPEED || 2), SEED = +(process.env.SEED || 1000);
const DISPLAY = ':97';
// исходная страница (до отделения шагов от отрисовки) — коммит из channel.json (selftestBaseline); берём из git
const OLD_BASE = process.env.OLD_BASE || require('../channel.json').selftestBaseline;
let OLD_HTML = process.env.OLD_HTML || null;
if (!OLD_HTML) {
  try {
    OLD_HTML = path.join(OUT, 'old_ants_arch4.html');
    fs.writeFileSync(OLD_HTML, execFileSync('git', ['show', OLD_BASE + ':anim/ants_arch4.html'], { cwd: __dirname, maxBuffer: 1e8 }));
  } catch (e) { OLD_HTML = null; }
}
const electron = path.join(ROOT, 'node_modules', '.bin', 'electron');

const xvfb = spawn('Xvfb', [DISPLAY, '-screen', '0', '1400x1000x24'], { stdio: 'ignore' });
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function runElectron(name, env) {
  const outFile = path.join(OUT, name + '.json');
  const r = spawnSync(electron, ['--no-sandbox', '.'], {
    cwd: ROOT, encoding: 'utf8', timeout: (HIDDEN_FOR + 60) * 1000,
    env: { ...process.env, DISPLAY, ANT_DESKTOP_SELFTEST: '1', ANT_SHOW: '1', ANT_OUT: outFile, ANT_SEED: String(SEED), ANT_SPEED: String(SPEED),
      ANT_HIDDEN_FOR: String(HIDDEN_FOR), ...env },
  });
  if (!fs.existsSync(outFile)) throw new Error(name + ': нет результата\n' + r.stderr);
  return JSON.parse(fs.readFileSync(outFile, 'utf8'));
}
const rate = (a, b) => (b.t - a.t) / (b.at - a.at);

(async () => {
  await sleep(1500);
  const wm = spawn('xfwm4', [], { stdio: 'ignore', env: { ...process.env, DISPLAY } });
  await sleep(2500);
  const scenarios = [
    ['visible',            { ANT_MODE: 'visible' }],
    ['minimize',           { ANT_MODE: 'minimize' }],
    ['hide',               { ANT_MODE: 'hide' }],
    ['minimize-browser',   { ANT_MODE: 'minimize', ANT_THROTTLE: '1' }],
  ];
  if (OLD_HTML) scenarios.push(['CONTROL-old-hide', { ANT_MODE: 'hide', ANT_THROTTLE: '1', ANT_HTML: OLD_HTML, ANT_LEGACY: '1' }]);
  const results = [];
  for (const [name, env] of scenarios) {
    process.stderr.write('... ' + name + '\n');
    results.push([name, runElectron(name, env)]);
  }
  wm.kill(); xvfb.kill();

  const maxTick = Math.max(...results.map(([, d]) => d.samples[d.samples.length - 1].t));
  const ref = reference(SEED, Math.ceil(maxTick / 250) * 250);
  const refOld = OLD_HTML ? reference(SEED, Math.ceil(maxTick / 250) * 250, OLD_HTML) : null;

  const lines = [];
  lines.push(`Сид ${SEED}, скорость ${SPEED} тик/кадр (= ${SPEED * 60} тиков/с), в фоне ${HIDDEN_FOR} с. Electron ${results[0][1].electron}, Chromium ${results[0][1].chrome}.`, '');
  lines.push('| сценарий | тиков/с до | тиков/с в фоне | тиков/с после | кадров rAF в фоне | тиков всего | отпечатки == эталон (чистый node) | == исходное ядро (' + OLD_BASE + ') |');
  lines.push('|---|---|---|---|---|---|---|---|');
  let allOk = true;
  for (const [name, d] of results) {
    const S = d.samples, by = (l) => S.find(s => s.label === l);
    const pre = by('before-hide'), jh = by('just-after-hide'), eh = by('end-hidden'), post = by('after-restore'), s0 = S[0];
    const before = rate(s0, pre), during = rate(jh, eh), after = rate(eh, post);
    const raf = eh.raf - jh.raf;
    let cmp = '—', cmpOld = '—';
    if (d.hashes) {
      const ks = Object.keys(d.hashes); const bad = ks.filter(k => ref[k] !== d.hashes[k]);
      cmp = `${ks.length - bad.length}/${ks.length} (тик ≤ ${Math.max(...ks)})`; if (bad.length) { cmp += ' ✗'; allOk = false }
      if (refOld) { const b2 = ks.filter(k => refOld[k] !== d.hashes[k]); cmpOld = `${ks.length - b2.length}/${ks.length}`; if (b2.length) { cmpOld += ' ✗'; allOk = false } }
    }
    lines.push(`| ${name} | ${before.toFixed(1)} | ${during.toFixed(1)} | ${after.toFixed(1)} | ${raf} | ${post.t} | ${cmp} | ${cmpOld} |`);
    if (d.errors.length) lines.push(`|  | ошибки: ${d.errors.join('; ')} | | | | | | |`);
  }
  const text = lines.join('\n');
  fs.writeFileSync(path.join(OUT, 'report.md'), text + '\n');
  console.log(text);
  process.exit(0);
})().catch(e => { try { xvfb.kill() } catch (_) {} console.error(e); process.exit(1); });
