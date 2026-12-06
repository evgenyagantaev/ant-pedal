// Автопроверка «модель идёт в фоне». Запускается main.js при ANT_DESKTOP_SELFTEST=1 (см. run_all.js).
// Сценарий (переменные окружения):
//   ANT_MODE=visible|minimize|hide   что делаем с окном после ANT_HIDE_AFTER секунд
//   ANT_SEED, ANT_SPEED              сид и скорость (тиков/кадр, 60 «кадров»/с)
//   ANT_HIDE_AFTER (с, по умолч. 5)  сколько окно видно до сворачивания
//   ANT_HIDDEN_FOR (с, по умолч. 60) сколько держим окно свёрнутым/скрытым
//   ANT_SHOWN_AFTER (с, по умолч. 5) сколько после возврата окна
//   ANT_OUT                          файл JSON с результатом
//   ANT_HTML                         другой HTML (например, старая версия, где шаги привязаны к rAF)
'use strict';
const fs = require('fs');
const env = process.env;
const num = (k, d) => (env[k] != null && env[k] !== '' ? +env[k] : d);

exports.run = ({ app, createWindow, getWindow, blockerId, powerSaveBlocker }) => {
  const mode = env.ANT_MODE || 'visible';
  const seed = num('ANT_SEED', 1000), speed = num('ANT_SPEED', 2);
  const tHide = num('ANT_HIDE_AFTER', 5), tHidden = num('ANT_HIDDEN_FOR', 60), tAfter = num('ANT_SHOWN_AFTER', 5);
  const legacy = !!env.ANT_HTML && env.ANT_LEGACY === '1';
  const win = createWindow(legacy ? '' : `seed=${seed}&speed=${speed}&autoplay&selfcheck`);
  const wc = win.webContents;
  const out = { mode, seed, speed, html: env.ANT_HTML || 'anim/ants_arch4.html', legacy, samples: [], phases: [], errors: [],
    electron: process.versions.electron, chrome: process.versions.chrome,
    powerBlocker: powerSaveBlocker.isStarted(blockerId) };
  const t0 = Date.now(), now = () => (Date.now() - t0) / 1000;
  wc.on('console-message', (e, level, message) => { if (level >= 3) out.errors.push(message); });
  wc.on('render-process-gone', (e, d) => out.errors.push('render-process-gone ' + d.reason));
  const js = (code) => wc.executeJavaScript(code, true);
  const sample = async (label) => {
    const w = getWindow();
    const r = await js('({t:_antUI.col.t,playing:_antUI.playing,vis:document.visibilityState,raf:window.__raf||0,hidden:document.hidden})');
    out.samples.push({ at: +now().toFixed(2), label, ...r, minimized: w ? w.isMinimized() : null, visible: w ? w.isVisible() : null });
    return r;
  };
  const phase = (name) => { out.phases.push({ name, at: +now().toFixed(2) }); };

  wc.once('did-finish-load', async () => {
    try {
      await js('window.__raf=0;(function f(){window.__raf++;requestAnimationFrame(f)})()');
      if (legacy) await js(`_antUI.newColony(${seed});_antUI.setSpeed(${speed});document.getElementById('bPlay').click()`);
      phase('start');
      const timer = setInterval(() => { sample('tick').catch(e => out.errors.push(String(e))); }, 1000);
      const wait = (s) => new Promise(r => setTimeout(r, s * 1000));
      await wait(tHide);
      await sample('before-hide');
      phase(mode);
      if (mode === 'minimize') getWindow().minimize();
      else if (mode === 'hide') getWindow().hide();
      await wait(1);
      await sample('just-after-hide');
      await wait(tHidden - 1);
      await sample('end-hidden');
      phase('restore');
      if (mode === 'minimize') getWindow().restore();
      else if (mode === 'hide') getWindow().show();
      await wait(tAfter);
      await sample('after-restore');
      clearInterval(timer);
      if (!legacy) {
        const sc = await js('({hashes:_antUI.selfcheck.hashes,ticks:_antUI.selfcheck.ticks})');
        out.hashes = sc.hashes; out.ticksRun = sc.ticks;
      }
      phase('done');
    } catch (e) { out.errors.push(String(e && e.stack || e)); }
    if (env.ANT_OUT) fs.writeFileSync(env.ANT_OUT, JSON.stringify(out, null, 1));
    app.exit(0);
  });
};
