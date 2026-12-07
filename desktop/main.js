// Десктопное приложение «Ant Pedal»: оболочка Electron вокруг ../anim/ants_arch4.html.
// Код модели не копируется и не форкается: окно грузит тот же самый HTML, что и страница на GitHub Pages.
// Главное отличие от вкладки браузера — моделирование не засыпает, когда окно свёрнуто, скрыто или перекрыто.
'use strict';
const { app, BrowserWindow, Menu, powerSaveBlocker, shell } = require('electron');
const path = require('path');
const fs = require('fs');

// Без этих флагов Chromium троттлит таймеры и перестаёт рисовать скрытые/перекрытые окна.
// (backgroundThrottling:false ниже отключает то же на уровне окна; флаги — для окклюзии и «backgrounding» рендерера.)
// AppImage на свежем Ubuntu (24.04+) без настроенного SUID-песочника не стартует; приложение грузит только свой локальный HTML
if (process.platform === 'linux' && process.env.APPIMAGE) app.commandLine.appendSwitch('no-sandbox');

// Канал сборки (main / develop): имя, каталог настроек. Версии из main и develop ставятся рядом и не мешают друг другу.
const CH = (() => { try { return require('./channel.json'); } catch (_) { return { channel: 'main', productName: 'Ant Pedal', userDataDir: 'ant-pedal' }; } })();
app.setPath('userData', path.join(app.getPath('appData'), CH.userDataDir));

const SELFTEST = !!process.env.ANT_DESKTOP_SELFTEST;
// ANT_THROTTLE=1 (только в автотесте) — контрольный режим «как обычный браузер»: ничего не отключаем
const THROTTLE = SELFTEST && process.env.ANT_THROTTLE === '1';
if (!THROTTLE) {
  app.commandLine.appendSwitch('disable-renderer-backgrounding');
  app.commandLine.appendSwitch('disable-background-timer-throttling');
  app.commandLine.appendSwitch('disable-backgrounding-occluded-windows');
}

function htmlPath() {
  if (process.env.ANT_HTML) return path.resolve(process.env.ANT_HTML); // для автотестов
  const packaged = path.join(process.resourcesPath || '', 'anim', 'ants_arch4.html');
  if (app.isPackaged && fs.existsSync(packaged)) return packaged;
  return path.join(__dirname, '..', 'anim', 'ants_arch4.html');
}

let win = null;
let blockerId = -1;

function createWindow(query) {
  win = new BrowserWindow({
    width: 1280, height: 900,
    title: CH.productName + ' — муравейник-машина',
    backgroundColor: '#ffffff',
    icon: path.join(__dirname, 'icon.png'), // своя иконка окна и панели задач (у develop — бирюзовая с ключом)
    show: !SELFTEST || process.env.ANT_SHOW === '1',
    webPreferences: {
      backgroundThrottling: THROTTLE, // главное: рендерер не замедляется, когда окно скрыто/свёрнуто
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  // в заголовке окна всегда видно, какая это версия
  win.on('page-title-updated', (e, t) => { e.preventDefault(); win.setTitle(CH.productName + ' — ' + t); });
  win.loadFile(htmlPath(), query ? { search: query } : undefined);
  // внешние ссылки — в системный браузер
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: 'deny' }; });
  win.on('closed', () => { win = null; });
  return win;
}

app.whenReady().then(() => {
  // не даём системе приостановить процесс (но экран гаснуть может — это не 'prevent-display-sleep')
  blockerId = powerSaveBlocker.start('prevent-app-suspension');
  if (SELFTEST) {
    require('./selftest/harness.js').run({ app, createWindow, getWindow: () => win, blockerId, powerSaveBlocker });
    return;
  }
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: 'Окно', submenu: [{ role: 'reload', label: 'Перезапустить' }, { role: 'toggleDevTools', label: 'Инструменты разработчика' }, { role: 'togglefullscreen', label: 'Во весь экран' }, { role: 'quit', label: 'Выход' }] },
  ]));
  createWindow();
  app.on('activate', () => { if (!BrowserWindow.getAllWindows().length) createWindow(); });
});

app.on('window-all-closed', () => { app.quit(); });
app.on('quit', () => { if (blockerId >= 0 && powerSaveBlocker.isStarted(blockerId)) powerSaveBlocker.stop(blockerId); });
