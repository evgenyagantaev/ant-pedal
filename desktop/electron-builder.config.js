// Конфиг сборки. Общий для веток; всё, чем отличаются версии main и develop, — в channel.json.
const ch = require('./channel.json');
module.exports = {
  appId: ch.appId,
  productName: ch.productName,
  artifactName: ch.artifactPrefix + '-${version}.${ext}',
  directories: { output: 'release' },
  files: ['main.js', 'package.json', 'channel.json', 'icon.png'],
  extraResources: [{ from: '../anim/ants_arch4.html', to: 'anim/ants_arch4.html' }],
  // name в упакованном package.json задаёт WM_CLASS окна и имя каталога по умолчанию — разводим версии
  extraMetadata: { name: ch.executableName, productName: ch.productName, desktopName: ch.executableName + '.desktop' },
  linux: {
    category: 'Education',
    executableName: ch.executableName,
    synopsis: 'Муравейник-машина: симуляция колонии',
    maintainer: 'Evgeny Agantaev <evgeny@i-brain.tech>',
    icon: 'icon.png',
    target: ['AppImage', 'deb'],
    desktop: { entry: { Name: ch.launcherName, StartupWMClass: ch.wmClass, Comment: 'Симуляция муравьиной колонии; идёт и в фоне' } },
  },
  deb: { compression: 'gz', packageName: ch.executableName },
  win: { icon: 'icon.png', target: ['portable'] },
};
