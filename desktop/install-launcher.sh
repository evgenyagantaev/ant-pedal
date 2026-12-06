#!/usr/bin/env bash
# Ставит ярлык «Ant Pedal» в меню приложений для AppImage (для .deb ярлык ставится сам).
# Использование: ./install-launcher.sh /путь/к/Ant\ Pedal-0.1.0.AppImage
set -euo pipefail
APPIMAGE="$(readlink -f "${1:?укажи путь к AppImage}")"
[ -f "$APPIMAGE" ] || { echo "нет файла $APPIMAGE" >&2; exit 1; }
chmod +x "$APPIMAGE"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/512x512/apps"
mkdir -p "$APPS" "$ICONS"
cp "$DIR/icon.png" "$ICONS/ant-pedal.png"
cat > "$APPS/ant-pedal.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Ant Pedal
Name[ru]=Муравейник-машина (Ant Pedal)
Comment=Симуляция муравьиной колонии АРХ 4c / 5C; идёт и в фоне
Exec="$APPIMAGE" %U
Icon=ant-pedal
Terminal=false
Categories=Education;Science;
StartupWMClass=Ant Pedal
DESK
update-desktop-database "$APPS" 2>/dev/null || true
echo "Готово: $APPS/ant-pedal.desktop"
