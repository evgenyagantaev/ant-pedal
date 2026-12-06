#!/usr/bin/env bash
# Ставит ярлык в меню приложений для AppImage (для .deb ярлык ставится сам).
# Имена берутся из channel.json рядом со скриптом (версия из main или из develop), либо из второго аргумента.
# Использование: ./install-launcher.sh /путь/к/AntPedal-main-0.1.0.AppImage [channel.json]
set -euo pipefail
APPIMAGE="$(readlink -f "${1:?укажи путь к AppImage}")"
[ -f "$APPIMAGE" ] || { echo "нет файла $APPIMAGE" >&2; exit 1; }
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CH="${2:-$DIR/channel.json}"
get() { sed -n "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p" "$CH" | head -1; }
NAME="$(get launcherName)"; EXE="$(get executableName)"; WM="$(get wmClass)"
[ -n "$NAME" ] && [ -n "$EXE" ] || { echo "не прочитал имена из $CH" >&2; exit 1; }
chmod +x "$APPIMAGE"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/512x512/apps"
mkdir -p "$APPS" "$ICONS"
cp "$DIR/icon.png" "$ICONS/$EXE.png"
cat > "$APPS/$EXE.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=$NAME
Comment=Симуляция муравьиной колонии; идёт и в фоне
Exec="$APPIMAGE" %U
Icon=$EXE
Terminal=false
Categories=Education;
StartupWMClass=$WM
DESK
update-desktop-database "$APPS" 2>/dev/null || true
echo "Готово: $APPS/$EXE.desktop ($NAME)"
