#!/bin/sh
# Gọi biber. Trên một số bản macOS, biber của TeX Live không tự tách được phần
# mã của máy; khi đó tách sẵn một bản vào build/bin rồi dùng bản này.
if biber --version >/dev/null 2>&1; then exec biber "$@"; fi
ban_tach=build/bin/biber
if [ ! -x "$ban_tach" ]; then
  mkdir -p build/bin
  lipo "$(command -v biber)" -thin "$(uname -m)" -output "$ban_tach" || exit 1
  chmod +x "$ban_tach"
fi
exec "$ban_tach" "$@"
