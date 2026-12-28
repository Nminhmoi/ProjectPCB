#!/bin/sh
# Build báo cáo rồi kiểm tra log, nội dung và xuất ảnh từng trang.
#   sh scripts/kiem_tra.sh
cd "$(dirname "$0")/.." || exit 1
PATH="/Library/TeX/texbin:$PATH"

latexmk -lualatex -interaction=nonstopmode -halt-on-error -file-line-error \
  -outdir=build main.tex >build/latexmk.out 2>&1 || {
  echo "BUILD LỖI:"; grep -nE -m1 -A8 '^[^ ]+:[0-9]+: |^!' build/main.log || tail -15 build/latexmk.out; exit 1; }

loi=0
echo "== Cảnh báo trong log"
# Bỏ qua có chủ đích: biblatex và csquotes không có bản tiếng Việt, báo cáo dùng kiểu IEEE tiếng Anh.
grep -nE 'Warning|Missing character|(Over|Under)full|undefined' build/main.log \
  | grep -vE "(biblatex|csquotes) Warning: .*'vietnamese'" && loi=1
grep -E 'WARN|ERROR' build/main.blg && loi=1

echo "== Trích chữ và xuất ảnh trang"
rm -f build/page-*.png
so_trang=$(sed -n 's/^Output written on .*(\([0-9]*\) page.*/\1/p' build/main.log)
gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=txtwrite -o build/main.txt build/main.pdf &
seq -f '%03g' 1 "$so_trang" | xargs -P 4 -I{} sh -c \
  'n=$(expr {} + 0); gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r80 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
   -dFirstPage=$n -dLastPage=$n -o build/page-{}.png build/main.pdf'
wait

LC_ALL=C grep -an '??' build/main.txt && loi=1
echo "Số trang: $so_trang"
echo "Chỗ cần bổ sung:"
grep -rnoE '\\(CanBoSung|AnhHoacCho)\{[^}]*\}(\{[^}]*\})?' sections/
[ $loi -eq 0 ] && echo "KẾT QUẢ: ĐẠT" || echo "KẾT QUẢ: CÒN CẢNH BÁO, xem ở trên"
exit $loi
