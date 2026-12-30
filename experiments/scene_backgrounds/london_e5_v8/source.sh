set -eu
src=../../../gujarati-dec18/parth-gujarati-native-accent-v2.mp4
test "$(shasum -a 256 "$src" | cut -d' ' -f1)" = 7512891b5f7283f1a435676be470f2bb20efb84cebc88f3c0cb03e35debb9647
ffmpeg -v error -y -ss 17.48 -i "$src" -t 30 -vf 'scale=1632:918:flags=lanczos,crop=1406:918:0:0,pad=1920:1080:514:162' -c:v libx264 -crf 12 -c:a aac -b:a 192k v8/new85.mp4
