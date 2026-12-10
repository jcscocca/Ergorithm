#!/bin/sh
# bundle.sh <the built mlx-serve checkout> <new folder>: the server and its libraries in one folder, to copy to both Macs.
set -eu
src=${1:?the mlx-serve checkout}; out=${2:?a new folder}
[ ! -e "$out" ] || { echo "$out exists" >&2; exit 1; }
mkdir -p "$out/lib"
cp "$src/zig-out/bin/mlx-serve" "$out/"
cp "$src"/lib/mlx/lib/libmlx.dylib "$src"/lib/mlx/lib/libmlxc.dylib "$src"/lib/mlx/lib/libjaccl.dylib "$src"/lib/mlx/lib/mlx.metallib "$out/lib/"
webp=$(otool -L "$out/mlx-serve" | awk '/libwebp/ {print $1}')
cp -L "$webp" "$(dirname "$webp")/libsharpyuv.0.dylib" "$out/lib/"
chmod u+w "$out/lib/"*
install_name_tool -change "$webp" @rpath/libwebp.7.dylib "$out/mlx-serve"
install_name_tool -id @rpath/libwebp.7.dylib "$out/lib/libwebp.7.dylib"
otool -L "$out/lib/libwebp.7.dylib" | awk '/libsharpyuv/ {print $1}' | while read -r y; do install_name_tool -change "$y" @rpath/libsharpyuv.0.dylib "$out/lib/libwebp.7.dylib"; done
codesign --force --sign - "$out"/lib/*.dylib "$out/mlx-serve"
cp "$src/LICENSE" "$src/LICENSE-APACHE-2.0" "$src/NOTICE" "$out/"
"$out/mlx-serve" --version
