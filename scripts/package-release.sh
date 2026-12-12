#!/usr/bin/env bash
# Packages a release build of neurotop for one target.
#
#   scripts/package-release.sh <target> <tar.gz|zip>
#
# Expects `cargo build --release --locked -p neurotop` (with `--target <target>` or not) to have
# run. Writes `dist/neurotop-<version>-<target>.<ext>` holding the binary, README, licences and
# changelog, and `<archive>.sha256` next to it. Runs on Linux, macOS and Windows (Git Bash).
set -euo pipefail

target="${1:?usage: package-release.sh <target> <tar.gz|zip>}"
ext="${2:?usage: package-release.sh <target> <tar.gz|zip>}"
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

version="$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)"
[ -n "$version" ] || { echo "no version in Cargo.toml" >&2; exit 1; }

binary=neurotop
case "$target" in *windows*) binary=neurotop.exe ;; esac
built="target/$target/release/$binary"
[ -f "$built" ] || built="target/release/$binary"
[ -f "$built" ] || { echo "no release build found for $target" >&2; exit 1; }

name="neurotop-$version-$target"
stage="dist/$name"
rm -rf "$stage"
mkdir -p "$stage"
cp "$built" README.md LICENSE-MIT LICENSE-APACHE CHANGELOG.md "$stage/"

cd dist
case "$ext" in
  tar.gz) tar -czf "$name.tar.gz" "$name" ;;
  zip)
    rm -f "$name.zip"
    if command -v 7z >/dev/null 2>&1; then
      7z a -tzip -bso0 "$name.zip" "$name" >/dev/null
    elif command -v zip >/dev/null 2>&1; then
      zip -qr "$name.zip" "$name"
    else
      powershell.exe -NoProfile -Command "Compress-Archive -Path '$name' -DestinationPath '$name.zip'"
    fi
    ;;
  *) echo "unknown archive type: $ext" >&2; exit 1 ;;
esac
rm -rf "$name"

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$name.$ext" > "$name.$ext.sha256"
else
  shasum -a 256 "$name.$ext" > "$name.$ext.sha256"
fi
echo "dist/$name.$ext"
