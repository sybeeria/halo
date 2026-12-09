#!/usr/bin/env bash
# Install the Linux CAD runtime beside Halo without modifying the image's Python.
set -euo pipefail
umask 022
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

root="${CAD_RUNTIME_DIR:-/tmp/halo-cad-runtime-0.14.0-${UID}}"
# Set both defaults when a redistribution-reviewed bundle is published.
default_bundle_url=""
default_bundle_sha256=""
bundle_url="${CAD_BUNDLE_URL-$default_bundle_url}"
sha="${CAD_BUNDLE_SHA256-$default_bundle_sha256}"
python="${CAD_BOOTSTRAP_PYTHON:-python}"
while (( $# )); do
    case "$1" in
        --target) root=$2; shift 2 ;;
        --bundle-url) bundle_url=$2; shift 2 ;;
        --sha256) sha=$2; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ -n "$bundle_url" || -n "$sha" ]]; then
    if [[ -z "$bundle_url" || ! "$sha" =~ ^[0-9a-fA-F]{64}$ ]]; then
        echo "Bundle mode requires a URL and its 64-digit SHA256" >&2
        exit 2
    fi
    sha="${sha,,}"
fi

mkdir -p -- "$root"
root=$(cd -- "$root" && pwd -P)
# The default path sits in a shared /tmp: refuse a directory another user created or can write into,
# since its .complete marker and site-packages would be trusted below.
if [[ ! -O "$root" ]] || [[ -n $(find "$root" -maxdepth 0 \( -perm -g+w -o -perm -o+w \) -print) ]]; then
    echo "CAD runtime directory $root must be owned by uid $(id -u) and not group- or world-writable" >&2
    exit 2
fi
exec 9>"$root/.lock"
flock 9
abi=$("$python" -c 'import sys; print(sys.implementation.cache_tag)')
arch=$(uname -m)
if [[ "$abi" != cpython-312 || "$arch" != x86_64 || $(uname -s) != Linux ]]; then
    echo "CAD runtime requires Linux x86_64 and CPython 3.12" >&2
    exit 2
fi
packages_sha=$(cat "$here/debs-noble-amd64.txt" "$here/requirements-linux-x86_64-py312.txt" | sha256sum)
package_target="$root/${abi}-${arch}-${packages_sha%% *}"
target="$package_target"

prepare_stage() {
    stage=$(mktemp -d "$root/.stage.XXXXXXXX")
    trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$stage"' EXIT
    chmod 755 "$stage"
}

finish_stage() {
    PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH="$stage/lib" PYTHONPATH="$stage/python" "$python" -c \
        'import ctypes, build123d; assert build123d.__version__ == "0.14.0"; ctypes.CDLL("libseccomp.so.2")' >&2
    touch -- "$stage/.complete"
    mv -T -- "$stage" "$target"
    trap - EXIT
}

if [[ -n "$bundle_url" ]]; then
    target="$root/${abi}-${arch}-${sha}"
    if [[ ! -f "$target/.complete" ]]; then
        prepare_stage
        if curl --fail --silent --show-error --location --retry 2 --connect-timeout 15 \
            "$bundle_url" -o "$stage/runtime.tar.gz"; then
            printf '%s  %s\n' "$sha" "$stage/runtime.tar.gz" | sha256sum --check --status
            tar --extract --gzip --file "$stage/runtime.tar.gz" --directory "$stage" --no-same-owner
            unlink "$stage/runtime.tar.gz"
            finish_stage
            echo "CAD runtime: verified bundle" >&2
        else
            "$python" -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$stage"
            trap - EXIT
            target="$package_target"
            echo "CAD runtime: bundle download failed; using pinned upstream packages" >&2
        fi
    fi
fi

if [[ ! -f "$target/.complete" ]]; then
    prepare_stage
    "$python" -m pip install --disable-pip-version-check --no-compile --no-deps --only-binary=:all: --require-hashes \
        --target "$stage/python" --requirement "$here/requirements-linux-x86_64-py312.txt" >&2
    mkdir -- "$stage/unpacked" "$stage/lib"
    mkdir -p -- "$stage/LICENSES/debs"
    while read -r digest archive_path; do
        package="$stage/${archive_path##*/}"
        curl --fail --silent --show-error --location --retry 2 \
            "https://archive.ubuntu.com/ubuntu/$archive_path" -o "$package"
        printf '%s  %s\n' "$digest" "$package" | sha256sum --check --status
        dpkg-deb -x "$package" "$stage/unpacked"
        unlink "$package"
    done < "$here/debs-noble-amd64.txt"
    for dir in "$stage"/unpacked/usr/lib/*-linux-gnu "$stage"/unpacked/lib/*-linux-gnu; do
        if [[ -d "$dir" ]]; then
            cp -a "$dir"/. "$stage/lib/"
        fi
    done
    for copyright in "$stage"/unpacked/usr/share/doc/*/copyright; do
        package=$(basename -- "$(dirname -- "$copyright")")
        cp -L -- "$copyright" "$stage/LICENSES/debs/$package"
    done
    "$python" -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$stage/unpacked"
    finish_stage
    echo "CAD runtime: verified upstream packages" >&2
fi

printf 'export CAD_PYTHONPATH=%q\n' "$target/python"
printf 'export CAD_LD_LIBRARY_PATH=%q\n' "$target/lib"
