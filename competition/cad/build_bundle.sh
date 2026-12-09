#!/usr/bin/env bash
# Run in the target Halo image. Keeps the archive and its SHA256 sidecar only.
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash competition/cad/build_bundle.sh OUTPUT.tar.gz" >&2
    exit 2
fi
out=$1
mkdir -p -- "$(dirname -- "$out")"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
scratch=$(mktemp -d)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
CAD_BUNDLE_URL= CAD_BUNDLE_SHA256= bash "$here/bootstrap.sh" --target "$scratch/runtime" > "$scratch/env"
source "$scratch/env"
runtime=$(dirname -- "$CAD_PYTHONPATH")
licenses="$runtime/LICENSES"
install -m 0644 -- "$here/../venue/cad-runtime-NOTICE" "$licenses/NOTICE"
while read -r digest source filename; do
    curl --fail --silent --show-error --location --retry 2 "$source" -o "$licenses/$filename"
    printf '%s  %s\n' "$digest" "$licenses/$filename" | sha256sum --check --status
done <<'LICENSES'
e237fa56668030e928551ddd60f05df5fe957f75eab874bbd017e085ed722e7c https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/b8f597c677811d1f9f4d8a97f5ae2825c0353a42/LICENSE_LGPL_21.txt LICENSE_LGPL_21.txt
04580a884ea6cea294402649ff7b5cbb167d47462d1340a4ed33e550db10a81b https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/b8f597c677811d1f9f4d8a97f5ae2825c0353a42/OCCT_LGPL_EXCEPTION.txt OCCT_LGPL_EXCEPTION.txt
a13caea71627202ad33cc4cafafdd18e667e16716488f8d9c568127121fb89fd https://raw.githubusercontent.com/CadQuery/OCP/a6d078cfda3e5e695c68d2bfbfe38e91b0ccb566/LICENSE OCP-APACHE-2.0.txt
LICENSES
tar --create --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner --directory "$runtime" \
    python lib LICENSES | gzip -n > "$scratch/runtime.tar.gz"
mv -- "$scratch/runtime.tar.gz" "$out"
sha256sum "$out" > "$out.sha256"
cat -- "$out.sha256"
