#!/usr/bin/env bash
# Build the wheel and the .debs from THIS tree, and install them in clean containers.
#
#     scripts/deb-smoke.sh
#
# The local twin of `.github/workflows/deb-e2e.yml`, on the same images
# (`tests/test_release_scripts.py` fails when the two lists differ). Called by
# `scripts/gate.sh`. Needs docker and nfpm.
set -euo pipefail

cd "$(dirname "$0")/.."

# The images `.github/workflows/deb-e2e.yml` installs into.
SMOKE_IMAGES=(ubuntu:22.04 ubuntu:24.04 ubuntu:26.04 ubuntu:26.10 debian:12 debian:13)

version=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
# dist/ keeps whatever earlier builds left, and the install below goes by glob.
rm -f dist/tapeback-*.whl dist/tapeback-*.tar.gz dist/*.deb
uv build
scripts/build-deb.sh "dist/tapeback-$version-py3-none-any.whl"

# The models, half a gigabyte, are downloaded in the first container and stay for the next ones. It is
# the one that has certificates to download by only if the package asks for them.
models="tapeback-smoke-$$"
trap 'docker volume rm -f "$models" >/dev/null' EXIT

for image in "${SMOKE_IMAGES[@]}"; do
  printf '── %s\n' "$image"
  # --init: without it bash in there ignores the signal that stops a gate, and runs on.
  docker run --rm --init -v "$PWD/dist:/dist:ro" -v "$PWD/tests/smoke:/smoke:ro" \
    -v "$models:/root/.cache/huggingface" "$image" bash -c '
    set -e
    apt-get update -qq
    apt-get install -y -qq /dist/tapeback_*.deb >/dev/null
    tapeback --version
    tapeback status
    /smoke/transcribe.sh
    apt-get install -y -qq /dist/tapeback-llm_*.deb /dist/tapeback-llm-local_*.deb >/dev/null
    /smoke/llm-local.sh /opt/tapeback/venv/bin/llama-server
  '
done
