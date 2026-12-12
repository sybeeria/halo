#!/usr/bin/env bash
# Bind locally. Pass --live to enable private generation and repair on the Modal account.
set -eu
cd "$(dirname "$0")/../.."
export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONDONTWRITEBYTECODE=1
exec uv run --no-project --python 3.12 --with modal==1.7.0 --with fastapi==0.115.14 --with uvicorn==0.34.3 \
    modal run -m competition.venue.preview "$@"
