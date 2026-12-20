#!/usr/bin/env bash
# Include both sides of renames so moves and deletions still trigger validation.
set -euo pipefail

if git diff --quiet --no-renames "${1:?base SHA}...${2:?head SHA}" -- \
    'src/spectrochempy/examples/' \
    ':(glob)plugins/*/**/examples/**' \
    ':(glob)plugins/*/**/gallery/**' \
    ':(glob)docs/sources/**/*.ipynb' \
    ':(glob)docs/sources/**/*.py'; then
    echo false
else
    result=$?
    if [[ "$result" != 1 ]]; then
        exit "$result"
    fi
    echo true
fi
