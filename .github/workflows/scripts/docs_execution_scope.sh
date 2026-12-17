#!/usr/bin/env bash
# Print whether a PR modifies executable documentation. Include both sides
# of renames so moves and deletions still trigger the documentation tests.
set -euo pipefail

changes=$(git diff --name-only --no-renames "${1:?base SHA}...${2:?head SHA}")
if grep -Eq '^(src/spectrochempy/examples/|plugins/[^/]+/([^/]+/)*(examples|gallery)/|docs/sources/.*\.(ipynb|py)$)' <<< "$changes"; then
    echo true
else
    echo false
fi
