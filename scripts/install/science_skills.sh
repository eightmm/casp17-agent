#!/usr/bin/env bash
# Vendor google-deepmind/science-skills (target research and result validation).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC_DIR="$REPO_ROOT/external/src/science-skills"
REPO_URL="https://github.com/google-deepmind/science-skills.git"
REF="${SCIENCE_SKILLS_REF:-33557e0f1faf0f281d255940de58935c61b2143b}"

if [[ -d "$SRC_DIR/skills" ]]; then
    echo "[science-skills] already present at $SRC_DIR"
    exit 0
fi

git init -q "$SRC_DIR"
git -C "$SRC_DIR" fetch --depth 1 "$REPO_URL" "$REF"
git -C "$SRC_DIR" checkout -q FETCH_HEAD
echo "[science-skills] installed at $SRC_DIR"
