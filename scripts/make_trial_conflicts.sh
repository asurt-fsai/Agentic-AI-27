#!/usr/bin/env bash
# Builds a throwaway git repo with 4 real merge conflicts for the T096 trial.
# Usage: bash scripts/make_trial_conflicts.sh [target-dir]
# Default target: ~/fsai-conflict-trial (must not exist yet). Touches nothing else.
set -euo pipefail

DIR="${1:-$HOME/fsai-conflict-trial}"
if [ -e "$DIR" ]; then
  echo "ERROR: $DIR already exists. Remove it or pass another folder." >&2
  exit 1
fi

mkdir -p "$DIR"
cd "$DIR"
git init -q -b main
git config user.name "Omar Elmashat"
git config user.email "oelmashat3@gmail.com"

printf 'import os\n\n\ndef f():\n    return 1\n' > imports_demo.py
printf 'value = 1\n' > spaces_demo.py
printf 'def a():\n    return 1\n' > added_demo.py
printf 'def rate() -> int:\n    return 5\n' > ambiguous_demo.py
git add .
git commit -q -m "base"

git checkout -q -b side-a
printf 'import os\nimport sys\n\n\ndef f():\n    return 1\n' > imports_demo.py
printf 'value = 1  \n' > spaces_demo.py
printf 'def a():\n    return 1\n\n\ndef from_a():\n    return "a"\n' > added_demo.py
printf 'def rate() -> int:\n    return 10\n' > ambiguous_demo.py
git commit -q -am "side a"

git checkout -q main
git checkout -q -b side-b
printf 'import os\nimport json\n\n\ndef f():\n    return 1\n' > imports_demo.py
printf 'value = 1\n\n' > spaces_demo.py
printf 'def a():\n    return 1\n\n\ndef from_b():\n    return "b"\n' > added_demo.py
printf 'def rate() -> int:\n    return 20\n' > ambiguous_demo.py
git commit -q -am "side b"

git checkout -q side-a
git -c merge.conflictstyle=diff3 merge side-b >/dev/null 2>&1 || true

echo "Conflicted files in $DIR:"
git diff --name-only --diff-filter=U
