#!/usr/bin/env bash
# Assemble the Space folder from env/ (single source of truth) and upload it.  usage: space/sync.sh <space-repo>
set -euo pipefail
cd "$(dirname "$0")/.."
B=$(mktemp -d); cp -r env/spatialgym env/server env/models.py env/client.py env/__init__.py env/openenv.yaml "$B"/
cp space/app.py space/requirements.txt space/README.md "$B"/
find "$B" -name __pycache__ -prune -exec rm -rf {} +
hf upload "$1" "$B" . --repo-type space --commit-message "${MSG:-sync from env/}"
