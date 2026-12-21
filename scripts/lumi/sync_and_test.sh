#!/usr/bin/env bash
# Sync current branch cleanly via GitHub (local -> origin -> LUMI git pull) and run LUMI unit tests.
# Uses GITHUB_TOKEN from the environment (or ~/.bashrc fallback) via an ephemeral in-memory
# credential helper without ever printing or storing credentials in git config.
set -euo pipefail

BRANCH=$(git rev-parse --abbrev-ref HEAD)

if [ -z "${GITHUB_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  # Load GITHUB_TOKEN from interactive bashrc without echoing it.
  GITHUB_TOKEN=$(bash -i -c 'printf %s "${GITHUB_TOKEN:-}"' 2>/dev/null || true)
fi

if [ -n "${GITHUB_TOKEN:-}" ]; then
  export GITHUB_TOKEN
  git -c credential.helper='!f() { echo username=sthalles; echo password=$GITHUB_TOKEN; }; f' \
    push -u origin "$BRANCH"
else
  git push -u origin "$BRANCH"
fi

timeout 90 ssh lumi "cd /project/project_465003462/thalles/CAM && \
  git fetch origin && \
  git checkout '$BRANCH' && \
  git pull --ff-only origin '$BRANCH' && \
  bash scripts/lumi/run_tests.sh"
