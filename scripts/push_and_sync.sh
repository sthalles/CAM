#!/usr/bin/env bash
# Local guardrail + GitHub push + auto-sync across all currently reachable clusters (LUMI, Olivia, Fox).
# Usage:
#   bash scripts/push_and_sync.sh [--no-test]
set -euo pipefail

RUN_TESTS=1
if [ "${1:-}" = "--no-test" ]; then
  RUN_TESTS=0
fi

BRANCH=$(git rev-parse --abbrev-ref HEAD)

echo "=== [1/3] Local shell/sbatch syntax guardrail (bash -n) ==="
while IFS= read -r -d '' f; do
  bash -n "$f"
done < <(find scripts -type f \( -name '*.sh' -o -name '*.sbatch' \) -print0)
echo "All scripts/*.{sh,sbatch} passed bash -n."

echo "=== [2/3] Push branch '${BRANCH}' to GitHub (origin) ==="
if [ -z "${GITHUB_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  GITHUB_TOKEN=$(bash -i -c 'printf %s "${GITHUB_TOKEN:-}"' 2>/dev/null || true)
fi

if [ -n "${GITHUB_TOKEN:-}" ]; then
  export GITHUB_TOKEN
  git -c credential.helper='!f() { echo username=sthalles; echo password=$GITHUB_TOKEN; }; f' \
    push -u origin "$BRANCH"
else
  git push -u origin "$BRANCH"
fi

echo "=== [3/3] Syncing reachable clusters ==="
TESTED=0

if [ -S "$HOME/.ssh/lumi-ctrl" ]; then
  echo "--- Syncing LUMI ---"
  timeout 90 ssh -o BatchMode=yes lumi "cd /project/project_465003462/thalles/CAM && \
    git fetch origin && git checkout '$BRANCH' && git pull --ff-only origin '$BRANCH'"
  if [ "$RUN_TESTS" = "1" ]; then
    timeout 120 ssh -o BatchMode=yes lumi "cd /project/project_465003462/thalles/CAM && bash scripts/lumi/run_tests.sh"
    TESTED=1
  fi
else
  echo "--- Skipping LUMI (socket ~/.ssh/lumi-ctrl not open) ---"
fi

if [ -S "$HOME/.ssh/olivia-ctrl" ]; then
  echo "--- Syncing Olivia ---"
  timeout 30 ssh -o BatchMode=yes -S "$HOME/.ssh/olivia-ctrl" thalva@olivia.sigma2.no \
    "cd /cluster/projects/nn8104k/homes/silvatha/methods/CAM && \
     git fetch origin && git checkout '$BRANCH' && git pull --ff-only origin '$BRANCH'"
else
  echo "--- Skipping Olivia (socket ~/.ssh/olivia-ctrl not open) ---"
fi

if [ -S "$HOME/.ssh/fox-ctrl" ]; then
  echo "--- Syncing Fox ---"
  timeout 30 ssh -o BatchMode=yes -S "$HOME/.ssh/fox-ctrl" ec-thallesss@fox.educloud.no \
    "cd /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM && \
     git fetch origin && git checkout '$BRANCH' && git pull --ff-only origin '$BRANCH'"
  if [ "$RUN_TESTS" = "1" ] && [ "$TESTED" = "0" ]; then
    echo "--- Running OT-CAM & config tests on Fox (LUMI unreachable) ---"
    timeout 60 ssh -o BatchMode=yes -S "$HOME/.ssh/fox-ctrl" ec-thallesss@fox.educloud.no \
      "export PATH=/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:\$PATH && \
       cd /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM && \
       python cam/tests/test_ot_cam.py && \
       python -c 'import cam.tests.test_configs_and_schedulers as t; \
         t.test_lumi_production_config_schedulers_valid(); \
         t.test_lumi_smoke_overrides_schedulers_valid(); \
         t.test_quix_dataset_string_parsing(); \
         t.test_all_lumi_configs_schedulers_and_storage_lean_checkpointing(); \
         t.test_lumi_sbatch_scripts_export_required_multinode_env(); \
         t.test_all_shell_and_sbatch_scripts_syntax_valid(); \
         t.test_cluster_sbatch_safety_and_minimum_gpu_contracts(); \
         print(\"All config & cluster launcher contract tests passed!\")'"
    TESTED=1
  fi
else
  echo "--- Skipping Fox (socket ~/.ssh/fox-ctrl not open) ---"
fi

if [ "$RUN_TESTS" = "1" ] && [ "$TESTED" = "0" ]; then
  echo "[WARN] No cluster SSH socket open; remote tests did not run."
fi
