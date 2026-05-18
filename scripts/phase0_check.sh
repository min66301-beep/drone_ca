#!/usr/bin/env bash
# Phase 0 environment pre-flight check
# Run: bash scripts/phase0_check.sh

set -euo pipefail
PASS=0; FAIL=0

check() {
    local label="$1"; shift
    if "$@" &>/dev/null; then
        echo "  ✅  $label"
        PASS=$((PASS+1))
    else
        echo "  ❌  $label"
        FAIL=$((FAIL+1))
    fi
}

echo ""
echo "═══════════════════════════════════════════"
echo "  Phase 0 — Environment Pre-flight Check"
echo "═══════════════════════════════════════════"

echo ""
echo "[1] GPU & Driver"
check "nvidia-smi" nvidia-smi
check "Driver ≥ 580" bash -c "nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. '\$1>=580'"

echo ""
echo "[2] Isaac Sim 4.5"
check "isaacsim45 exists" test -d "$HOME/isaacsim45"
check "IsaacLab exists"   test -d "$HOME/IsaacLab"
check "_isaac_sim symlink" bash -c "readlink $HOME/IsaacLab/_isaac_sim | grep -q isaacsim"

echo ""
echo "[3] Isaac Lab basic smoke test"
check "isaaclab.sh exists" test -f "$HOME/IsaacLab/isaaclab.sh"

echo ""
echo "[4] ROS2 Humble"
check "ROS2 sourced" bash -c "source /opt/ros/humble/setup.bash && ros2 topic list --help"

echo ""
echo "[5] CUDA Toolkit (nvcc)"
if nvcc --version &>/dev/null; then
    echo "  ✅  nvcc installed: $(nvcc --version | grep release)"
    PASS=$((PASS+1))
else
    echo "  ⚠️   nvcc not found — CUDA Toolkit not installed (Phase 0-2)"
    echo "       Run: bash scripts/install_cuda_toolkit.sh"
fi

echo ""
echo "[6] Workspace"
check "Inha_Isaac/drone_ca" test -d "$HOME/Inha_Isaac/drone_ca"
check "skrl importable" bash -c "$HOME/IsaacLab/isaaclab.sh -p -c 'import skrl; print(skrl.__version__)'"

echo ""
echo "═══════════════════════════════════════════"
echo "  Result: $PASS passed, $FAIL failed"
echo "═══════════════════════════════════════════"
echo ""
