"""Measure midpoint interpolation errors across fixed gaps in EuRoC reference poses."""

import argparse
import csv
import math
import statistics
import sys
from decimal import Decimal
from pathlib import Path


SEQUENCES = ("MH_01_easy", "MH_03_medium", "MH_05_difficult")
SAMPLE_US = 5_000
GAPS_MS = (100, 500, 1000)


def load_positions(path):
    """Read a 200 Hz OpenVINS EuRoC reference trajectory, preserving its order."""
    positions = []
    previous_us = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stamp, x, y, z, *_ = line.split()
        stamp_us = int((Decimal(stamp) * 1_000_000).to_integral_value())
        if previous_us is not None and stamp_us - previous_us != SAMPLE_US:
            raise ValueError(f"{path}: expected 5 ms between samples at {stamp}")
        point = tuple(map(float, (x, y, z)))
        if not all(map(math.isfinite, point)):
            raise ValueError(f"{path}: nonfinite position at {stamp}")
        positions.append(point)
        previous_us = stamp_us
    return positions


def summarize(positions, gap_ms):
    # Use identical centers for all gaps, 1 s from the start and then every 2 s.
    half_gap = gap_ms * 1000 // (2 * SAMPLE_US)
    first_center = 1_000_000 // SAMPLE_US
    max_half_gap = max(GAPS_MS) * 1000 // (2 * SAMPLE_US)
    errors_cm = []
    for center in range(first_center, len(positions) - max_half_gap, 2 * first_center):
        before = positions[center - half_gap]
        after = positions[center + half_gap]
        midpoint = [(a + b) / 2 for a, b in zip(before, after)]
        errors_cm.append(100 * math.dist(midpoint, positions[center]))
    if not errors_cm:
        raise ValueError("Trajectory too short to contain a complete gap window")
    errors_cm.sort()
    p95 = errors_cm[math.ceil(0.95 * len(errors_cm)) - 1]
    return len(errors_cm), statistics.median(errors_cm), p95, errors_cm[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="folder of OpenVINS EuRoC .txt files")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("sequence", "reference_poses", "gap_ms", "windows",
                     "median_error_cm", "p95_error_cm", "max_error_cm"))
    for name in SEQUENCES:
        positions = load_positions(args.data_dir / f"{name}.txt")
        for gap_ms in GAPS_MS:
            count, median, p95, maximum = summarize(positions, gap_ms)
            writer.writerow((name, len(positions), gap_ms, count,
                             f"{median:.3f}", f"{p95:.3f}", f"{maximum:.3f}"))


if __name__ == "__main__":
    main()
