# Drone collision avoidance in Isaac Lab

LiDAR 기반 드론 충돌회피를 연구하기 위한 시뮬레이션 환경과 PPO 평가 코드입니다. 평가 스크립트는 에피소드를 목표 도달, 충돌, 시간 초과, 경계 이탈로 나눕니다. 아래 공개 데이터 실험은 비행 기록이 끊겼을 때 위치를 얼마나 정확하게 복원할 수 있는지 따로 측정합니다.

| Repository component | Entry point |
| --- | --- |
| Isaac Lab simulation environment | [Environment](envs/drone_ca_env.py) · [Configuration](envs/drone_ca_env_cfg.py) |
| LiDAR and observation processing | [LiDAR processor](envs/mdp/lidar_processor.py) · [Observations](envs/mdp/observations.py) |
| PPO training and episode evaluation | [Training](scripts/train.py) · [Evaluation](scripts/eval.py) |
| CPU-only public-data experiment | [Pose-gap audit](scripts/audit_pose_gaps.py) · [Numerical results](results/euroc_pose_gaps.csv) |

## How much position error can a gap in a drone log hide?

We withheld the center of a time window in three recorded indoor flights from the ETH Zurich **EuRoC MAV** dataset. Using only the positions at the two ends of the gap, we estimated the midpoint by linear interpolation and compared it with the recorded reference position. The same instants were evaluated at each gap duration.

![Bar chart of 95th-percentile position error for three EuRoC flights at gap durations of 100, 500 and 1000 milliseconds. Exact values follow.](results/euroc_pose_gaps.svg)

**95th-percentile midpoint position error**, in centimeters

| Flight | Reference poses | Evaluation instants | 100 ms gap | 500 ms gap | 1,000 ms gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| MH_01_easy | 36,382 | 91 | 0.186 | 4.244 | 13.449 |
| MH_03_medium | 26,302 | 66 | 0.311 | 7.260 | 25.776 |
| MH_05_difficult | 22,212 | 55 | 0.203 | 5.042 | 17.925 |

Across these three recordings, the 95th-percentile error grew from **under 0.32 cm at 100 ms** to **13.45–25.78 cm at one second**. The sequence labeled *medium* had the largest error under this measurement. These results describe interpolation of reference positions at sampled instants. They do not measure obstacle clearance, collision rate, or policy performance.

### Reproduce the table

Python 3.8+ and the standard library are sufficient. From the repository root, download the three reference files from the pinned OpenVINS revision and run the audit. The following commands use Bash and curl.

```bash
data_dir="$(mktemp -d)"
base='https://raw.githubusercontent.com/rpng/open_vins/69488123ed9362dd44b6f28e7f4680abbff1442b/ov_data/euroc_mav'
for sequence in MH_01_easy MH_03_medium MH_05_difficult; do
    curl -fsSL "$base/$sequence.txt" -o "$data_dir/$sequence.txt" || exit 1
done
python3 scripts/audit_pose_gaps.py "$data_dir"
```

The script checks that adjacent reference poses are 5 ms apart. Starting one second into each recording, it evaluates one center every two seconds, keeping only centers with a complete one-second window. The reported distance is the 3D Euclidean error at the withheld center. P95 uses the nearest-rank definition within each flight. The [CSV](results/euroc_pose_gaps.csv) also reports the median and maximum.

**Data credit.** Michael Burri and colleagues recorded the EuRoC MAV dataset. The inputs are the OpenVINS text-format reference trajectories. [ETH Zurich dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/) · [Dataset paper](https://doi.org/10.1177/0278364915620033) · [Exact OpenVINS data revision](https://github.com/rpng/open_vins/tree/69488123ed9362dd44b6f28e7f4680abbff1442b/ov_data/euroc_mav)
