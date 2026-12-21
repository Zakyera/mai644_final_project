# Classical and learned optical flow on the same image points

**MAI644 · Computer Vision · Zacharias Yeranis**

Can learned image features improve Kimera-VIO's estimate of a robot's path? We tested three decisions separately. Where did a point move in the image? Is it stationary in the world? When two systems disagree, which translation should the robot use?

## Results

### 1. Tracking the same starting points

We selected Shi–Tomasi corners in the first image and compared pyramidal Lucas–Kanade (LK), MAC-VO Fast flow, and LK initialized at MAC-VO's predicted endpoint. We counted a hit when endpoint error was at most one pixel. Only visible, labeled, in-frame endpoints qualified. A missing prediction counted as a miss.

| Benchmark | Scored points | LK | MAC-VO | MAC-VO then LK |
|---|---:|---:|---:|---:|
| KITTI 2015, 200 pairs | 9,643 | 57.55% | **71.17%** | 58.45% |
| Sintel Clean, 1,041 pairs | 258,149 | 85.03% | **92.80%** | 85.11% |
| Sintel Final, same points | 258,149 | 73.36% | **89.55%** | 73.38% |

On KITTI, LK refinement rescued 640 MAC-VO misses and lost 1,867 previously correct matches. This experiment used Kimera's LK settings on image pairs without IMU prediction. Full visual-inertial odometry was evaluated separately on GrandTour.

In the [selector experiment](results/kitti_2015/selector_crossover/scores.json), we matched the point budget and excluded a 32-pixel border for both selectors. LK reached 56.18% on Shi–Tomasi corners and 50.62% on MAC-VO selections. The selectors choose different points and have different label coverage. The learned selector also uses both frames. These percentages answer a different question from the table above.

[Tracking metrics and per-scene counts](results/mac_initialized_lk/metrics.json) · [Selector counts](results/kitti_2015/selector_crossover/by_scene.csv)

### 2. Learning which observations to keep

A car can be tracked perfectly while moving independently of the camera. We used the pretrained MAC-VO image encoder and trained a small network to predict whether a point is stationary. Kimera still tracks and triangulates its features. The classifier can withhold an observation before it enters a backend landmark.

On held-out Sintel points that LK tracked within one pixel, we compared models at the same stationary-point retention of 21,934 out of 23,088 (about 95%).

| Model | Moving points detected out of 3,197 | Recall |
|---|---:|---:|
| Frozen encoder with trained classifier | 1,619 | 50.64% |
| Frozen encoder with four more classifier epochs | 1,628 | 50.92% |
| Fine-tuned final encoder block and classifier | **1,857** | **58.09%** |

These matched thresholds describe the test curves. For deployment, we chose separate thresholds on calibration scenes. We held out the market and temple families until scoring.

| GrandTour mission | Shared Leica fixes | Normal Kimera | Frozen encoder | Fine-tuned encoder |
|---|---:|---:|---:|---:|
| LEE-1 | 5,606 | 13.887 m | 10.613 m | **10.507 m** |
| SNOW-3 | 4,592 | **1.457 m** | 1.540 m | 1.526 m |

The fine-tuned model caught more moving points on Sintel. On GrandTour, the frozen classifier lowered position RMSE on 7 of 14 complete paired missions. Each comparison uses the Leica timestamps shared by its methods. Adding a third method can change the set of timestamps and the reported baseline.

[Fine-tuning results](results/sintel_stationarity/last_block/sintel.json) · [Extra classifier training](results/sintel_stationarity/last_block/head_only_control/sintel.json) · [All frozen runs](results/grandtour/frozen.csv) · [Three-way comparisons](results/grandtour/fine_tuned.csv)

### 3. Switching translation estimates during replay

We ran MAC-VO at 320 × 240 with six decoder iterations alongside native Kimera. When valid, time-matched prism displacement lengths differed by more than 2 cm, the switch used MAC-VO's local translation and kept Kimera's rotation. A separate ROS output applied the latest completed correction to the current Kimera position. The estimator state stayed unchanged. The switch had no access to Leica measurements.

Across **29 scored replays of 23 missions**, the corrected path had lower RMSE on 11 missions, higher RMSE on 9, the same RMSE on 1, and mixed results across repeats on 2. The five successful examples in the talk are marked `presented=True` in the [full replay table](results/grandtour/live.csv). [Coverage and exclusions](results/grandtour/live_coverage.json) list the other missions.

## Run the project

Run the consistency checks without downloading any datasets. The five result checks use the Python standard library. The three native tests run when their scientific Python dependencies are available.

```bash
python3 -m unittest discover -s tests -v
```

For the image experiments, use Linux, Python 3.12 and a CUDA GPU. The [environment snapshot](environment/requirements-blackwell.lock.txt) records the original CUDA 12.8 setup. Use an isolated environment and enough storage for the input archives and intermediate files. Run the scripts from the repository root with Python assertions enabled.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-blackwell.lock.txt
python environment/sources.py --mac-only
export MACVO_ROOT="$PWD/third_party/MAC-VO"
export DATA_ROOT="/path/to/data"
mkdir -p "$MACVO_ROOT/Model"
curl -fL https://github.com/MAC-VO/MAC-VO/releases/download/model/MACVO_FrontendCov.pth \
  -o "$MACVO_ROOT/Model/MACVO_FrontendCov.pth"
```

The scripts verify the pretrained checkpoint SHA-256 before use. Place the original training data in the following layout. The image benchmark needs the first two Sintel archives. The stationarity experiment also needs depth and camera poses.

```text
$DATA_ROOT/
  KITTI/flow_2015/training/
    image_2/  image_3/  calib_cam_to_cam/  flow_occ/  flow_noc/
  CV_Tracking/Sintel/
    MPI-Sintel-training_images.zip
    MPI-Sintel-training_extras.zip
    MPI-Sintel-depth-training-20150305.zip
  GrandTour/<mission>/                     # native replay only
```

### Image tracking and selection

```bash
python kitti_2015/run.py
python kitti_2015/selector_crossover/experiment.py
python kitti_2015/selector_crossover/analyze.py
python external/temporal.py
python external/evaluate.py
python mac_initialized_lk/run.py
python mac_initialized_lk/report.py
```

The temporal model check compares three KITTI scenes with the stereo frontend before running Sintel. Both Sintel renders use the corners selected in the Clean frame. The last two scripts verify the zero-start LK result, repeat tracking from the learned endpoint, and compute paired changes. The scripts save generated files beside the code. The `results/` directory holds the archived scores.

### Stationarity training

```bash
python motion/extract.py
python motion/labels.py --mode z
python sintel_stationarity/prepare.py
python sintel_stationarity/train_head.py
python sintel_stationarity/check_sintel.py
python sintel_stationarity/last_block/fit.py --head-only
python sintel_stationarity/last_block/fit.py
```

We used the Final render for training. Ground-truth camera motion and depth predict where a static point should land. We compared this prediction with reference flow and observed depth, excluding ambiguous labels and depth discontinuities. Static points must agree within 0.5 px and 0.5% depth. A discrepancy of at least 3 px or 2% depth indicates movement.

The network consumes 256 source descriptor channels, two local displacement components, and two components relative to background motion estimated from an 80-point grid. Its fully connected layers have sizes 260 → 96 → 32 → 1. The first run freezes MAC-VO and trains the classifier for 12 epochs. The second stage trains for four epochs, either keeping the encoder frozen or updating its last Twins block (`0.svt.blocks.1.1`). Training uses six scene families, calibration uses alley and shaman, and testing uses market and temple. The two-frame training labels and predicted stationarity are independent of LK endpoint error.

## Native integration and provenance

The [native replay guide](native/README.md) covers the Kimera patches, GrandTour inputs, ROS configuration, classifier service, live switch and Leica scoring. [Pinned sources](environment/sources.py) fetch exact revisions and apply the course changes in fresh directories. The two Kimera patches port the experiment hooks to clean source versions. The MAC-VO patch addresses evaluation compatibility with evo. The classifier and fine-tuning code live in this repository.

The repository contains source code, configuration and numerical summaries. Obtain [KITTI](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=flow), [MPI Sintel](https://sintel.is.tue.mpg.de/), [GrandTour](https://grand-tour.leggedrobotics.com/) and [MAC-VO weights](https://github.com/MAC-VO/MAC-VO) separately under their respective terms. Upstream code notices are in [licenses](licenses/).
