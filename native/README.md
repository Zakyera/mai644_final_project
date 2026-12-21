# GrandTour replay and evaluation

The experiments make two separate changes to Kimera. The **observation gate** runs inside the tracker and backend. The **live switch** runs at the odometry publisher and leaves the estimator state unchanged. Run them separately to reproduce the comparisons.

## Source versions

| Component | Clean source revision | Course changes |
|---|---|---|
| [Kimera-VIO](https://github.com/Zakyera/Kimera-VIO/tree/ce8c59b7b273ab5ac29db7e5572e1623760e19c7) | `ce8c59b7` | [LK query and binary observation gate](Kimera-VIO.patch), [socket client](gate/FrameWeights.cpp) |
| [Kimera-VIO-ROS](https://github.com/Zakyera/Kimera-VIO-ROS/tree/d13b7b94cf4bc99bf9ed35b09163850463f4ed8d) | `d13b7b94` | [Publisher hooks](Kimera-VIO-ROS.patch), [live switch](live/LiveSwitch.cpp) |
| [MAC-VO](https://github.com/MAC-VO/MAC-VO/tree/8683b532d6f6e8981f6b1a646fb5f52f02c1ea61) | `8683b532` | [evo alignment option](MAC-VO.patch), [stereo inference](live/gpu.py), [encoder and classifier](../motion/model.py) |

The experimental ROS build used a headless odometry publisher. [The original hook diff](live/headless-reference.diff) documents those calls. The portable ROS patch connects the same C++ switch to `RosVisualizer::publishState` in the pinned source. Only apply the portable patch. The course gate uses the original client with binary admission before stock smart stereo factors. The clean port omits the original build system's diagnostic logging and handles disabled gating directly.

From the project root, run `python environment/sources.py` for a fresh setup. If you already fetched MAC-VO, use a separate source root for Kimera or fetch the two Kimera pins individually. The helper refuses to replace existing directories. Build the patched Kimera packages in a ROS 1 Noetic catkin workspace with the dependencies specified by their upstream projects. Use the same computer for ROS and the CUDA worker so the monotonic clocks agree. The ROS player needs `rospy`, `rosbag`, and compressed image transport. The host scripts use the Python environment described in the [project README](../README.md).

The bundled launch file is a port to the stock ROS publisher. It enables the ROS visualizer callbacks and sets the visualization type to none. Keep a subscriber on `/kimera_vio_ros/odometry` throughout the run because the publisher checks subscriber count before calling the hook. An isolated ROS master is recommended for each run.

## Inputs

```bash
export GRANDTOUR_ROOT="$PWD/runs/prepared"
python native/prepare.py ETH-1
export MISSION="$GRANDTOUR_ROOT/ETH-1"
```

Under `$DATA_ROOT/GrandTour/ETH-1/` the standard input expects ROS bags ending in `_alphasense.bag`, `_alphasense_imu.bag`, `_tf_minimal.bag`, `_tf_model.bag`, and `_ap20_prism_position.bag`. If the IMU bag is absent, `imu_archive.py` can read `alphasense_imu.tar`. The archive readers need the system Blosc library. For ARC-6, place its released `data/`, `images/`, `metadata/` and `manifest.json` under `$DATA_ROOT/GrandTour/ARC-6/` and run `python native/prepare_arc6.py`. Its missing prism transform was checked against ARC-1, ARC-3, ARC-4 and ARC-5 static calibration, with a second camera calibration check on prepared ARC-5.

The preparation step builds a synchronized stereo index, cached camera messages, stereo rectification, the mission-specific Kimera profile and an ordered sensor bag. Delivery starts the IMU early while preserving message headers. The prism lever arm is calibration. Only the evaluation code reads the measured Leica trajectory. Use a fresh output directory for each replay.

## Observation gate

Train the two classifiers using the [stationarity commands](../README.md#stationarity-training). Make the prepared profile available inside ROS as `/mission/profile`, the ordered bag as `/sensors.bag` and a new writable run directory as `/output`. The normal control leaves `WEIGHT_MODE` and `CV_SWITCH_ENABLE` unset.

For a gated replay, share a Unix-socket directory with ROS as `/ipc`. Use a filesystem that supports Unix sockets. Start the scoring process first on the host.

```bash
export MODE=stationarity
export IPC_DIR="$(mktemp -d)"
python native/gate/serve.py "$MODE" "$IPC_DIR" "$PWD/runs/$MODE" "$MISSION"
```

Set `WEIGHT_MODE=stationarity` in the ROS process. Use `stationarity_tuned` on both sides for the adapted block, or `stationarity_pass` for an all-ones transport control. With the ROS workspace sourced, launch the profile, start a recorder, then play the synchronized input in separate terminals. Use the absolute path to the course launch file.

```bash
roslaunch "$PWD/native/grandtour.launch"
rosbag record -O /output/odometry.bag /kimera_vio_ros/odometry
rosbag play --clock /sensors.bag
```

The client sends a timestamp pair and native LK observations. The network samples the source location in two image feature maps and estimates stationarity. It does not consume LK endpoint error, a moving-object label, or the Leica reference. The server returns one binary decision per landmark. Unscored observations pass. The model cutoffs learned on calibration scenes were 0.387073 for the frozen network and 0.426383 for the tuned network.

## Live translation switch

Leave `WEIGHT_MODE` unset. A new directory provides the shared files for one mission.

```bash
export STREAM="$PWD/runs/live-ETH-1"
mkdir -p "$STREAM/real"
cp "$MISSION/run.json" "$STREAM/run.json"
cp "$MISSION/lever.txt" "$STREAM/real/lever.txt"
touch "$STREAM/real/released.bin" "$STREAM/mac.bin"
python native/live/gpu.py "$STREAM"
```

In the ROS environment, mount `$STREAM` at `/stream`, `$STREAM/real` at `/output`, `$MISSION/ordered.bag` at `/sensors.bag` and `$MISSION/profile` at `/mission/profile`. Enable `CV_SWITCH_ENABLE=1` for the estimator. Run the following in separate terminals, starting the player last. Record all four topics until the bounded queue finishes, then stop the recorder cleanly.

```bash
CV_SWITCH_ENABLE=1 roslaunch "$PWD/native/grandtour.launch"
rosbag record -O /output/odometry.bag /kimera_vio_ros/odometry \
  /cv_switch/immediate /cv_switch/bounded /cv_switch/current
CHANNEL=real python3 native/live/player.py
```

The player releases stereo timestamps at replay speed. MAC-VO uses the released frames and logs when its estimate becomes available. The switch checks both endpoints and rejects gaps. The immediate branch uses estimates ready at Kimera publication. The bounded branch allows up to one second. The current branch publishes without waiting and applies the latest completed bounded correction. It keeps Kimera orientation and never revises an earlier output. The result table compares **current** against the normal pose from the same replay.

## Scoring

From the host, use one of the following commands with the corresponding recorded bags.

```bash
python native/score.py "$MISSION" normal/odometry.bag frozen/odometry.bag \
  --tuned tuned/odometry.bag
python native/live/evaluate.py "$STREAM" "$MISSION"
```

The scorer interpolates translation and orientation, adds the calibrated IMU-to-prism offset, and requires exact timestamps or a bracketing interval of at most 0.5 s. A rigid alignment with scale one is fitted to normal Kimera alone. The fit starts with one minute and expands by whole minutes if geometry or sample count is insufficient. Supply `--alignment FILE` with `fixed_transform` and `calibration_end_s` to reuse an archived alignment. Scores use only common supported timestamps. The live evaluator also reconstructs each decision, checks timing and compares reconstructed positions with recorded outputs.

The archived measurements were produced on the original research build. The clean-source patches have been checked for applicability and both standalone C++ modules passed syntax checks. The complete ROS and GPU pipeline has not been rerun on this port. Different builds, accelerators, replay schedules and alignment windows can affect the measurements.
