<div align="center">

<h1>TriEgo: A Triplet Reciprocal Framework for Egocentric Video Understanding, Scene Reconstruction, and Motion Estimation</h1>

<p>
  <a href="https://winkness.github.io/Triego/">Project Page</a> ·
  <a href="https://github.com/Winkness/Triego">Code</a> ·
  <a href="#data-toolkit">Data Toolkit</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

![TriEgo framework](./fig/fig1_00.png)

## Release Roadmap

| Component | Status |
| --- | --- |
| Environment setup | Documented on 2026-12-01 |
| Data toolkit | Documented on 2026-12-16 |
| Egocentric video understanding (EVU) | Planned |
| Egocentric motion estimation (BIG-Ego) | Planned |
| Egocentric scene reconstruction (ESR) | Planned |
| Model checkpoints | Planned |

## Getting Started

### Clone the repository

```bash
git clone https://github.com/Winkness/Triego.git
cd Triego
conda create -n TriEgo python=3.12 -y
conda activate TriEgo
```

### Install dependencies

The reference environment uses Python 3.12 and PyTorch 2.7.1 with CUDA 12.8. For ADT camera pose and video depth preparation, install the following packages.

```bash
python -m pip install projectaria-tools numpy pillow scipy
```

For SMPL-H motion preparation, install [EgoAllo](https://github.com/brentyi/egoallo) in the same environment and make the neutral SMPL-H model available locally.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install smplx viser PyYAML
```

For model-specific setup, see the instructions for [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [HaMeR](https://github.com/geopavlakos/hamer), and [Human3R](https://github.com/fanegg/Human3R).

## Datasets

| Dataset | Use in TriEgo |
| --- | --- |
| [Aria Digital Twin (ADT)](https://www.projectaria.com/datasets/adt/) | Egocentric RGB, depth, camera trajectories, and motion capture |
| [AMASS](https://amass.is.tue.mpg.de/) | Human motion sequences for training BIG-Ego |
| [BABEL](https://github.com/abhinanda-punnakkal/BABEL) | Temporal action labels for AMASS motion sequences |

Download the datasets from their respective providers and follow their terms of use. The preparation steps below use ADT only.

## Data Toolkit

Run the commands below from [`Data-toolkit/`](./Data-toolkit). Set `DATA_ROOT` to the absolute path of your data directory. Use a fresh output directory for each new conversion.

```bash
cd Data-toolkit
export DATA_ROOT="/path/to/data"
```

### 1. First-person motion · ADT to SMPL-H

[`transfer.py`](./Data-toolkit/transfer.py) fits SMPL-H to the wearer's ADT skeleton and synchronizes the motion with the Aria trajectory at 30 Hz. 

Set the following variables at the top of `transfer.py` before running it.

| Variable | Value |
| --- | --- |
| `TRAJ_ROOT` | ADT sequence directory containing the recording and MPS SLAM trajectory |
| `JSON_PATH` | Path to the wearer's skeleton file, e.g. `TRAJ_ROOT / "Skeleton_T.json"` |
| `SMPLH_PATH` | Model directory used by `smplx.create` |
| `OUTPUT_DIR` | Output directory for this sequence |
| `SAVE_NPZ` | Set to `True` to export the motion and configuration |
| `VISUALIZE` | Set to `False` for headless processing |

```bash
python transfer.py
```

The script writes a motion archive (`.npz`) and a configuration file (`_args.yaml`). With visualization enabled, open `http://localhost:8080` to inspect the result.

![Example of ADT motion fitted to SMPL-H](./fig/sample.png)

### 2. Camera pose and video depth · ADT to TUM RGB-D

The two tasks share the same conversion step. Keep each sequence's RGB recording, trajectory, calibration metadata, and depth recording together. If your ADT downloads are split across directories, make the matching `depth_images.vrs` available in each sequence directory before using `--with_depth`.

```text
data/
└── adt-raw/
    └── <sequence>/
        ├── video.vrs
        ├── depth_images.vrs
        ├── aria_trajectory.csv
        ├── metadata.json
        └── ...
```

Run [`batch_adt_to_tum.py`](./Data-toolkit/batch_adt_to_tum.py) on the parent directory containing the ADT sequences. Omit `--with_depth` for camera pose evaluation alone.

```bash
# Export RGB, depth, and camera poses at the original frame rate.
python batch_adt_to_tum.py \
    --adt_root "$DATA_ROOT/adt-raw" \
    --out "$DATA_ROOT/adt_tum" \
    --subsample 1 --max_frames 2000 \
    --focal 350 --size 512 --with_depth

# Preview repeated poses at the beginning of each sequence.
python dedup_static_head.py "$DATA_ROOT/adt_tum"

# Apply the changes after reviewing the preview.
python dedup_static_head.py "$DATA_ROOT/adt_tum" --apply
```

The last command retains the final frame of the initial run of identical poses. It updates the exported indexes and deletes the corresponding earlier RGB and depth images from `adt_tum/`. Keep the original ADT recordings separate.

Each converted sequence contains `rgb/`, `depth/`, `rgb.txt`, `depth.txt`, and `groundtruth.txt`. The trajectory uses the TUM convention `timestamp tx ty tz qx qy qz qw`. Divide stored depth values by 5,000 to obtain meters.

### 3. Prepare fixed-length evaluation clips

The frame indices below are zero-based and refer to the sequences after the initial duplicate poses have been removed.

| Task | Evaluation list | Start index | Stride | Clip lengths in frames |
| --- | --- | ---: | ---: | --- |
| Camera pose | [70 streams](./Data-toolkit/relpose_70.txt) | 0 | 1 | 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000 |
| Video depth | [67 streams](./Data-toolkit/video_depth_67.txt) | 30 | 1 | 50, 100, 150, 200, 250, 300, 350, 400, 450, 500 |

Both scripts scan every sequence in the input directory. Use the linked lists to select the evaluation streams in your evaluator. 

#### Camera pose · TUM layout

In [`long_prepare_tum.py`](./Data-toolkit/long_prepare_tum.py), replace the existing `output_base_dir` and `dirs = glob.glob(...)` assignments in place. Keep the trailing slashes.

```python
output_base_dir = os.path.join(os.environ["DATA_ROOT"], "long_adt_s1", "")
dirs = glob.glob(os.path.join(os.environ["DATA_ROOT"], "adt_tum", "*", ""))
```

```bash
python long_prepare_tum.py
```

The script matches RGB timestamps to trajectory timestamps within 20 ms. A 500-frame clip uses the first 500 matched frames.

#### Video depth · BONN layout

In [`long_prepare_bonn.py`](./Data-toolkit/long_prepare_bonn.py), replace the `base_new_dir` assignment inside the loop, preserving its indentation. The input directory is set through `EVAL_BONN_ROOT`.

```python
base_new_dir = os.path.join(os.environ["DATA_ROOT"], "long_bonn_s1", "rgbd_bonn_dataset", "")
```

```bash
EVAL_BONN_ROOT="$DATA_ROOT/adt_tum" python long_prepare_bonn.py
```

The script slices sorted RGB and depth files by index and replaces existing clip folders of the same length. Verify that RGB, depth, and trajectory timestamps agree before slicing. A 500-frame clip uses indices 30–529 and requires at least 530 aligned frames. Check the actual frame counts because shorter inputs can produce incomplete clips.

### Output layout

```text
data/
├── adt-raw/
├── adt_tum/
│   ├── seq_list.txt
│   └── <sequence>/
├── long_adt_s1/
│   └── <sequence>/
│       ├── rgb_500/
│       └── groundtruth_500.txt
└── long_bonn_s1/
    └── rgbd_bonn_dataset/
        └── <sequence>/
            ├── rgb_500/
            ├── depth_500/
            └── groundtruth_500.txt
```
Data-toolkit supports evaluation of EgoEgo, EgoAllo, and 3R-family methods (CUT3R, TTT3R, TTSA3R, MeMix, etc.) on ADT at sequence lengths of 50, 100, 150, …, 500. Simply configure paths and sequence lists in the generic evaluation loader (e.g., eval/video_path (relpose)/metadata.py and eval/protocol_config.py). If needed, directly download a subset of the [processed data](https://pan.baidu.com/s/1HP5LWWhR255sfavgOHlgjA?pwd=ktsz), Access code: ktsz.
## Citation

If you find TriEgo useful in your research, please consider citing our work and starring the repository.

```bibtex
@misc{wang_triego,
  title  = {{TriEgo}: A Triplet Reciprocal Framework for Egocentric Video Understanding, Scene Reconstruction, and Motion Estimation},
  author = {Wang, Heng and Gao, Xuehao and Fu, Zhe and Yang, Yang},
  url    = {https://winkness.github.io/Triego/}
}
```

## Acknowledgments

We thank the teams behind [EgoAllo](https://github.com/brentyi/egoallo), [HaMeR](https://github.com/geopavlakos/hamer), [Human3R](https://github.com/fanegg/Human3R), and [Project Aria Tools](https://github.com/facebookresearch/projectaria_tools) for their open-source software.

We also thank the developers of [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano), and the teams who made [AMASS](https://amass.is.tue.mpg.de/), [BABEL](https://github.com/abhinanda-punnakkal/BABEL), and [ADT](https://www.projectaria.com/datasets/adt/) available for research.
