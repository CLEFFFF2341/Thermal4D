# Dynamic Thermal Gaussians

Official repository for **Dynamic Thermal Gaussians: Multimodal 4D Gaussian Splatting**.

DTG reconstructs dynamic RGB-Thermal scenes with a unified Gaussian representation, modality-aware deformation, and Gaussian routing for shared, RGB-specialized, and thermal-specialized components.

## Environmental Setup

```bash
git clone https://github.com/LinLif1869/DTG.git
cd DTG

conda env create -f environment.yml
conda activate dtg

pip install -e submodules/diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

The released environment uses Python 3.10.18 and PyTorch 2.4.1 with CUDA 12.1 wheels. The CUDA extensions require a local CUDA toolkit with `nvcc`.

## Data Preparation

Please download the DTG dataset from [Google Drive](https://drive.google.com/drive/folders/18LlZhhpanqZk8iEi-a00o7Bhiabx3c7g?usp=drive_link).

The 12 released scenes correspond to the configs in `arguments/MeetingRoom` and `arguments/Lab`:

```text
MeetingRoom: Bacon, Covers, DeliverIcePacks, HairDryer, HairDryerDark,
             IroningClothes, LightTheCandles, PourHotWater, WhiteFoamCovers
Lab:         Heatingtable, HotPressMachine, Hotwind
```

## Training

Train one scene:

```bash
python train.py \
  -s /path/to/DTG_dataset/MeetingRoom/PourHotWater \
  --configs arguments/MeetingRoom/PourHotWater.py \
  --model_path output/MeetingRoom/PourHotWater \
  --expname MeetingRoom/PourHotWater \
  -r 2
```

Or use the single-scene helper:

```bash
DATA_PATH=/path/to/DTG_dataset/MeetingRoom/PourHotWater \
CONFIG=arguments/MeetingRoom/PourHotWater.py \
MODEL_PATH=output/MeetingRoom/PourHotWater \
EXP_NAME=MeetingRoom/PourHotWater \
scripts/train.sh -r 2
```

Train all 12 scenes:

```bash
GPU=0 PORT_BASE=6002 DATA_ROOT=/path/to/DTG_dataset OUTPUT_ROOT=output scripts/train_all.sh -r 2
```

The paper results use the default `dynamic_loss_th=False`. Passing `--dynamic_loss_th` enables a comparison experiment with dynamic RGB/Thermal loss balancing.

In the paper, all methods are trained for 30,000 iterations on a single NVIDIA A5000 GPU. Both RGB and thermal images are resized to 320 x 240. The image resolution can be changed with `-r`; the default value used in the examples is `-r 2`.

## Rendering

Render the test views of one trained scene:

```bash
python render.py \
  --model_path output/MeetingRoom/PourHotWater \
  --configs arguments/MeetingRoom/PourHotWater.py \
  --iteration -1 \
  --skip_train
```

Or use the single-scene helper:

```bash
CONFIG=arguments/MeetingRoom/PourHotWater.py \
MODEL_PATH=output/MeetingRoom/PourHotWater \
scripts/render.sh
```

Render all 12 scenes:

```bash
GPU=0 OUTPUT_ROOT=output scripts/render_all.sh
```

## Evaluation

Evaluate one scene:

```bash
python metrics.py --model_paths output/MeetingRoom/PourHotWater
```

Or use the single-scene helper:

```bash
MODEL_PATH=output/MeetingRoom/PourHotWater scripts/eval.sh
```

Evaluate all 12 scenes:

```bash
GPU=0 OUTPUT_ROOT=output scripts/eval_all.sh
```

The evaluator reports RGB and thermal metrics and writes `results_rgb.json`, `results_thermal.json`, `per_view_rgb.json`, and `per_view_thermal.json` to each model directory.

## Notes

- The scene configs in `arguments/MeetingRoom` and `arguments/Lab` are the main paper configs.
- Make sure `total_num_frames` and `maxtime` in each scene config match the number of training frames.
- Large data, outputs, checkpoints, rendered images, and compiled CUDA artifacts are ignored by `.gitignore`.

## Acknowledgements

This code builds on [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [4DGaussians](https://github.com/hustvl/4DGaussians), and [E-D3DGS](https://github.com/JeongminB/E-D3DGS). We also thank [MMOne](https://github.com/Neal2020GitHub/MMOne) for inspiring multimodal dynamic scene research. We thank the authors for releasing their code.
