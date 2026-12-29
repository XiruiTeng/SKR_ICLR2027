# [ICLR 2027] Structured Kinematic Routing for Unified Action Difference Reasoning

Official code for [_Structured Kinematic Routing for Unified Action Difference Reasoning_](https://arxiv.org/pdf/2612.38162)

**Xirui Teng, Ziqing Chang, Tianyu Luan, Kang Dang, Hongxing Wang, Jingjing Meng, Junsong Yuan, Nan Xi**

[![arXiv](https://img.shields.io/badge/arXiv-2612.38162-b31b1b.svg)](https://arxiv.org/pdf/2612.38162)

## Environment

Run all commands from the repository root. Create and activate a Python environment first.

```bash
conda create -n skr python=3.12 -y
conda activate skr
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torch-geometric==2.7.0 numpy scipy
```

Use a CUDA-enabled PyTorch build for GPU training and inference. Install the following packages for text embeddings, comparative feedback, and evaluation metrics.

```bash
python -m pip install transformers==4.51.3 sentencepiece Pillow nltk evaluate rouge-score
```

For video, 3D pose, and 3D mesh preprocessing, install the additional packages below along with the dependencies of SAM 3D Body and your local InternVideo model.

```bash
python -m pip install torchvision==0.23.0 decord einops timm opencv-python trimesh
```

## Data Preparation

Set `AQA_DIR` to your local data directory.

```bash
export AQA_DIR="$PWD/../aqa-local"
mkdir -p "$AQA_DIR/features" "$AQA_DIR/checkpoints" "$AQA_DIR/outputs"
```

Run only the steps for features you do not already have.

```bash
python prepare_data.py frames \
  --videos "$AQA_DIR/videos" --output "$AQA_DIR/frames" --fps 1

python prepare_data.py sam3d \
  --frames "$AQA_DIR/frames" --output "$AQA_DIR/sam3d" \
  --model facebook/sam-3d-body-dinov3 --device cuda

python prepare_data.py track \
  --sam-dir "$AQA_DIR/sam3d"

python prepare_data.py pose \
  --source "$AQA_DIR/sam3d" \
  --keypoint-out "$AQA_DIR/features/keypoint" \
  --knowledge-out "$AQA_DIR/features/knowledge" --fps 1

python prepare_data.py mesh \
  --sam-dir "$AQA_DIR/sam3d" \
  --frames "$AQA_DIR/frames" \
  --mhr-model "$AQA_DIR/models/mhr_model.pt" \
  --output "$AQA_DIR/features/mesh"

python prepare_data.py comment \
  --source "$AQA_DIR/comments.json" \
  --output "$AQA_DIR/features/comment" \
  --model google-t5/t5-base --device cuda

python prepare_data.py feature \
  --source "$AQA_DIR/videos" \
  --output "$AQA_DIR/features/feature" \
  --model "$AQA_DIR/models/internvideo" --device cuda --trust-model-code
```

`prepare_data.py pose` also accepts a directory of 3D pose sequences directly (pass `--source "$AQA_DIR/poses" --fps 30`).

## Training

Run end-to-end training with `train.py`.

```bash
python train.py \
  --features "$AQA_DIR/features" \
  --train-pairs "$AQA_DIR/pairs.json" \
  --train-comparisons "$AQA_DIR/comparisons.json" \
  --recipe joint --device cuda \
  --qwen-model Qwen/Qwen2.5-VL-7B-Instruct \
  --output "$AQA_DIR/checkpoints/skr.pt"
```

- See `aqa_mesh/config.py` for all available recipes (`--recipe`).

## Inference and Evaluation

Run action quality scoring and comparative feedback generation with `inference.py`.

```bash
python inference.py \
  --features "$AQA_DIR/features" \
  --checkpoint "$AQA_DIR/checkpoints/skr.pt" \
  --test-scores "$AQA_DIR/test.json" \
  --test-comparisons "$AQA_DIR/test_comparisons.json" \
  --qwen-model Qwen/Qwen2.5-VL-7B-Instruct \
  --output-dir "$AQA_DIR/outputs"
```

- Pass `--test-scores` for scoring only, `--test-comparisons` for comparative feedback only, or both together.
- Metrics (Spearman's ρ, Relative ℓ₂, BLEU, ROUGE, and METEOR) are computed automatically when ground-truth labels are provided.
- Use `--keypoint-noise` and `--mesh-noise` for inference-time noise robustness evaluation, and `--first-sentence` to trim generated feedback to one sentence.

## Citation

If you find this work useful for your research, please consider citing:

```bibtex
@inproceedings{teng2027structured,
  title={Structured Kinematic Routing for Unified Action Difference Reasoning},
  author={Teng, Xirui and Chang, Ziqing and Luan, Tianyu and Dang, Kang and Wang, Hongxing and Meng, Jingjing and Yuan, Junsong and Xi, Nan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2612.38162},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.38162}
}
```
