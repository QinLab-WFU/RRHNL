# RRHNL

This repository contains the implementation of **Robust Retrospective Hashing
for Image Retrieval with Noisy Labels (RRHNL)**. 

## Environment

The code is intended for Python 3.8+ with CUDA-enabled PyTorch. The main
dependencies are:

```text
torch
torchvision
timm
faiss-gpu
numpy
scipy
scikit-learn
pillow
loguru
tqdm
pynvml
```

The reported experiments used PyTorch 2.5.1 with CUDA 11.8. Install a FAISS
build compatible with the selected CUDA/PyTorch environment.

## Data preparation

The default metadata root is `./_datasets`. Each dataset contains split files,
class names, and an image-location configuration:

```text
_datasets/
├── coco/
├── flickr/
└── nuswide/
    ├── train.txt
    ├── query.txt
    ├── dbase.txt
    ├── concepts.txt
    └── images/location.ini
```

Before training, edit each `images/location.ini` so that its `SLURM`, `Linux`,
or `Windows` entry points to the real image directory on the current machine.
An alternative metadata root can be supplied with `--data-dir`.

## Fixed noisy labels

 `./noisy_labels` using the following layout:

```text
noisy_labels/
├── noise_rate=0.2/
│   ├── cifar_0.2_noisy_labels.pkl
│   ├── coco_0.2_noisy_labels.pkl
│   ├── flickr_0.2_noisy_labels.pkl
│   └── nuswide_0.2_noisy_labels.pkl
├── noise_rate=0.4/
├── noise_rate=0.6/
└── noise_rate=0.8/
```


## Training

Run commands from the repository root. For MIRFLICKR-25K, 32-bit codes, and
40% noise:

```bash
python train.py \
  --datasets flickr \
  --bits 32 \
  --noise-rate 0.4 \
  --data-dir ./_datasets \
  --noise-dir ./noisy_labels \
  --save-dir ./output
```

To run the default benchmark grid (four datasets, four code lengths, and noise
rates 0.2/0.4/0.6/0.8):

```bash
python train.py \
  --datasets cifar coco flickr nuswide \
  --bits 16 32 64 128 \
  --data-dir ./_datasets \
  --noise-dir ./noisy_labels \
  --save-dir ./output
```

Results are written as:

```text
output/<dataset>_nr=<rate>/<bits>/
├── config.json
├── train.log
└── e<epoch>_<mAP>.pth
```



##