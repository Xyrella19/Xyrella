# Pluggable-Encoder Integration (drop-in)

This package adapts your project to a **plug-in encoder** architecture:
- Each encoder is a **single file** in `models/encoders/`.
- Switch encoders by **name** only (no parameter rewiring).
- Encoders output **raw backbone features** (GAP + Flatten). **No MLP** inside.

## What to copy
- Merge the `models/` folder into your repository (keeps your existing files intact).
- Replace your `train_pretrain.py` and `train_cluster.py` with the provided ones (or copy the argument handling).
- No need to change configs: prototype dimension and feature dimension are inferred from the encoder.

## Run
```bash
# ResNet-18
python train_pretrain.py --config configs.cifar10 --encoder resnet18_cifar
python train_cluster.py  --config configs.cifar10 --encoder resnet18_cifar

# ResNet-50
python train_pretrain.py --config configs.cifar10 --encoder resnet50_cifar
python train_cluster.py  --config configs.cifar10 --encoder resnet50_cifar
```
