# Faster detector training through the data feed (after 0.8.0)

Status: proposed, after 0.8.0. The 0.8.0 scope is frozen; nothing here is built in 0.8.0.

## The user's job

A person labels their own classes cluster by cluster, then trains a detector on them. Training time is the wait
between "my labels are done" and "my model is ready". This plan shortens that wait. It does not replace the
training framework.

## Why the data feed, not the kernels

The training loop runs on PyTorch. Its convolutions and matrix products, forward and backward, already run on
NVIDIA's cuDNN and cuBLAS. Rewriting training in our Rust kernels would mean writing backward kernels, the optimizer,
loss scaling and the YOLO losses and assigners, all matched to Ultralytics' results. That costs months and makes no
measured gain likely. YOLO training is often limited instead by the CPU: decoding images and running the
augmentations (mosaic, mixup, colour, affine) while the GPU waits.

## What to build

1. **Measure first.** Profile one training run on public data (COCO subset) with the PyTorch profiler and
   `nvidia-smi` utilisation. Record GPU idle time per step and dataloader time per batch, and register the bar
   before any change.
2. **Cache decoded inputs.** An export of a frozen dataset writes decoded, resized images once (the frame engine
   already decodes on the GPU). Training then reads the cache instead of decoding every epoch, the same idea as
   Ultralytics' `cache=ram|disk`.
3. **GPU augmentation where it matches.** Evaluate NVIDIA DALI for decoding and augmentation on the GPU. Adopt it
   only where its output matches the Ultralytics augmentation closely enough that final mAP holds on the registered
   bar.
4. **Framework settings.** Mixed precision, `torch.compile` where the trainer version supports it, the largest
   batch that fits, and data-parallel training on more than one card when present. Use only documented trainer
   options.
5. **Validation and pre-labelling on the Rust engine.** Run the validation passes between epochs and the later
   pre-labelling on the native engine, which is already faster than PyTorch eager inference. Gate this on the same
   parity bars as serving.

## Rules

- Identity by class name across export, train and promote; never a raw index.
- No change to labels, splits or the frozen holdout.
- A speed change ships only if final mAP on the registered bar is unchanged within the run-to-run spread.

## GitHub issue text

Title: Faster detector training through the data feed (cache, GPU augmentation, native validation)

Training a detector on a project's labels is often limited by CPU-side decoding and augmentation, not the GPU.
Measure GPU idle time per step on public data, then cache decoded inputs from the frozen dataset export. Evaluate
GPU augmentation (NVIDIA DALI) against the Ultralytics augmentations, use the trainer's documented speed options
(mixed precision, compile, multi-GPU), and run the validation passes on the native engine. A change ships only if
final mAP holds. Plan: docs/design/training_data_feed_plan.md. After 0.8.0.
