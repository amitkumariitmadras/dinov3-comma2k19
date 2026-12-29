---
license: other
license_name: dinov3-license
license_link: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
base_model: facebook/dinov3-vitb16-pretrain-lvd1689m
datasets:
- amitkumariitm/DINOv3-Comma2k19-Temporal-V2-data
---
# DINOv3 temporal trajectory prediction on comma2k19

This private research release uses Meta DINOv3 ViT-B/16 and four frames at camera indices -10, -2, -1 and 0. Each visual head learns final normalization initialized from DINOv3 and a trajectory network while the transformer blocks stay fixed. The nine Safetensors files contain three seeds each for the motion-only, single-frame and temporal predictors. The DINOv3 backbone is separate. The model predicts eight forward/left waypoints in metres from 0.5 to 4 seconds. It requires 20 historical XY points at 10 Hz through the current pose in the current camera coordinate system.

## Measured open-loop errors

Training used 30,105 windows from 52 recordings. Validation used 182 windows. The original test contains 182 previously benchmarked windows. The fresh test uses 1,512 windows from 4 additional recordings withheld before training. ADE and FDE are in metres. Lower is better.

| Model | Original ADE | Original FDE | Fresh ADE | Fresh FDE |
|---|---:|---:|---:|---:|
| Constant velocity, 0.5 s | 3.0391 | 7.1790 | 1.8967 | 4.4599 |
| Constant velocity, 0.1 s | 2.6886 | 6.5815 | 1.6760 | 4.0803 |
| Constant acceleration, 0.5 s | 1.2901 | 3.5714 | 0.8875 | 2.4345 |
| Constant acceleration, 1 s | 1.3338 | 3.6446 | 0.9127 | 2.4819 |
| Motion only | 1.1464 | 3.0988 | 0.8342 | 2.2458 |
| One frame + motion | 1.1012 | 2.9767 | 0.8516 | 2.2746 |
| Four frames + motion | 1.0811 | 2.9249 | 0.8199 | 2.1875 |


Each learned prediction averages three seeds (42, 43 and 44), each selected for minimum validation ADE. scores.json includes per-seed ADE and per-recording [ADE, FDE]. Compare the temporal and single-frame rows to assess the contribution of extra frames. V1 had 3.1174 m ADE and 7.3423 m FDE on the original test. V2 changes data size, motion inputs, model, resolution and ensemble size together.

## Reproduce

Download the [features](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V2-data) and model repositories locally. From this directory install torch 2.6.0, torchvision 0.21.0 and requirements.txt, then run `python evaluate.py . /path/to/features`. This uses CPU and needs no separate backbone. To use raw frames, obtain Meta's ViT-B/16 LVD-1689M checkpoint and run `python import_meta.py /path/to/checkpoint.pth base`. Use infer.predict with images shaped [batch,4,160,320,3] in RGB uint8 and history [batch,20,2]. The training feature cache uses BF16 autocast on the L40S. Raw CPU inference can differ slightly.

Overlapping windows are correlated. Repeated roads, pose estimation errors, selection of moving clips and highway-only coverage limit interpretation. No closed-loop validation. Do not use for vehicle control. See [code and protocol](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/v2).
