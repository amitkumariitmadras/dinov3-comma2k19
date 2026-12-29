---
license: other
license_name: dinov3-license
license_link: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
base_model: facebook/dinov3-vitb16-pretrain-lvd1689m
datasets:
- amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data
---
# DINOv3 V3 · eight-frame trajectory prediction

This private research model uses Meta DINOv3 ViT-B/16. The full backbone and forecasting head were optimized end to end on a single L40S. planner.safetensors contains the full custom network. motion.safetensors is a separate motion-only comparison. The V3 run uses one seed (42) and one checkpoint. V2 uses its existing three-seed ensemble.

Training included 149,691 windows from 76 recordings. Two initial epochs on chunks 1–3 were followed by three epochs on the expanded set. The checkpoint selected by lowest validation ADE was epoch 3 of the final stage. See [code](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/main/v3) for preprocessing, checks and ablations.

## Open-loop metrics in metres

| Evaluation | Windows | Recordings | V2 ADE | V3 ADE | V2 FDE | V3 FDE | ADE reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 182 | 3 | 0.9663 | 0.9682 | 2.5867 | 2.5921 | -0.19% |
| V1 test | 182 | 4 | 1.0811 | 1.0475 | 2.9249 | 2.8309 | +3.10% |
| V2 holdout | 1,512 | 4 | 0.8199 | 0.6945 | 2.1875 | 1.8337 | +15.30% |
| V3 holdout | 9,674 | 4 | 0.7496 | 0.6034 | 2.0124 | 1.6024 | +19.51% |

Lower ADE and FDE are better. Positive reductions favor V3. Only the V3 holdout is new to this project. Both versions used the same anchor timestamps and targets there. V2 used its original sampling and input resolution. Differences include changes to data, history features, camera sampling, resolution, architecture and ensemble size.

## Inference

Install torch 2.6.0, torchvision 0.21.0 and requirements.txt. From the downloaded model directory run `python inference.py . /path/to/decoded-clip.npz`. Use archive.py unpack on the downloaded [dataset](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data) to reconstruct clips. The built-in check expects the clip named in example.json. For other inputs call inference.load and inference.predict. Supply RGB uint8 [batch,8,64,192,3] at video indices -35 to 0 every five frames, and float32 pose history [batch,20,2] from -1.9 to 0 seconds at 10 Hz. Coordinates point forward and left in metres in the current camera frame. Outputs are eight positions from 0.5 to 4 seconds. The example check uses CPU FP32. GPU scores use BF16 autocast.

Highway driving, camera-pose labels, motion filtering, overlapping windows and a small number of separate recordings limit generalization. The reference poses may use offline estimation. This experiment does not establish on-road safety. No closed-loop evaluation. Do not use for vehicle control.
