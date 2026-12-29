# DINOv3 for four-second trajectory prediction

[Latest V3 code and setup](v3/README.md) · [V3 model](https://huggingface.co/amitkumariitm/DINOv3-Comma2k19-Temporal-V3) · [V3 data](https://huggingface.co/datasets/amitkumariitm/DINOv3-Comma2k19-Temporal-V3-data) · [Full metrics](v3/MODEL.md)

V3 trains all 12 ViT-B/16 blocks using eight camera frames and 20 historical positions. On 9,674 windows from four new recordings, mean displacement error fell from 0.7496 m with V2 to 0.6034 m with V3. Validation ADE was slightly higher for V3 (0.9682 m versus 0.9663 m). Each set contains overlapping windows, so the recording count matters when interpreting these differences.

![V2 and V3 test results](v3/benchmark/comparison.png)

| Version | Directory | Method |
|---|---|---|
| V3 | [v3/](v3/README.md) | Eight frames, full encoder training, 149,691 training windows |
| V2 | [v2/](v2/README.md) | Four frames, cached visual features, three-seed ensemble |
| V1 | [repository root](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/a9b88e461299c992e71d0698b1d10140eb09a8b7) | One frame, last two blocks tuned |

Run V3 commands inside the v3 directory. Root scripts reproduce V1. All experiments are for offline research. No on-road or closed-loop testing was performed.
