---
license: mit
configs:
- config_name: default
  data_files:
  - split: train
    path: train/*.parquet
  - split: validation
    path: validation/*.parquet
  - split: test
    path: test/*.parquet
  - split: fresh
    path: fresh/*.parquet
  - split: challenge
    path: challenge/*.parquet
---
# comma2k19 V3 temporal road clips

Copyright 2018 comma.ai. Derived from [comma2k19](https://huggingface.co/datasets/commaai/comma2k19/tree/4bff77c7254c654c28d4c2726186b4e825adccee), chunks 1–5. Original MIT notice included. Private research data. The camera views can contain identifying details. Keep restricted.

Each Parquet row is one clip with multiple windows. The [V3 code](https://github.com/amitkumariitmadras/dinov3-comma2k19/tree/main/v3) contains archive.py for decoding. It verifies SHA-256 over the decoded arrays. Decode rgb_delta as uint8 [frames,64,192,3] with cumulative sum modulo 256 across width. Frames were resized to 192 × 96 then center cropped vertically. ts is little-endian int64 frame time in microseconds. ix is int64 [windows,8] indexing the frames at video offsets -35 through 0 in steps of 5. h and y are float32 XY arrays in metres, forward and left in the current camera frame. History [windows,20,2] covers -1.9 through 0 seconds at 10 Hz. Future [windows,8,2] covers 0.5 through 4 seconds at 2 Hz.

See manifest.json for counts and disjoint recording IDs. Validation, test and fresh retain the V2 examples. Challenge is a new holdout from chunk 5. Training and challenge use anchors spaced five video frames apart. Windows overlap and roads may repeat. Filtering removes ambiguous poses and low-motion segments. Camera poses are proxies for vehicle motion. No closed-loop or safety validation.
