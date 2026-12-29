"""Convert the official Meta ViT-B/16 LVD checkpoint to Transformers."""

import sys
from pathlib import Path
import torch
from transformers import AutoModel, DINOv3ViTConfig
import hashlib


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


DIGEST = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"


def convert(src, out):
    if sha(src) != DIGEST:
        raise ValueError("Expected Meta ViT-B/16 LVD-1689M 73cec8be")
    state = torch.load(src, map_location="cpu", weights_only=True)
    config = DINOv3ViTConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_attention_heads=12,
        num_register_tokens=4,
        layerscale_value=1e-5,
    )
    net = AutoModel.from_config(config).eval()
    params = {}
    for k, v in state.items():
        if k == "rope_embed.periods":
            torch.testing.assert_close(v, (100 ** (torch.arange(16) / 16)).bfloat16())
            continue
        if k.endswith("bias_mask"):
            continue
        if k == "mask_token":
            v = v.unsqueeze(0)
        for old, new in [
            ("cls_token", "embeddings.cls_token"),
            ("storage_tokens", "embeddings.register_tokens"),
            ("mask_token", "embeddings.mask_token"),
            ("patch_embed.proj", "embeddings.patch_embeddings"),
            ("blocks.", "layer."),
            ("attn.proj", "attention.o_proj"),
            ("ls1.gamma", "layer_scale1.lambda1"),
            ("ls2.gamma", "layer_scale2.lambda1"),
            ("mlp.fc1", "mlp.up_proj"),
            ("mlp.fc2", "mlp.down_proj"),
        ]:
            k = k.replace(old, new)
        if "attn.qkv" in k:
            if k.endswith("bias"):
                v = v * state[k.replace("layer.", "blocks.") + "_mask"]
            for name, tensor in zip("qkv", v.chunk(3)):
                if name == "k" and k.endswith("bias"):
                    assert not tensor.count_nonzero()
                    continue
                params[k.replace("attn.qkv", "attention." + name + "_proj")] = tensor
        else:
            params[k] = v
    net.load_state_dict(params, strict=True)
    net.save_pretrained(out)
    with torch.inference_mode():
        x = torch.linspace(-1, 1, 3 * 224 * 448).reshape(1, 3, 224, 448)
        y = net(x).last_hidden_state
        assert y.shape == (1, 397, 768) and torch.isfinite(y).all()
        torch.testing.assert_close(
            y,
            AutoModel.from_pretrained(out, local_files_only=True)
            .eval()(x)
            .last_hidden_state,
        )
    (out / "meta.sha256").write_text(DIGEST)
    print("Strict conversion and inference reload passed", tuple(y.shape))


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
