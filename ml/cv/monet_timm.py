"""MONET (suinleelab/monet, HF CLIP ViT-L/14) as a timm ViT, so that layer decay, EMA and resizing work as for the other teachers. `python -m ml.cv.monet_timm` checks the two outputs agree."""
import re

import torch


def build(num_classes=0, img_size=224, drop_rate=0.0):
    import timm
    from timm.layers import resample_abs_pos_embed
    from transformers import CLIPVisionModelWithProjection
    h = CLIPVisionModelWithProjection.from_pretrained("suinleelab/monet", torch_dtype=torch.float32).state_dict(); o = {}
    v = {k.replace("vision_model.", "", 1): t for k, t in h.items()}; o["cls_token"] = v["embeddings.class_embedding"][None, None]; o["patch_embed.proj.weight"] = v["embeddings.patch_embedding.weight"]; pos = v["embeddings.position_embedding.weight"][None]
    o["pos_embed"] = resample_abs_pos_embed(pos, [img_size // 14] * 2, num_prefix_tokens=1) if img_size != 224 else pos
    for n in ("weight", "bias"):
        o[f"norm_pre.{n}"] = v[f"pre_layrnorm.{n}"]; o[f"norm.{n}"] = v[f"post_layernorm.{n}"]
        for i in range(1 + max(int(re.match(r"encoder\.layers\.(\d+)\.", k)[1]) for k in v if k.startswith("encoder.layers."))):
            e, b = f"encoder.layers.{i}.", f"blocks.{i}."
            o[b + f"attn.qkv.{n}"] = torch.cat([v[e + f"self_attn.{q}_proj.{n}"] for q in "qkv"]); o[b + f"attn.proj.{n}"] = v[e + f"self_attn.out_proj.{n}"]
            for a, c in (("norm1", "layer_norm1"), ("norm2", "layer_norm2"), ("mlp.fc1", "mlp.fc1"), ("mlp.fc2", "mlp.fc2")): o[b + f"{a}.{n}"] = v[e + f"{c}.{n}"]
    m = timm.create_model("vit_large_patch14_clip_quickgelu_224", pretrained=False, num_classes=num_classes, img_size=img_size, drop_rate=drop_rate); r = m.load_state_dict(o, strict=False)
    assert not r.unexpected_keys and all(k.startswith("head") for k in r.missing_keys), r
    return m


if __name__ == "__main__":
    from transformers import CLIPVisionModelWithProjection
    h = CLIPVisionModelWithProjection.from_pretrained("suinleelab/monet").eval(); m = build().eval(); x = torch.randn(2, 3, 224, 224)
    with torch.no_grad(): a = h.vision_model(x).pooler_output; b = m.forward_head(m.forward_features(x), pre_logits=True)
    d = float((a - b).abs().max()); print("max diff", d, "scale", float(a.abs().mean())); assert d < 1e-3
