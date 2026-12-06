"""MedSigLIP image encoder (HF SiglipVisionModel, private fp16 copy) as a timm ViT-So400m, so that train_v4's layer decay, EMA and sampler work as for the other teachers (rule V7-MED-FT).
Health AI Developer Foundations terms: the weights and anything derived from them stay out of the repository and releases (V6-MED).

  SKINNOVA_MEDSIGLIP_DIR=<dir with vision_config.json + vision_fp16.safetensors> python -m ml.cv.medsiglip_timm   # parity: timm pooled output ≡ HF pooler_output
"""
import json
import os

import torch

MEAN = STD = (0.5, 0.5, 0.5)       # SigLIP: x / 127.5 - 1


def _dir(d=None):
    d = d or os.environ.get("SKINNOVA_MEDSIGLIP_DIR")
    assert d, "set SKINNOVA_MEDSIGLIP_DIR"
    return d


def hf_state(d=None) -> dict:
    from safetensors.torch import load_file
    return {k.removeprefix("vision_model."): v.float() for k, v in load_file(f"{_dir(d)}/vision_fp16.safetensors").items()}


def build(num_classes=0, img_size=448, drop_rate=0.0, drop_path_rate=0.0, d=None):
    import timm
    cfg = json.load(open(f"{_dir(d)}/vision_config.json")); v = hf_state(d); D = cfg["hidden_size"]; assert cfg["patch_size"] == 14 and img_size == cfg["image_size"]
    o = {"patch_embed.proj.weight": v["embeddings.patch_embedding.weight"], "patch_embed.proj.bias": v["embeddings.patch_embedding.bias"],
         "pos_embed": v["embeddings.position_embedding.weight"][None], "norm.weight": v["post_layernorm.weight"], "norm.bias": v["post_layernorm.bias"],
         "attn_pool.latent": v["head.probe"], "attn_pool.q.weight": v["head.attention.in_proj_weight"][:D], "attn_pool.q.bias": v["head.attention.in_proj_bias"][:D],
         "attn_pool.kv.weight": v["head.attention.in_proj_weight"][D:], "attn_pool.kv.bias": v["head.attention.in_proj_bias"][D:],
         "attn_pool.proj.weight": v["head.attention.out_proj.weight"], "attn_pool.proj.bias": v["head.attention.out_proj.bias"],
         "attn_pool.norm.weight": v["head.layernorm.weight"], "attn_pool.norm.bias": v["head.layernorm.bias"]}
    for n in ("weight", "bias"):
        for a in ("fc1", "fc2"):
            o[f"attn_pool.mlp.{a}.{n}"] = v[f"head.mlp.{a}.{n}"]
        for i in range(cfg["num_hidden_layers"]):
            e, b = f"encoder.layers.{i}.", f"blocks.{i}."
            o[b + f"attn.qkv.{n}"] = torch.cat([v[e + f"self_attn.{q}_proj.{n}"] for q in "qkv"]); o[b + f"attn.proj.{n}"] = v[e + f"self_attn.out_proj.{n}"]
            for a, c in (("norm1", "layer_norm1"), ("norm2", "layer_norm2"), ("mlp.fc1", "mlp.fc1"), ("mlp.fc2", "mlp.fc2")):
                o[b + f"{a}.{n}"] = v[e + f"{c}.{n}"]
    m = timm.create_model("vit_so400m_patch14_siglip_384", pretrained=False, num_classes=num_classes, img_size=img_size, drop_rate=drop_rate, drop_path_rate=drop_path_rate, act_layer="gelu_tanh")   # HF: gelu_pytorch_tanh
    r = m.load_state_dict(o, strict=False)
    assert not r.unexpected_keys and all(k.startswith("head") for k in r.missing_keys), r
    return m


if __name__ == "__main__":
    from transformers import SiglipVisionConfig, SiglipVisionModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {k: x for k, x in json.load(open(f"{_dir()}/vision_config.json")).items() if k != "model_type"}
    h = SiglipVisionModel(SiglipVisionConfig(**cfg)); h.load_state_dict(hf_state(), strict=True); h = h.to(dev).eval()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.manual_seed(0); x = torch.rand(2, 3, 448, 448, device=dev) * 2 - 1
    with torch.no_grad():
        a = h(pixel_values=x).pooler_output.cpu()
    del h; torch.cuda.empty_cache()
    m = build().to(dev).eval()
    with torch.no_grad():
        b = m.forward_head(m.forward_features(x), pre_logits=True).cpu()
    d = float((a - b).abs().max()); print("max diff", d, "scale", float(a.abs().mean())); assert d < 2e-3 * max(1.0, float(a.abs().max()))
    print("PARITY_OK")
