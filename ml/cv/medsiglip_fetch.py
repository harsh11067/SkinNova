"""Image encoder of google/medsiglip-448 only, as float16, by range requests (gated; needs HF_TOKEN in the environment; the token is sent to huggingface.co only). → <out>/vision_fp16.safetensors + NOTICE"""
import json, os, struct, sys, time
from pathlib import Path
import numpy as np, requests
from safetensors.numpy import save_file
U = "https://huggingface.co/google/medsiglip-448/resolve/main/"
def main(out):
    out = Path(out); H = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}; url = requests.head(U + "model.safetensors", headers=H, allow_redirects=False, timeout=30).headers["location"]      # signed storage link: no token goes there
    def get(a, b):
        for k in range(6):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120); assert r.status_code == 206 and len(r.content) == b - a; return r.content
            except Exception as e: print("retry", k, type(e).__name__, flush=True); time.sleep(5)
        sys.exit("download failed")
    n = struct.unpack("<Q", get(0, 8))[0]; h = json.loads(get(8, 8 + n)); base = 8 + n; names = sorted([k for k in h if k.startswith("vision_model.")], key=lambda k: h[k]["data_offsets"][0]); T, tot = {}, 0
    for k in names:
        assert h[k]["dtype"] == "F32"; a, b = h[k]["data_offsets"]; x = np.frombuffer(get(base + a, base + b), "<f4").reshape(h[k]["shape"]); assert np.isfinite(x).all() and np.abs(x).max() < 6e4; T[k] = x.astype(np.float16); tot += x.size
    cfg = json.loads(requests.get(U + "config.json", headers=H, timeout=30).text)["vision_config"]; save_file(T, str(out / "vision_fp16.safetensors")); (out / "vision_config.json").write_text(json.dumps(cfg))
    (out / "NOTICE").write_text("HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms\nModified: image encoder only, converted to float16. Private copy, not for sharing; the use restrictions in section 3.2 of the terms apply.\n"); print("tensors", len(T), "parameters", tot, "bytes", (out / "vision_fp16.safetensors").stat().st_size)
if __name__ == "__main__": main(sys.argv[1])
