"""Hard non-skin probe for the shipped skin gate (assets/cv/skin_gate.tflite): synthetic everyday images that the gate's test sets (COCO, DTD, Places, MINC, Imagenette) do not contain.
  .venv-export/bin/python -m ml.eval.gate_probe [--save-dir DIR]  -> reports/v7/gate_probe.json (verdict shares per kind; t_block/t_pass from assets/cv/skin_gate.json)."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
R = Path(__file__).resolve().parents[2]; A = R / "android/app/src/main/assets/cv"
MONK = ["#f6ede4", "#f3e7db", "#f7ead0", "#eadaba", "#d7bd96", "#a07e56", "#825c43", "#604134", "#3a312a", "#292420"]   # Monk skin tone scale
def rgb(h): return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
def kinds(rng):
    W = 768
    for c in MONK:                                                     # flat painted wall / paper in a skin colour
        yield "flat_skin_colour", Image.new("RGB", (W, W), rgb(c))
        a = np.array(rgb(c), np.float32); g = np.clip(a[None, None] * np.linspace(0.75, 1.15, W)[:, None, None], 0, 255).astype(np.uint8).repeat(W, 1)
        yield "gradient_skin_colour", Image.fromarray(g)
        n = np.clip(a[None, None] + rng.normal(0, 12, (W, W, 3)), 0, 255).astype(np.uint8); yield "noise_skin_colour", Image.fromarray(n).filter(ImageFilter.GaussianBlur(1.5))
        im = Image.new("RGB", (W, W), rgb(c)); d = ImageDraw.Draw(im)                                   # wood / sand / plaster-like streaks
        for _ in range(60): y = int(rng.integers(0, W)); d.line([(0, y), (W, y + int(rng.integers(-40, 40)))], fill=tuple(int(v) for v in np.clip(a * rng.uniform(.8, 1.1), 0, 255)), width=int(rng.integers(2, 9)))
        yield "streaks_skin_colour", im.filter(ImageFilter.GaussianBlur(2))
    for c in ["#ffffff", "#000000", "#808080", "#3060c0", "#20a040", "#c03030"]: yield "flat_other_colour", Image.new("RGB", (W, W), rgb(c))
    for k in range(12):                                                # document / book page / whiteboard
        im = Image.new("RGB", (W, W), (250, 250, 246) if k % 2 else (236, 226, 205)); d = ImageDraw.Draw(im)
        for y in range(40, W - 40, 22): d.line([(40, y), (40 + int(rng.integers(200, W - 80)), y)], fill=(30, 30, 30), width=int(rng.integers(5, 9)))
        yield "document_text", im
    for k in range(12):                                                # phone screenshot / app UI
        im = Image.new("RGB", (W, W), (245, 245, 245) if k % 2 else (18, 18, 22)); d = ImageDraw.Draw(im)
        for y in range(20, W, 90):
            col = tuple(int(v) for v in rng.integers(40, 220, 3)); d.rounded_rectangle([24, y, W - 24, y + 70], 16, fill=col)
            d.line([(48, y + 35), (int(rng.integers(200, 600)), y + 35)], fill=(255, 255, 255), width=8)
        yield "screenshot_ui", im
    for k in range(8):                                                 # QR / barcode
        m = rng.random((33, 33)) > 0.5; im = Image.fromarray(np.kron(~m, np.ones((20, 20), bool)).astype(np.uint8) * 255).convert("RGB").resize((W, W), Image.NEAREST); yield "qr_code", im
    for k in range(10):                                                # cartoon: skin-coloured blobs on white (a drawing of a hand / face)
        im = Image.new("RGB", (W, W), (255, 255, 255)); d = ImageDraw.Draw(im); c = rgb(MONK[k % 10])
        d.ellipse([150, 120, 620, 680], fill=c, outline=(40, 30, 30), width=6); d.ellipse([280, 300, 330, 350], fill=(40, 30, 30)); d.ellipse([440, 300, 490, 350], fill=(40, 30, 30)); d.arc([300, 420, 470, 540], 20, 160, fill=(120, 40, 40), width=8)
        yield "cartoon_face", im
    for k in range(10):                                                # random noise of any colour (sensor noise, covered lens)
        yield "random_noise", Image.fromarray(rng.integers(0, 256, (W, W, 3), dtype=np.uint8))
def main():
    a = argparse.ArgumentParser(); a.add_argument("--save-dir", default=""); a = a.parse_args()
    from ai_edge_litert.interpreter import Interpreter
    from ml.cv.dataset import center_square
    s = json.loads((A / "skin_gate.json").read_text()); S, mean, std = s["size"], np.array(s["mean"], np.float32), np.array(s["std"], np.float32)
    it = Interpreter(model_path=str(A / "skin_gate.tflite")); it.allocate_tensors(); inp = it.get_input_details()[0]["index"]; i_img = next(o["index"] for o in it.get_output_details() if np.prod(o["shape"]) == 1)
    sig = lambda x: 1 / (1 + np.exp(-x)); out = {}; rng = np.random.default_rng(3407)
    for n, (kind, im) in enumerate(kinds(rng)):
        x = ((np.asarray(center_square(im).resize((S, S), Image.BILINEAR), np.float32) / 255 - mean) / std)[None]; it.set_tensor(inp, x); it.invoke(); p = float(sig(it.get_tensor(i_img).ravel()[0]))
        v = "blocked" if p < s["t_block"] else "confirm" if p < s["t_pass"] else "PASSED"; o = out.setdefault(kind, {"n": 0, "blocked": 0, "confirm": 0, "PASSED": 0, "max_p": 0.0}); o["n"] += 1; o[v] += 1; o["max_p"] = max(o["max_p"], p)
        if a.save_dir and v != "blocked": Path(a.save_dir).mkdir(parents=True, exist_ok=True); im.save(Path(a.save_dir) / f"{n:03d}_{kind}_{v}_{p:.3f}.png")
    tot = {k: sum(o[k] for o in out.values()) for k in ("n", "blocked", "confirm", "PASSED")}; rep = {"gate_sha256": s["model_sha256"], "t_block": s["t_block"], "t_pass": s["t_pass"], "kinds": out, "all": tot}
    (R / "reports/v7").mkdir(exist_ok=True); (R / "reports/v7/gate_probe.json").write_text(json.dumps(rep, indent=1))
    for k, o in out.items(): print(f"{k:22s} n={o['n']:3d} blocked={o['blocked']:3d} confirm={o['confirm']:3d} PASSED={o['PASSED']:3d} max_p={o['max_p']:.3f}")
    print("ALL", tot)
if __name__ == "__main__": main()
