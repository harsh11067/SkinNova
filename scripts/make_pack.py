"""Signed model pack for an adopted photo model.  .venv/bin/python scripts/make_pack.py --tag _v5x --version 2
The signing key lives in ~/.kaggle/skinnova_pack_key.pem (mode 600; one of the places the repo allows for secrets) and is never printed, committed or uploaded. The public key is an app asset (assets/cv/pack_pub.der)."""
import argparse, hashlib, json, os, subprocess, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
R = Path(__file__).resolve().parents[1]; KEY = Path.home() / ".kaggle/skinnova_pack_key.pem"; PUB = R / "android/app/src/main/assets/cv/pack_pub.der"
def key():
    if not KEY.exists():
        KEY.parent.mkdir(mode=0o700, exist_ok=True); old = os.umask(0o077); subprocess.run(["openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(KEY)], check=True); os.umask(old)
    if not PUB.exists(): subprocess.run(["openssl", "ec", "-in", str(KEY), "-pubout", "-outform", "DER", "-out", str(PUB)], check=True, capture_output=True)
def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); a.add_argument("--version", type=int, required=True); a.add_argument("--min-app", type=int, default=1); a = a.parse_args(); lad = json.loads((R / f"reports/v5/ladder{a.tag}.json").read_text()); par = json.loads((R / f"reports/v5/cv_parity{a.tag}.json").read_text())
    if not lad["replace_champion"] or not par["C3_pass"]: sys.exit("not packed: the ladder or the parity check did not pass")
    key(); model = (R / f"models/tflite/skin_cls{a.tag}.tflite").read_bytes(); pre = (R / "android/app/src/main/assets/cv/preprocess.json").read_bytes(); h = lambda b: hashlib.sha256(b).hexdigest()
    if h(model) != par["tflite_sha256"] or json.loads(pre)["model_sha256"] != h(model): sys.exit("not packed: model, parity report and preprocess.json do not belong together")
    man = json.dumps({"format": 1, "version": a.version, "tag": a.tag, "model_sha256": h(model), "preprocess_sha256": h(pre), "ladder_passed": True, "parity_passed": True, "min_app": a.min_app, "created": datetime.now(timezone.utc).isoformat()}).encode()
    sig = subprocess.run(["openssl", "dgst", "-sha256", "-sign", str(KEY)], input=man, capture_output=True, check=True).stdout; out = R / f"models/packs/skinnova_cv_{a.version}.zip"; out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for n, b in (("manifest.json", man), ("manifest.sig", sig), ("model.tflite", model), ("preprocess.json", pre)): z.writestr(n, b)
    print(out, out.stat().st_size)
if __name__ == "__main__":
    if sys.argv[1:] == ["--init-key"]: key(); print("public key", hashlib.sha256(PUB.read_bytes()).hexdigest()[:16])
    else: main()
