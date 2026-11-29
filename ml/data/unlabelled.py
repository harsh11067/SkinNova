"""Unlabelled SCIN phone photos → distillation inputs (rule V5-unl). Drops: case ids in an eval set, verified copies of ANY eval image (all splits except train), non-skin.
  python -m ml.data.unlabelled → data/splits/v4/unlabelled.csv + reports/v5/unlabelled.json"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ml.common.paths import PROCESSED, RAW, REPORTS, SPLITS, report_meta


def main():
    import torch
    import ml.data.embed_dedupe as ed
    from ml.data.normalize import process
    files = sorted((RAW / "scin_unlabelled").glob("*.jpg")); rows = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(process, [{"path": str(p)} for p in files], chunksize=16):
            if not r.get("error"): rows.append(r)
    u = pd.DataFrame(rows).drop_duplicates("sha1").reset_index(drop=True); u["case"] = ["scin:" + p.split("/")[-1].split("__")[0] for p in u.path]
    ev = pd.concat([pd.read_csv(SPLITS / "v4" / f"{s}.csv", low_memory=False, usecols=["img", "sha1", "group_id"]) for s in ("val", "test", "india_val", "india_test", "fitz_val", "fitz_test", "external_bd", "openset")]); n0 = len(u)
    in_eval = u.case.isin(set(ev.group_id)); same = u.sha1.isin(set(ev.sha1)); u = u[~(in_eval | same)].reset_index(drop=True); ev = ev.drop_duplicates("sha1").reset_index(drop=True)
    z = np.load(PROCESSED / "emb_cache.npz"); pos = {h: i for i, h in enumerate(z["sha1"])}; Ee = torch.from_numpy(z["E"][[pos[h] for h in ev.sha1]].astype(np.float32)).cuda(); Eu = torch.from_numpy(ed.embed_items(ed.model(), u.img.tolist(), workers=4).astype(np.float32)).cuda()
    pairs = set()
    for s in range(0, len(Eu), 1024):
        v, ix = (Eu[s:s + 1024] @ Ee.T).topk(ed.K_NN, 1)
        for k, (a, b) in enumerate(zip(v.cpu().numpy(), ix.cpu().numpy())): pairs |= {(u.sha1[s + k], ev.sha1[int(j)]) for c, j in zip(a, b) if c >= ed.MIN_COS}
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(ed._orb_job, [(h, i) for h, i in list(zip(u.sha1, u.img)) + list(zip(ev.sha1, ev.img)) if not (ed.ORB_DIR / f"{h}.npz").exists()], chunksize=32))
        res = list(ex.map(ed._photo_sha, sorted(pairs), chunksize=256))
    t = json.loads(ed.CAL.read_text())["chosen"]["min_inliers"]; copies = {a for a, b, n, ncc, ov in res if n >= t and ncc >= ed.ORB_MIN_NCC and ov >= ed.ORB_MIN_OVERLAP}; u = u[~u.sha1.isin(copies)].reset_index(drop=True)
    from ml.cv.gate3 import CK, Gate, infer
    net = Gate(False); net.load_state_dict(torch.load(CK, weights_only=False)["sd"]); u["p_skin"] = infer(net.cuda(), u.img.tolist())[0]; tb = json.loads((REPORTS / "v4" / "skin_gate_v3.json").read_text())["t_block"]; k = u[u.p_skin >= tb]
    k[["img", "sha1", "case", "p_skin"]].to_csv(SPLITS / "v4" / "unlabelled.csv", index=False)
    r = {"downloaded": len(files), "readable_distinct": n0, "in_eval_case": int(in_eval.sum()), "same_file_as_eval": int(same.sum()), "candidate_pairs_checked": len(pairs), "verified_copies_dropped": len(copies), "not_skin_dropped": len(u) - len(k), "kept": len(k)}
    (REPORTS / "v5" / "unlabelled.json").write_text(json.dumps({**report_meta(), "rule": "V5-unl", **r}, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
