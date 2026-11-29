"""Error audit (plan_v5 §2.1, rule V5-audit).
  python -m ml.eval.error_audit make  data/processed/v5/preds/v4b0/india_val.csv v4b0 [--n 300]   → data/processed/v5/audit_<tag>/index.html (local; photos never leave the PC)
  open the page, tag with keys L T Q A S D M, export, then:
  python -m ml.eval.error_audit report audit_tags.json v4b0                                      → reports/v5/error_audit_<tag>.json (counts only)
Only T (true class outside the named leaves) and Q (measured blur / exposure / size) are suggested. The tag is a person's; untagged stays untagged."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.paths import PROCESSED, REPO, REPORTS, SEED, report_meta

CAUSES = {"L": "label looks wrong", "T": "outside the list of conditions", "Q": "photo quality", "A": "look-alike confusion", "S": "skin-tone related", "D": "atlas vs phone look", "M": "none of these (model)"}
INVEST = {"L": "label review sprint (§2.3)", "T": "add leaves / open-set threshold (§2.2)", "Q": "capture guidance, burst, crop (§2.5)", "A": "hard pairs + concepts + follow-up questions (§2.4, §2.6)",
          "S": "tone-stratified data", "D": "more phone data, unlabelled distillation", "M": "stronger teacher / student / ensemble (§2.4)"}
BLUR, DARK, BRIGHT, SMALL = 25.0, 50, 215, 300


def quality(p):
    from PIL import Image
    im = Image.open(p).convert("L"); side = min(im.size); im.thumbnail((512, 512)); g = np.asarray(im, np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]).var(); m = float(g.mean())
    return [w for w, b in (("blurred", lap < BLUR), ("dark", m < DARK), ("overexposed", m > BRIGHT), ("tiny", side < SMALL)) if b]


def errors(d, n, seed=SEED):
    P = d[[c for c in d if c.startswith("p_")]]; said = P.values.argmax(1); d = d.assign(said=[P.columns[k][2:] for k in said], p_said=P.values.max(1), rank=(-P.values).argsort(1, kind="stable").tolist())
    d["top3"] = [[P.columns[k][2:] for k in r[:3]] for r in d["rank"]]; e = d[d.said != d.y]
    return e.sample(min(n, len(e)), random_state=seed).reset_index(drop=True)


def make(csv, tag, n):
    e = errors(pd.read_csv(csv, low_memory=False), n); out = PROCESSED / "v5" / f"audit_{tag}"; (out / "img").mkdir(parents=True, exist_ok=True); rows = []
    from PIL import Image
    for i, r in e.iterrows():
        p = Path(r.img if str(r.img).startswith("/") else REPO / r.img); im = Image.open(p).convert("RGB"); im.thumbnail((900, 900)); im.save(out / "img" / f"{i:03d}.jpg", quality=88); q = quality(p)
        rows.append({"id": i, "img": r.img, "y": r.y, "top3": r.top3, "p": round(float(r.p_said), 3), "tone": str(r.tone), "body": str(r.body_part), "q": q, "hint": "T" if r.y.startswith("other_") else "Q" if q else ""})
    (out / "items.json").write_text(json.dumps(rows))
    (out / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(rows).replace("</", "<\\/")).replace("__CAUSES__", json.dumps(CAUSES)).replace("__TAG__", html.escape(tag)))
    print(f"{len(rows)} errors → {out / 'index.html'}")


def report(tags_file, tag):
    t = json.loads(Path(tags_file).read_text()); items = {r["id"]: r for r in json.loads((PROCESSED / "v5" / f"audit_{tag}" / "items.json").read_text())}; r = summarise(t, items)
    (REPORTS / "v5" / f"error_audit_{tag}.json").write_text(json.dumps({**report_meta(), "release": tag, **r}, indent=1)); print(json.dumps(r, indent=1))


def summarise(t, items):
    role = t.get("labeller_role", "")
    if role not in ("dermatologist", "doctor", "team + reference atlas"):
        raise ValueError("labeller_role missing: the report must say who tagged")
    g = {int(k): v for k, v in t["tags"].items()}
    bad = [k for k, v in g.items() if v not in CAUSES or k not in items]
    if bad:
        raise ValueError(f"invalid tags for items {bad[:5]}")
    c = {k: sum(v == k for v in g.values()) for k in CAUSES}; rank = sorted((k for k in c if c[k]), key=lambda k: -c[k]); n = len(g); tie = len(rank) > 1 and c[rank[0]] == c[rank[1]]
    pairs = {}
    for k, v in g.items():
        if v == "A":
            p = f"{items[k]['y']} → {items[k]['top3'][0]}"; pairs[p] = pairs.get(p, 0) + 1
    return {"labeller_role": role, "errors_sampled": len(items), "tagged": n, "untagged": len(items) - n, "complete": n == len(items), "counts": c, "ranked": rank, "tie_for_first": tie,
            "next_investment": INVEST[rank[0]] if rank and n == len(items) and not tie else None, "look_alike_pairs": dict(sorted(pairs.items(), key=lambda t: -t[1])[:15])}


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Error audit __TAG__</title><style>
:root{--bg:#f5f6f4;--ink:#1d2421;--mut:#5a655f;--line:#cfd6d1;--acc:#165534;--card:#fff}@media(prefers-color-scheme:dark){:root{--bg:#141816;--ink:#e6ebe8;--mut:#9aa69f;--line:#333b37;--acc:#7cc79a;--card:#1c211f}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui;display:grid;grid-template-columns:minmax(0,1fr) 380px;min-height:100vh}@media(max-width:820px){body{display:block}}
#p{display:flex;align-items:center;justify-content:center;padding:16px;background:#000}#p img{max-width:100%;max-height:92vh}aside{padding:20px;background:var(--card);border-left:1px solid var(--line)}h1{font-size:17px;margin:0 0 4px}
.m{color:var(--mut);font-size:14px}button,select{font:inherit;min-height:44px;border:1px solid var(--line);background:transparent;color:inherit;border-radius:8px;padding:6px 12px;text-align:left}button.c{display:block;width:100%;margin:6px 0}button.on{border-color:var(--acc);box-shadow:inset 0 0 0 1px var(--acc);font-weight:600}
b{font-weight:600}.row{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}.hint{color:var(--acc)}progress{width:100%}</style><div id=p><img id=im alt="error photo"></div><aside><h1>Error audit __TAG__</h1><div class=m id=n></div><progress id=pr></progress>
<p>Recorded: <b id=y></b><br>Model said: <b id=t></b><br><span class=m id=x></span><br><span class=hint id=h></span></p><div id=b></div><div class=row><button id=prev>← Back</button><button id=next>Next →</button></div>
<div class=row><select id=role aria-label="Who is tagging"><option value="">Who is tagging?</option><option>dermatologist</option><option>doctor</option><option>team + reference atlas</option></select><button id=ex>Export tags</button></div><p class=m>One main cause per photo. Photos stay on this computer.</p></aside><script>
const D=__DATA__,C=__CAUSES__,K="audit___TAG__";let S={tags:{},role:""},i=0;try{S=JSON.parse(localStorage.getItem(K))||S}catch(e){}const $=q=>document.getElementById(q);const save=()=>{try{localStorage.setItem(K,JSON.stringify(S))}catch(e){}};
for(const k in C){const b=document.createElement("button");b.className="c";b.dataset.k=k;b.textContent=k+"  "+C[k];b.onclick=()=>tag(k);$("b").append(b)}
function show(){const r=D[i];$("im").src="img/"+String(r.id).padStart(3,"0")+".jpg";$("n").textContent=(i+1)+" of "+D.length+" · tagged "+Object.keys(S.tags).length;$("pr").max=D.length;$("pr").value=Object.keys(S.tags).length;$("y").textContent=r.y;$("t").textContent=r.top3.join(", ")+" ("+r.p+")";$("x").textContent=r.tone+" · "+r.body+(r.q.length?" · "+r.q.join(", "):"");$("h").textContent=r.hint?"Suggested: "+r.hint+" ("+C[r.hint]+"), check it":"";document.querySelectorAll(".c").forEach(b=>b.classList.toggle("on",S.tags[r.id]===b.dataset.k))}
function tag(k){S.tags[D[i].id]=k;save();if(i<D.length-1)i++;show()}$("prev").onclick=()=>{if(i)i--;show()};$("next").onclick=()=>{if(i<D.length-1)i++;show()};$("role").value=S.role;$("role").onchange=e=>{S.role=e.target.value;save()};
$("ex").onclick=()=>{if(!S.role){alert("Choose who is tagging first.");return}const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({labeller_role:S.role,tags:S.tags})]));a.download="audit_tags.json";a.click()};
onkeydown=e=>{if(e.ctrlKey||e.metaKey||e.target.tagName==="SELECT")return;const k=e.key.toUpperCase();if(C[k])tag(k);else if(e.key==="ArrowLeft")$("prev").click();else if(e.key==="ArrowRight")$("next").click()};show()</script>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="c", required=True); a = sp.add_parser("make"); a.add_argument("csv"); a.add_argument("tag"); a.add_argument("--n", type=int, default=300)
    b = sp.add_parser("report"); b.add_argument("tags"); b.add_argument("tag"); x = ap.parse_args()
    make(x.csv, x.tag, x.n) if x.c == "make" else report(x.tags, x.tag)
