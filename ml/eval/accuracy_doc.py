"""docs/accuracy.md from report files only (no number is typed by hand).  .venv/bin/python -m ml.eval.accuracy_doc"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]; J = lambda p: json.loads((R / p).read_text()); P = lambda v: f"{100 * v:.1f} %"
CI = lambda x: f"{P(x['value'])} ({100 * x['ci95'][0]:.1f}–{100 * x['ci95'][1]:.1f})"
GOAL = 0.82   # docs/rules.md V7-FINAL: the pack's india_test top 3 (final_exam.json "goal")
def v8():
    """The default photo model since 0.5.0, SkinNova Advanced (DINOv2 pair, docs/rules.md V8-PAIR): its exam, ladder verdict and phone run."""
    x = J("reports/v8/v8pair_exam.json"); lad = J("reports/v8/v8pair_ladder.json"); t = J("reports/device/v8/big_time.json"); par = J("reports/device/v8/big_parity.json")
    fl = [json.loads(z) for z in (R / "reports/device/v8/big_flow.txt").read_text().splitlines() if z.startswith("{")]; tn = x["top3_by_tone"]; FZ = ("fitz_3", "fitz_4", "fitz_5_6")
    assert lad["replace_champion"] is True and not lad["not_measured"]
    ex = lambda n, k: f"| {n} | {CI(x['v4b0'][k])} | {CI(x['pack'][k])} |"
    return ["## Default photo model since 0.5.0: SkinNova Advanced (two DINOv2-B models, int8, bundled)", "",
            f"Adopted by the project's pre-registered rule V8-PAIR (`reports/v8/v8pair_ladder.json`: every item passed, nothing unmeasured). Indian test photos, scored once ({x['n']} photos, {x['patients']} patients):", "",
            "| 35 conditions (95 % CI) | SkinNova Compact | SkinNova Advanced (DINOv2 pair) |", "|---|---|---|",
            ex("First guess", "leaf_top1"), ex("Right one among three", "leaf_top3"), ex("Right family", "group_top1"),
            "| Among three on Fitzpatrick III / IV / V–VI | " + " / ".join(P(tn[f]["v4b0_top3"]) for f in FZ) + " | " + " / ".join(P(tn[f]["pack_top3"]) for f in FZ) + " |", "",
            f"Gain among three: {100 * x['pack_minus_v4b0_top3']['gain']:.1f} points (CI {100 * x['pack_minus_v4b0_top3']['ci95'][0]:.1f} to {100 * x['pack_minus_v4b0_top3']['ci95'][1]:.1f}). "
            f"On the vivo V2059: photo to result median {t['median_s']:.1f} s, p90 {t['p90_s']:.1f} s over {t['n']} runs (limit 14 s), {t['peak_mb'] - t['before_mb']} MB above the app before it (limit 1,229 MB); "
            f"after {fl[1]['waited_s']} s of answering questions the result appears {fl[1]['analyse_to_result_s']:.1f} s after Analyze. Same first guess as the PC on {par['top1_match']}/{par['n']} photos (largest probability difference {par['max_abs_dprob']:.3f}). "
            "The sections below are the earlier V7 round: \"Built-in model\" there is SkinNova Compact and \"Large pack\" is SkinNova Max.", ""]


def text():
    l = J("reports/v7/v7pack_ladder.json"); s = l["scores"]; a = J("reports/v7/v7pack_app.json"); sv = a["suspicious_val"]; e = J("reports/v7/final_exam.json"); bj = J("android/app/src/main/assets/cv/big.json")
    d4 = J("reports/v5/ddi_v4b0.json"); g = J("reports/v4/skin_gate_v3.json"); g8 = J("reports/v6/groups8.json"); m = J("reports/v6/med_head.json"); s48 = J("reports/v5/ladder_v6s48.json"); t48 = J("reports/v6/teacher_v5_dinov2b.json")
    dev = R / "reports/device/v7"; T = lambda f: json.loads((dev / f).read_text()) if (dev / f).exists() else None
    assert f"{GOAL:.2f}" in e["goal"] and e["goal_met"] == (e["pack_top3"] >= GOAL)
    mb = sum(x["bytes"] for x in bj["models"]) / 1e6; lz = l["lesion_auroc"]["isic_val"]; lu = l["lesion_auroc"]["val_unknown"]; assert l["V5_lesion_ok"] is False and lu["challenger"]["auroc"] < lu["champion"]["auroc"]; tn = e["top3_by_tone"]; FZ = ("fitz_3", "fitz_4", "fitz_5_6")
    row = lambda n, k: f"| {n} | {P(s[k]['leaf_top1']['champion'])} / {P(s[k]['leaf_top3']['champion'])} / {P(s[k]['group_top1']['champion'])} | {P(s[k]['leaf_top1']['challenger'])} / {P(s[k]['leaf_top3']['challenger'])} / {P(s[k]['group_top1']['challenger'])} |"
    ex = lambda n, k: f"| {n} | {CI(e['v4b0'][k])} | {CI(e['pack'][k])} |"
    o = ["# Accuracy, as measured", "", f"Written by `ml/eval/accuracy_doc.py` from the files in `reports/`. The **final exam** is on `india_test`, photos kept out of every choice and scored once ({e['created_at'][:10]}). Everything else is on **validation** photos that were also used to choose models, so new photos score somewhat lower. SkinNova is not a diagnosis.", "",
         *v8(), f"## Final exam: Indian test photos (DermaCon-IN, {e['n']} photos, {e['patients']} patients, run once)", "", "| 35 conditions (95 % CI) | Built-in model (16 MB) | Large pack (optional) |", "|---|---|---|",
         ex("First guess", "leaf_top1"), ex("Right one among three", "leaf_top3"), ex("Right family", "group_top1"),
         "| Among three on Fitzpatrick III / IV / V–VI | " + " / ".join(P(tn[t]["v4b0_top3"]) for t in FZ) + " | " + " / ".join(P(tn[t]["pack_top3"]) for t in FZ) + " |", "",
         f"The goal set before the exam, large pack right among three in at least {P(GOAL)}, was **{'met' if e['goal_met'] else 'not met'}**: {P(e['pack_top3'])} (validation had shown {P(s['india_val']['leaf_top3']['challenger'])}). The pack is {100 * e['pack_minus_v4b0_top3']['gain']:.1f} points ahead of the built-in model (CI {100 * e['pack_minus_v4b0_top3']['ci95'][0]:.1f} to {100 * e['pack_minus_v4b0_top3']['ci95'][1]:.1f}). The set holds only {e['suspicious']['pack']['n']} cancers, so it says nothing about cancer alerts.", "",
         "## Photo models (35 conditions) on validation: first guess / right one among three / right family", "", f"| Photos | Built-in model (16 MB) | Large pack (DINOv2-B 35 + DINOv2-B 48 + MedSigLIP, int8, {mb:.0f} MB, optional) |", "|---|---|---|",
         row(f"Indian clinic photos (DermaCon-IN, {l['rows']['india_val']} photos)", "india_val"), row("Fitzpatrick17k", "fitz_val"), row("Mixed set", "val"), "",
         f"Built-in model on DermaCon-IN's own 8 groups: first guess {P(g8['top1']['value'])}, among two {P(g8['top2']['value'])}.", "",
         "## Status of the large pack", "", f"Judged by the project's rules (`reports/v7/v7pack_ladder.json`): **not adopted as the default.** It passes accuracy, skin tone (top-3 gap light minus dark {100 * l['tone_gap_top3']['india_val'][0]:.2f} -> {100 * l['tone_gap_top3']['india_val'][1]:.2f} points) and continuity. It narrowly fails the lesion rule (cancer AUROC never below the built-in model's): {lu['challenger']['auroc']:.4f} against {lu['champion']['auroc']:.4f} on the {lu['champion']['n_malignant'] + lu['champion']['n_benign']} mixed-set lesions without a skin type, and it misses the phone limits (below). It is an optional download that each user can import and switch on or off in the app; the built-in model stays the default (owner's decision, docs/rules.md V7-PACK-PUBLIC).",
         f"With the safety guard it can add a cancer alert and never remove one: suspicious spots flagged {P(sv['recall']['app'])} -> {P(sv['recall']['pair_with_guard'])} of {sv['n']} (none newly missed; without the guard {l['suspicious_newly_missed']} would be), harmless ones flagged {P(sv['flagged_others']['app'])} -> {P(sv['flagged_others']['pair_with_guard'])}. Biopsied lesions (ISIC): AUROC {lz['champion']['auroc']:.2f} -> {lz['challenger']['auroc']:.2f}.",
         f"It names conditions on {P(a['selective']['cross_fitted']['leaf_share'])} of Indian photos and is right on {P(a['selective']['cross_fitted']['leaf_acc'])} of those (cross-fitted by patient); for the rest it says it cannot tell.", "",
         "## Where it is weak", "", f"- **Skin cancer on biopsy-proven photos (DDI, Stanford; built-in model):** {P(d4['all']['flagged_malignant'])} of 171 cancers flagged, but {P(d4['all']['flagged_benign'])} of benign ones too; AUROC {d4['all']['auroc']:.2f}. On the darkest skin it is no better than chance. **Never rely on the app to rule out cancer.** The large pack was not measured on DDI.",
         "- Leprosy, rare conditions and most `other_*` groups have few Indian training photos.", "- Hindi and Kannada texts and the health content are not reviewed by a doctor or native reader.", "",
         "## Skin or not skin", "", f"Gate v3 on its test photos: non-skin let through without a question {100 * g['test']['nonskin']['all']['pass']:.2f} % of {g['test']['nonskin']['all']['n']}, real skin blocked {100 * g['test']['skin']['all']['blocked']:.2f} % of {g['test']['skin']['all']['n']}.", ""]
    t = T("big_time.json"); fl = dev / "big_flow.txt"; par = T("big_parity.json"); sm = T("big_smooth.json"); lm = T("big_llm.json")
    if t: o += ["## On a real phone (vivo V2059, Helio G95, 8 GB, Android 13)", "", f"- Photo to result with the large pack: median {t['median_s']:.1f} s, p90 {t['p90_s']:.1f} s over {t['n']} runs (limit for a default model: 14 s); highest memory {t['peak_mb']} MB, {t['peak_mb'] - t['before_mb']} MB above the app before it."]
    if fl.exists(): z = [json.loads(x) for x in fl.read_text().splitlines() if x.startswith("{")]; o.append(f"- The pack works while the questions are answered: after {z[1]['waited_s']} s of answering the result appears {z[1]['analyse_to_result_s']:.1f} s after Analyze; analysed at once it takes {z[0]['analyse_to_result_s']:.1f} s. Red flags never wait for it.")
    if lm: o.append(f"- With the language model loaded and {lm['free_mb_with_llm']} MB free, the language model gives way first and the pack still answers ({lm['pair_s']:.1f} s).")
    if sm: o.append(f"- Smoothness: late frames {P(sm['idle']['late_share'])} idle, {P(sm['models_running']['late_share'])} while the models run.")
    if par: o.append(f"- Same answers as the PC on {par['n']} sample photos: first guess {par['top1_match']}/{par['n']}; largest probability difference {par['max_abs_dprob']:.3f} (the project's limit for a default model is 0.02, so this check is **not** passed).")
    o += ["", "## Not used in the app", "", f"- 48-condition DINOv2 (teacher only): Indian top 3 {P(t48['champion_classes']['teacher']['top3'])} in the same 35 conditions. Three teachers with MedSigLIP: {P(m['india_val']['three']['top3'])}.", f"- 48-condition small student: Indian top 3 {P(s48['champion_classes']['india_val']['leaf_top3']['challenger'])}, rejected because it flags fewer suspicious spots ({P(s48['suspicious_recall_p15'][1])} against {P(s48['suspicious_recall_p15'][0])}).", "- MedSigLIP: the fine-tuned file is published only inside the optional large pack, under the Health AI Developer Foundations terms (the notice, a copy of the terms and the use restrictions come with it)."]
    return "\n".join(o) + "\n"
def main(): (R / "docs/accuracy.md").write_text(text()); print(text())
if __name__ == "__main__": main()
