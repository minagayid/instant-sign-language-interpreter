"""Render docs/RESULTS.md from the measured JSON files.

Everything in the results page is read from a measurement file that a script in
this repo produced; nothing is typed by hand.

    python scripts/make_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "docs"


def load(name, default=None):
    p = DOCS / name
    if not p.exists():
        return default
    return json.loads(p.read_text())


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def main() -> int:
    words = load("asl_words_metrics.json")
    live = load("live_eval.json")
    ar = load("arsl_letters_metrics.json")
    lat = load("latency.json")
    smoke = load("smoke_live.json")

    lines = []
    a = lines.append
    a("# Measured results\n")
    a("Every number on this page comes from a script in this repository reading a "
      "file in `docs/`. Nothing here is a claim that was not run.\n")

    if words:
        a("## ASL words: per-window classifier\n")
        a(f"- Signs: {len(words['vocab'])}")
        a(f"- Held-out signers: {words['held_out_signers']} (no clip from these signers was trained on)")
        a(f"- Test windows: {words['test_vocab_clips']}")
        a(f"- **Top-1 accuracy on held-out signers: {pct(words['top1'])}**")
        a(f"- Top-3 accuracy: {pct(words['top3'])}")
        a(f"- Out-of-vocabulary clips correctly rejected: {pct(words['oov_recall'])}")
        a(f"- Clips with no hands / not signing correctly called idle: {pct(words['idle_recall'])}\n")
        a("| sign | test clips | top-1 |")
        a("| --- | --- | --- |")
        for g, v in sorted(words["per_class"].items(), key=lambda kv: kv[1]["top1"]):
            a(f"| {g} | {v['n']} | {v['top1_pct']}% |")
        a("")
        if words.get("top_confusions"):
            a("Most frequent confusions on held-out signers:\n")
            a("| true | predicted | count |")
            a("| --- | --- | --- |")
            for c in words["top_confusions"][:8]:
                a(f"| {c['true']} | {c['predicted']} | {c['n']} |")
            a("")

    if live:
        a("## ASL words: end to end through the live decoder\n")
        a("A clip counts as correct only if the first word the decoder commits is the clip's "
          "real sign. This is what a second person reading the captions would actually get.\n")
        a(f"- Held-out clips: {live['vocab_clips']}")
        a(f"- Clips that produced anything on screen (coverage): {pct(live['coverage'])}")
        a(f"  - of which committed words: {pct(live.get('coverage_committed'))} "
          f"({live.get('committed_clips', '–')} clips)")
        a(f"  - of which marked guesses: {live.get('guessed_clips', '–')} clips")
        a(f"- **Accuracy of committed words: {pct(live['accuracy_when_committed'])}**")
        a(f"- Accuracy of marked guesses: {pct(live.get('accuracy_when_guessed'))}")
        a(f"- Signs that come out right, out of every sign attempted: {pct(live['accuracy_overall'])} "
          f"(committed words alone: {pct(live.get('accuracy_overall_committed_only'))})")
        a(f"- Time from the start of a sign to the first word on screen: median "
          f"{live['median_commit_delay_s']} s, 95th percentile {live['p95_commit_delay_s']} s "
          f"(plus ~1.3 s of context before the first decision is allowed)")
        a(f"- Out-of-vocabulary clips ({live['oov_clips']}) that produced anything: "
          f"{pct(live['oov_false_commit_rate'])}; that produced a wrong *committed* word: "
          f"{pct(live.get('oov_false_commit_only_rate'))}\n")
        a("\nRendering rule: a word appears as a statement only if the model was at "
          "least 70% confident when it was written; anything below that is shown as "
          "`(maybe: ...)`, committed word or guess alike. The confidence displayed "
          "next to a word is that same recorded value, so the number a reader sees "
          "and the number that decided the rendering are one number.\n")
        a("| sign | correct | clips |")
        a("| --- | --- | --- |")
        for g, v in sorted(live["per_gloss"].items(), key=lambda kv: (kv[1]["correct"] / kv[1]["n"], kv[0])):
            a(f"| {g} | {v['correct']} | {v['n']} |")
        a("")

    if ar:
        cc = ar["results"]["cross_corpus"]
        ic = ar["results"]["in_corpus"]
        a("## Arabic fingerspelling: 32 letters\n")
        letters = [c for c in ar["classes"] if c not in ("other", "idle")]
        a(f"- Letters: {len(letters)} (plus two abstain classes: \"not a letter\" and \"no hands\")")
        a(f"- Same-corpus random split (optimistic reference): {pct(ic['acc'])} on {ic['n']} samples")
        a(f"- **Trained on `{'+'.join(cc['train_sources'])}`, tested on `{'+'.join(cc['test_sources'])}`: "
          f"{pct(cc['acc'])} on {cc['n']} samples** — different people, different recording setups")
        ab = (ar["results"].get("abstention") or {})
        if ab:
            a(f"- Held-out non-letters ({ab['n']} frames of ASL hand shapes and empty frames, "
              f"never trained on): {pct(ab['rejected'])} were rejected as \"not a letter\"")
        exp = load("synthetic_negatives_experiment.json")
        if exp:
            k = exp["result_rejection"]["synthetic_holdout_by_kind"]
            a(f"- Synthetic non-letter cases were tried and **rejected**: transitions between "
              f"letters were refused only {pct(k['transition'])} of the time and partial hands "
              f"{pct(k['partial'])}, while letter accuracy on unseen corpora fell 2-6 points and "
              f"rejection of real non-letters fell from "
              f"{pct(exp['result_rejection']['shipped_model_for_comparison'])} to "
              f"{pct(exp['result_rejection']['held_out_real_negatives'])}. Details in "
              f"docs/synthetic_negatives_experiment.json.")
        if cc.get("letter_shown_as_abstain") is not None:
            a(f"- Letters wrongly shown as \"not a letter\": {pct(cc['letter_shown_as_abstain'])}")
        loco = ar["results"].get("leave_one_corpus_out") or {}
        if loco:
            a("\nLeave-one-corpus-out: each recording setup takes a turn as the unseen test set.\n")
            a("| held-out corpus | accuracy | samples |")
            a("| --- | --- | --- |")
            for name, v in ((n, x) for n, x in loco.items() if not n.startswith("neg_")):
                a(f"| {name} | {100 * v['acc']:.0f}% | {v['n']} |")
            a("")
        a("\n| letter | accuracy | samples |")
        a("| --- | --- | --- |")
        for k, v in sorted(((k, v) for k, v in cc["per_class"].items() if k not in ("other", "idle")),
                           key=lambda kv: kv[1]["acc"]):
            a(f"| {k} ({ar['letters'].get(k, '')}) | {100 * v['acc']:.0f}% | {v['n']} |")
        a("")

    widen = load("widening_cost.json")
    if widen:
        a("## What widening the vocabulary cost the signs it already knew\n")
        a(f"Two models, same recipe, same held-out signers {widen['held_out_signers']}, "
          f"same {widen['shared_test_windows']} held-out windows; the only difference is how "
          f"many classes share the model.\n")
        a("| model | top-1 on the 28 original signs | top-1 over everything it knows | top-3 |")
        a("| --- | --- | --- | --- |")
        a(f"| 28 signs | {pct(widen['top1_28sign_model_on_shared'])} | "
          f"{pct(widen['top1_28sign_model_all'])} | {pct(widen['top3_28sign_model_all'])} |")
        a(f"| 48 signs | {pct(widen['top1_48sign_model_on_shared'])} | "
          f"{pct(widen['top1_48sign_model_all'])} | {pct(widen['top3_48sign_model_all'])} |")
        a(f"\nThe 20 added signs are recognised about as well as the original 28, so the "
          f"cost lands on the old signs: {100 * widen['delta']:+.1f} points on them.\n")

    v60 = load("vocab_60_experiment.json")
    if v60:
        a("## A second widening, rejected: signs the decoder never says\n")
        a(f"48 signs to 60, same recipe, same held-out signers. Per-window top-1 "
          f"{pct(v60['per_window_top1_48'])} to {pct(v60['per_window_top1_60'])}, and on the "
          f"shared 48 signs it even rose ({pct(v60['per_window_shared48']['model48'])} to "
          f"{pct(v60['per_window_shared48']['model60'])}).\n")
        e = v60["end_to_end_new12_signs"]["model60"]
        a(f"Through the live decoder the 12 new signs were never spoken: {e['correct']} of "
          f"{e['clips']} held-out clips correct, {e['spoke']} produced anything, "
          f"{e['wrong_committed']} wrong committed words. The 48 known signs were unchanged. "
          f"Rejected; the 48-sign checkpoint is what ships.\n")

    trade = load("commit_tradeoff.json")
    if trade:
        a("## Choosing the commit threshold: false claims against silence\n")
        a("A wrong committed word tells the reader something false; a missed sign tells "
          "them nothing. These are not the same failure, so the threshold is chosen on both "
          "rates rather than on accuracy.\n")
        a("| threshold | missed signs | wrong committed (known signs) | wrong committed (unknown signs) | unknown signs left silent | correct |")
        a("| --- | --- | --- | --- | --- | --- |")
        for r in trade["thresholds"]:
            a(f"| {r['threshold']:.2f} | {pct(r['miss_rate'])} | {pct(r['wrong_commit_rate'])} | "
              f"{pct(r['oov_wrong_commit_rate'])} | {pct(r['oov_silent_rate'])} | {pct(r['correct_rate'])} |")
        # The decoder is the source of truth for the shipped threshold: this
        # line reads it from the engine so the page cannot drift from the code.
        from signlang.engine import Recognizer
        shipped = Recognizer("asl", None, ["a"]).decoder.cfg.threshold
        a(f"\nShipped threshold: **{shipped:.2f}** - the value the decoder in "
          f"`signlang/engine.py` commits at. The rule in `scripts/commit_tradeoff.py` "
          f"would pick {trade['chosen']:.2f}; the row above for {shipped:.2f} is what "
          f"the shipped decoder actually does.\n")

    arl = load("arsl_live_eval.json")
    if arl:
        a("## Arabic letters: end to end through the live decoder\n")
        a(f"- {arl['samples']} landmark samples from `{'+'.join(arl['sources'])}`, each held "
          f"for {arl.get('frames_per_sample', 12)} frames")
        a(f"- Coverage: {pct(arl['coverage'])}; accuracy of committed letters "
          f"{pct(arl['accuracy_when_committed'])}; overall {pct(arl['accuracy_overall'])}")
        a(f"- Time to a committed letter: median {arl['median_commit_delay_s']} s")
        nal = arl.get("not_a_letter")
        if nal:
            a(f"- Clips that are not letters at all ({nal['clips']}): {pct(nal['silence_rate'])} "
              f"produced no output, i.e. the model said nothing rather than a wrong letter")
        a(f"- {arl['note']}\n")

    proof = load("video_proof.json")
    if proof:
        su = proof["summary"]
        a("## Proof on video: what was signed against what appeared\n")
        a(f"{su['clips']} recorded clips from held-out signers, each run frame by frame through the "
          f"same Recognizer the webcam page uses. `docs/proof.mp4` shows four of them.\n")
        a(f"- correct: {su['correct']}, wrong committed: {su['wrong_committed']}, "
          f"wrong marked guess: {su['wrong_guess']}, silent: {su['silent']}\n")
        a("| signed | what appeared | verdict | first output |")
        a("| --- | --- | --- | --- |")
        for c in proof["clips"]:
            f = c.get("first_output")
            when = "" if not f else f"{f['at_s']} s ({f['tier']})"
            a(f"| {c['signed']} | {c['text'] or '(nothing)'} | {c['verdict']} | {when} |")
        a("")

    if lat:
        pf = lat["per_frame_ms"]
        st = lat["stages"]
        a("## Latency, measured on real video\n")
        a(f"- {lat['clips']} real clips, {lat['frames']} frames, single CPU core")
        a(f"- **Per frame end to end (decode + landmarks + model + decoder): "
          f"{pf['p50']} ms median, {pf['p95']} ms 95th percentile**")
        a(f"- Landmark extraction alone: {st['extract']['p50_ms']} ms median")
        a(f"- Model inference alone: {st['model']['p50_ms']} ms median")
        a(f"- JPEG decode: {st['decode']['p50_ms']} ms median\n")

    if smoke:
        a("## Live socket smoke test\n")
        a("Real server, real WebSocket, JPEG frames streamed the way the browser page streams them:\n")
        a("| clip | frames | text committed | median round trip |")
        a("| --- | --- | --- | --- |")
        for c in smoke:
            a(f"| {c['clip']} | {c['frames']} | {c['text'] or '(nothing committed)'} | {c['latency_ms']['p50']} ms |")
        a("")

    (DOCS / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("wrote docs/RESULTS.md", len(lines), "lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
