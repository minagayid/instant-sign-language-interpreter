# Instant Sign Language Interpreter

![Camera-off state with language selection and the caption reader](docs/previews/overview.jpg)

*Interface preview with the camera off and no inference server connected. The vocabulary counts update from the local models when available.*

## Try one sign at a time

```mermaid
flowchart LR
    A["Local camera"] --> B["Choose vocabulary"] --> C["48 ASL words"]
    B --> D["32 Arabic letters"]
    style A fill:#16324f,stroke:#16324f,color:#fff
    style C fill:#d1fae5,stroke:#0f766e,color:#134e4a
```

Launch the server below and select a vocabulary before starting the camera. Try one supported word or letter and compare the caption with the intended input. A blank or incorrect caption is possible. The demo does not translate continuous conversation.

Recognizes isolated signs or letters from a webcam and displays local captions. Runs entirely on your own machine, with free and open components.

Two recognisers ship in this repository:

| Language | What it recognises | Vocabulary |
| --- | --- | --- |
| ASL | isolated signs, one at a time | 48 words |
| Arabic sign language | fingerspelling, one letter at a time | 32 letters |

**Read the numbers before the demo.** The ASL classification figures describe the
48-sign checkpoint in `models/asl_words.pt`, with three seeds averaged in
`docs/asl_words_metrics.json`. The separate end-to-end archived evaluation in
`docs/live_eval.json` uses the selected global ASL commit threshold of 0.90
(see `docs/abstention_policy.json`), matching the engine's default. On signers
the model never saw:

- ASL words: 55% top-1, 81% top-3 over 48 signs, measured on 4 held-out signers.
- End to end (what a reader actually gets): 124 of 154 held-out vocabulary clips
  showed a word or guess (80.5%). Fifteen of 154 showed a plain committed word
  (9.7%); 14 of those 15 were right (93.3%). Of 109 marked guesses, 59 were right.
  Across all 154 clips, 73 were correct (47.4%), including marked guesses; the
  other 30 clips showed nothing. The model would rather say "maybe" than commit.
- Out-of-vocabulary signs: 0.6% produce a wrong *committed* word (1 of 168
  unknown clips), and 84 of 168 (50.0%) produce a marked guess, with 83 of 168
  showing nothing. The commit threshold was
  chosen to make a false claim rare rather than to maximise the number of words:
  at 0.75, 10% of unknown signs were stated as fact, at 0.90 it is 0.6%, and the
  price is that the share of signs stated plainly drops from 26% to 10%. Both
  sides of that trade are in `docs/abstention_policy.json` and docs/RESULTS.md.
- Arabic letters: 63-88% over 32 letters across leave-one-corpus-out folds (four
  recording setups, each taking a turn as the unseen test set), and 68% when
  trained on two corpora and tested on the other two. Same-corpus accuracy is
  93%, which is the optimistic number and not the one to trust.
- Arabic can now say "not a letter": two abstain classes were added, trained on
  ASL hand shapes and empty frames. 97% of held-out non-letters are rejected,
  and 98% of clips that are not letters produce no output at all.
- Speed: 22 ms per frame end to end on one CPU core (45 frames a second, of
  which 19 ms is landmark extraction and 3 ms is the three-model ensemble), so a
  webcam stream is never the bottleneck. Delay from the start of a sign to a word
  on screen: ~1.3 s of context plus the commit delay, median 0 s and 95th
  percentile 0.5 s after the sign settles.

Full per-sign tables, confusions and latency: [`docs/RESULTS.md`](docs/RESULTS.md).

Proof on video, not on a promise: `python scripts/prove_on_video.py --clips clips.json`
runs recorded clips through the live path and prints what was signed against what
appeared, with timings; [`docs/proof.mp4`](docs/proof.mp4) is four of those clips
rendered, including one it gets wrong. [`docs/demo.mp4`](docs/demo.mp4) is the
longer walkthrough. Every frame of
that video is the live decoder's own output on clips from held-out signers,
including one out-of-vocabulary sign that produces a wrong committed word and
one that produces nothing.

This is a captioning aid for a conversation between two people who are willing
to work with it. It is not a sign-language translator: it has no grammar, no
non-manual markers, no continuous signing, and no idea what a sentence is. It
must not be used for medical, legal, employment or emergency communication.

## What it does and does not do

It does: take webcam frames, extract hand and body landmarks with MediaPipe,
classify the landmark sequence with a small recurrent model, gate the output
through a stability decoder, and print the words it is confident about.

It does not: translate ASL grammar into English, handle two-handed continuous
signing, keep up with a fluent signer, or recognise anything outside its
vocabulary. Out-of-vocabulary signs can produce silence, a marked guess, or a
wrong committed word. In the archived ASL evaluation at the selected threshold,
1 of 168 unknown clips produced a wrong committed word. Arabic letters have
their own "not a letter" class, but erroneous outputs remain possible.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

# After dependency installation, start the local server using the bundled models.
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000 and press "Start camera"
```

The page shows the signer on the left and the caption on the right. Switch
between ASL words and Arabic letters with the dropdown. The camera feed is
mirrored for your comfort; the frames sent to the model are not mirrored,
because that is how the training videos were recorded.

Check the camera path on a machine that has one:

```bash
python scripts/check_camera.py            # or --lang arsl
```

It opens the webcam, runs the same recogniser the page uses, and prints a
verdict: camera frames arriving, hands detected in at least half the frames, the
loop holding 12 fps or better, and at least one word after you sign three. If
hands are detected but nothing is ever recognised, the model is not matching
that camera, that light or that signer - which is the honest thing to find out
first.

No webcam? Run a clip through the same path:

```bash
curl -X POST "http://127.0.0.1:8000/translate-video?lang=asl" -F "file=@clip.mp4"
```

## How it works

```
webcam ──► JPEG frame ──► MediaPipe hands + pose ──► 156-dim feature vector
                                                        │
                          32-frame window (~2.1 s) ◄────┘
                                    │
                     GRU (ASL words) / MLP (Arabic letters)
                                    │
                    stability decoder: confidence + hold + re-arm
                                    │
                            text for the reader
```

Certainty is enforced in one place (`signlang/text.py`): a word is only rendered
as a statement when the model was at least 70% confident of it at the moment it
was written. Anything below that, committed word or guess, is shown as
"(maybe: ...)" - so nothing on the panel ever looks more certain than it was.
The percentage shown next to a word is that same recorded value, not the live
frame confidence, so the number on screen and the number that decided the
rendering cannot disagree.

One feature extractor serves training and inference, so the model never sees a
distribution at inference that it was not trained on. The decoder commits a word
only when the same class wins for several frames in a row at high confidence,
and it re-arms only after the signer comes back to rest, which stops one sign
from producing three words as the window slides.

The webcam loop, the offline video endpoint and the evaluation script all call
the same `signlang.engine.Recognizer`, so the numbers in `docs/` describe the
code that runs.

## Data

- **ASL words**: WLASL (2,000 glosses, per-clip signer ids) under the
  Computational Use of Data Agreement: free for computational research, not for
  commercial use, and the videos are not redistributed here. 28 glosses with
  enough clips and signers were used; 569 clips were processed, 0 failed.
- **Arabic letters**: a CC BY-SA 4.0 landmark corpus that merges four Arabic
  alphabet datasets, 32 classes, 257k samples, four different recording setups.

Licences, what each permits, and what was rejected and why: [`DATASETS.md`](DATASETS.md).

## Reproduce

```bash
python scripts/download_models.py                 # MediaPipe task files
python scripts/extract_features.py --manifest data/manifest.json \
    --video-dir data/videos --out data/features/asl
python scripts/train_words.py --features data/features/asl
python scripts/eval_live.py --features data/features/asl
python scripts/build_arabic.py --parquet data/ar_landmarks.parquet
python scripts/benchmark.py --clips data/clips
python scripts/smoke_live.py --clips data/clips
python scripts/make_results.py                    # rebuild docs/RESULTS.md
```

`data/` is not committed: the corpora are large and their licences do not allow
redistribution. The trained checkpoints (`models/*.pt`, ~600 KB) are committed so
the app runs without any download.

## Repository layout

```
signlang/features.py    MediaPipe landmarks -> feature vector (one code path)
signlang/model.py       GRU sign classifier
signlang/letters.py     MLP letter classifier
signlang/engine.py      the recogniser: buffer + model + decoder + text
signlang/streaming.py   stability decoder, re-arming, latency meter
signlang/text.py        glosses and letters -> readable text
server/app.py           local FastAPI server, WebSocket + offline endpoint
server/static/          the webcam page
scripts/                extraction, training, evaluation, benchmarks
docs/RESULTS.md         measured numbers, generated from docs/*.json
```

## Notes on what went wrong

Three paths in this repo measured well and were wrong: an engine that answered
with the same letter, a flag that silently dropped the training negatives, and a
panel that showed two confidences for one word. Each is written up in
[`docs/NOTES.md`](docs/NOTES.md) with the measurement that caught it, because the
lesson is more reusable than the fix: when a number improves, check it against a
measurement that could not have improved for the same reason.

## Known limits

Read this before you try it.

- **48 ASL signs and 32 Arabic letters.** ASL has thousands of signs. Anything
  outside those two lists is not understood.
- **One signer, one sign at a time.** Front-facing, hands visible, decent light,
  one person signing. It does not follow continuous signing, has no grammar, and
  has no idea what a sentence is.
- **About a second and a third from sign to screen**, plus up to half a second
  for the word to settle. It is a captioning aid for a patient conversation, not
  a simultaneous interpreter.
- **One word in ten is stated plainly.** In the archived 154-clip ASL vocabulary
  evaluation, 15 clips yielded a committed word (14 correct), 109 yielded a
  marked guess (59 correct), and 30 yielded no output. Per-window accuracy is 55%
  top-1; this is separate from end-to-end accuracy.
- **It still states a wrong word sometimes.** One in 168 unknown signs, and two
  of the twenty clips in `docs/video_proof.json`.
- **Signs that look alike at the hand level** (`what`, `before`, `why`) are
  confused, and `brother`, `wait`, `what`, `woman` scored zero on held-out
  signers.
- **Arabic is fingerspelling only** - one letter at a time. No Arabic word-level
  or continuous corpus was usable, so no such claim is made here.
- **Trained on dictionary-style clips**: single sign, short, centred. A real
  conversation drifts away from that quickly.

Code is MIT licensed. Dataset terms remain those of their upstream sources.
