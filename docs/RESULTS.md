# Measured results

Every number on this page comes from a script in this repository reading a file in `docs/`. Nothing here is a claim that was not run.

## ASL words: per-window classifier

- Signs: 48
- Held-out signers: [11, 12, 13, 36] (no clip from these signers was trained on)
- Test windows: 865
- **Top-1 accuracy on held-out signers: 55%**
- Top-3 accuracy: 81%
- Out-of-vocabulary clips correctly rejected: 29%
- Clips with no hands / not signing correctly called idle: 100%

| sign | test clips | top-1 |
| --- | --- | --- |
| brother | 15 | 0.0% |
| wait | 20 | 0.0% |
| what | 25 | 0.0% |
| woman | 25 | 0.0% |
| hot | 20 | 5.0% |
| yes | 10 | 10.0% |
| before | 40 | 17.5% |
| candy | 20 | 25.0% |
| car | 15 | 33.3% |
| cold | 15 | 33.3% |
| girl | 15 | 33.3% |
| good | 15 | 33.3% |
| bad | 25 | 36.0% |
| finish | 15 | 40.0% |
| no | 15 | 40.0% |
| school | 15 | 40.0% |
| drink | 25 | 48.0% |
| baby | 20 | 50.0% |
| coffee | 10 | 50.0% |
| home | 10 | 50.0% |
| mother | 20 | 50.0% |
| time | 20 | 50.0% |
| want | 20 | 50.0% |
| who | 25 | 56.0% |
| father | 15 | 60.0% |
| more | 25 | 60.0% |
| now | 25 | 60.0% |
| work | 20 | 65.0% |
| computer | 15 | 66.7% |
| sick | 15 | 66.7% |
| year | 25 | 72.0% |
| know | 15 | 73.3% |
| happy | 10 | 80.0% |
| water | 15 | 80.0% |
| help | 30 | 86.7% |
| fine | 20 | 90.0% |
| please | 20 | 90.0% |
| why | 30 | 93.3% |
| boy | 15 | 100.0% |
| buy | 10 | 100.0% |
| day | 10 | 100.0% |
| deaf | 10 | 100.0% |
| family | 15 | 100.0% |
| go | 5 | 100.0% |
| man | 15 | 100.0% |
| sad | 20 | 100.0% |
| think | 15 | 100.0% |
| walk | 15 | 100.0% |

Most frequent confusions on held-out signers:

| true | predicted | count |
| --- | --- | --- |
| woman | man | 15 |
| before | candy | 10 |
| before | know | 10 |
| candy | think | 10 |
| mother | water | 10 |
| now | buy | 10 |
| what | want | 10 |
| woman | fine | 10 |

## ASL words: end to end through the live decoder

A clip counts as correct only if the first word the decoder commits is the clip's real sign. This is what a second person reading the captions would actually get.

- Held-out clips: 154
- Clips that produced anything on screen (coverage): 80%
  - of which committed words: 16% (25 clips)
  - of which marked guesses: 99 clips
- **Accuracy of committed words: 92%**
- Accuracy of marked guesses: 50%
- Signs that come out right, out of every sign attempted: 47% (committed words alone: 15%)
- Time from the start of a sign to the first word on screen: median 0.0 s, 95th percentile 0.16 s (plus ~1.3 s of context before the first decision is allowed)
- Out-of-vocabulary clips (129) that produced anything: 52%; that produced a wrong *committed* word: 2%


Rendering rule: a word appears as a statement only if the model was at least 70% confident when it was written; anything below that is shown as `(maybe: ...)`, committed word or guess alike. The confidence displayed next to a word is that same recorded value, so the number a reader sees and the number that decided the rendering are one number.

| sign | correct | clips |
| --- | --- | --- |
| bad | 0 | 5 |
| brother | 0 | 2 |
| candy | 0 | 3 |
| finish | 0 | 1 |
| hot | 0 | 4 |
| man | 0 | 2 |
| wait | 0 | 4 |
| what | 0 | 5 |
| woman | 0 | 4 |
| year | 0 | 4 |
| yes | 0 | 2 |
| before | 1 | 7 |
| more | 1 | 4 |
| car | 1 | 3 |
| girl | 1 | 3 |
| no | 1 | 3 |
| think | 1 | 3 |
| baby | 2 | 4 |
| boy | 1 | 2 |
| coffee | 1 | 2 |
| drink | 2 | 4 |
| fine | 2 | 4 |
| happy | 1 | 2 |
| home | 1 | 2 |
| mother | 2 | 4 |
| work | 2 | 4 |
| who | 3 | 5 |
| why | 3 | 5 |
| computer | 2 | 3 |
| family | 2 | 3 |
| good | 2 | 3 |
| know | 2 | 3 |
| school | 2 | 3 |
| sick | 2 | 3 |
| time | 2 | 3 |
| want | 2 | 3 |
| now | 3 | 4 |
| help | 4 | 5 |
| buy | 1 | 1 |
| cold | 3 | 3 |
| day | 2 | 2 |
| deaf | 2 | 2 |
| father | 2 | 2 |
| go | 1 | 1 |
| please | 4 | 4 |
| sad | 3 | 3 |
| walk | 3 | 3 |
| water | 3 | 3 |

## Arabic fingerspelling: 32 letters

- Letters: 32 (plus two abstain classes: "not a letter" and "no hands")
- Same-corpus random split (optimistic reference): 93% on 14151 samples
- **Trained on `aslad+arsl21l`, tested on `arasl+aasl`: 68% on 14086 samples** — different people, different recording setups
- Held-out non-letters (2687 frames of ASL hand shapes and empty frames, never trained on): 97% were rejected as "not a letter"
- Synthetic non-letter cases were tried and **rejected**: transitions between letters were refused only 42% of the time and partial hands 16%, while letter accuracy on unseen corpora fell 2-6 points and rejection of real non-letters fell from 97% to 80%. Details in docs/synthetic_negatives_experiment.json.
- Letters wrongly shown as "not a letter": 0%

Leave-one-corpus-out: each recording setup takes a turn as the unseen test set.

| held-out corpus | accuracy | samples |
| --- | --- | --- |
| aasl | 85% | 1803 |
| arasl | 63% | 12283 |
| arsl21l | 63% | 3173 |
| aslad | 88% | 42741 |


| letter | accuracy | samples |
| --- | --- | --- |
| ta (ط) | 29% | 459 |
| ain (ع) | 39% | 535 |
| ghain (غ) | 40% | 571 |
| taa (ت) | 49% | 448 |
| fa (ف) | 49% | 512 |
| thal (ذ) | 52% | 422 |
| gaaf (ق) | 57% | 430 |
| yaa (ى) | 58% | 305 |
| ya (ي) | 58% | 426 |
| zay (ز) | 58% | 376 |
| dal (د) | 59% | 397 |
| ra (ر) | 64% | 430 |
| meem (م) | 70% | 459 |
| nun (ن) | 70% | 482 |
| dha (ظ) | 71% | 461 |
| saad (ص) | 71% | 462 |
| khaa (خ) | 75% | 436 |
| la (لا) | 75% | 431 |
| laam (ل) | 76% | 484 |
| jeem (ج) | 77% | 377 |
| haa (ح) | 77% | 400 |
| waw (و) | 77% | 386 |
| bb (ب) | 78% | 485 |
| ha (ه) | 79% | 423 |
| dhad (ض) | 80% | 458 |
| toot (ة) | 82% | 449 |
| thaa (ث) | 84% | 478 |
| aleff (ا) | 86% | 440 |
| al (ال) | 87% | 346 |
| kaaf (ك) | 89% | 470 |
| sheen (ش) | 93% | 415 |
| seen (س) | 96% | 433 |

## What widening the vocabulary cost the signs it already knew

Two models, same recipe, same held-out signers [11, 12, 13, 36], same 555 held-out windows; the only difference is how many classes share the model.

| model | top-1 on the 28 original signs | top-1 over everything it knows | top-3 |
| --- | --- | --- | --- |
| 28 signs | 56% | 56% | 80% |
| 48 signs | 52% | 55% | 81% |

The 20 added signs are recognised about as well as the original 28, so the cost lands on the old signs: -3.2 points on them.

## A second widening, rejected: signs the decoder never says

48 signs to 60, same recipe, same held-out signers. Per-window top-1 55% to 53%, and on the shared 48 signs it even rose (55% to 56%).

Through the live decoder the 12 new signs were never spoken: 0 of 41 held-out clips correct, 16 produced anything, 2 wrong committed words. The 48 known signs were unchanged. Rejected; the 48-sign checkpoint is what ships.

## Choosing the commit threshold: false claims against silence

A wrong committed word tells the reader something false; a missed sign tells them nothing. These are not the same failure, so the threshold is chosen on both rates rather than on accuracy.

| threshold | missed signs | wrong committed (known signs) | wrong committed (unknown signs) | unknown signs left silent | correct |
| --- | --- | --- | --- | --- | --- |
| 0.60 | 32% | 9% | 19% | 64% | 48% |
| 0.65 | 33% | 8% | 14% | 64% | 48% |
| 0.70 | 33% | 7% | 9% | 64% | 48% |
| 0.75 | 33% | 4% | 6% | 64% | 48% |
| 0.80 | 33% | 2% | 1% | 64% | 47% |

Shipped threshold: **0.75** - the value the decoder in `signlang/engine.py` commits at. The rule in `scripts/commit_tradeoff.py` would pick 0.80; the row above for 0.75 is what the shipped decoder actually does.

## Arabic letters: end to end through the live decoder

- 347 landmark samples from `arasl+aasl`, each held for 12 frames
- Coverage: 96%; accuracy of committed letters 91%; overall 87%
- Time to a committed letter: median 0.33 s
- Clips that are not letters at all (118): 98% produced no output, i.e. the model said nothing rather than a wrong letter
- These corpora are inside the shipped model's training data, so this is an in-domain number. Unseen-corpus performance is the leave-one-corpus-out range in docs/arsl_letters_metrics.json.

## Proof on video: what was signed against what appeared

20 recorded clips from held-out signers, each run frame by frame through the same Recognizer the webcam page uses. `docs/proof.mp4` shows four of them.

- correct: 8, wrong committed: 2, wrong marked guess: 5, silent: 5

| signed | what appeared | verdict | first output |
| --- | --- | --- | --- |
| before | (nothing) | silent |  |
| call | (maybe: who) | wrong-guess | 2.11 s (guess) |
| cold | Cold | correct | 0.67 s (commit) |
| day | (maybe: day) | correct | 1.35 s (guess) |
| deaf | (maybe: deaf) | correct | 0.96 s (guess) |
| dog | (nothing) | silent |  |
| fine | (nothing) | silent |  |
| finish | (maybe: computer) | wrong-guess | 1.33 s (guess) |
| girl | (maybe: girl) | correct | 0.96 s (guess) |
| help | (maybe: help) | correct | 1.09 s (guess) |
| hot | (nothing) | silent |  |
| know | Know | correct | 1.19 s (commit) |
| like | (maybe: happy) | wrong-guess | 0.83 s (guess) |
| man | Father | wrong-committed | 1.47 s (commit) |
| now | (maybe: now) | correct | 0.97 s (guess) |
| play | Cold | wrong-committed | 0.67 s (commit) |
| school | (maybe: help) | wrong-guess | 1.0 s (guess) |
| sick | (nothing) | silent |  |
| time | (maybe: time) | correct | 2.6 s (guess) |
| yes | (maybe: girl) | wrong-guess | 1.7 s (guess) |

## Latency, measured on real video

- 20 real clips, 1147 frames, single CPU core
- **Per frame end to end (decode + landmarks + model + decoder): 40.7 ms median, 47.7 ms 95th percentile**
- Landmark extraction alone: 38.7 ms median
- Model inference alone: 0.0 ms median
- JPEG decode: 0.4 ms median

