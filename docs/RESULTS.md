# Measured results

Every number on this page comes from a script in this repository reading a file in `docs/`. Nothing here is a claim that was not run.

## ASL words: per-window classifier

- Signs: 28
- Held-out signers: [4, 11, 13, 36] (no clip from these signers was trained on)
- Test windows: 590
- **Top-1 accuracy on held-out signers: 48%**
- Top-3 accuracy: 79%
- Out-of-vocabulary clips correctly rejected: 67%
- Clips with no hands / not signing correctly called idle: 100%

| sign | test clips | top-1 |
| --- | --- | --- |
| bad | 25 | 0.0% |
| man | 20 | 0.0% |
| woman | 30 | 10.0% |
| before | 35 | 14.3% |
| what | 20 | 25.0% |
| no | 15 | 26.7% |
| hot | 15 | 33.3% |
| school | 15 | 33.3% |
| computer | 40 | 40.0% |
| why | 30 | 43.3% |
| want | 25 | 44.0% |
| drink | 15 | 46.7% |
| candy | 25 | 48.0% |
| good | 20 | 50.0% |
| who | 25 | 56.0% |
| now | 20 | 65.0% |
| cold | 15 | 66.7% |
| family | 15 | 66.7% |
| fine | 15 | 66.7% |
| help | 30 | 66.7% |
| walk | 15 | 66.7% |
| year | 30 | 66.7% |
| yes | 15 | 66.7% |
| mother | 25 | 72.0% |
| deaf | 15 | 100.0% |
| go | 5 | 100.0% |
| water | 10 | 100.0% |
| work | 25 | 100.0% |

Most frequent confusions on held-out signers:

| true | predicted | count |
| --- | --- | --- |
| what | other | 15 |
| before | why | 13 |
| computer | drink | 10 |
| woman | other | 10 |
| woman | fine | 10 |
| year | other | 10 |
| bad | other | 10 |
| man | other | 9 |

## ASL words: end to end through the live decoder

A clip counts as correct only if the first word the decoder commits is the clip's real sign. This is what a second person reading the captions would actually get.

- Held-out clips: 103
- Clips that produced anything on screen (coverage): 70%
  - of which committed words: 50% (52 clips)
  - of which marked guesses: 20 clips
- **Accuracy of committed words: 71%**
- Accuracy of marked guesses: 60%
- Signs that come out right, out of every sign attempted: 48% (committed words alone: 36%)
- Time from the start of a sign to the first word on screen: median 0.0 s, 95th percentile 0.6 s (plus ~1.3 s of context before the first decision is allowed)
- Out-of-vocabulary clips (69) that produced anything: 38%; that produced a wrong *committed* word: 20%


Rendering rule: a word appears as a statement only if the model was at least 70% confident when it was written; anything below that is shown as `(maybe: ...)`, committed word or guess alike. The confidence displayed next to a word is that same recorded value, so the number a reader sees and the number that decided the rendering are one number.

| sign | correct | clips |
| --- | --- | --- |
| bad | 0 | 4 |
| drink | 0 | 2 |
| go | 0 | 1 |
| man | 0 | 3 |
| woman | 0 | 4 |
| before | 1 | 6 |
| want | 1 | 4 |
| family | 1 | 3 |
| good | 1 | 3 |
| hot | 1 | 3 |
| no | 1 | 3 |
| what | 1 | 3 |
| computer | 3 | 8 |
| mother | 2 | 5 |
| candy | 2 | 4 |
| yes | 1 | 2 |
| help | 3 | 5 |
| who | 3 | 5 |
| why | 3 | 5 |
| year | 3 | 5 |
| now | 2 | 3 |
| school | 2 | 3 |
| work | 4 | 5 |
| cold | 3 | 3 |
| deaf | 3 | 3 |
| fine | 3 | 3 |
| walk | 3 | 3 |
| water | 2 | 2 |

## Arabic fingerspelling: 32 letters

- Letters: 32
- Same-corpus random split (optimistic reference): 93% on 12000 samples
- **Trained on `aslad+arsl21l`, tested on `arasl+aasl`: 68% on 14086 samples** — different people, different recording setups

Leave-one-corpus-out: each recording setup takes a turn as the unseen test set.

| held-out corpus | accuracy | samples |
| --- | --- | --- |
| aasl | 84% | 1803 |
| arasl | 66% | 12283 |
| arsl21l | 66% | 3173 |
| aslad | 89% | 42741 |


| letter | accuracy | samples |
| --- | --- | --- |
| ta (ط) | 30% | 459 |
| ain (ع) | 37% | 535 |
| ghain (غ) | 40% | 571 |
| thal (ذ) | 46% | 422 |
| fa (ف) | 46% | 512 |
| gaaf (ق) | 48% | 430 |
| ra (ر) | 56% | 430 |
| taa (ت) | 57% | 448 |
| zay (ز) | 60% | 376 |
| ya (ي) | 61% | 426 |
| dal (د) | 65% | 397 |
| saad (ص) | 70% | 462 |
| toot (ة) | 72% | 449 |
| waw (و) | 72% | 386 |
| nun (ن) | 72% | 482 |
| meem (م) | 72% | 459 |
| laam (ل) | 74% | 484 |
| jeem (ج) | 74% | 377 |
| dha (ظ) | 75% | 461 |
| la (لا) | 76% | 431 |
| haa (ح) | 76% | 400 |
| khaa (خ) | 77% | 436 |
| dhad (ض) | 78% | 458 |
| bb (ب) | 80% | 485 |
| ha (ه) | 80% | 423 |
| thaa (ث) | 82% | 478 |
| yaa (ى) | 83% | 305 |
| aleff (ا) | 84% | 440 |
| al (ال) | 86% | 346 |
| kaaf (ك) | 88% | 470 |
| sheen (ش) | 94% | 415 |
| seen (س) | 94% | 433 |

## Arabic letters: end to end through the live decoder

- 347 landmark samples from `arasl+aasl`, each held for 12 frames
- Coverage: 98%; accuracy of committed letters 88%; overall 87%
- Time to a committed letter: median 0.33 s
- These corpora are inside the shipped model's training data, so this is an in-domain number. Unseen-corpus performance is the leave-one-corpus-out range in docs/arsl_letters_metrics.json.

## Latency, measured on real video

- 20 real clips, 1147 frames, single CPU core
- **Per frame end to end (decode + landmarks + model + decoder): 40.7 ms median, 47.7 ms 95th percentile**
- Landmark extraction alone: 38.7 ms median
- Model inference alone: 0.0 ms median
- JPEG decode: 0.4 ms median

