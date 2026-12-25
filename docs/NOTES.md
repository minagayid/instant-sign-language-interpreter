# What went wrong here, and what caught it

Every measurement in `docs/RESULTS.md` exists because something lied first. These
are the failures worth remembering, kept in the repo rather than in a chat log.

## The rule that came out of them

**When a number improves, check it against a measurement that could not have
improved for the same reason.** Two numbers produced by the same broken path
agree with each other perfectly. A second measurement with a different shape is
what turns "it looks better" into "it works".

## The Arabic path that answered with one letter

The letter model scored 68% when called directly and 6% through the engine. The
engine was feeding it a `(1, 1, 128)` tensor, so `softmax(1)` ran over an axis of
size one and every prediction was class 0. Nothing crashed; the output looked
plausible and was always the same letter.

Caught by: comparing the engine's answer with the model's own top class, which
is now a test. Checking either number on its own would have found nothing,
because the classifier was fine and the engine was internally consistent.

## The negatives that disappeared

Adding synthetic non-letter negatives behind a flag, the flag ended up gating the
block that also loaded the *real* negatives. The model trained happily without
them. Two things disagreed with the previous run: the held-out rejection figure
came back empty, and live-path silence fell from 98% to 75%.

Caught by: a second, differently-shaped measurement (silence rate through the
whole decoder) disagreeing with the first (classifier rejection rate). One of
them was structurally unable to improve for the reason the other would have.

## The panel that looked more certain than it was

An out-of-vocabulary sign was committed at low confidence and rendered in the
same weight as a correct sign, with the doubt hidden in small print. Then, after
that was fixed, the footer printed the live frame confidence while the renderer
used the confidence recorded when the word was written - two numbers about the
same word, disagreeing on screen.

Caught by: watching the output rather than reading the code. The fix is one
record per word (`signlang/text.py: word_view`), with the displayed number and
the deciding number being the same field, and a test that a 62% commit renders as
doubt no matter what later frames say.

## The synthetic negatives that did not work

Recorded in `docs/synthetic_negatives_experiment.json`: a hand halfway between
two letters is nearly a letter in this feature space, so teaching the model to
refuse it blurred the letters instead. Shipped without them, with the numbers
and the reason left where the next person will find them.

## What moved the misses, and what did not

34% of held-out signs produced nothing. The diagnosis: on silent clips the
model's peak confidence sat at 0.67 against 0.91 on the ones it captioned, and
hand detection was not the cause (only 7 of 35 silent clips had hands visible in
under half their frames). So it was confidence, not vision.

- **Velocity input** (`docs/velocity_experiment.json`): top-3 improved, live
  correct fell 47.6% to 34%. Rejected.
- **Motion-trimmed window** (`signlang/engine.py: _most_active`): training clips
  are cropped to the sign, but a live buffer drifts in and out of it. Feeding the
  busiest 24 of 32 frames cut wrong committed words on unknown signs from 13% to
  6%, kept the correct rate, and dropped the 95th-percentile commit delay from
  0.58 s to 0.14 s. Kept.
- What is left is signer variation with 9-15 clips per sign. That needs more
  signers per sign, which is a corpus problem, not a tuning one.

## Widening the vocabulary: what it cost, and what hid it

The vocabulary went from 28 signs to 48 (`scripts/build_manifest.py` holds the
list). With the same recipe, the wider set scored *higher* per window, not
lower: 55% top-1 against 49% before. That is not a controlled comparison - the
held-out signers differ, because the split is chosen from the signs present -
so the honest reading is "widening did not cost accuracy on this corpus", not
"widening improved accuracy".

What it did cost was the out-of-vocabulary class. With 28 classes the model
rejected 64% of unknown signs per window; with 48 classes it rejects 32%. More
classes means more chances to find one that fits an unknown sign. Through the
live decoder at the unchanged 0.75 threshold that showed up as 15% of unknown
signs producing a wrong committed word, against 9% before. That is the failure
this project cares most about, so it was not shipped as-is.

Averaging three seeds at the same threshold brought it back. With the validation
split fixed as well (see below), the shipped model commits a wrong word on 3 of
129 unknown clips (2.3%), 92% of its committed words are right, 81% of held-out
signs produce something, and 47% come out correct. On the same 129 unknown clips
the model published before this change produced 6 wrong committed words (4.7%)
at 74% coverage, so the change is better on coverage, better on precision and
better on false claims, and slightly worse on the single "how many signs come out
right" number - which is the trade this project keeps choosing on purpose.

The proof clip is thinner than the numbers: `docs/video_proof.json` has 10
recorded clips from held-out signers, and the shipped model shows 2 correct, 0
wrong committed, 3 marked wrong guesses and 5 silent. Ten clips is a small
sample, but it is the same ten the previous commit used (4 correct, 0 wrong
committed, 4 guesses, 2 silent), and it is the honest picture: on that sample
this model is quieter, not louder.

## More out-of-vocabulary data, and why it was rejected

The obvious fix for the unknown-sign rate was more negative examples, so the
`other` set went from 120 clips to 320. It made everything worse except the
number it targeted: coverage fell 81% to 69%, committed accuracy 92% to 87%,
overall 47% to 46%, and wrong commits stayed at 3 of 129. Nearly doubling the
windows labelled `other` and `idle` pulled the model towards abstaining
everywhere. Recorded in `docs/oov_extra_data_experiment.json` and not shipped.

## The validation split that could not fail (fixed)

`--seeds` trained happily and every seed reported validation accuracy between
0.997 and 1.000 by epoch 10. The reason was a leak: the validation slice was
drawn from training *windows*, and each clip contributes five windows (one
clean, four augmented), so a clip in validation usually still had siblings in
training. The number was never measuring generalisation, only memorisation, which
meant the early-stopping choice was arbitrary in every run that used it.

Fixed by splitting validation on `video_id`: every window of a clip lands on one
side. Validation accuracy immediately became a real number - 0.58 to 0.67 across
seeds, moving epoch to epoch - and the checkpoint is now the best epoch on clips
it never saw, not the best epoch at recalling clips it did. The reported numbers
never depended on this (they come from held-out *signers*, disjoint at clip
level), but the shipped model did: with the leak, training stopped around epoch
10 of 40.


`--seeds` trained happily and every seed reported validation accuracy between
0.997 and 1.000 by epoch 10. The reason is a leak: the validation slice is drawn
from training *windows*, and each clip contributes five windows (one clean, four
augmented), so a clip in validation usually still has siblings in training. The
number was never measuring generalisation, only memorisation, which means the
early-stopping choice has been arbitrary in every run that used it.

Not fixed in this commit. The fix is to split validation by `video_id` rather
than by window; the reported numbers are unaffected because they come from the
held-out *signers*, which are disjoint at the clip level. Until it is fixed, the
validation number should be read as "the model fit the training clips", nothing
more.

## Twelve more signs that the model could classify but never said

The vocabulary went to 60 signs with the same recipe and the same held-out
signers. Per window the 12 new signs looked trainable: bed 87%, later 100%,
laugh 100%, dog 60%, change 40%, cry 40%, and per-window top-1 over the shared
48 signs actually rose, 55.3% to 56.4%.

Through the live decoder they were never spoken. On 41 held-out clips of those
12 signs the model got 0 right, produced something on 16, and committed a wrong
word on 2. Meanwhile the 48 signs it already knew were unchanged end to end
(73 of 154 clips correct, coverage 80.5%, committed accuracy 92%) - identical
numbers, because the added classes sit below the commit and guess bars rather
than competing with the old ones.

So window accuracy is not usability. A sign whose window confidence peaks around
0.35 is a sign the decoder will never show, and the decoder's thresholds are
tuned against the confidence distribution of the vocabulary that was shipped, not
the one being added. The 12 signs are recorded in
`docs/vocab_60_experiment.json` and the 48-sign checkpoint stays shipped. The
lesson for the next widening: check end-to-end output for the *new* signs before
counting them, because per-window top-1 will happily call them learned.

Proof on 20 held-out clips, same clips both ways: 48-sign model 8 correct, 2
wrong committed, 5 marked guesses, 5 silent; 60-sign model 8 correct, 1 wrong
committed, 6 guesses, 5 silent. The two are the same model in practice, which is
the point - the extra signs bought nothing a reader can see.

## The page that quoted a previous model

The README said "55% top-1, 78% top-3" while `docs/RESULTS.md`, generated from
`docs/asl_words_metrics.json`, said 55% and 81%. Neither number was invented: 78%
was the top-3 of the checkpoint two commits back, and the README line survived
the swap because nothing compared the two documents. The results page is
regenerated from the measurement file by `scripts/make_results.py`, so it moved
with the model; the README is written by hand, so it did not.

The fix is not just the number. `tests/test_contracts.py` now parses the README's
headline figures, the end-to-end coverage and commit accuracy, the
out-of-vocabulary rate, and the list of signs that score zero, and compares each
one against the JSON that measured it. Reverting the top-3 to 78% makes the test
fail against the measured 81%, which is the only proof that a test about numbers
is worth having. The same file checks the server's response shape, the commit
threshold at its boundary, and that the Arabic model refuses an empty frame
instead of inventing a letter.

## Abstention: what it costs to stop stating wrong words

The commit threshold is the whole difference between a captioner that is useful
and one that cannot be trusted, so it was measured as a policy, not tuned to make
a number look better. Same checkpoint, same 154 held-out clips, same 168 unknown
clips, only the bar moves:

| commit bar | signs stated as fact | of those, right | false statements on unknown signs |
| --- | --- | --- | --- |
| 0.75 | 26% | 90% | 10.1% |
| 0.85 | 16% | 92% | 3.6% |
| 0.90 | 10% | 93% | 0.6% |

Shipped: **0.90**. The share of held-out signs that produce *something* stays at
80.5% across all three rows, because a sign that fails the commit bar is still
shown as `(maybe: ...)` - the bar moves words between "stated" and "guessed", not
between "shown" and "silent". So the cost of abstention is not silence, it is
humility: one word in ten is stated plainly instead of one in four.

## Per-class thresholds, which lost to a single number

Per-sign thresholds are the obvious way to get both coverage and precision: an
easy sign commits early, a hard one late. Two fits were tried.

Fitting on validation clips of *seen* signers is the cheap version, and it is
wrong: those clips are much easier than the ones that matter, so the fitted
thresholds were too permissive. Through the decoder they committed a wrong word
on 8.9% of unknown clips against 2.3% for the global bar they replaced.

The honest version is cross-fitting - hold out different signers, train a model
that has never seen them, read the threshold at which *that* model is right about
*those* signers - and it says something worse about the corpus. With 7-15 clips
per sign, 42 of the 48 signs cannot reach 90% precision at any threshold on
unseen signers, so the policy silences almost everything: it answered 4.5% of
held-out clips and was right 71% of the time, against 10% answered and 93% right
for one global 0.90.

So the per-class machinery is in `scripts/calibrate_thresholds.py` and the fit is
in `docs/class_thresholds.json`, but the shipped decoder uses one number. A
per-sign promise needs more clips per sign than this corpus has, which is the
same wall the vocabulary widening hit.
