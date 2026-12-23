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

Averaging three seeds at the same threshold brought it back: 7.5% of unknown
signs produce a wrong committed word, committed words are 91% right, and overall
correctness is 49%. The cost of the ensemble is coverage: 74% of signs produce
something, against 81% for the single model, because the averaged probabilities
sit lower and fewer windows clear the bar. The single model was the better
captioner if you count only correct words; the ensemble is the better one if a
false word is worse than a missed one, which is the rule this project chose.
Both numbers are in `docs/RESULTS.md`; `docs/video_proof.json` is the ensemble on
10 recorded clips: 4 correct, 0 wrong committed, 4 marked wrong guesses, 2 silent.

## The validation split that cannot fail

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
