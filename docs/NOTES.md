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
