# Data: what is usable, and what each licence permits

Sign-language corpora are the hard part of this project, not the model. This
page records what was checked, what was used, and what was rejected.

## Used

### WLASL — American Sign Language, word level

- **What**: 2,000 glosses, ~12k clips from dictionary sites and YouTube, each
  clip tagged with a signer id and sign boundaries.
- **Licence**: Computational Use of Data Agreement (C-UDA). Free for
  computational research; **no commercial use**; the videos may not be
  redistributed. Code that consumes it can be any licence; the media cannot.
- **Access**: the official repository publishes metadata only, and YouTube
  download from a datacenter IP is blocked ("sign in to confirm you're not a
  bot"). The raw clips are mirrored on Hugging Face
  (`aipieces/WLASL`, 14 shards, 6.3 GB); that mirror is what was used, locally,
  under the same C-UDA terms. **No videos are committed to this repository.**
- **Used for**: 28 glosses with the most clips and the widest spread of signers.
  569 clips extracted, 0 decode failures, 4 signers held out entirely.

### Arabic Sign Language landmark corpus — alphabet, merged

- **What**: `eng7mi/arabic-sign-language-landmarks-dataset`, 257k samples of
  MediaPipe hand landmarks over 32 Arabic alphabet signs, merged from four
  public Arabic alphabet datasets (`aslad`, `arasl`, `arsl21l`, `aasl`).
- **Licence**: CC BY-SA 4.0 as published by the uploader. The four upstream
  datasets have their own terms; this project uses the derived landmarks only
  and shares them under the same CC BY-SA 4.0 terms.
- **Used for**: the Arabic fingerspelling model. Four different recording setups
  make a real generalisation test possible: train on some corpora, test on the
  others.
- **Caveat**: the corpus carries no signer id, so "signer-disjoint" is measured
  as corpus-disjoint, which is the same idea at a coarser grain: different
  people, different cameras, different rooms.

### MediaPipe models

- `hand_landmarker.task` and `pose_landmarker_lite.task` from Google's public
  MediaPipe model storage, Apache 2.0.

## Rejected, and why

| Corpus | Licence / access | Why it is not used |
| --- | --- | --- |
| KArSL (Arabic, 502 words, 3 signers) | research licence, request form | no public download; a word-level Arabic claim needs this or similar, so the Arabic side is fingerspelling only |
| PopSign images (ASL, CC BY 4.0) | usable | frame images only, no signer ids; kept as a fallback, not needed once WLASL clips were reachable |
| ASL Citizen (ASL, word level) | research licence, redistribution restricted | would be the better word-level corpus, but access is not open |
| MS-ASL | YouTube-sourced, research licence | same download wall as WLASL, no advantage |
| Sign Language MNIST (28×28 stills) | public | too low-resolution to train anything that works on a webcam |
| asl-now fingerspelling landmarks (MIT) | usable | single-frame samples from unknown participants; no held-out signer possible |

## What this means for the claims in the README

- ASL numbers are on signs the model never trained on and signers it never saw.
- Arabic numbers are on recording corpora it never trained on.
- Neither number is a claim about fluent, continuous signing, which none of
  these corpora contain.
