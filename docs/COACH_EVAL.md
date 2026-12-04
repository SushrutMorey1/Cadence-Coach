# Communication Coach: measuring delivery instead of guessing it

Record of the work from 19 to 29 November 2026: what was decided, why, what was measured, and what is
still open. Numbers are measured unless marked *inferred*. Built by the owner with Claude Code.

---

## At a glance

| Question | Answer (measured) |
|---|---|
| Which speech-to-text catches fillers? | **CrisperWhisper 2.0** (Nyra API): 50 of 52 human-labelled um/uh on real meeting speech (recall 0.96, F1 0.88). Whisper large-v3: 32 of 52 (recall 0.62, F1 0.71). |
| Cut-off words ("th- Thursday")? | CrisperWhisper finds some (F1 0.50). Whisper cannot produce them at all. |
| Repeats ("I I", "I hate I hate")? | CrisperWhisper F1 0.63, Whisper 0.56. |
| Long pauses (≥ 0.7 s, reference built from the audio's silences) | CrisperWhisper finds 95% (F1 0.81); Whisper 24% (F1 0.38). |
| Speed, 3-minute recording | Whisper 3.5–4.2 s. CrisperWhisper 15–22 s as WAV, **~12 s as FLAC** (whole file; splitting into parallel pieces gave no worthwhile gain). |
| Word-level emphasis on read speech | WavLM features + logistic regression F1 **0.88**; acoustic-only models 0.77; hand rule 0.67; the app's old rule 0.41. |
| Word-level emphasis on real conversation | **Not reliable yet.** Best precision 0.34 on random words against a 0.22 base rate; 0.42 on the words a second listening pass agreed on. Not shipped. |
| How consistent are human stress labels on conversation? | Moderate: the same listener agreed with themselves on 78% of "stressed or not" calls (Cohen's kappa 0.48). |
| Total spent | About $1.0 on Nyra: 6 own clips $0.037, 12 min of meetings ~$0.18, 218 short sentences ~$0.26, meetings split into pieces $0.18, three latency runs ~$0.40. Whisper runs were free (Groq). Check against the Nyra dashboard. |

---

## 1. The problem

The Coach scored delivery (pace, pauses, modulation, emphasis) from text plus a few numbers from
Whisper. Whisper is trained on cleaned-up transcripts, so it drops most "um" and "uh", and it gives
only segment timings. The coach model was therefore guessing at the very things it was meant to coach.

**Goal:** capture what the speaker actually did (every word, filler, repeat, cut-off, pause, change of
loudness and pitch), place it on the audio timeline, and give the coach that timeline as evidence.

## 2. Choosing the speech-to-text

Requirements: keep fillers verbatim, give word-level timestamps, low latency, low cost.

| Model | Fillers | Word timestamps | Notes |
|---|---|---|---|
| Whisper large-v3 (Groq), current | mostly dropped | yes (not requested before) | free tier |
| Whisper large-v3-turbo (Groq) | same problem | yes | faster, not better at fillers |
| Reson8 Rumble-2-Flash | option on open weights | **no** (hosted API returns plain text) | cannot build a timeline |
| Reson8 Rumble-2 | "verbatim" mode, not guaranteed | yes | no published filler figures |
| **CrisperWhisper 2.0** (Nyra) | best published (disfluency F1 87.8, Nyra's own benchmark) | yes, ~30 ms error | weights non-commercial; **hosted API $0.90 per audio hour** |
| ElevenLabs Scribe v2 | good (79.2 on the same benchmark) | yes | paid |
| AssemblyAI, Deepgram | weaker on that benchmark | yes | paid |
| Azure pronunciation assessment | dropped | yes | gives prosody scores; a complement, not a replacement |

**Decision:** CrisperWhisper through Nyra's API. The project is a portfolio piece (non-commercial), the
owner's laptop has no GPU (Ryzen 3 3200U, 6 GB), and Google Colab suits batch jobs but cannot serve a
live app. Cost is about $0.015 per minute of audio, and evaluations cache each transcription, so a
recording is paid for once however many times it is re-scored.

*Caveat:* the benchmark that ranks CrisperWhisper first is published by its makers. Section 5 checks
the claim on independent data.

## 3. What was built

Committed in `69f315c`; further evaluation tooling on top of it.

- `app/services/stt_nyra.py`: Nyra client. Retries once on transient errors with the same
  idempotency key (never billed twice); stops at once when the wallet is empty.
- `app/services/speech_tokens.py`: one word format for every provider; each item typed as word,
  filler, repetition, cut-off, false start, correction or sound.
- `app/services/prosody.py`: loudness, pitch and pitch movement per word (Praat via parselmouth),
  relative to the speaker's own level.
- `app/services/speech_timeline.py`: everything on one timeline, plus a compact annotated text for
  the coach, e.g. `[0:04.2] So [FILLER um] we grew revenue [PAUSE 1.4s] by forty percent.`
- `STT_PROVIDER` switch: **the app still defaults to Whisper.** `STT_PROVIDER=nyra` turns the new path on.

Added 2–3 Dec, for putting the timeline into the Coach (not yet the default):
- **Validated signals only:** the text the coach receives carries fillers, repeats, cut-offs, false starts,
  corrections, pauses and pace. Emphasis, "quiet word" marks and the voice summary are left out, because
  none of them is validated on conversation (section 7).
- **Coach prompt v2** (`COACH_PROMPT=v2`, default v1): identical to v1 except the paragraph about the measured
  data. It receives the timeline, is told loudness, pitch and emphasis were NOT measured, and must cite only
  numbers that appear in the data.
- **Upload:** the whole recording in one request; WAV re-encoded as lossless FLAC (6.2). Splitting into
  parallel pieces at quiet moments is implemented (`NYRA_PIECE_SEC`) but off by default.
- **Blind A/B harness** (`evals/coach_ab.py`): today's Coach (Whisper + v1) against the new one (CrisperWhisper
  timeline + v2), generated fresh in the same run, on the owner's 6 recordings and the 4 AMI clips, reported
  separately and combined. It has an automatic fact check (are the numbers the coach cites present in the data
  it was given, and how far is that data from the human/audio reference) and writes blind files for a Fable
  judge agent (`.claude/agents/coach-judge.md`) and for the owner.

## 4. A first trial on the owner's recordings, and why it stopped there

Six scripted and natural clips (cost $0.037). Planted fillers: 5 of 5; repeats 2 of 2; deliberate
pauses 3 of 3; no fillers invented on the clean read. It also found real bugs: Nyra labels "eleven" →
"11" as a self-correction (fixed), and the emphasis, pace and pitch-range flags were miscalibrated.

**Decision:** validate on public, human-labelled data first, and return to the owner's own recordings once
the basics hold. Scripted self-recordings are weak ground truth.

## 5. Independent data

No free dataset labels everything the Coach measures on the same audio. Switchboard NXT comes closest,
but its audio costs $3,000. So each missing label was taken from where it exists:

| Dataset | Used for | Licence | Notes |
|---|---|---|---|
| **AMI Meeting Corpus** (Edinburgh) | fillers, repeats, cut-offs, word timings | CC BY 4.0 | 4 speakers × 3 min from the standard **test** meetings (ES2004a, IS1009a, TS3003a, EN2002a), headset microphones; downloaded by byte range (~6 MB each) |
| **StressTest** (Hebrew University, 2025) | emphasis | CC BY-NC 4.0 | 218 read sentences with the stressed words marked; split in half **by sentence** (112 train / 106 test) |

Checks and caveats:
- The excerpts line up with the labels: speech is 8–18× louder than the labelled gaps, and about 1×
  when the labels are shifted by 2 s.
- CrisperWhisper's authors have reported results on AMI, so its training meetings may be in their
  data; only test meetings are used.
- AMI's word times come from automatic alignment, not hand marking. This later turned out to matter (pauses).
- The reference covers one speaker per headset; other people's voices can leak in (crosstalk).

**Scoring is matched by position, not counted:** a detected filler counts only if it sits where a
labelled one is, each label used once. Count comparisons let a missed filler and an invented one cancel out.

## 6. Whisper against CrisperWhisper on AMI

Same 12 minutes, same human labels. Precision / recall / F1.

| | Labelled | Whisper large-v3 | CrisperWhisper 2.0 |
|---|---|---|---|
| Fillers | 52 | 0.84 / 0.62 / **0.71** | 0.82 / **0.96** / **0.88** |
| Repeats (incl. phrase repeats) | 42 | 0.82 / 0.43 / 0.56 | 0.54 / 0.76 / 0.63 |
| Cut-off words | 16 | – / **0.00** / – | 0.75 / 0.38 / 0.50 |
| Long pauses (≥ 0.7 s) | 49 | 0.57 / 0.35 / 0.43 | 0.33 / **0.98** / 0.49* |

- **Fillers:** CrisperWhisper wins on every speaker (13 vs 11, 12 vs 8, 8 vs 6, 17 vs 7). Approximate
  95% ranges for recall are 0.87–0.99 against 0.48–0.74, so the gap is not luck.
- **Repeats:** many of CrisperWhisper's "extra" repeats are restarts that are not word-for-word
  ("if it's really, if it's"), partly a matter of definition.
- \***Pauses:** the reference is the problem. At CrisperWhisper's "extra" pauses the audio is
  genuinely quiet (36 of 39 in one clip, about 10% of speech level), while AMI's aligner stretches words
  across them. Neither model can be scored on pauses until the reference is rebuilt from the audio.
- **Pace:** Whisper's word rate matched within 1–9 wpm on three speakers. On the fourth it read 187 wpm
  against 136, because it also transcribed another person audible on that headset.
- **Speed:** a 3-minute clip took 3.5–4.2 s on Whisper and 14.8–22.0 s on CrisperWhisper. One run each;
  indicative, not a benchmark.

### 6.1 Pauses, re-scored against the audio's real silences (2 Dec)

AMI's word gaps miss pauses, so the pause reference was rebuilt from the audio: a pause is at least
0.7 s during which the level stays a fixed margin below the speaker's own speech level (short blips
under 50 ms ignored), within their speaking span. The margin was fixed **before scoring any model**: the
strictest that still recovers ≥ 95% of AMI's own labelled pauses (AMI's gaps are trustworthy where they
exist; its errors are missing pauses). That gave **12 dB**, which recovered 98% of AMI's 49 pauses and
found **111** silences in total.

| | Precision | Recall | F1 |
|---|---|---|---|
| Whisper large-v3 | 0.90 | **0.24** | 0.38 |
| **CrisperWhisper 2.0** | 0.71 | **0.95** | **0.81** |

- Whisper finds a quarter of the real pauses: its word timings run words into the silence after them.
- CrisperWhisper finds 95%. Its 42 "extra" pauses have a median level 20 dB below speech (quieter than
  the reference's own cut), so most are quiet gaps that a breath or short sound split in the reference.
  10 of them fall where the speaker is silent and another person on the headset is talking: real pauses
  a loudness-based reference cannot see. Its precision of 0.71 is therefore a lower bound.
- The reference was not tuned after seeing these scores.

Two reference bugs were found and fixed on the way: repeats now include phrases ("I hate I hate"), and
the earlier copy of a repeat is the one marked, as AMI and Nyra do.

**Claim that holds:** *On independent, human-labelled meeting speech, CrisperWhisper caught 96% of
fillers against Whisper's 62%, and was the only one to detect cut-off words.* The sample is small
(12 minutes, 4 speakers, 52 fillers). On speed see 6.2: about 3× slower than Whisper once sent as FLAC.

### 6.2 Speed: split into parallel pieces, or send the whole file? (2–3 Dec)

Sent whole as WAV, a 3-minute clip took 15–22 s on CrisperWhisper against ~4 s on Whisper. The idea:
cut the recording at quiet moments into pieces, send them at the same time, and stitch the timelines.

**Step 1: 45 s pieces as WAV, 4 AMI clips, one run each.** No gain: 16.5–24.2 s split against
14.8–22.0 s whole. Accuracy was unchanged (fillers F1 0.88 → 0.87, pauses 0.81 → 0.82, repeats 0.63 → 0.63;
cut-offs 6 → 4 of 16, a tiny sample).

**Step 2: is the cost in Nyra or in the upload?** With the free test key (a dummy transcript, no real
transcription), a 45 s piece:

| Format | Upload | Sent alone | 4 sent at once (total) |
|---|---|---|---|
| WAV | 1.44 MB | 6.7–12.9 s | 7.1 s |
| FLAC (lossless) | 0.31 MB | 4.7 s | 6.0 s |
| Opus (lossy) | 0.32 MB | 4.2–4.5 s | 5.0 s |

Parallel requests are not queued: four at once take about as long as one, as Nyra's documentation
implies (a rate limit of 600 requests a minute, no published concurrency limit). Every request has a floor
of ~4–5 s before any transcription (round trip from India plus fixed overhead). WAV's size adds to it.
The splitter was changed to send FLAC; Opus was not used because it is lossy.

**Step 3: one 3-minute clip (ES2004a_B), three ways, three runs with a rotating order, FLAC throughout:**

| Setting | Wait (3 runs) | Mean | Fillers (12 labelled) | Pauses (26 in the audio) |
|---|---|---|---|---|
| **Whole file** | 13.3 / 12.2 / 11.8 s | **12.4 s** | 12 every run | 25 every run |
| 45 s pieces (4) | 17.5 / 15.6 / 14.3 s | 15.8 s | 12 | 26 |
| 15 s pieces (11) | 11.8* / 11.4 / 10.0 s | ~10.7 s | **11 in every run** | 26 |

\*The first 15 s run sent at most 6 pieces at a time (two rounds); the cap was then raised to 16.

- **The biggest gain was FLAC, not splitting:** the same clip took 19.5 s whole as WAV (26 Nov) and
  ~12 s whole as FLAC.
- 15 s pieces saved ~2 s but lost one filler in every run, most likely cut at a piece boundary.
  45 s pieces were slower, because the wait is set by the slowest piece.
- Each 15 s piece took 3.5–8.5 s at Nyra, close to the ~4–5 s floor. The parallel runs add ~3 s on the
  laptop beyond the slowest piece; local decoding, cutting and FLAC encoding take ~1 s of that, the rest
  is likely connection set-up for 11 requests on 2 CPU cores *(inferred)*.

**Decision (3 Dec):** send the whole recording as one request by default; uncompressed WAV is re-encoded
as FLAC, compressed formats (the browser's webm/opus) go as they are (`NYRA_PIECE_SEC=0`; splitting stays
available). Finer splitting cannot reach a drastic drop because of the per-request floor. The route to one
is to transcribe while the user is still speaking, so only the last short piece is left after they stop
*(to be built and measured, with the same boundary check)*.

### 6.3 Blind A/B: today's Coach against the timeline-reading Coach (3–4 Dec)

A = today's Coach (Whisper + prompt v1). B = the new one (CrisperWhisper timeline, validated signals only, prompt
v2). Both generated fresh in the same run on 10 recordings: the owner's 6 practice clips and the 4 AMI excerpts.
Coach model: Qwen 27B on Groq.

**Automatic fact check** (`evals/coach_ab.py facts`):

| | Cited numbers found in the data given | Input error vs reference, mean (um/uh fillers / long pauses / wpm) |
|---|---|---|
| Own clips, A / B | 20/30 (67%) / 51/59 (86%) | 1.2 / 3.0 / – against **0.0 / 0.0** / – |
| AMI, A / B | 29/33 (88%) / 50/51 (98%) | 3.5 / 24.2 / 16.1 against 2.8 / 9.0 / 8.8 |
| Combined, A / B | 49/63 (78%) / **101/110 (92%)** | 2.4 / 20.0 / 16.1 against **1.4 / 7.2 / 8.8** |

Neither side stated a loudness or pitch measurement. Most "not in the data" numbers are targets ("aim for
140 wpm"), which the check cannot tell apart from claims.

**Blind judge** (the `coach-judge` instructions, run on Claude Opus 5.5 because Fable 5.2 needed usage credits;
each recording judged twice with sides swapped):

| Set | New (B) | Today (A) | Same |
|---|---|---|---|
| Own clips | 3 | 2 | 1 |
| AMI | 4 | 0 | 0 |
| **Combined** | **7** | **2** | **1** |

The judge gave the same answer both ways round on 10 of 10 recordings. B won on accuracy (it reported the 5
planted fillers where A reported one "so"; A claimed 190 wpm where 136 was measured; A's answer on one clip
degenerated into a loop). A's two wins came from B reporting a repeat where the owner's truth file says none;
CrisperWhisper heard a repeat in one of those clips earlier, so the truth file may be what is wrong (to be
checked by listening). B misread "fifty million" as "15 million" once.

**Not done yet:** the owner's own blind verdicts (10 items prepared). Per the owner's rule the defaults
(`STT_PROVIDER`, `COACH_PROMPT`) do not change until both judgements are in.

## 7. Emphasis

Emphasis matters at word level: stressing a different word changes what the speaker means. The aim,
set by the owner, is to detect where stress **was**, not where it should be. Every detector therefore
sees only acoustic measurements, never the word itself.

### 7.1 What marks a stressed word (StressTest, train half)

Mean robust z-score against the speaker's other words:

| Cue | Whisper timings: stressed / unstressed | CrisperWhisper timings: stressed / unstressed |
|---|---|---|
| Louder | +1.10 / −0.75 | +0.98 / −0.28 |
| Longer | +1.22 / −0.02 | **+1.90 / −0.24** |
| Higher pitch | +0.96 / +0.13 | +0.76 / +0.11 |

Lengthening is the strongest cue and pitch level adds little. Tighter word timings sharpen the length cue.

### 7.2 Rules on read speech (StressTest test half, never used for choosing)

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| App's rule before this work | 0.57 | 0.32 | 0.41 |
| Learned weighted rule, Whisper timings | 0.49 | 0.68 | 0.57 |
| Learned weighted rule, CrisperWhisper timings | 0.67 | 0.66 | 0.67 |
| "Longer AND louder", strictest within 0.03 of the best train F1 | 0.74 | 0.61 | 0.67 |

### 7.3 Blind listening checks on AMI conversation

Read speech has almost no thinking aloud, so the owner listened to AMI words blind (the detector's
choice hidden, unmarked words mixed in) and judged each: stressed / stretched while thinking / neither.

- **Batch 1** (detector's words): 9 of 20 flagged words sounded stressed (0.45); 6 of the 20 were
  stretched while thinking. None of the 9 unmarked words sounded stressed.
  By ear, stressed words were louder **and** longer (+4.6 dB, 2.6×); stretched words were longer but
  not louder (+0.8 dB, 3.1×); ordinary words could be loud but were short (+3.1 dB, 1.2×).
- **Split** into *stressed* (longer and louder) and *stretched* (longer, not louder).
- **Batch 2:** stressed precision 6/12 (0.50), stretched 5/10 (0.50).
- The owner noticed that flags often landed **next to** the stressed word. Investigation: AMI's word
  windows run about 40% long and 16% spill into the next word, but this did not separate right flags
  from wrong ones. The detector finds the right moment, not always the exact word.

### 7.4 Learned models

Features per word (acoustic only): loudness, length, pitch level, pitch range and rise inside the word,
contrast with the neighbouring words, pauses either side.

On read speech (StressTest test half): hand rule F1 0.67, logistic regression 0.75, gradient-boosted
trees 0.75, small neural net (MLP) **0.77**.

### 7.5 The decisive test: random conversational words

The owner labelled **192 words drawn at random** (no detector involved), 48 per speaker: 22% heard as
stressed, 21% as stretched. Models were trained on StressTest plus three speakers and tested on the
fourth, rotating, so every score is on a voice the model never heard.

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Chance (flag 22% at random) | 0.22 | 0.22 | 0.22 |
| Flag every word | 0.22 | 1.00 | 0.36 |
| Hand rule (longer and louder) | 0.32 | 0.24 | 0.27 |
| Logistic regression, read speech only | 0.29 | 0.33 | 0.31 |
| Gradient-boosted trees, read speech only | 0.33 | 0.43 | 0.37 |
| Neural net, read speech only | 0.35 | 0.50 | 0.41 |
| Logistic regression, read + conversation | 0.34 | 0.76 | 0.47 |
| Gradient-boosted trees, read + conversation | 0.28 | 0.69 | 0.40 |
| Neural net, read + conversation | 0.33 | 0.55 | 0.41 |

- No detector exceeds about **0.35 precision**: one flag in three is right, against one in five by chance.
- The best F1 comes mostly from flagging about half of all words.
- The 0.45–0.50 from batches 1–2 was flattered by how those words were chosen.
- Results vary widely by speaker (F1 0.26 to 0.61 for the same model).

**Conclusion:** with loudness, length and pitch per word, word-level emphasis in unscripted speech is not
reliably detectable yet; on read speech it is. Part of the limit may be the labels themselves. Stress
in casual speech is ambiguous, there is one listener, and batch 4 had far more "stretched" answers (18)
than the others (7–8). *(inferred; not yet measured)*

### 7.6 Last attempt: pretrained speech features (WavLM Base+)

WavLM Base+ (Microsoft, 95M parameters, pretrained on ~94k hours of speech) describes the audio every
20 ms. Per word: its WavLM vector from one layer (3, 6, 9 or 12), the difference from its neighbours'
vectors, compressed to 32 numbers by PCA fitted on training data only, plus the 18 acoustic features.
Same training, choices and grading as 7.4–7.5. Feature extraction ran on the laptop CPU at about 2× real
time (27 min of audio in 13 min).

| | Precision | Recall | F1 |
|---|---|---|---|
| Read speech, best acoustic-only (MLP) | 0.82 | 0.73 | 0.77 |
| **Read speech, WavLM layer 9 + logistic regression** | **0.89** | **0.86** | **0.88** |
| Conversation, best acoustic-only (logistic, read + conversation) | 0.34 | 0.76 | 0.47 |
| **Conversation, WavLM** (unseen speaker, 192 random words) | 0.33 | 0.64 | 0.43 |
| Conversation, flag every word | 0.22 | 1.00 | 0.36 |

- On read speech the pretrained features are a large step: F1 0.77 → **0.88**, with 110 of 128
  stressed words found and 13 false flags.
- On conversation they add nothing: precision stays at about one in three.
- The choices made inside each held-out-speaker fold were unstable: a different layer each time
  (3, 6, 9, 12) and low thresholds (0.13–0.42). That is what a model does when the training signal is
  weak or noisy.

**Reading of all emphasis results:** the method works on read speech and reaches F1 0.88 there. On
conversation, three feature sets (hand rule, 18 acoustic features, WavLM) and three model types all
stop at about 0.33–0.35 precision. That points away from the model and towards the conversational
labels: about 144 training words per fold, one listener, and stress that is genuinely ambiguous in
casual speech. *(inferred)* The label-ceiling check (open item 3) would test this directly.

### 7.7 How consistent are the labels? A second listening pass

The owner re-labelled all 251 conversational words: same clips, new order and numbering, first answers
hidden, after a warm-up on 8 read sentences with known stress. Rules for the second pass: "s" only when
the word clearly stands out; when torn between s and n, choose n; at most two listens.

| Batch | Items | Same answer (s/h/n) | Kappa | Same "stressed or not" | Kappa |
|---|---|---|---|---|---|
| 1 | 29 | 62% | 0.43 | 69% | 0.40 |
| 2 | 30 | 70% | 0.55 | 80% | 0.59 |
| 3 | 48 | 71% | 0.51 | 79% | 0.53 |
| 4 | 48 | 62% | 0.42 | 77% | 0.37 |
| 5 | 48 | 73% | 0.52 | 79% | 0.48 |
| 6 | 48 | 73% | 0.48 | 81% | 0.45 |
| **All** | **251** | **69%** | **0.50** | **78%** | **0.48** |

- Self-agreement is **moderate** (Cohen's kappa ≈ 0.5). Stress in casual speech is ambiguous even for
  one careful listener.
- The bar for "stressed" moved: the most common change was neither → stressed (28 words), and the stress
  rate on the random words rose from 22% to 30%.
- Batch 4 is again the least consistent (kappa 0.37).

Models re-run on two label sets, with the same leave-one-speaker-out grading:

| Label set | Words (stressed) | Best precision, and lift over the base rate | Best F1 vs "flag every word" |
|---|---|---|---|
| First pass (7.5) | 192 (42, 22%) | 0.35 (1.6×) | 0.47 vs 0.36 |
| Second pass only | 192 (58, 30%) | 0.48 hand rule (low recall 0.26); models 0.42–0.47 (1.4–1.6×) | 0.53 vs 0.46 |
| **Both passes agree** | 134 (30, 22%) | **0.42** (1.9×), gradient-boosted trees and MLP trained on read speech | 0.54 vs 0.37 |
| Both agree, WavLM | 134 (30, 22%) | 0.33 | 0.35 vs 0.37 |

- On the words where both passes agree (the cleanest labels), precision rises from about 0.34 to
  about 0.42: from 1.6× to 1.9× the chance level. The labels were part of the ceiling.
- It is still far from read speech (0.89). The agreed set is small (30 stressed words, only 1 for one
  speaker), so these numbers are noisy.
- WavLM does worse on the smaller, cleaner set (its choices again changed with every held-out speaker),
  which fits a model that needs more data than this.

**Reading:** two things cap word-level emphasis on conversation. One is the labels: moderate
self-agreement, so even a perfect detector would look imperfect against them. The other is the detectors
themselves. Moving further needs more, and more consistent, conversational labels, ideally from
several listeners with the label taken where they agree. *(inferred from the above)*

**Decision:** word-level emphasis is **not shipped** to the Coach until a detector clears a precision bar
on random conversational words. Pretrained features were the last option tried for now.

## 8. Decisions log

| Date | Decision | Reason |
|---|---|---|
| 19 Nov | Replace guessing with a measured timeline | Whisper drops fillers; the coach was guessing delivery |
| 20 Nov | CrisperWhisper via Nyra's API | best published filler capture and timing; no GPU; non-commercial project |
| 20 Nov | Cache every transcription for evaluations | pay once per recording |
| 25 Nov | Public, independent data before own recordings | stronger ground truth; self-recordings come later |
| 25 Nov | AMI + StressTest; build missing labels instead of a new corpus | no free dataset covers everything |
| 25 Nov | Whisper baseline first, then CrisperWhisper | a fair before/after |
| 26 Nov | Score by position, not counts | counts let errors cancel out |
| 26 Nov | Emphasis = where stress *was*, from acoustics only | detect what is done, not what should be |
| 27 Nov | Split stressed / stretched | the listening check heard hesitations as a separate thing |
| 28 Nov | Word-level emphasis (not phrase-level) | stress on a different word changes meaning |
| 29 Nov | Emphasis not shipped | precision 0.34 on random conversational words |
| 29 Nov | Pretrained features (WavLM) as the last option for now | read speech 0.77 → 0.88 F1; conversation unchanged (0.43 F1) |
| 2 Dec | Split long recordings into parallel pieces (45 s), test 12–15 s later | cut the 15–22 s wait |
| 3 Dec | Whole file as FLAC by default; no splitting | FLAC cut the wait to ~12 s; 15 s pieces saved ~2 s but lost a filler every run |
| 2 Dec | Pause reference from the audio, margin fixed before scoring | AMI's word gaps miss more than half of the real pauses |
| 29 Nov | Second listening pass, first answers kept | the owner was unsure of the first labels; it also measures label consistency |

## 9. Open items

1. **Ship the reliable part:** the blind A/B judge prefers v2 7–2–1 (6.3); the owner's verdicts are pending. If they agree, turn on
   `STT_PROVIDER=nyra` and `COACH_PROMPT=v2`. Speed is now ~12 s against ~4 s for a 3-minute recording.
6. **Transcribe while the user is speaking**, so only the last short piece is left when they stop; measure the
   wait and check fillers and pauses at piece boundaries, as in 6.2.
2. ~~Pause reference~~: done (6.1), CrisperWhisper 0.95 recall against Whisper 0.24.
3. ~~Label ceiling for emphasis~~: measured (7.7), self-agreement kappa 0.48. Next would be a second
   listener, with labels taken where listeners agree.
4. ~~Pretrained speech features~~: tried (WavLM, 7.6). A large gain on read speech, none on conversation.
5. Return to the owner's own recordings once the basics are proven.

## 10. Reproduce

Everything below `evals/out/` is git-ignored (datasets, transcripts, listening answers). The emphasis models
need the extra packages in `requirements-evals.txt`.

**Running the paid and keyed steps safely** (lessons from this work):
- Nyra calls are billed. Every billed command prints its cost first and spends nothing without `--yes`; free
  dry runs use the `nl_test_` key. Transcriptions are cached, so a recording is paid for once.
- Evaluations use a separate Groq account's key, set only for the command; the key in `.env` is not read.
  In PowerShell, load it from the clipboard so it is never shown or saved in history:
  `$env:GROQ_API_KEY = (Get-Clipboard).Trim(); Set-Clipboard -Value " "`, and `Remove-Item Env:GROQ_API_KEY`
  afterwards. Two things went wrong before this: `Read-Host` without `-AsSecureString` showed the key on
  screen (it was then treated as exposed), and the masked prompt stored the Ctrl+V keystroke instead of the
  key, which Groq answered with a bare HTTP 400. `python -m evals.coach_stt check-groq` describes the key
  (length, prefix, whitespace) without printing it and tests it against Groq.
- Paste multi-line commands one line at a time: a prompt can take the next pasted line as its answer.

Data handling notes: the owner's own clips came as raw AAC with no container and a damaged first packet
(~20 ms); they were converted to 16 kHz mono FLAC, skipping that packet. The AMI audio server answers HTTP
503 intermittently; the fetcher retries with a growing wait.

```
python -m evals.coach_data fetch                                     # AMI excerpts + StressTest
python -m evals.coach_stt transcribe --live --clips evals/out/coach_data/ami          # Nyra, billed (prints cost first without --yes)
GROQ_API_KEY=... python -m evals.coach_stt transcribe --source whisper --clips evals/out/coach_data/ami
python -m evals.coach_score score --source nyra-live                 # position-matched scores
python -m evals.coach_score pauses                                   # pause reference from the audio; both models
python -m evals.coach_latency --yes                                  # whole vs 45 s vs 15 s pieces (billed, ~$0.13)
python -m evals.coach_score emphasis --source nyra-live              # learn on train half, grade on test half
python -m evals.coach_listen prepare-random                          # blind listening batches
python -m evals.coach_emphasis_model                                 # models on read speech
python -m evals.coach_emphasis_model conversation                    # leave-one-speaker-out on random words
python -m evals.coach_ssl_features                                   # WavLM Base+ vectors per word (CPU, ~2x real time)
python -m evals.coach_emphasis_model ssl                             # WavLM models, same grading
python -m evals.coach_listen prepare-relabel                         # second listening pass (first answers kept)
python -m evals.coach_listen agreement                               # self-agreement, Cohen's kappa
COACH_LABELS=agreed python -m evals.coach_emphasis_model conversation  # labels: first | second | agreed
```

Data credits: AMI Meeting Corpus, University of Edinburgh et al., CC BY 4.0. StressTest, Yosha et al.
2025 (arXiv:2505.22765), CC BY-NC 4.0. CrisperWhisper 2.0 by Nyra Health. Whisper large-v3 served by Groq.
