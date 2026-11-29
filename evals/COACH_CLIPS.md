# Coach test recordings

Six short clips, each testing one thing the Coach measures. Record them with any recorder
(Windows Voice Recorder saves `.m4a`, which works), name them exactly as below, and put them in
`evals/coach_clips/`. Git ignores that folder except `truth.json`, so the audio stays on your machine.

How to read the scripts:
- **um**, **uh**: say the filler exactly where it is written, naturally, not as a word you read out.
- A doubled word in bold, **I I**: repeat it the way people do when they restart.
- `[PAUSE]`: stay silent for about two seconds (count "one-thousand, two-thousand" in your head).
- A word in CAPITALS: stress it clearly, louder and a little higher. Keep the other words even.
- `>>> ... <<<`: say that stretch noticeably faster, then return to your normal pace.

Anywhere else, read at a steady, normal pace without extra fillers or long gaps. If you slip
(an extra "um", a pause you did not plan), re-record the clip rather than editing `truth.json`,
or `truth.json` stops being the truth.

Fillers in `truth.json` count only the um/uh kind. "Like", "so" and "you know" are not counted.

---

## 1_clean.m4a: no disfluencies

> Good morning, everyone. Over the last quarter our team rebuilt the onboarding flow from the
> ground up. New customers now reach their first finished project in eleven minutes instead of
> forty. Support tickets in the first week fell by a third. Today I want to walk you through
> what we changed, what we learned, and where we are taking it next.

Checks that nothing is invented: 0 fillers, 0 repeats, no emphasis expected.

## 2_natural.m4a: unscripted

Talk for about 45 seconds about what you did yesterday, without a script. Let fillers happen
naturally. Afterwards, listen back and count the um/uh fillers yourself; put that number in
`truth.json` (or leave the clip out of `truth.json` and just read its timeline).

## 3_planted.m4a: 5 fillers, 2 repeats

> So the plan for next month is, **um**, fairly simple. **I I** think we should start with the
> pricing page, because that is where most visitors, **uh**, leave. After that, **um**, we can test
> two new headlines. **The the** results from last time were, **uh**, encouraging, and the team is,
> **um**, ready to move quickly.

Fillers: um ×3, uh ×2 = 5. Repeats: "I I", "the the" = 2.

## 4_pauses.m4a: 3 long pauses

> Every great talk has a moment of silence. `[PAUSE]` It gives the audience time to think. `[PAUSE]`
> It shows the speaker is in control. `[PAUSE]` And it makes the next sentence land harder than
> anything you could add to it.

Long pauses (over 0.7 s): 3. Read everything else without stopping.

## 5_emphasis.m4a: 4 stressed words

> We did NOT miss the deadline. We finished EARLY. And the result was better than anyone
> expected. This is the moment to invest, and the time to do it is NOW. Let us make this the
> year we GROW.

Emphasised: not, early, now, grow.

## 6_pace.m4a: one fast stretch

> Let me explain how the system works, step by step. First, a request arrives at the server.
> >>> Then it is checked, logged, routed to the right worker, processed and sent back to the user
> in under a second, <<< and that is the part people never see. Finally, the result is saved so
> we can learn from it.

Check by reading the timeline: the fast stretch should be marked `{fast ... wpm}`.
