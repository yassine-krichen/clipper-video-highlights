# Next steps (written 2026-11-16, for the owner to read before the next work session)

Nothing here is built yet. This is the plan and the reasoning, so tomorrow starts fast.

## 1. Where the clipper stands

Phase 1 discovery plus the render/transform step, `clipper go`, ranking and `report.html` all work
and were run on five real videos (see the README status table and DECISIONS.md, 2026-11-15).
Quality verdict from those runs: comedy and stranger-interaction content produced the best clips;
podcasts were fine but the owner does not want them as a focus.

## 2. Focus change: prank / stranger-interaction comedy first

Priority channels:

1. Impractical Jokers (already tested, top pick judged "perfect" by the owner).
2. NicolasCold, Bonsov and Family Friendly: creators who pitch funny ideas to strangers and troll
   business meetings. **The exact channel handles are not confirmed.** A web search found no match
   for those names, so tomorrow the owner should send three links (one video per channel) and the
   runs use those.

Podcasts: kept working (`configs/podcast.yaml` stays) but no more tuning or evaluation time.
Gaming-news (GTA 6) stays as a profile for launch week only.

What "a great clip" means for this content, and what to build for it:

- Tier-1 moment = the stranger's reaction or the punchline, with just enough setup before it to
  make sense. The comedy profile (`configs/comedy.yaml`) is the base; make a `prank.yaml` that
  rewards setup -> reaction structure and penalizes dead air.
- The transcript-only judge cannot see a visual gag or hear a laugh. Planned fixes, cheapest first:
  (a) laughter/energy audio features (spec phase 2: rms, silence, laugh bursts) as a generator and
  a ranking input; (b) sample 3-4 frames per candidate and send them to a vision-capable model in
  the judge call, only for the top ~15 candidates so cost stays small.
- Annotate the golden set from THESE channels, not podcasts: 5 videos, owner marks tier-1 moments
  and traps. That is still the one thing nobody but the owner can do.

## 3. Why only the first Jokers clip looked finished

Most likely cause (not yet confirmed): only `clip_01` was rendered with the transform step; the
other picks in `runs/final-*/preview/` are plain ffmpeg cuts for review, with no subtitles, hook
line or reframe. Fix: `clipper go` renders every selected clip by default (the default stops at
render, not at pick), and the report shows the rendered vertical, not the raw cut.

## 4. Refinement list (the owner's earlier requirements, status)

| Ask | Status | To do |
|---|---|---|
| Stop at any stage (discover / pick / render / publish) | done (`--until`) | make render the default end point |
| Pick clip count and length, with recommended + default shown | done (`go`, `recommend`) | show the prank-profile recommendation (shorter, 20-45 s) |
| Ranking score so the owner knows which to pick | done (0-100, `rank`, `report.html`) | add a "clip sheet" with rendered previews; tune weights on the new golden set |
| Subtitles, SFX, transitions | done (clean / punchy / none) | owner listens to one clean and one punchy clip; fix the Dude Perfect loudness miss (-15.5 LUFS, -0.2 dBTP vs target -14 / -1.5) |
| Clips that start mid-sentence | open | boundary refine must snap to a sentence start when the transcript has no punctuation (restore punctuation or use pauses) |
| Quota / speed | open | see section 5 |

## 5. LLM quota (what actually happened)

The clipper calls the owner's **freellmapi proxy** (`FREELLM_BASE_URL` / `FREELLM_API_KEY` in
`.env`), not a normal provider API. The limit seen on 2026-11-15 was the proxy's own: the default
model `gemini-3.1-flash-lite` stopped answering after about 300 calls with no reset time, and two
other Gemini ids returned 404 or 429. So "many keys" did not translate into more calls for that
model id. Tomorrow: ask the proxy which model ids really pool across the keys, check its dashboard
for per-key usage, then (a) pick the best working model per stage (long-context generator vs judge),
(b) add model fallback in the client (try the next model on 429 instead of only waiting), and
(c) cap concurrency so one run cannot drain a model. This is a measurement task, not a guess:
do not assume which model to use before testing.

## 6. Live GTA 6 / Twitch auto-clipper: is it feasible, and how

Short answer: yes, the tech is feasible and mostly reuses what exists. The hard part is policy,
not code. Date context: GTA 6 launches 2026-11-19, so streams appear in days.

### Design (recommended: a separate long-running app that imports the clipper as a library)

Name suggestion: `my-live-stream-auto-clipper`. Separate project because it is a continuous process
with different deploy and failure modes; shares `clipper/` for transcribe, judge, refine, render.

```
Twitch Helix "Get Streams" (game = GTA VI, top N by viewers)  -> pick streams to watch
   |
per stream (cheap detection, runs all the time):
   audio-only HLS (streamlink --twitch-low-latency, audio_only quality)  -> rolling ffmpeg buffer (10 min segments)
   chat via anonymous IRC read (no auth)                                  -> messages/sec, emote + caps bursts
   rolling 30 s transcription chunks (Groq whisper)                       -> keywords, laughter, shouting
   |
spike score = weighted(chat velocity z-score, audio loudness/laughter, keyword hits, stream-event words)
   |
on spike above threshold (with cooldown per stream):
   pull the VIDEO segment for [t-45 s, t+15 s] (only now, so bandwidth stays low)
   -> existing pipeline in "window mode": judge + boundary refine + render (clean style, 9:16)
   -> clip + score land in an approval queue (report.html style page)
   -> publish stays manual or `--live` behind confirmation, same gate as today
```

Why audio-only plus chat for detection: video for many streams at 720p is roughly 3-6 Mbps each;
audio and chat are tiny, and video is fetched only when something happens. (Twitch's audio-only
quality is assumed here; verify per stream before relying on it.)

Optional extra: Twitch's Create Clip API makes an official Twitch clip of a live stream. It needs
a user OAuth token with the `clips:edit` scope, only works while the stream is live, and the clip
belongs to Twitch's clip system, not our render. Useful as a cheap backup trigger; not a substitute
for our 9:16 render. (Sourced from Twitch developer docs and forum posts; current duration controls
are unconfirmed, check the official reference when building.)

### Cost and scale (rough, to be measured)

- Transcription about $0.04 per audio hour per stream (existing Groq figure). 10 streams for a 10-hour
  day is about $4/day.
- LLM cost is per trigger, not per hour: a few thousand tokens per judged window.
- Local machine: ffmpeg audio buffers are light; the video pull and render are the CPU cost
  (about 10-20 s of rendering per clip). Fine on this PC for 5-10 streams; a cheap always-on VM
  would be needed for 24/7 (owner's deploy rule is cloud-first where it can move).
- Needs: a Twitch developer app (free) for Helix; no token needed for anonymous chat read.

### Build order (each step testable without waiting for live GTA 6)

1. **Offline replay test first.** Take a past VOD plus its chat log, run the detector over it, and
   check that known highlights score high. This proves the signal without live streams.
2. Single live stream: buffer + chat spike detection + log of "would clip here" timestamps.
3. Add transcription and keyword/laughter scoring; calibrate the threshold on the replay set.
4. Window-mode pipeline: spike -> clip -> render -> approval page.
5. Multi-stream scheduler (Get Streams, top N, cooldowns, de-duplicate the same moment seen on two
   streams).
6. Publishing hand-off (repurposer, dry-run by default).

### Risk the owner must decide on before posting anything

Stream footage belongs to the streamer (and the game to Rockstar). Re-uploading raw clips without
permission can draw copyright claims, Twitch/TikTok/YouTube strikes and demonetization, regardless
of how good the tech is. Realistic options: (a) ask streamers for permission or run it as a
clip-service for streamers who opt in; (b) add real commentary or heavy transformation so it is
original work; (c) use it as a detection tool that only suggests clips, with the owner deciding
what to post. The build above does not auto-post by default, which keeps (c) open.

## 7. Questions for the owner (only these block work)

1. Three links, one video each for NicolasCold, Bonsov and Family Friendly (the handles could not be verified).
2. Live clipper: separate app (recommended) or a mode inside the clipper?
3. Live clipper policy: suggest-only, permission-based, or commentary-based? (Section 6, last paragraph.)
