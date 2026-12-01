# Status and open work (updated 2026-12-01)

## Where it stands

- Discovery pipeline, rendering (9:16, captions, hook line, sound effects), `clipper go`,
  ranking, `report.html` and a dry-run publish hand-off work from the CLI.
- Run on five real videos of 27-60 minutes (table in the README). Comedy and
  stranger-interaction content gave the best clips. The verdicts are an informal read of
  transcripts and contact sheets.
- `clipper/window.py` serves the live Twitch clipper (`my-live-stream-auto-clipper`), a
  separate project that imports this package.
- LLM calls go through a freellmapi proxy. Model aliases and their fallbacks are in
  `clipper/llm/registry.py`; the free catalogue changes, so check them live.

## Open work, in suggested order

1. **Golden set.** About five videos with hand-marked must-find moments and traps (spec
   section 11). Without it no quality change can be measured. Needs a human annotator.
2. **Prank / stranger-comedy profile** (the current content focus): reward setup then
   reaction, penalise dead air. `configs/comedy.yaml` is the base.
3. **Audio features** (laughter, energy, silence) as a candidate generator and ranking input.
   The judge reads only the transcript, so visual gags and laughs are invisible to it. The
   live clipper's frame-based judge (`vision_judge.py`) is a starting point.
4. **Render by default**: `clipper go` stops at the ranked list, so the report shows plain
   cuts unless `--until render` is chosen.
5. **Boundaries**: clips can start mid-sentence when the transcript has no punctuation.
6. **Loudness**: one real render came out at -15.5 LUFS with -0.2 dBTP, outside the target.

## Policy

The footage belongs to its creator. Nothing is uploaded unless `--live --yes` is passed; get
permission or add real commentary before posting anyone's content.
