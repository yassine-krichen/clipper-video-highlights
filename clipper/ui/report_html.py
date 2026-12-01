"""self-contained report.html for a run: ranked clips with previews, score
breakdown, risk flags, and a picker that builds the render command.

no server and no network: css and js are inline, previews point at the
rendered clip if it exists, else at the source video with a #t= fragment.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

from clipper.types import JUDGE_DIMENSIONS
from clipper.ui.ranking import RankedClip, RankedPool
from clipper.util.timing import format_ms_as_mmss

_CSS = """
:root{--paper:#e8ecef;--sheet:#f7f9fa;--ink:#1c2731;--muted:#5b6b78;--line:#cdd5db;
--score:#1f6f8b;--score-soft:#cfe3ea;--flag:#9a5412;--flag-soft:#f6e6d4;--pick:#2f6b3a;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--paper:#161c21;--sheet:#1e262c;
--ink:#e3e9ed;--muted:#97a6b1;--line:#33404a;--score:#6fb7cf;--score-soft:#22414d;--flag:#e0a46a;
--flag-soft:#3b2d1f;--pick:#8fcf98;}}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
.num,h1,.score{font-family:Bahnschrift,"DIN Alternate","Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
header{max-width:1100px;margin:0 auto;padding:32px 16px 8px}
h1{font-size:30px;font-weight:600;margin:0 0 4px;letter-spacing:.2px}
header p{margin:0;color:var(--muted);max-width:75ch}
.timeline{position:relative;height:46px;margin:22px 0 6px;background:var(--sheet);border:1px solid var(--line);border-radius:6px}
.timeline a{position:absolute;top:8px;bottom:8px;min-width:6px;border-radius:3px;background:var(--score);
color:#fff;font:600 11px Bahnschrift,sans-serif;display:flex;align-items:center;justify-content:center;text-decoration:none}
.timeline a.alt{background:var(--score-soft);color:var(--ink)}
.timeline a:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
.axis{display:flex;justify-content:space-between;color:var(--muted);font-size:12px}
.legend{color:var(--muted);font-size:13px;margin-top:6px}
main{max-width:1100px;margin:0 auto;padding:8px 16px 140px}
.clip{display:grid;grid-template-columns:auto 190px 1fr;gap:18px;padding:20px 0;border-top:1px solid var(--line)}
.clip input[type=checkbox]{width:22px;height:22px;margin-top:6px;accent-color:var(--score)}
video{width:190px;aspect-ratio:9/16;object-fit:contain;background:#000;border-radius:6px}
.head{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
.score{font-size:40px;font-weight:600;color:var(--score);line-height:1}
.score small{font-size:14px;color:var(--muted);font-weight:400}
h2{font-size:19px;margin:0;font-weight:600}
.meta{color:var(--muted);font-size:13px;margin:4px 0 10px}
.picked{color:var(--pick);font-weight:600}
.why{margin:0 0 10px;max-width:72ch}
.hook{margin:0 0 12px;font-size:14px}
.bars{display:grid;grid-template-columns:110px 1fr 34px;gap:3px 10px;font-size:12.5px;max-width:520px;align-items:center}
.bars span.b{height:7px;background:var(--score-soft);border-radius:4px;overflow:hidden}
.bars span.b i{display:block;height:100%;background:var(--score)}
.bars .sep{grid-column:1/-1;height:6px}
.flags{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 0;padding:0;list-style:none}
.flags li{background:var(--flag-soft);color:var(--flag);font-size:12.5px;padding:2px 9px;border-radius:10px}
details{margin-top:10px;font-size:13.5px;color:var(--muted);max-width:75ch}
.dock{position:fixed;left:0;right:0;bottom:0;background:var(--sheet);border-top:1px solid var(--line);padding:12px 16px}
.dock .in{max-width:1100px;margin:0 auto;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.dock code{flex:1;min-width:240px;background:var(--paper);border:1px solid var(--line);border-radius:6px;padding:8px 10px;
font:13px Consolas,monospace;overflow-x:auto;white-space:nowrap}
.dock select,.dock button{font:inherit;padding:7px 12px;border-radius:6px;border:1px solid var(--line);background:var(--paper);color:var(--ink)}
.dock button{background:var(--score);border-color:var(--score);color:#fff;font-weight:600;cursor:pointer}
.dock button:focus-visible,.dock select:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
@media (max-width:700px){.clip{grid-template-columns:auto 1fr}.clip video{grid-column:2;width:150px}
.clip .body{grid-column:1/-1}.score{font-size:32px}}
"""

_JS = """
const run=%s;
const boxes=[...document.querySelectorAll('input[data-id]')];
const style=document.getElementById('style');
const code=document.getElementById('cmd');
const count=document.getElementById('count');
function update(){
  const ids=boxes.filter(b=>b.checked).map(b=>b.dataset.id);
  count.textContent=ids.length?ids.length+' picked':'nothing picked';
  code.textContent=ids.length?'uv run clipper render '+run+' --clip '+ids.join(',')+' --style '+style.value
    :'tick the clips you want, the render command appears here';
}
boxes.forEach(b=>b.addEventListener('change',update));style.addEventListener('change',update);
document.getElementById('copy').addEventListener('click',async e=>{
  const t=code.textContent;
  try{await navigator.clipboard.writeText(t);}catch(err){
    const r=document.createRange();r.selectNodeContents(code);const s=getSelection();s.removeAllRanges();s.addRange(r);
    document.execCommand('copy');}
  e.target.textContent='Copied';setTimeout(()=>e.target.textContent='Copy command',1400);
});
update();
"""


def _href(target: Path, report_dir: Path) -> str:
    try:
        rel = os.path.relpath(target.resolve(), report_dir.resolve())
        return rel.replace(os.sep, "/")
    except ValueError:  # different drive on windows
        return target.resolve().as_uri()


def _preview_src(clip: RankedClip, source: Path, rendered_dir: Path, report_dir: Path) -> str:
    rendered = rendered_dir / f"{clip.id}.mp4"
    if rendered.is_file():
        return html.escape(_href(rendered, report_dir))
    fragment = f"#t={clip.start_ms / 1000:.2f},{clip.end_ms / 1000:.2f}"
    return html.escape(_href(source, report_dir) + fragment)


def _bars(clip: RankedClip) -> str:
    rows = []
    for name in ("judge", "standalone", "boundaries", "length_fit"):
        value = clip.components[name]
        label = name.replace("_", " ")
        rows.append(
            f'<span>{label}</span><span class="b"><i style="width:{value:.0f}%"></i></span>'
            f'<span class="num">{value:.0f}</span>'
        )
    rows.append('<span class="sep"></span>')
    for dim in JUDGE_DIMENSIONS:
        value = clip.dimensions[dim]
        rows.append(
            f'<span>{dim}</span><span class="b"><i style="width:{value * 10}%"></i></span>'
            f'<span class="num">{value}/10</span>'
        )
    return '<div class="bars" aria-label="score breakdown">' + "".join(rows) + "</div>"


def _clip_row(clip: RankedClip, source: Path, rendered_dir: Path, report_dir: Path) -> str:
    e = html.escape
    picked = '<span class="picked">picked by select</span> · ' if clip.selected else ""
    flags = "".join(f"<li>{e(f)}</li>" for f in clip.flags)
    missing = (
        f"<p class='why'>Missing context: {e(clip.missing_context)}</p>"
        if clip.missing_context
        else ""
    )
    return f"""
<article class="clip" id="{e(clip.id)}">
  <input type="checkbox" data-id="{e(clip.id)}" aria-label="pick {e(clip.id)}" {"checked" if clip.selected else ""}>
  <video controls preload="metadata" src="{_preview_src(clip, source, rendered_dir, report_dir)}"></video>
  <div class="body">
    <div class="head"><span class="score">{clip.composite:.0f}<small> / 100</small></span>
      <h2>#{clip.rank} {e(clip.title)}</h2></div>
    <div class="meta">{picked}<span class="num">{e(clip.id)} · {format_ms_as_mmss(clip.start_ms)}-{format_ms_as_mmss(clip.end_ms)}
      · {clip.duration_ms / 1000:.0f}s · judge {clip.judge_score:.0f}</span></div>
    <p class="why">{e(clip.reason)}</p>{missing}
    <p class="hook"><strong>Hook line:</strong> {e(clip.title)}</p>
    {_bars(clip)}
    {f'<ul class="flags">{flags}</ul>' if flags else ""}
    <details><summary>Transcript</summary><p>{e(clip.transcript)}</p></details>
  </div>
</article>"""


def _timeline(pool: RankedPool) -> str:
    total = max(pool.source_duration_ms, 1)
    marks = []
    for clip in sorted(pool.clips, key=lambda c: -c.duration_ms):
        left = clip.start_ms / total * 100
        width = max(0.6, clip.duration_ms / total * 100)
        cls = "" if clip.selected else ' class="alt"'
        marks.append(
            f'<a href="#{html.escape(clip.id)}"{cls} style="left:{left:.2f}%;width:{width:.2f}%" '
            f'title="#{clip.rank} {html.escape(clip.title)} ({clip.composite:.0f})">{clip.rank}</a>'
        )
    return (
        f'<div class="timeline" role="navigation" aria-label="clips on the source timeline">{"".join(marks)}</div>'
        f'<div class="axis num"><span>0:00</span><span>{format_ms_as_mmss(total)}</span></div>'
    )


def build_report(
    pool: RankedPool, run_dir: Path, source: Path, rendered_dir: Path | None = None
) -> str:
    rendered_dir = rendered_dir or run_dir / "clips"
    w = pool.weights
    low, high = pool.recommended_length_ms
    rows = "".join(_clip_row(c, source, rendered_dir, run_dir) for c in pool.clips)
    picked = sum(1 for c in pool.clips if c.selected)
    run_arg = json.dumps(str(run_dir).replace("\\", "/"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clip picks</title><style>{_CSS}</style></head>
<body>
<header>
  <h1>Clips from {html.escape(Path(pool.source_path).name)}</h1>
  <p>{len(pool.clips)} clips survived the filters; select chose {picked}. Ranked by a 0-100 score:
  {w.judge:.0%} judge score, {w.standalone:.0%} works without context, {w.boundaries:.0%} clean start and end,
  {w.length_fit:.0%} fits {low // 1000}-{high // 1000}s. Tick the ones you want and copy the command at the bottom.</p>
  {_timeline(pool)}
  <div class="legend">Dark bars: picked by select. Light bars: runners-up. Numbers are ranks.</div>
</header>
<main>{rows if rows else "<p>No clip survived the filters. Try a different profile or a longer source.</p>"}</main>
<div class="dock"><div class="in">
  <span id="count" class="num"></span>
  <label>Style <select id="style"><option>clean</option><option>punchy</option><option>none</option></select></label>
  <code id="cmd"></code><button id="copy" type="button">Copy command</button>
</div></div>
<script>{_JS % run_arg}</script>
</body></html>
"""


def write_report(
    pool: RankedPool, run_dir: Path, source: Path, rendered_dir: Path | None = None
) -> Path:
    path = run_dir / "report.html"
    path.write_text(build_report(pool, run_dir, source, rendered_dir), encoding="utf-8")
    return path
