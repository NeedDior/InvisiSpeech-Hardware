"""The text Elvin copies back. It holds numbers and the kit's own sentences, never audio, keys or free questions."""

from __future__ import annotations

from .engine import PROMPTS, summarize_takes

STYLE = {"voiced": "normal voice", "whisper": "whisper"}
PATH = {"mic": "microphone as is", "device": "sensor board format (8 kHz ADPCM)"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(res: dict) -> str:
    out = [f"# InvisiSpeech laptop tests (kit {res['version']})", ""]
    c = res["checks"]
    if c.get("computer"):
        k = c["computer"]
        out += [f"Computer: {k['system']} {k['machine']}, {k['processor']}, {k['cores']} cores. Checked {c.get('at', '')}.", ""]
    if c.get("bluetooth"):
        b = {k: v for k, v in c["bluetooth"].items() if v is not None}
        out += ["Bluetooth: " + ", ".join(f"{k}={v}" for k, v in b.items()), ""]
    if c.get("outputs"):
        out += ["Sound outputs: " + "; ".join(f"{o['name']}{' (default)' if o['default'] else ''}"
                                              f"{' [seen as loudspeaker]' if o['loudspeaker'] else ''}"
                                              for o in c["outputs"]), ""]
    if c.get("speed"):
        out += ["## Speed", "", "| What | Clip | Threads | Audio | Time |", "| --- | --- | --- | --- | --- |"]
        out += [f"| {r['what']} | {r['clip']} | {r['threads']} | {r['audio_s']} s | {r['seconds']} s |" for r in c["speed"]]
        out.append("")
    takes = res["takes"]
    if takes:
        out += ["## Reading my voice", ""]
        rows = summarize_takes(takes)
        if rows:
            out += ["Word errors (lower is better), 95% interval in brackets.", "",
                    "| Voice | Sentences | Model | Audio | Takes | Words | Word errors | Perfect |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            out += [f"| {STYLE[r['style']]} | {r['group']} | {r['model']} | {PATH[r['path']]} | {r['takes']} | {r['words']} | "
                    f"{pct(r['wer'])} ({pct(r['low'])} to {pct(r['high'])}) | {r['perfect']}/{r['takes']} |" for r in rows]
            out.append("")
        bad = sum(bool(t["problem"]) for t in takes)
        good = [t for t in takes if t["style"] == "whisper" and not t["problem"]]
        if good:
            med = sorted(t["above_room_db"] for t in good)[len(good) // 2]
            out.append(f"Whispers were {med} dB above the room (median).")
        out += [f"Recordings: {len(takes)}, sent back for a retry: {bad}.",
                f"Microphone settings: {takes[-1]['mic']}", "", "What was read:", ""]
        for t in takes:
            if t["reads"]:
                want = PROMPTS["prompts"][t["prompt"]]["text"]
                out.append(f"- {t['style']} {t['prompt']} \"{want}\" -> " + "; ".join(
                    f"{k}: \"{v['text']}\"" + (" (ignored)" if v["ignored"] else "") for k, v in t["reads"].items()))
        out.append("")
    if res["asks"]:
        out += ["## Asking and hearing answers", "", "| Question length | Outcome | Model | Read | Think | Wait until sound | Rating |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        out += [f"| {a['seconds']} s | {a['outcome']} | {a['model'] or '-'} | {a['asr_s']} s | {a['llm_s']} s | "
                f"{a['wait_s'] or '-'} s | {a['rating'] or '-'} |" for a in res["asks"]]
        out.append("")
    if res["earbuds"]:
        out += ["## Voice in my earbuds", ""]
        out += [f"- line {e['line'] + 1} at volume {e['volume']}: {e['rating']}" for e in res["earbuds"]] + [""]
    for model, s in res["scores"].items():
        out += [f"## Math and English score: {model}", "", "| Category | Right | Median time |", "| --- | --- | --- |"]
        out += [f"| {k} | {v['correct']}/{v['n']} | {v['median_time_s']} s |" for k, v in s["summary"].items()]
        out += [""] + [f"- wrong {w['id']} ({w['outcome']}): {w['reply']}" for w in s["wrong"]] + [""]
    return "\n".join(out)
