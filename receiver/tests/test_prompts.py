import re

from invisirx.prompts import builtin_sets, chunk_paragraph, load_sets, parse_prompt_file

PARA = ("Photosynthesis is the process plants use to make their own food. Using energy from sunlight, they "
        "turn carbon dioxide and water into glucose. Oxygen is released as a by-product, which is why forests "
        "matter so much for the air we breathe, and it is also why people plant trees in cities, along roads "
        "and rivers, near schools and hospitals, everywhere they can.")


def test_chunks_cover_the_paragraph_in_order():
    chunks = chunk_paragraph(PARA, 10)
    assert " ".join(chunks) == re.sub(r"\s+", " ", PARA)
    assert all(len(c.split()) <= 13 for c in chunks)  # max_words + slack
    assert all(len(c.split()) >= 3 for c in chunks)
    assert len(chunks) >= 5


def test_short_sentence_kept_whole():
    assert chunk_paragraph("Cells are the basic units of life.") == ["Cells are the basic units of life."]


def test_ids_stable_when_lines_move(tmp_path):
    a = tmp_path / "s.txt"
    a.write_text("# kind: question\nWhat is 2 plus 2?\nWhat is 3 plus 3?\n")
    b = tmp_path / "s2.txt"
    b.write_text("# kind: question\n# a comment\nWhat is 3 plus 3?\n\nNew line here?\nWhat is 2 plus 2?\n")
    ida = {p.text: p.id.split(":")[1] for p in parse_prompt_file(a)}
    idb = {p.text: p.id.split(":")[1] for p in parse_prompt_file(b, name="s")}
    assert ida["What is 2 plus 2?"] == idb["What is 2 plus 2?"]
    assert all(p.kind == "question" for p in parse_prompt_file(b))


def test_duplicates_dropped_and_text_cleaned(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("It\u2019s  fine.\nIt's fine.\n")
    ps = parse_prompt_file(f)
    assert [p.text for p in ps] == ["It's fine."]


def test_passage_file_and_free_text(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text(PARA + "\n\nSecond paragraph is short.\n")
    ps = load_sets([], passages=[f])
    groups = {p.group for p in ps}
    assert len(groups) == 2
    first = [p for p in ps if p.group == ps[0].group]
    assert [p.position for p in first] == list(range(1, len(first) + 1))
    assert all(p.of == len(first) for p in first)


def test_builtin_sets_load():
    sets = builtin_sets()
    assert {"commands", "math", "english", "sentences", "passages"} <= set(sets)
    ps = load_sets(list(sets))
    assert len(ps) > 300
    assert len({p.id for p in ps}) == len(ps)
    assert all(p.text and len(p.text.split()) <= 16 for p in ps)
