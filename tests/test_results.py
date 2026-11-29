"""The shipped results/ hold only item ids and 0/1 correctness (plus validity flags where a comparison needs them); no reply or
question text is shipped."""
import json


from conftest import ROOT

RESULTS = ROOT / "results"
COMPETITION = "qwen3.5-9b-competition"
BENCH = json.loads((ROOT / "configs" / "benchmarks.json").read_text())["files"]
ITEMS = {"test": 4690, "vote": 4690, "math500_scalar": 371, "aime2526": 60, "gpqa_diamond": 198, "mmlupro": 12032, "gsm8k_platinum": 1209}


def keys_of(x) -> set[str]:
    return set(x) | {k for v in x.values() for k in keys_of(v)} if isinstance(x, dict) else \
        {k for v in x for k in keys_of(v)} if isinstance(x, list) else set()


def test_results_hold_ids_and_bits_only():
    for p in RESULTS.rglob("*_p[1-4].json"):
        d = json.loads(p.read_text())
        tag = p.name.rsplit("_p", 1)[0]
        n = 2269 if tag == "test" and p.parts[-4] == COMPETITION else ITEMS[tag]
        assert len(d) == n and set(d.values()) <= {0, 1} and all(isinstance(k, str) for k in d), p
        f = p.with_name(p.stem + ".flags.json")
        rc30 = p.parts[-3].endswith(("_as_loop", "_bs256"))  # the twin-in-loop runs ship their validity flags
        assert f.exists() == (tag in BENCH or p.parts[-4] == COMPETITION or rc30), p  # or where a comparison leaves scored items out
        if f.exists():
            flags = json.loads(f.read_text())
            assert set(flags) == {"invalid", "truncated"} and set(flags["invalid"]) | set(flags["truncated"]) <= set(d), f
    assert not keys_of([json.loads(p.read_text()) for p in RESULTS.rglob("*.json")]) & {"text", "question", "options", "samples"}
    fam = json.loads((RESULTS / "families.json").read_text())
    assert len(fam) == 4690 and len(set(fam.values())) == 4671
    harp = json.loads((RESULTS / COMPETITION / "families.json").read_text())  # HARP's clean items (2,269 scored, 131 excluded)
    assert len(harp) == 2138 and len(set(harp.values())) == 2086
    assert set(harp) < set(json.loads((RESULTS / COMPETITION / "twin8" / "s1" / "test_p1.json").read_text()))


