"""IFEval instruction checker (prompt-level strict and loose) with no external dependencies."""
import json
import re


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _sentences(text: str) -> list[str]:
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if x.strip()]
    return s


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _compare(val: int, relation: str, target: int) -> bool:
    rel = (relation or "at least").lower().strip()
    if rel in ("at least", ">=", "more than or equal"):
        return val >= target
    if rel in ("less than", "<"):
        return val < target
    if rel in ("at most", "<="):
        return val <= target
    if rel in ("more than", ">"):
        return val > target
    return val == target


def check_instruction(text: str, iid: str, kw: dict) -> bool:
    kw = kw or {}
    t = text.strip()
    tl = t.lower()

    if iid == "keywords:existence":
        return all(str(w).lower() in tl for w in (kw.get("keywords") or []))
    if iid == "keywords:forbidden_words":
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", tl) for w in (kw.get("forbidden_words") or []))
    if iid == "keywords:frequency":
        w = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", tl)) if w else 0
        return _compare(cnt, kw.get("relation", "at least"), int(kw.get("frequency", 1)))
    if iid == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        cnt = tl.count(ch) if ch else 0
        return _compare(cnt, kw.get("let_relation", "at least"), int(kw.get("let_frequency", 1)))

    if iid == "length_constraints:number_words":
        return _compare(len(_words(t)), kw.get("relation", "at least"), int(kw.get("num_words", 1)))
    if iid == "length_constraints:number_sentences":
        return _compare(len(_sentences(t)), kw.get("relation", "at least"), int(kw.get("num_sentences", 1)))
    if iid == "length_constraints:number_paragraphs":
        ps = [p.strip() for p in t.split("***") if p.strip()] if "***" in t else _paragraphs(t)
        return len(ps) == int(kw.get("num_paragraphs", 1))
    if iid == "length_constraints:nth_paragraph_first_word":
        ps = _paragraphs(t)
        n = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        fw = str(kw.get("first_word", "")).lower().strip()
        if len(ps) != n or nth < 1 or nth > len(ps):
            return False
        ws = _words(ps[nth - 1])
        return bool(ws) and ws[0].lower() == fw

    if iid == "punctuation:no_comma":
        return "," not in t

    if iid == "change_case:english_uppercase":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if iid == "change_case:english_lowercase":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if iid == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", t) if w.isupper()]
        return _compare(len(caps), kw.get("capital_relation", "at least"), int(kw.get("capital_frequency", 1)))

    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip()
        return t.rstrip().endswith(ep) or t.rstrip().rstrip('"').endswith(ep)
    if iid == "startend:quotation":
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"'

    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-|•)\s+\S", t)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:number_highlighted_sections":
        hs = re.findall(r"\*[^*\n]+\*", t)
        return len(hs) >= int(kw.get("num_highlights", 1))
    if iid == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "SECTION"))
        cnt = len(re.findall(rf"(?i)\b{re.escape(spl)}\s*\d+", t))
        return cnt >= int(kw.get("num_sections", 1))
    if iid == "detectable_format:json_format":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I | re.S).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", t))
    if iid == "detectable_format:constrained_response":
        opts = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        return any(o in tl for o in opts)

    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", t)
        return len(phs) >= int(kw.get("num_placeholders", 1))
    if iid == "detectable_content:postscript":
        m = str(kw.get("postscript_marker", "P.S.")).lower()
        return m in tl or m.replace(".", "") in tl

    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", "")).strip()
        return tl.startswith(pr.lower()) if pr else False

    if iid == "language:response_language":
        # Basic heuristic for non-ASCII scripts; ASCII defaults pass when mostly Latin
        lang = str(kw.get("language", "en")).lower()
        if lang == "en":
            ascii_ratio = sum(ord(c) < 128 for c in t) / max(1, len(t))
            return ascii_ratio > 0.85
        return len(t) > 10

    return False


def grade_ifeval_prompt(text: str, instruction_id_list: list[str], kwargs_list: list[dict]) -> tuple[int, int]:
    """Returns (prompt_strict_ok, prompt_loose_ok) matching IFEval's loose transforms."""
    lines = text.strip().splitlines()
    variants = [
        text.strip(),
        text.strip().replace("*", ""),
        "\n".join(lines[1:]).strip() if len(lines) > 1 else text.strip(),
        "\n".join(lines[:-1]).strip() if len(lines) > 1 else text.strip(),
        "\n".join(lines[1:-1]).strip() if len(lines) > 2 else text.strip(),
    ]
    variants += [v.replace("*", "") for v in variants[2:]]

    strict_all = all(check_instruction(text, iid, kw) for iid, kw in zip(instruction_id_list, kwargs_list))
    loose_all = all(any(check_instruction(v, iid, kw) for v in variants) for iid, kw in zip(instruction_id_list, kwargs_list))
    return int(strict_all), int(loose_all)
