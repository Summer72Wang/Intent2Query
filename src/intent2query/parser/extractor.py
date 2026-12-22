"""Extract a :class:`QueryFrame` from controlled NL text.

Pipeline:

1. Lowercase the text.
2. Find all class-word mentions and assign auto-names (``V1``, ``P1`` …).
3. Split the text into clauses on connectives ("and", "while", "before", …),
   recording the connective kind that links each clause to the previous one.
4. Per clause, pick a *subject* mention (first mention inside the clause, or
   inherit from the previous clause for pronoun-like phrasing).
5. Match each predicate template against the clause; resolve the second
   argument of pairwise predicates to the next mention after the predicate
   span (or the next mention overall).
6. Wire temporal links between consecutive clauses whose connective was
   ``"before"``.
"""

from __future__ import annotations

import re
from typing import Optional

from intent2query.parser.frame import FrameAtom, Mention, QueryFrame, TemporalLink
from intent2query.parser.lexicon import CLASS_PREFIX, CLASS_WORDS, CLAUSE_SPLITTERS, PRED_TEMPLATES

_WORD = re.compile(r"\b[a-zA-Z]+\b")

_WITHOUT_PRED = re.compile(r"\bwithout\b")

_NEGATABLE_PREDS = {"stop"}

_MULTIPLIERS = {"two": 2, "three": 3, "2": 2, "3": 3, "multiple": 2, "several": 2}

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _find_mentions(text: str) -> list[Mention]:
    counters: dict[str, int] = {}
    out: list[Mention] = []
    pending_multiplier = 1
    for m in _WORD.finditer(text):
        word = m.group().lower()
        # Check for multiplier words ("two vehicles" -> 2 vehicle mentions)
        if word in _MULTIPLIERS:
            pending_multiplier = _MULTIPLIERS[word]
            continue
        cls = CLASS_WORDS.get(word)
        if cls is None:
            pending_multiplier = 1
            continue
        count = pending_multiplier
        pending_multiplier = 1
        for _ in range(count):
            counters[cls] = counters.get(cls, 0) + 1
            name = f"{CLASS_PREFIX[cls]}{counters[cls]}"
            out.append(Mention(name=name, agent_class=cls, char_start=m.start(), char_end=m.end()))
    return out


def _split_clauses(text: str) -> list[tuple[int, int, Optional[str]]]:
    """Return [(start, end, connective_kind_into_this_clause), …]."""
    splits: list[tuple[int, int, str]] = []
    for pat, kind in CLAUSE_SPLITTERS:
        for m in pat.finditer(text):
            splits.append((m.start(), m.end(), kind))
    splits.sort(key=lambda x: x[0])

    # Resolve overlapping splitter regexes by keeping earliest non-overlapping match.
    pruned: list[tuple[int, int, str]] = []
    last_end = -1
    for s, e, k in splits:
        if s < last_end:
            continue
        pruned.append((s, e, k))
        last_end = e

    clauses: list[tuple[int, int, Optional[str]]] = []
    cursor = 0
    incoming_kind: Optional[str] = None
    for s, e, k in pruned:
        if s > cursor:
            clauses.append((cursor, s, incoming_kind))
        cursor = e
        incoming_kind = k
    if cursor < len(text):
        clauses.append((cursor, len(text), incoming_kind))
    return clauses


def _mentions_in(mentions: list[Mention], lo: int, hi: int) -> list[Mention]:
    return [m for m in mentions if lo <= m.char_start < hi]


def _next_mention_after(
    mentions: list[Mention],
    pos: int,
    exclude: Optional[Mention] = None,
) -> Optional[Mention]:
    for m in mentions:
        if m is exclude:
            continue
        if m.char_start >= pos:
            return m
    return None


def _first_other(
    mentions: list[Mention],
    exclude: Mention,
) -> Optional[Mention]:
    for m in mentions:
        if m is not exclude:
            return m
    return None


def extract(text: str) -> QueryFrame:
    text_l = text.lower()
    frame = QueryFrame(text=text)
    mentions = _find_mentions(text_l)
    frame.mentions = mentions
    if not mentions:
        frame.warnings.append("no agent mentions found")
        return frame

    clauses = _split_clauses(text_l)
    if not clauses:
        clauses = [(0, len(text_l), None)]

    last_subject: Optional[Mention] = None
    interval_counter = 0
    current_interval = "I0"
    frame.interval_ids.append(current_interval)
    prev_interval: Optional[str] = None

    for c_idx, (lo, hi, link_kind) in enumerate(clauses):
        clause_text = text_l[lo:hi]
        if link_kind == "before":
            interval_counter += 1
            new_interval = f"I{interval_counter}"
            frame.interval_ids.append(new_interval)
            frame.temporal_links.append(
                TemporalLink(kind="before", a_interval=current_interval, b_interval=new_interval)
            )
            prev_interval = current_interval
            current_interval = new_interval
        elif link_kind == "after":
            interval_counter += 1
            new_interval = f"I{interval_counter}"
            frame.interval_ids.append(new_interval)
            frame.temporal_links.append(
                TemporalLink(kind="before", a_interval=new_interval, b_interval=current_interval)
            )
            prev_interval = current_interval
            current_interval = new_interval

        in_clause = _mentions_in(mentions, lo, hi)
        subject: Optional[Mention] = in_clause[0] if in_clause else last_subject
        if subject is None:
            frame.warnings.append(f"clause {c_idx}: no agent subject available")
            continue

        matched_any = False
        for pat, pred_name, arity in PRED_TEMPLATES:
            m = pat.search(clause_text)
            if m is None:
                continue
            if pred_name in _NEGATABLE_PREDS:
                before = clause_text[:m.start()]
                if _WITHOUT_PRED.search(before):
                    continue
            matched_any = True
            if arity == 1:
                args = [subject.name]
                if pred_name in ("speed_above", "speed_below"):
                    num_m = _NUM_RE.search(m.group(0))
                    if not num_m:
                        num_m = _NUM_RE.search(clause_text[m.end():m.end() + 20])
                    if num_m:
                        args.append(num_m.group(0))
                frame.atoms.append(
                    FrameAtom(predicate=pred_name, args=args, interval_id=current_interval)
                )
            else:
                # arity 2: find the "other" mention. Prefer one that comes
                # after the predicate span; fall back to the next mention in
                # the clause; finally fall back to any other mention.
                pred_abs = lo + m.end()
                other = _next_mention_after(mentions, pred_abs, exclude=subject)
                if other is None:
                    other = _first_other(in_clause, subject)
                if other is None:
                    other = _first_other(mentions, subject)
                if other is None:
                    frame.warnings.append(
                        f"clause {c_idx}: pairwise predicate {pred_name!r} missing second agent"
                    )
                    continue
                frame.atoms.append(
                    FrameAtom(
                        predicate=pred_name,
                        args=[subject.name, other.name],
                        interval_id=current_interval,
                    )
                )
        if not matched_any:
            frame.warnings.append(f"clause {c_idx}: no predicate template matched")

        last_subject = subject

    return frame
