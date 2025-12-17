# --- file: ss_maker_rogs.py ---
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# =========================
# Optional PDF extraction backends
# =========================


def _try_import_pdfplumber():
    try:
        import pdfplumber  # type: ignore

        return pdfplumber
    except Exception:
        return None


def _try_import_pypdf():
    try:
        from pypdf import PdfReader  # type: ignore

        return PdfReader
    except Exception:
        return None


# =========================
# Text extraction
# =========================


def pdf_to_text(pdf_path: str) -> str:
    """
    Best-effort PDF-to-text:
      1) pdfplumber
      2) pypdf extract_text
      3) pdftotext subprocess fallback (-layout)
    Returns raw-ish text. Further cleanup happens in normalize_text_for_parsing().
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    pdfplumber = _try_import_pdfplumber()
    if pdfplumber is not None:
        try:
            chunks: List[str] = []
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
                    chunks.append(t)
            text = "\n\n".join(chunks)
            if text.strip():
                return text
        except Exception:
            pass

    PdfReader = _try_import_pypdf()
    if PdfReader is not None:
        try:
            reader = PdfReader(pdf_path)
            chunks = []
            for p in reader.pages:
                t = p.extract_text() or ""
                chunks.append(t)
            text = "\n\n".join(chunks)
            if text.strip():
                return text
        except Exception:
            pass

    try:
        with tempfile.TemporaryDirectory() as td:
            out_txt = os.path.join(td, "out.txt")
            subprocess.run(["pdftotext", "-layout", pdf_path, out_txt], check=True)
            with open(out_txt, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    except Exception as e:
        raise RuntimeError(f"Unable to extract text from PDF: {pdf_path} ({e})")


# =========================
# Cleanup / normalization
# =========================

_JUNK_LINE_EXACT = {"FSP", "WC", "WN", "HD", "NY", "A", "Ne)", "oH", "Hl", "(6b)"}

_JUNK_LINE_REGEXES = [
    re.compile(r"^\s*\d+\s*$"),  # pleading paper line numbers (standalone digits)
    re.compile(r"^\s*PLAINTIFF[’'`]?S\s+RESPONSES\s+TO\s+DEFENDANT.*$", re.I),
    re.compile(r"^\s*JACOBY\s*&\s*MEYERS.*$", re.I),
    re.compile(r"^\s*\d{3,5}\s+.*Avenue.*Stars.*$", re.I),
    re.compile(r"^\s*Los\s+Angeles,\s+California\s+\d{5}.*$", re.I),
    re.compile(r"^\s*Telephone:\s*\(.*$", re.I),
    re.compile(r"^\s*Facsimile:\s*\(.*$", re.I),
    re.compile(r"^\s*Suite\s+\d+.*$", re.I),
    re.compile(r"^\s*2000\s+Avenue\s+of\s+the\s+Stars.*$", re.I),
]


def normalize_text_for_parsing(raw: str) -> str:
    """
    Converts raw PDF text into a parse-friendly text stream while preserving
    interrogatory subpart structure.

    Goals:
      - Keep meaningful line breaks (especially around (a)(b)(c))
      - Remove known OCR/pleading-paper artifacts
      - Reduce bizarre spacing
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    lines = text.split("\n")
    cleaned: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            cleaned.append("")  # keep paragraph breaks
            continue
        if s in _JUNK_LINE_EXACT:
            continue
        if any(rx.match(s) for rx in _JUNK_LINE_REGEXES):
            continue
        if re.fullmatch(r"[|_]+", s):
            continue
        s = re.sub(r"[ \t]+", " ", s)
        cleaned.append(s)

    out_lines: List[str] = []
    blank_run = 0
    for ln in cleaned:
        if ln.strip() == "":
            blank_run += 1
            if blank_run <= 1:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(ln)

    text2 = "\n".join(out_lines)

    # common OCR issue: "RESPONSE FORM INTERROGATORY" missing "TO"
    text2 = re.sub(
        r"\bRESPONSE\s+FORM\s+INTERROGATORY\b",
        "RESPONSE TO FORM INTERROGATORY",
        text2,
        flags=re.I,
    )
    text2 = re.sub(r"\s+:", ":", text2)
    return text2.strip()


# =========================
# Parsing responses (DISC-001 / SPECIAL)
# =========================

@dataclass
class InterrogatoryPair:
    number: str
    request_text: str
    response_text: str
    kind: str  # "form" or "special"


_FORM_Q_RX = re.compile(
    r"(?im)^\s*FORM\s+INTERROGATORY\s+NO\.?\s*([0-9]+\.[0-9]+)\s*:?\s*$"
)

# Match either "RESPONSE TO FORM INTERROGATORY..." or mistaken "RESPONSE TO REQUEST NO."
_FORM_RESP_RX = re.compile(
    r"(?im)^\s*RESPONSE\s+TO\s+(?:FORM\s+INTERROGATORY|REQUEST)\s+NO\.?\s*([0-9]+\.[0-9]+)\s*:?\s*$"
)

_SPEC_Q_RX = re.compile(
    r"(?im)^\s*SPECIAL\s+INTERROGATORY\s+NO\.?\s*([0-9]+)\s*:?\s*$"
)
_SPEC_RESP_RX = re.compile(
    r"(?im)^\s*RESPONSE\s+TO\s+SPECIAL\s+INTERROGATORY\s+NO\.?\s*([0-9]+)\s*:?\s*$"
)

# Stop reasons from absorbing other global headers
_GLOBAL_STOP_HEADERS_RX = re.compile(
    r"(?im)^\s*(SPECIAL\s+INTERROGATORIES|FORM\s+INTERROGATORIES|REQUESTS?\s+FOR\s+ADMISSIONS|PROOF\s+OF\s+SERVICE|SERVICE\s+LIST|SEPARATE\s+STATEMENT)\b"
)


def _slice_between(text: str, start: int, end: int) -> str:
    return text[start:end].strip()


def parse_form_interrogatory_pairs(text: str) -> Dict[str, InterrogatoryPair]:
    pairs: Dict[str, InterrogatoryPair] = {}
    q_matches = list(_FORM_Q_RX.finditer(text))
    if not q_matches:
        return pairs

    for i, qm in enumerate(q_matches):
        q_num = qm.group(1)
        q_start = qm.end()
        next_qm = q_matches[i + 1] if i + 1 < len(q_matches) else None
        block_end = next_qm.start() if next_qm else len(text)

        # Find the response heading for the same number within this question's block
        resp_match: Optional[re.Match[str]] = None
        for rm in _FORM_RESP_RX.finditer(text, q_start):
            if rm.start() >= block_end:
                break
            if rm.group(1) == q_num:
                resp_match = rm
                break

        if resp_match is None:
            req = _slice_between(text, q_start, block_end)
            pairs[q_num] = InterrogatoryPair(q_num, req, "", "form")
            continue

        req = _slice_between(text, q_start, resp_match.start())

        # Response ends at next FORM response heading (any number) or next FORM interrogatory heading
        # (or end of this block).
        resp_start = resp_match.end()
        response_end = block_end

        # next response heading within block
        rm2 = _FORM_RESP_RX.search(text, resp_start)
        if rm2 and rm2.start() < response_end:
            response_end = min(response_end, rm2.start())

        # also guard against a new question heading (OCR sometimes duplicates)
        qm2 = _FORM_Q_RX.search(text, resp_start)
        if qm2 and qm2.start() < response_end:
            response_end = min(response_end, qm2.start())

        resp = _slice_between(text, resp_start, response_end)

        # De-dup guard: if response contains another "RESPONSE TO ..." heading, trim at first occurrence
        inner = _FORM_RESP_RX.search(resp)
        if inner:
            resp = resp[: inner.start()].strip()

        pairs[q_num] = InterrogatoryPair(q_num, req, resp, "form")

    return pairs


def parse_special_interrogatory_pairs(text: str) -> Dict[str, InterrogatoryPair]:
    pairs: Dict[str, InterrogatoryPair] = {}
    q_matches = list(_SPEC_Q_RX.finditer(text))
    if not q_matches:
        return pairs

    for i, qm in enumerate(q_matches):
        q_num = qm.group(1)
        q_start = qm.end()
        next_qm = q_matches[i + 1] if i + 1 < len(q_matches) else None
        block_end = next_qm.start() if next_qm else len(text)

        resp_match: Optional[re.Match[str]] = None
        for rm in _SPEC_RESP_RX.finditer(text, q_start):
            if rm.start() >= block_end:
                break
            if rm.group(1) == q_num:
                resp_match = rm
                break

        if resp_match is None:
            req = _slice_between(text, q_start, block_end)
            pairs[q_num] = InterrogatoryPair(q_num, req, "", "special")
            continue

        req = _slice_between(text, q_start, resp_match.start())
        resp_start = resp_match.end()
        response_end = block_end

        rm2 = _SPEC_RESP_RX.search(text, resp_start)
        if rm2 and rm2.start() < response_end:
            response_end = min(response_end, rm2.start())

        qm2 = _SPEC_Q_RX.search(text, resp_start)
        if qm2 and qm2.start() < response_end:
            response_end = min(response_end, qm2.start())

        resp = _slice_between(text, resp_start, response_end)

        inner = _SPEC_RESP_RX.search(resp)
        if inner:
            resp = resp[: inner.start()].strip()

        pairs[q_num] = InterrogatoryPair(q_num, req, resp, "special")

    return pairs


# =========================
# Meet & Confer (MC) parsing
# =========================

def extract_mc_text(mc_pdf_path: str) -> str:
    raw = pdf_to_text(mc_pdf_path)
    norm = normalize_text_for_parsing(raw)
    return norm


def _clean_mc_prose(s: str) -> str:
    s = re.sub(r"\s+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _expand_number_token(token: str) -> List[str]:
    """
    Expand tokens like:
      "2.2-2.8" -> ["2.2", ..., "2.8"] (same integer part)
    """
    token = token.strip()
    m = re.fullmatch(r"(\d+)\.(\d+)\s*-\s*(\d+)\.(\d+)", token)
    if m:
        a1, a2, b1, b2 = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        if a1 != b1:
            return [token]  # conservative
        return [f"{a1}.{i}" for i in range(a2, b2 + 1)]
    return [token]


def _parse_nos_list(raw: str) -> List[str]:
    """
    Parses "2.7, 2.8" / "2.2-2.8" / "2.2–2.8" / "2.7 and 2.8" into a list of strings.
    """
    s = raw.replace("–", "-")
    s = re.sub(r"\band\b", ",", s, flags=re.I)
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out: List[str] = []
    for p in parts:
        out.extend(_expand_number_token(p))
    seen = set()
    final = []
    for x in out:
        if x not in seen:
            seen.add(x)
            final.append(x)
    return final


def parse_mc_for_form_interrogatories(mc_text: str) -> Tuple[str, Dict[str, str], List[str]]:
    """
    Returns:
      general_standard: string
      specific_map: dict num -> deficiency paragraph(s)
      allowed_authorities: list of literal citations extracted from mc_text
    """
    if not mc_text:
        return "", {}, []

    t = mc_text

    # Extract authorities literally appearing (simple heuristic: case names "v." and "Code of Civil Procedure ..." etc.)
    authorities: List[str] = []
    for m in re.finditer(r"\b[A-Z][A-Za-z&.\- ]+ v\. [A-Z][A-Za-z&.\- ]+(?:\s*\(\d{4}\))?(?:\s*\d+\s*Cal\.[A-Za-z0-9.\s]*\d+)?", t):
        authorities.append(m.group(0).strip())
    for m in re.finditer(r"\bCode of Civil Procedure\s*§+\s*[0-9.]+(?:\s*-\s*[0-9.]+)?", t, flags=re.I):
        authorities.append(m.group(0).strip())
    # De-dupe
    seen = set()
    allowed_authorities = []
    for a in authorities:
        if a not in seen:
            seen.add(a)
            allowed_authorities.append(a)

    # Narrow to FORM INTERROGATORIES section if possible
    form_start = re.search(r"(?i)\bFORM\s+INTERROGATORIES\b", t)
    if not form_start:
        return "", {}, allowed_authorities
    t_form = t[form_start.end():]

    # Cut off at SPECIAL INTERROGATORIES if present
    spec_start = re.search(r"(?i)\bSPECIAL\s+INTERROGATORIES\b", t_form)
    if spec_start:
        t_form = t_form[:spec_start.start()]

    t_form = _clean_mc_prose(t_form)

    general = ""
    m_gen = re.search(
        r"(?is)(Form\s+Interrogatories\s+are\s+designed.*?)(?=\n\s*(In\s+this\s+matter|No\.|Nos\.)\b)",
        t_form,
    )
    if m_gen:
        general = _clean_mc_prose(m_gen.group(1))

    specific_map: Dict[str, str] = {}

    # "No. 2.8 ..." / "Nos. 2.2-2.8 ..." blocks
    block_rx = re.compile(
        r"(?is)\n\s*(Nos?\.\s*([0-9][0-9\.\,\-\sand–]+))\s+(.*?)(?=\n\s*(Nos?\.)\s*[0-9]|$)"
    )
    for bm in block_rx.finditer("\n" + t_form):
        heading = bm.group(2).strip()
        body = bm.group(3).strip()
        nums = _parse_nos_list(heading)
        body_clean = _clean_mc_prose(body)
        for n in nums:
            if "." in n and n not in specific_map:
                specific_map[n] = body_clean

    block_rx2 = re.compile(
        r"(?is)\n\s*No\.\s*([0-9]+\.[0-9]+)\s+(.*?)(?=\n\s*No\.\s*[0-9]+\.[0-9]+|\n\s*Nos?\.\s*[0-9]|$)"
    )
    for bm in block_rx2.finditer("\n" + t_form):
        n = bm.group(1).strip()
        body = _clean_mc_prose(bm.group(2).strip())
        if n not in specific_map:
            specific_map[n] = body

    return general, specific_map, allowed_authorities


def adapt_mc_specific_to_court(num: str, mc_specific: str) -> str:
    """
    Light adaptation from "letter voice" to "separate statement / court voice".
    No aggressive rewriting; removes "please" phrasing and "we/you" references.
    """
    s = mc_specific.strip()
    if not s:
        return ""

    s = re.sub(r"\bPlease\b", "Plaintiff must", s, flags=re.I)
    s = re.sub(r"\bwe\s+(?:are\s+)?writing\s+to\s+meet\s+and\s+confer.*?\.", "", s, flags=re.I)
    s = re.sub(r"\bwe\s+believe\b", "Defendant contends", s, flags=re.I)
    s = re.sub(r"\bwe\s+request\b", "Defendant seeks", s, flags=re.I)
    s = re.sub(r"\byour\s+firm\b", "Plaintiff's counsel", s, flags=re.I)
    s = re.sub(r"\byou\s+are\b", "Plaintiff is", s, flags=re.I)
    if not re.search(rf"(?i)\b(Form\s+Interrogatory\s+No\.\s*{re.escape(num)}|No\.\s*{re.escape(num)})\b", s):
        s = f"Form Interrogatory No. {num}: {s}"
    s = s.replace("–", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


# =========================
# LLM integration (optional)
# =========================

def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _load_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception:
        return {}


def _save_json(path: str, obj: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, path)


def _openai_chat(model: str, messages: List[Dict[str, str]]) -> str:
    """
    Uses OpenAI if OPENAI_API_KEY is set and openai package is installed.
    Supports both new and old SDK layouts.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    # Prefer new SDK: from openai import OpenAI
    try:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(model=model, messages=messages)
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        pass

    # Fallback old SDK: import openai; openai.ChatCompletion.create
    try:
        import openai  # type: ignore

        openai.api_key = api_key
        resp = openai.ChatCompletion.create(model=model, messages=messages)
        return (resp["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        raise RuntimeError(f"OpenAI call failed: {e}")


def llm_extract_reasons(
    *,
    model: str,
    pair: InterrogatoryPair,
    mc_general: str,
    mc_specific: str,
    allowed_authorities: List[str],
    cache: Optional[Dict[str, Any]],
    cache_key: str,
) -> Dict[str, str]:
    """
    Returns dict with keys:
      general (may be empty)
      specific (may be empty)
    Must not invent authorities: prompt enforces quoting only from provided text.
    """
    if cache is not None and cache_key in cache:
        cached = cache.get(cache_key, {})
        if isinstance(cached, dict) and "general" in cached and "specific" in cached:
            return {"general": str(cached.get("general", "")), "specific": str(cached.get("specific", ""))}

    # Provide minimal but explicit instruction re: authorities.
    sys_prompt = (
        "You are assisting drafting a California discovery separate statement section.\n"
        "STRICT RULES:\n"
        "1) Do not add or invent any statutes, cases, treatises, jury instructions, or authorities.\n"
        "2) You may ONLY cite authorities that literally appear in the provided meet-and-confer text.\n"
        "3) If an authority does not appear, do not cite it.\n"
        "4) Preserve interrogatory numbers exactly as written (e.g., 'No. 6.7').\n"
        "5) Do not mention 'SPECIAL INTERROGATORIES' unless the interrogatory is special.\n"
        "Output JSON with keys: general, specific.\n"
    )

    user = {
        "role": "user",
        "content": (
            f"Interrogatory number: {pair.number}\n"
            f"Request text:\n{pair.request_text.strip()}\n\n"
            f"Response text:\n{pair.response_text.strip()}\n\n"
            f"Meet-and-confer general standard (may be empty):\n{mc_general.strip()}\n\n"
            f"Meet-and-confer interrogatory-specific discussion for this number (may be empty):\n{mc_specific.strip()}\n\n"
            f"Authorities literally found in meet-and-confer text (do not add others):\n"
            + "\n".join(f"- {a}" for a in allowed_authorities[:80])
            + "\n\nTask:\n"
            "Draft (A) a concise general-standard paragraph suitable for a separate statement, derived from the meet-and-confer general standard;\n"
            "and (B) a concise interrogatory-specific paragraph grounded in the request/response and the meet-and-confer specific discussion.\n"
            "If the meet-and-confer specific discussion is empty, still draft a specific paragraph grounded in the request/response WITHOUT adding new authorities.\n"
            "Return JSON only."
        ),
    }

    txt = _openai_chat(model=model, messages=[{"role": "system", "content": sys_prompt}, user])

    # Parse JSON robustly
    out: Dict[str, str] = {"general": "", "specific": ""}
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            out["general"] = str(obj.get("general", "") or "")
            out["specific"] = str(obj.get("specific", "") or "")
    except Exception:
        # fallback: treat entire output as specific
        out["specific"] = txt.strip()

    if cache is not None:
        cache[cache_key] = out
    return out


# =========================
# Reasons section builder (fixed order)
# =========================

_HARDCODED_RULE = (
    "Each answer to an interrogatory must be as complete and straightforward as the information reasonably available to the responding party permits, "
    "and if an interrogatory cannot be answered completely, it must be answered to the extent possible. (Code Civ. Proc., § 2030.220.) "
    "Objections must be stated with specificity and, if only part of an interrogatory is objectionable, the remainder must be answered. "
    "(Code Civ. Proc., § 2030.240.) The Court may compel further verified responses where an answer is evasive or incomplete, "
    "or where an objection is without merit or too general. (Code Civ. Proc., § 2030.300(a).) "
    "Failure to provide responsive information and asserting unmeritorious objections without substantial justification constitutes a misuse of the discovery process. "
    "(Code Civ. Proc., § 2023.010.)"
)

_CONCLUSION_SENTENCE_TPL = (
    "Plaintiff’s response to Form Interrogatory No. {num} is incomplete and/or evasive. A further verified response must be ordered."
)


def build_reasons_paragraphs(
    pair: InterrogatoryPair,
    mc_general: str,
    mc_specific_map: Dict[str, str],
    *,
    use_llm: bool,
    model: str,
    allowed_authorities: List[str],
    cache: Optional[Dict[str, Any]],
) -> List[str]:
    """
    Returns a list of paragraphs in the required order:
      (1) Hard-coded statutory paragraph
      (2) General legal standard from M&C (or LLM-derived from it)
      (3) Interrogatory-specific reasons from M&C (or LLM-derived)
      (4) Concluding sentence (fixed)
    """
    paras: List[str] = []
    paras.append(_HARDCODED_RULE)

    mc_specific = mc_specific_map.get(pair.number, "").strip()

    if use_llm:
        cache_key = _sha256(
            f"v1|{model}|{pair.number}|{pair.kind}|{pair.request_text}|{pair.response_text}|{mc_general}|{mc_specific}|{','.join(allowed_authorities)}"
        )
        llm_out = llm_extract_reasons(
            model=model,
            pair=pair,
            mc_general=mc_general,
            mc_specific=mc_specific,
            allowed_authorities=allowed_authorities,
            cache=cache,
            cache_key=cache_key,
        )
        gen = llm_out.get("general", "").strip()
        spec = llm_out.get("specific", "").strip()
        if gen:
            paras.append(gen)
        elif mc_general.strip():
            paras.append(mc_general.strip())

        if spec:
            # Ensure we don't accidentally bleed into other sections by removing any global headers that appear
            spec = _GLOBAL_STOP_HEADERS_RX.split(spec)[0].strip()
            paras.append(spec)
        elif mc_specific:
            paras.append(adapt_mc_specific_to_court(pair.number, mc_specific))
        else:
            paras.append(
                f"Here, Plaintiff’s response to Form Interrogatory No. {pair.number} is incomplete and/or evasive and must be supplemented with a code-compliant narrative response."
            )
    else:
        if mc_general.strip():
            paras.append(mc_general.strip())
        if mc_specific:
            paras.append(adapt_mc_specific_to_court(pair.number, mc_specific))
        else:
            resp = (pair.response_text or "").strip()
            if not resp:
                paras.append("Here, Plaintiff provided no substantive response and must serve a further verified response.")
            else:
                paras.append(
                    f"Here, Plaintiff’s response to Form Interrogatory No. {pair.number} is incomplete and/or evasive and must be supplemented with a code-compliant narrative response."
                )

    paras.append(_CONCLUSION_SENTENCE_TPL.format(num=pair.number))

    paras = [re.sub(r"\s+", " ", p).strip() for p in paras if p and p.strip()]
    return paras


# =========================
# Output (DOCX)
# =========================

def _add_bold_heading(doc, text: str):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    return p


def _add_text_block(doc, text: str, keep_line_breaks: bool = True):
    """
    Adds text as paragraphs. If keep_line_breaks=True, blank lines split paragraphs,
    and single newlines that look like subparts are kept as separate paragraphs.
    """
    if not text or not text.strip():
        doc.add_paragraph("")
        return
    t = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    blocks = re.split(r"\n\s*\n", t)
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if keep_line_breaks:
            lines = [ln.strip() for ln in b.split("\n") if ln.strip()]
            buffer: List[str] = []
            for ln in lines:
                if re.match(r"^\([a-z]\)\s*", ln, flags=re.I) or re.match(r"^\([0-9]+\)\s*", ln) or re.match(
                    r"^[a-zA-Z0-9]+\.\s+", ln
                ):
                    if buffer:
                        doc.add_paragraph(" ".join(buffer).strip())
                        buffer = []
                    doc.add_paragraph(ln)
                else:
                    buffer.append(ln)
            if buffer:
                doc.add_paragraph(" ".join(buffer).strip())
        else:
            doc.add_paragraph(re.sub(r"\s+", " ", b).strip())


def write_docx(
    output_path: str,
    requested_nums: List[str],
    form_pairs: Dict[str, InterrogatoryPair],
    spec_pairs: Dict[str, InterrogatoryPair],
    mc_general: str,
    mc_specific_map: Dict[str, str],
    *,
    use_llm: bool,
    model: str,
    allowed_authorities: List[str],
    cache: Optional[Dict[str, Any]],
) -> None:
    try:
        from docx import Document  # type: ignore
        from docx.shared import Pt  # type: ignore
    except Exception as e:
        raise RuntimeError(f"python-docx is required to write .docx output: {e}")

    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = Pt(23.15)
    style.paragraph_format.space_after = Pt(0)

    _add_bold_heading(doc, "SEPARATE STATEMENT (CRC 3.1345)")
    doc.add_paragraph("RE: MOTION TO COMPEL FURTHER RESPONSES")
    doc.add_paragraph("")

    missing: List[str] = []

    for num in requested_nums:
        is_form = "." in num
        if is_form:
            pair = form_pairs.get(num)
            if not pair:
                missing.append(num)
                pair = InterrogatoryPair(num, "", "", "form")

            _add_bold_heading(doc, f"FORM INTERROGATORY NO. {num}:")
            req = pair.request_text.strip() if pair.request_text.strip() else "[NOT FOUND]"
            _add_text_block(doc, req, keep_line_breaks=True)
            doc.add_paragraph("")

            _add_bold_heading(doc, f"RESPONSE TO FORM INTERROGATORY NO. {num}:")
            resp = pair.response_text.strip() if pair.response_text.strip() else "[NOT FOUND]"
            # No duplicated RESPONSE blocks: sanitize if response accidentally includes another response heading.
            resp = _FORM_RESP_RX.split(resp)[0].strip() if _FORM_RESP_RX.search(resp) else resp
            _add_text_block(doc, resp, keep_line_breaks=True)
            doc.add_paragraph("")

            _add_bold_heading(doc, "REASONS WHY THE COURT SHOULD COMPEL A FURTHER RESPONSE:")
            paras = build_reasons_paragraphs(
                pair,
                mc_general,
                mc_specific_map,
                use_llm=use_llm,
                model=model,
                allowed_authorities=allowed_authorities,
                cache=cache,
            )
            for ptxt in paras:
                _add_text_block(doc, ptxt, keep_line_breaks=False)
            doc.add_paragraph("")
            doc.add_paragraph("")
        else:
            pair = spec_pairs.get(num)
            if not pair:
                missing.append(num)
                pair = InterrogatoryPair(num, "", "", "special")

            _add_bold_heading(doc, f"SPECIAL INTERROGATORY NO. {num}:")
            req = pair.request_text.strip() if pair.request_text.strip() else "[NOT FOUND]"
            _add_text_block(doc, req, keep_line_breaks=True)
            doc.add_paragraph("")

            _add_bold_heading(doc, f"RESPONSE TO SPECIAL INTERROGATORY NO. {num}:")
            resp = pair.response_text.strip() if pair.response_text.strip() else "[NOT FOUND]"
            resp = _SPEC_RESP_RX.split(resp)[0].strip() if _SPEC_RESP_RX.search(resp) else resp
            _add_text_block(doc, resp, keep_line_breaks=True)
            doc.add_paragraph("")

            _add_bold_heading(doc, "REASONS WHY THE COURT SHOULD COMPEL A FURTHER RESPONSE:")
            # For specials, still use same builder but conclusion sentence references Form Interrogatory;
            # keep conservative: don't generate special reasons unless you expand requirements.
            paras = build_reasons_paragraphs(
                pair,
                mc_general,
                mc_specific_map,
                use_llm=use_llm,
                model=model,
                allowed_authorities=allowed_authorities,
                cache=cache,
            )
            for ptxt in paras:
                _add_text_block(doc, ptxt, keep_line_breaks=False)
            doc.add_paragraph("")
            doc.add_paragraph("")

    if missing:
        doc.add_paragraph("—" * 40)
        _add_bold_heading(doc, "PARSER WARNINGS (for your review):")
        doc.add_paragraph(
            "The following interrogatories were requested but were not confidently found in the responses text extraction: "
            + ", ".join(missing)
            + "."
        )
        doc.add_paragraph(
            "If these are present in the PDF, the issue is almost always OCR/layout. Re-OCR the responses PDF (or export as text-based PDF) and re-run."
        )

    doc.save(output_path)


# =========================
# CLI / main
# =========================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="ss_maker_rogs.py")
    ap.add_argument("--template", default=None, help="Optional. Style only; currently ignored.")
    ap.add_argument("--responses", required=True, help="Path to responses PDF (required).")
    ap.add_argument("--mc", required=True, help="Path to meet-and-confer PDF (required).")
    ap.add_argument("--output", required=True, help="Output .docx path")
    ap.add_argument(
        "--interrogatory-nums",
        nargs="+",
        required=True,
        help="Interrogatory numbers, e.g. 2.8 6.5 6.7 12.1 17.1 (use integers for SPECIAL).",
    )
    ap.add_argument(
        "--discovery-type",
        default="rogs",
        choices=["rogs", "special", "both"],
        help="Discovery type (rogs|special|both).",
    )
    ap.add_argument("--model", default="gpt-4.1", help="OpenAI model (default gpt-4.1)")
    ap.add_argument("--no-llm", action="store_true", help="Disable LLM; use heuristic extraction only.")
    ap.add_argument("--cache-json", default=None, help="Optional path to JSON cache for LLM outputs.")
    ap.add_argument("--debug-dump", action="store_true", help="Print debug info.")
    ap.add_argument("--self-check", action="store_true", help="Run self-check (py_compile + unit tests).")
    return ap.parse_args(argv)


def _self_check() -> int:
    # 1) py_compile
    import py_compile

    try:
        py_compile.compile(__file__, doraise=True)
    except Exception as e:
        print(f"[self-check] py_compile failed: {e}", file=sys.stderr)
        return 2

    # 2) unittest
    try:
        import unittest

        loader = unittest.TestLoader()
        suite = loader.discover("tests")
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        return 0 if result.wasSuccessful() else 3
    except Exception as e:
        print(f"[self-check] unittest failed: {e}", file=sys.stderr)
        return 4


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)

    if args.self_check:
        raise SystemExit(_self_check())

    requested_nums = [n.strip() for n in args.interrogatory_nums if n and n.strip()]
    if not requested_nums:
        raise SystemExit("No interrogatory numbers provided.")

    # Enforce "no motion input" rule: no flag, no usage.

    # Extract responses
    raw_resp = pdf_to_text(args.responses)
    norm_resp = normalize_text_for_parsing(raw_resp)

    form_pairs = parse_form_interrogatory_pairs(norm_resp)
    want_special = args.discovery_type in ("special", "both") or any("." not in n for n in requested_nums)
    spec_pairs = parse_special_interrogatory_pairs(norm_resp) if want_special else {}

    # Extract MC
    mc_text = extract_mc_text(args.mc)
    mc_general, mc_specific_map, allowed_authorities = parse_mc_for_form_interrogatories(mc_text)

    use_llm = (not args.no_llm) and bool(os.environ.get("OPENAI_API_KEY", "").strip())

    cache: Optional[Dict[str, Any]] = None
    cache_path = args.cache_json
    if cache_path:
        cache = _load_json(cache_path)

    if args.debug_dump:
        print("[DBG] responses_pdf:", args.responses)
        print("[DBG] extracted length:", len(norm_resp))
        print("[DBG] FORM pairs found:", len(form_pairs))
        print("[DBG] SPECIAL pairs found:", len(spec_pairs))
        print("[DBG] MC general found:", bool(mc_general), "MC specifics:", len(mc_specific_map))
        print("[DBG] LLM enabled:", use_llm, "model:", args.model)
        print("[DBG] allowed authorities extracted:", len(allowed_authorities))
        for n in requested_nums:
            if "." in n:
                print(f"[DBG] has FORM {n}:", n in form_pairs, "| has MC specific:", n in mc_specific_map)
            else:
                print(f"[DBG] has SPECIAL {n}:", n in spec_pairs)

    if len(form_pairs) == 0 and (not want_special or len(spec_pairs) == 0):
        has_form_word = bool(re.search(r"(?i)\bFORM\s+INTERROGATORY\b", norm_resp))
        has_response_word = bool(re.search(r"(?i)\bRESPONSE\b", norm_resp))
        msg = (
            "Failed to parse any interrogatory/response pairs from the responses document.\n\n"
            f"Diagnostic:\n"
            f" - Found 'FORM INTERROGATORY' anywhere in extracted text? {has_form_word}\n"
            f" - Found 'RESPONSE' anywhere in extracted text? {has_response_word}\n\n"
            "This almost always means the PDF text extraction/OCR is too corrupted for heading-based parsing.\n"
            "Fix: re-OCR the responses PDF (or export as text-based PDF), then re-run. Also run with --debug-dump.\n"
        )
        raise RuntimeError(msg)

    write_docx(
        output_path=args.output,
        requested_nums=requested_nums,
        form_pairs=form_pairs,
        spec_pairs=spec_pairs,
        mc_general=mc_general,
        mc_specific_map=mc_specific_map,
        use_llm=use_llm,
        model=args.model,
        allowed_authorities=allowed_authorities,
        cache=cache,
    )

    if cache_path and cache is not None:
        _save_json(cache_path, cache)

    print(f"[i] Wrote: {args.output}")
    print("[i] Meet-and-confer parsing: ENABLED")
    print(f"[i] LLM: {'ENABLED' if use_llm else 'DISABLED'}")


if __name__ == "__main__":
    main()
```

```text
# --- file: requirements.txt ---
python-docx>=1.1.2
pypdf>=5.0.0
pdfplumber>=0.11.0
openai>=1.40.0
```

```python
# --- file: tests/test_parsing.py ---
import unittest

from ss_maker_rogs import (
    normalize_text_for_parsing,
    parse_form_interrogatory_pairs,
    parse_mc_for_form_interrogatories,
)


class TestParsing(unittest.TestCase):
    def test_parse_form_pairs_basic_and_no_dup_response(self):
        sample = """
FORM INTERROGATORIES

FORM INTERROGATORY NO. 6.7:
Has any HEALTH CARE PROVIDER advised that you may require future or additional
treatment for any injuries that you attribute to the INCIDENT?
(a) name and ADDRESS
(b) complaints
(c) nature duration estimated cost

RESPONSE FORM INTERROGATORY NO. 6.7:
Objection. Seeks premature disclosure of expert opinion.
Yes. For ongoing back pain, Ian Dworkin MD recommends a Spinal Cord Stimulator Trial/Implant.

FORM INTERROGATORY NO. 7.1:
Do you attribute loss of income?

RESPONSE TO FORM INTERROGATORY NO. 7.1:
No.

RESPONSE TO FORM INTERROGATORY NO. 6.7:
THIS SHOULD NOT BLEED INTO 6.7 RESPONSE.
"""
        norm = normalize_text_for_parsing(sample)
        pairs = parse_form_interrogatory_pairs(norm)
        self.assertIn("6.7", pairs)
        self.assertIn("7.1", pairs)
        self.assertIn("Ian Dworkin", pairs["6.7"].response_text)
        # Ensure duplicated response heading doesn't get included
        self.assertNotIn("THIS SHOULD NOT BLEED", pairs["6.7"].response_text)

    def test_mc_parsing_general_and_specific(self):
        mc = """
FORM INTERROGATORIES
Form Interrogatories are designed to obtain the factual bases of a party’s claims and defenses.

In this matter, several responses are deficient.

No. 6.7 requests that Plaintiff identify all recommendations for future medical care made by healthcare providers,
including the nature and estimated cost of such treatment. Plaintiff objected that the request seeks premature disclosure
of expert opinion. These objections are improper.

SPECIAL INTERROGATORIES
No. 31 This interrogatory...
"""
        general, specific_map, authorities = parse_mc_for_form_interrogatories(normalize_text_for_parsing(mc))
        self.assertTrue(general.startswith("Form Interrogatories are designed"))
        self.assertIn("6.7", specific_map)
        self.assertIn("future medical care", specific_map["6.7"])
        # Ensure it doesn't include special section
        self.assertNotIn("Special Interrogatories", specific_map["6.7"])
        self.assertIsInstance(authorities, list)

    def test_preserve_interrogatory_number_in_text(self):
        # Ensure normalization doesn't strip "No. 6.7"
        s = "Plaintiff’s response to Form Interrogatory No. 6.7 is incomplete."
        norm = normalize_text_for_parsing(s)
        self.assertIn("No. 6.7", norm)


if __name__ == "__main__":
    unittest.main()