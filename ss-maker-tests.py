from ss_maker_rogs import (
    normalize_text_for_parsing,
    parse_form_responses_from_text,
)

def test_parse_form_responses_basic():
    raw = """
    RESPONSE TO FORM INTERROGATORY NO. 6.7:
    Objection. Responding party answers as follows...

    RESPONSE TO FORM INTERROGATORY NO. 12.1:
    Responding party lacks sufficient information...
    """
    norm = normalize_text_for_parsing(raw)
    resps = parse_form_responses_from_text(norm)
    assert "6.7" in resps
    assert "12.1" in resps
    assert "Objection" in resps["6.7"]