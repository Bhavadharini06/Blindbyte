#normalize_text.py
import re
import unicodedata

ARTICLE_BREAK = "---"

_ABBREV = {
    r"\bProf\.": "Professor",
    r"\bSt\.":   "Saint",
    r"\bAve\.":  "Avenue",
    r"\bRd\.":   "Road",
    r"\bBldg\.": "Building",
    r"\bDept\.": "Department",
    r"\bGovt\.": "Government",
    r"\bvs\.":   "versus",
    r"\betc\.":  "etcetera",
    r"\bi\.e\.": "that is",
    r"\be\.g\.": "for example",
}

_NOISE_TOKENS = {
    "{M)", "(M)", "{m)", "a-", "|", "~", "\\", "/",
}

_FUSED_CITIES = [
    (re.compile(r"\bNEWDELHI\b",         re.IGNORECASE), "New Delhi"),
    (re.compile(r"\bNEWMUMBAI\b",        re.IGNORECASE), "Navi Mumbai"),
    (re.compile(r"\bNEWYORK\b",          re.IGNORECASE), "New York"),
    (re.compile(r"\bLOSANGELES\b",       re.IGNORECASE), "Los Angeles"),
    (re.compile(r"\bSANFRANCISCO\b",     re.IGNORECASE), "San Francisco"),
    (re.compile(r"\bWASHINGTONDC\b",     re.IGNORECASE), "Washington DC"),
    (re.compile(r"\bKUALALUMPUR\b",      re.IGNORECASE), "Kuala Lumpur"),
    (re.compile(r"\bJAIPRAKASH\b",       re.IGNORECASE), "Jaiprakash"),
    (re.compile(r"\bADANIPORTS\b",       re.IGNORECASE), "Adani Ports"),
    (re.compile(r"\bADANIPOWER\b",       re.IGNORECASE), "Adani Power"),
    (re.compile(r"\bADANIENTERPRISES\b", re.IGNORECASE), "Adani Enterprises"),
]

_LEADING_JUNK   = re.compile(r"^[^A-Za-z0-9\"'(\u201c\u2018]{1,6}")
_DUP_CITY_RE    = re.compile(r"\b(New Delhi|Bengaluru|Mumbai)\s+\1\b", re.IGNORECASE)
_LONE_CHAR_RE   = re.compile(r"(?m)^\s*[a-z]\s*$")
_ORDINAL_RE     = re.compile(r"(\d+)\s+(st|nd|rd|th)\b", re.IGNORECASE)
_POSSESSIVE_RE  = re.compile(r"(\b[A-Za-z]+'s)([A-Za-z])")
_PLURAL_POSS_RE = re.compile(r"(\b[A-Za-z]{3,}s')([A-Za-z])")
_CONTRACTION_RE = re.compile(r"(\b[A-Za-z]+(?:n't|'re|'ve|'ll|'m|'t|'d))([A-Za-z])")
_HEADING_RE     = re.compile(
    r"^((?:[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){1,7}))\s+([A-Z][a-z].*)", re.DOTALL)
_VOWELS         = set("aeiouAEIOU")

_KEEP_SHORT = {
    "I", "A", "OK", "US", "UK", "UN", "EU", "AI", "IT",
    "PM", "CM", "MP", "CPI", "UDF", "LDF", "SC", "ST", "HC", "BC",
    "ED", "UP", "SP", "DY", "JS", "NO", "MK", "IG", "DG", "GP", "DC",
    "DM", "BS", "LS", "RS", "CJ", "AG", "SG", "SS", "GK", "RK", "SK",
    "IN", "ON", "AT", "TO", "OF", "BY", "OR", "IF", "AS", "DO", "GO",
    "SO", "BE", "AN", "HE", "ME", "MY", "WE", "IS", "AM", "FIR", "DVAC",
    "MW", "KW", "GW", "KV", "KM",
}

_PRONOUN_ACRONYM_CONFLICTS = {
    "it", "us", "in", "on", "at", "as", "an", "am", "is", "be", "do", "go",
    "so", "or", "if", "me", "my", "we", "he", "no", "up", "by", "of", "to",
}

_ALL_CAPS_RE = re.compile(r'\b[A-Z]{2,8}\b')

_RUPEE_RESTORE_RE = re.compile(
    r'(?:'
    r'rupees\s+'
    r'|Rs\.?\s*'
    r'|R[sS]\s+'
    r'|(?<!\w)[z`|tT7£€¥%](?=\s*\d[\d,]*)'
    r')(\d[\d,]*)',
    re.IGNORECASE
)

_UNIT_SPACE_RE = [
    (re.compile(r'(\d)\s*MW\b'),                    r'\1 MW'),
    (re.compile(r'(\d)\s*KW\b'),                    r'\1 KW'),
    (re.compile(r'(\d)\s*GW\b'),                    r'\1 GW'),
    (re.compile(r'(\d)\s*KV\b'),                    r'\1 KV'),
    (re.compile(r'(\d)\s*KM\b'),                    r'\1 KM'),
    (re.compile(r'(\d)\s*crore\b',  re.IGNORECASE), r'\1 crore'),
    (re.compile(r'(\d)\s*lakh\b',   re.IGNORECASE), r'\1 lakh'),
    (re.compile(r'(\d)\s*per\s*cent\b', re.IGNORECASE), r'\1 per cent'),
]

_MIXED_CASE_ACRONYMS = re.compile(
    r'\b(BC|Cc|Ci|BCci|Cci|bcci|BCCi)\b'
)

_COMMON_V_Y_WORDS = {
    "royal": "royal",
    "roval": "royal",
    "rovally": "royally",
}


def _fix_ocr_char_errors(text):
    def fix_mixed_acronym(m):
        tok   = m.group(0)
        upper = tok.upper()
        if upper in ('BCCI', 'ICC', 'BCG', 'BCC'):
            return upper
        return tok
    text = _MIXED_CASE_ACRONYMS.sub(fix_mixed_acronym, text)

    def fix_v_y(m):
        word  = m.group(0)
        lower = word.lower()
        if lower in _COMMON_V_Y_WORDS:
            replacement = _COMMON_V_Y_WORDS[lower]
            if word[0].isupper():
                return replacement[0].upper() + replacement[1:]
            return replacement
        return word
    text = re.sub(r'\bRo[vy]al\b', fix_v_y, text, flags=re.IGNORECASE)

    text = re.sub(r'\bBCci\b', 'BCCI', text)
    text = re.sub(r'\bBcCI\b', 'BCCI', text)
    text = re.sub(r'\bBcci\b', 'BCCI', text)

    return text


def _strip_ocr_artifacts(text):
    return "\n".join(_LEADING_JUNK.sub("", line).strip() for line in text.splitlines())


def _unicode_normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", ", ").replace("\u2013", " to ")
    text = text.replace("\u2026", "...")
    text = re.sub(r"[\u2022\u2023\u25e6\u2043\u2219]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text


def _recover_currency(text):
    text = _RUPEE_RESTORE_RE.sub(r'₹\1', text)
    text = re.sub(r'₹\s+(\d)', r'₹\1', text)
    text = re.sub(r'  +', ' ', text)
    return text


def _fix_units(text):
    for pattern, replacement in _UNIT_SPACE_RE:
        text = pattern.sub(replacement, text)
    return text


def _fix_city_fusions(text):
    for pattern, replacement in _FUSED_CITIES:
        text = pattern.sub(replacement, text)
    return text


def _fix_punctuation_merges(text):
    text = _POSSESSIVE_RE.sub(r"\1 \2", text)
    text = _PLURAL_POSS_RE.sub(r"\1 \2", text)
    text = _CONTRACTION_RE.sub(r"\1 \2", text)
    text = re.sub(r"([,;:])([A-Za-z])",              r"\1 \2",   text)
    text = re.sub(r"([.!?])([A-Za-z])",              r"\1 \2",   text)
    text = re.sub(r'([A-Za-z])(["\u201c])([A-Z])',   r"\1 \2\3", text)
    text = re.sub(r'(["\u201d\u2019])([A-Za-z])',    r"\1 \2",   text)
    text = re.sub(r'(["\u201c])\s+([A-Za-z])',       r"\1\2",    text)
    text = _ORDINAL_RE.sub(r"\1\2", text)
    text = re.sub(r"([A-Za-z])(\d)",                 r"\1 \2",   text)
    text = re.sub(r"(\d{4})s\b", lambda m: m.group(0), text)
    text = re.sub(r"(\d)\s+s\b",                     r"\1s",     text)
    text = re.sub(r"(\d)([A-Za-z])(?!s\b)",          r"\1 \2",   text)
    text = re.sub(r"(\d),\s+(\d{2,3})\b",            r"\1,\2",   text)
    text = re.sub(r"  +",                             " ",        text)
    return text


def _clean_noise_tokens(text):
    cleaned = []
    for line in text.splitlines():
        line   = re.sub(r"<([A-Za-z])",       r"\1",  line)
        line   = re.sub(r"_([A-Za-z])",       r" \1", line)
        line   = re.sub(r"([A-Za-z])_",       r"\1",  line)
        line   = re.sub(r"(?<=\w) \. (?=\w)", " ",    line)
        line   = re.sub(r"^[.\-_]+\s*",       "",     line).strip()
        tokens = line.split()
        tokens = [t for t in tokens if t not in _NOISE_TOKENS]
        tokens = [
            t for t in tokens
            if not (len(t) <= 2 and t.isupper() and t not in _KEEP_SHORT and not t.isdigit())
            or re.match(r'^[A-Z]\.$', t)
            or re.match(r'^([A-Z]\.){2,}$', t)
        ]
        cleaned.append(" ".join(tokens).strip())
    return "\n".join(cleaned)


def _restore_caps_tokens(text):
    def _fix(m):
        tok   = m.group(0)
        lower = tok.lower()
        if lower in _PRONOUN_ACRONYM_CONFLICTS:
            return tok
        return tok.upper()
    return _ALL_CAPS_RE.sub(_fix, text)


def _smooth_punctuation(text):
    text = re.sub(r"([.!?])([A-Za-z])",     r"\1 \2", text)
    text = re.sub(r"\s[({)\[\]}\|\\=~]+\s", " ",      text)
    text = re.sub(r"  +",                   " ",       text)
    text = re.sub(r"\ba-\s+",              "a ",      text)
    text = re.sub(r"\bCpi\s*\([{]?[Mm][)}]\)", "CPI(M)", text)
    text = re.sub(r"\bCPI\s*\([{]?[Mm][)}]\)", "CPI(M)", text)
    text = re.sub(r"\s+-\s+",              " ",       text)
    text = re.sub(r"\(([A-Z]{2,5})\b(?!\))", r"(\1)", text)
    return text.strip()


def _expand_abbreviations(text):
    for pattern, replacement in _ABBREV.items():
        text = re.sub(pattern, replacement, text)
    return text


def _expand_numbers(text):
    text = re.sub(r"(\d),(\d{3})\b",  r"\1\2",       text)
    text = re.sub(r"₹\s*(\d)",        r"rupees \1",  text)
    text = re.sub(r"\$\s*",           "dollars ",    text)
    text = re.sub(r"(\d)\s*%",        r"\1 percent", text)
    text = re.sub(r"\bNo\.\s*(\d)",   r"number \1",  text)
    text = re.sub(r"(\d)\s+crore\b",  r"\1 crore",   text, flags=re.IGNORECASE)
    text = re.sub(r"(\d)\s+lakh\b",   r"\1 lakh",    text, flags=re.IGNORECASE)
    text = re.sub(r"(\d)\s+MW\b",     r"\1 megawatt", text)
    text = re.sub(r"(\d)\s+KW\b",     r"\1 kilowatt", text)
    text = re.sub(r"(\d)\s+GW\b",     r"\1 gigawatt", text)
    return text


def _normalize_punctuation(text):
    text = re.sub(r"\.{3,}",            "...", text)
    text = re.sub(r"!{2,}",             "!",   text)
    text = re.sub(r"\?{2,}",            "?",   text)
    text = re.sub(r",{2,}",             ",",   text)
    text = re.sub(r"\.\.(?!\.)",         ".",   text)
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"([,;:])([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"(?<!\w)[|\\/*_~^`](?!\w)", " ", text)
    text = re.sub(r"  +",               " ",   text)
    return text.strip()


def _post_cleanup(text):
    text = _DUP_CITY_RE.sub(r"\1", text)
    text = _LONE_CHAR_RE.sub("",   text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _merge_broken_lines(text):
    raw_blocks = re.split(r"\n{2,}", text)
    merged     = []
    for block in raw_blocks:
        if block.strip() == ARTICLE_BREAK:
            merged.append(ARTICLE_BREAK)
            continue
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if lines:
            merged.append(" ".join(lines))
    return merged


def _split_heading_from_body(para):
    para = para.strip()
    if not para:
        return []
    m = _HEADING_RE.match(para)
    if not m:
        return [para]
    heading = m.group(1).strip()
    body    = m.group(2).strip()
    words   = heading.split()
    if len(words) > 8 or heading.endswith("."):
        return [para]
    title_count = sum(1 for w in words if w and w[0].isupper())
    if title_count / max(len(words), 1) < 0.6:
        return [para]
    if not re.search(r"[a-zA-Z]{4,}", body):
        return [para]
    return [heading, body]


def normalize_for_speech(raw_ocr_text):
    text = _strip_ocr_artifacts(raw_ocr_text)
    text = _unicode_normalize(text)
    text = _fix_ocr_char_errors(text)
    text = _recover_currency(text)
    text = _fix_units(text)
    text = _fix_city_fusions(text)
    text = _fix_punctuation_merges(text)
    text = _clean_noise_tokens(text)
    text = _restore_caps_tokens(text)
    text = _smooth_punctuation(text)
    text = _post_cleanup(text)

    paragraphs = _merge_broken_lines(text)
    processed  = []
    for para in paragraphs:
        if para == ARTICLE_BREAK:
            processed.append(ARTICLE_BREAK)
            continue
        para = _expand_abbreviations(para)
        para = _expand_numbers(para)
        para = _normalize_punctuation(para)
        if para:
            processed.append(para)
    return "\n\n".join(processed)


def get_tts_chunks(raw_ocr_text):
    MIN_CHUNK_WORDS = 6
    clean      = normalize_for_speech(raw_ocr_text)
    chunks     = []
    pending    = ""
    raw_blocks = clean.split("\n\n")
    for block in raw_blocks:
        block = block.strip()
        if not block or block == ARTICLE_BREAK:
            if pending:
                chunks.append(pending)
                pending = ""
            continue
        for part in _split_heading_from_body(block):
            part = part.strip()
            if not part:
                continue
            if len(part.split()) < MIN_CHUNK_WORDS:
                pending = (pending + " " + part).strip() if pending else part
            else:
                if pending:
                    part    = (pending + " " + part).strip()
                    pending = ""
                chunks.append(part)
    if pending:
        chunks.append(pending)
    return chunks