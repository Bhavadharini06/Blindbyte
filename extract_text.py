#extract_text.py
import re
import numpy as np
import cv2

try:
    import enchant as _enchant_mod
    _EN_DICT = _enchant_mod.Dict("en_US")
except Exception:
    _EN_DICT = None

MIN_WORD_CONFIDENCE        = 0.60
MIN_REAL_WORD_COUNT        = 2
_PADDLE_LANG               = "en"
_USE_ANGLE_CLS             = True
_USE_GPU                   = False

_HEADLINE_MIN_WIDTH_FRAC   = 0.50
_HEADLINE_MIN_HEIGHT_RATIO = 1.6
_HEADLINE_ZONE_FRAC        = 0.35

_HIST_BINS                 = 300
_VALLEY_SMOOTH             = 5
_MIN_VALLEY_WIDTH          = 0.006
_VALLEY_PERCENTILE         = 18

_LINE_MERGE_FACTOR         = 0.60
_PARA_GAP_FACTOR           = 1.8

_PHOTO_GAP_MIN_BODIES      = 3.0

_VOWELS              = set("aeiouAEIOU")
_MAX_CONSONANT_RUN   = re.compile(r'[^aeiouAEIOU\s\d]{5,}')
_MIN_VOWEL_RATIO     = 0.20

_VALID_SHORT = {
    "BJP","MVA","UBT","NCP","SP","INC","AAP","DMK","TMC","PTI","ANI","AFP",
    "NDA","UPA","CPI","CPM","RSS","CEC","CJI","Mr","Mrs","Ms","Dr","St",
    "Jr","Sr","CBI","EC","SC","HC","MP","CM","PM","IPL","ICC","BCCI","SRH",
    "RCB","FIR","DC","CSK","KKR","MI","RR","LSG","GT","MW","KW","GW","KV","KM",
    "Poll","ANI","AFP","PTI","UNI","WTO","FTA","UK","US","UN","EU","GDP",
    "CETA","MVA","UBT",
}

_COMMON_WORDS = {
    "the","a","an","and","but","or","in","on","at","of","for","to","with",
    "from","by","as","if","this","that","these","those","its","his","her",
    "our","their","your","my","we","he","she","it","they","there","here",
    "had","has","have","was","were","is","are","be","been","do","did",
    "will","would","could","should","may","might","must","not","no","so",
}


def _is_garbage(text: str) -> bool:
    if not text.strip():
        return True
    tokens = [w.strip(".,;:!?\"'()-|") for w in text.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return True

    if len(tokens) == 1:
        t = tokens[0]
        if t.isupper() and t in _VALID_SHORT:
            return False
        if t.isupper() and len(t) >= 3:
            return False
        alpha = re.sub(r'[^a-zA-Z]', '', t)
        if not alpha:
            return True
        if len(alpha) >= 6:
            vowel_ratio = sum(1 for c in alpha if c in _VOWELS) / len(alpha)
            if vowel_ratio < _MIN_VOWEL_RATIO:
                return True
            if _MAX_CONSONANT_RUN.search(alpha):
                return True
        if len(alpha) >= 4 and any(c in _VOWELS for c in alpha):
            return False
        return True

    real = [
        t for t in tokens
        if t.isalpha() and len(t) >= 3
        and (any(c in _VOWELS for c in t) or t.upper() in _VALID_SHORT)
    ]
    if len(real) < MIN_REAL_WORD_COUNT:
        return True
    if len(real) / len(tokens) < 0.30:
        return True
    return False


_ocr_engine = None


def _get_engine():
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        raise ImportError("[OCR] PaddleOCR not installed.")
    print("[OCR] Loading PaddleOCR mobile models (first call — one-time cost)...")
    _ocr_engine = PaddleOCR(
        use_angle_cls=_USE_ANGLE_CLS,
        lang=_PADDLE_LANG,
        use_gpu=_USE_GPU,
        det_model_dir=None,
        rec_model_dir=None,
        show_log=False,
        det_db_score_mode="fast",
        rec_batch_num=6,
    )
    print("[OCR] PaddleOCR ready.")
    return _ocr_engine


def _box_to_rect(box):
    xs = [int(p[0]) for p in box]
    ys = [int(p[1]) for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def _parse_results(raw_results, img_h: int, img_w: int) -> list:
    if not raw_results or not raw_results[0]:
        return []
    detections = []
    for line in raw_results[0]:
        box, (text, conf) = line
        if conf < MIN_WORD_CONFIDENCE:
            continue
        text = text.strip()
        if not text:
            continue
        x1, y1, x2, y2 = _box_to_rect(box)
        x1 = max(0, min(x1, img_w - 1))
        x2 = max(0, min(x2, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        y2 = max(0, min(y2, img_h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(dict(
            x1=x1, y1=y1, x2=x2, y2=y2,
            cx=(x1 + x2) // 2,
            cy=(y1 + y2) // 2,
            w=x2 - x1,
            h=y2 - y1,
            text=text,
            conf=conf,
        ))
    return detections


def _median_body_height(detections: list, img_w: int) -> float:
    heights = [d["h"] for d in detections
               if (d["x2"] - d["x1"]) / max(img_w, 1) < 0.30]
    if len(heights) < 3:
        heights = [d["h"] for d in detections]
    return float(np.median(heights)) if heights else 10.0


def _content_x_extent(detections: list) -> tuple:
    if not detections:
        return 0, 1
    return min(d["x1"] for d in detections), max(d["x2"] for d in detections)


def _find_column_boundaries(detections: list, img_w: int) -> list:
    if not detections:
        return []

    from scipy.ndimage import uniform_filter1d

    cx1, cx2 = _content_x_extent(detections)
    content_w = max(cx2 - cx1, 1)

    hist  = np.zeros(_HIST_BINS, dtype=np.float32)
    scale = _HIST_BINS / max(img_w, 1)
    for d in detections:
        b1 = int(d["x1"] * scale)
        b2 = int(d["x2"] * scale)
        for b in range(max(0, b1), min(_HIST_BINS, b2 + 1)):
            hist[b] += d["conf"]

    smoothed = uniform_filter1d(hist.astype(float), size=_VALLEY_SMOOTH * 2 + 1)

    occupied  = smoothed[smoothed > 0]
    if len(occupied) == 0:
        return []
    threshold = float(np.percentile(occupied, _VALLEY_PERCENTILE))

    min_valley_bins = max(2, int(_MIN_VALLEY_WIDTH * _HIST_BINS))
    boundaries      = []
    in_valley       = False
    val_start       = 0

    for i, v in enumerate(smoothed):
        if v <= threshold and not in_valley:
            in_valley = True
            val_start = i
        elif v > threshold and in_valley:
            in_valley = False
            if (i - val_start) >= min_valley_bins:
                mid_x = int(((val_start + i) // 2) / _HIST_BINS * img_w)
                left_pct  = (mid_x - cx1) / content_w
                right_pct = (cx2 - mid_x) / content_w
                if left_pct >= 0.05 and right_pct >= 0.05:
                    boundaries.append(mid_x)

    if in_valley and (_HIST_BINS - val_start) >= min_valley_bins:
        mid_x = int(((val_start + _HIST_BINS) // 2) / _HIST_BINS * img_w)
        left_pct  = (mid_x - cx1) / content_w
        right_pct = (cx2 - mid_x) / content_w
        if left_pct >= 0.05 and right_pct >= 0.05:
            boundaries.append(mid_x)

    min_sep = img_w * 0.03
    deduped = []
    for b in sorted(boundaries):
        if not deduped or b - deduped[-1] > min_sep:
            deduped.append(b)

    print(f"[OCR] Column boundaries: {deduped}")
    return deduped


def _assign_columns(detections: list, boundaries: list, img_w: int):
    edges   = [0] + boundaries + [img_w]
    spans   = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    columns = {i: [] for i in range(len(spans))}

    for d in detections:
        best_col   = 0
        best_ratio = -1.0
        det_w      = max(d["x2"] - d["x1"], 1)
        for ci, (s1, s2) in enumerate(spans):
            overlap = max(0, min(d["x2"], s2) - max(d["x1"], s1))
            ratio   = overlap / det_w
            if ratio > best_ratio:
                best_ratio = ratio
                best_col   = ci
        columns[best_col].append(d)

    return columns, spans


def _find_photo_zones(columns: dict, spans: list, body_h: float) -> list:
    """
    Detect photo regions by finding large vertical gaps inside each column.

    Within a newspaper column, a photo creates a continuous vertical gap
    where PaddleOCR finds no text. A gap larger than _PHOTO_GAP_MIN_BODIES
    body-heights is treated as a photo zone. Only gaps that have at least
    one detection above AND one detection below are counted (to exclude empty
    columns or the top/bottom margins).

    Returns a list of (x1, y1, x2, y2) rectangles covering photo zones.
    Text detections whose CENTER falls inside one of these rectangles are
    embedded in the photo (signage, watermarks) and should be suppressed.
    """
    min_gap = body_h * _PHOTO_GAP_MIN_BODIES
    photo_zones = []

    for ci, col_dets in columns.items():
        if len(col_dets) < 2:
            continue
        col_x1, col_x2 = spans[ci]
        sorted_dets = sorted(col_dets, key=lambda d: d["cy"])

        for i in range(len(sorted_dets) - 1):
            bot_of_above = sorted_dets[i]["y2"]
            top_of_below = sorted_dets[i + 1]["y1"]
            gap = top_of_below - bot_of_above
            if gap >= min_gap:
                photo_zones.append((col_x1, bot_of_above, col_x2, top_of_below))
                print(f"[OCR] Photo zone detected in col{ci}: "
                      f"y={bot_of_above}-{top_of_below} gap={gap:.0f}px "
                      f"({gap/body_h:.1f} body-heights)")

    return photo_zones


def _suppress_in_photo_zones(detections: list, photo_zones: list) -> list:
    """
    Remove detections whose center lies inside a detected photo zone.
    All other detections are kept unchanged.
    """
    if not photo_zones:
        return detections

    clean = []
    suppressed = 0
    for d in detections:
        cx, cy = d["cx"], d["cy"]
        inside = any(
            zx1 <= cx <= zx2 and zy1 <= cy <= zy2
            for (zx1, zy1, zx2, zy2) in photo_zones
        )
        if inside:
            print(f"[OCR] In-photo text suppressed: {d['text']!r}")
            suppressed += 1
        else:
            clean.append(d)

    if suppressed:
        print(f"[OCR] Suppressed {suppressed} in-photo detection(s).")
    return clean


def _group_lines(dets: list, img_h: int) -> list:
    if not dets:
        return []
    heights  = [d["h"] for d in dets if d["h"] > 0]
    median_h = float(np.median(heights)) if heights else 10.0
    y_thresh = max(img_h * 0.008, median_h * _LINE_MERGE_FACTOR)
    dets_sorted = sorted(dets, key=lambda d: d["cy"])
    lines = [[dets_sorted[0]]]
    for d in dets_sorted[1:]:
        if abs(d["cy"] - lines[-1][0]["cy"]) <= y_thresh:
            lines[-1].append(d)
        else:
            lines.append([d])
    for line in lines:
        line.sort(key=lambda d: d["x1"])
    return lines


def _line_to_text(line: list) -> str:
    if not line:
        return ""
    text = line[0]["text"].strip()
    for j in range(1, len(line)):
        gap = line[j]["x1"] - line[j - 1]["x2"]
        sep = "" if gap < -2 else " "
        text += sep + line[j]["text"].strip()
    return text


def _extract_headline(detections: list, img_w: int, img_h: int,
                      body_h: float) -> tuple:
    zone_bot = img_h * _HEADLINE_ZONE_FRAC

    def is_hl(d):
        wf = (d["x2"] - d["x1"]) / max(img_w, 1)
        hr = d["h"] / max(body_h, 1)
        return d["y1"] < zone_bot and wf >= _HEADLINE_MIN_WIDTH_FRAC and hr >= _HEADLINE_MIN_HEIGHT_RATIO

    seed = [d for d in detections if is_hl(d)]
    if not seed:
        print("[OCR] No spanning headline detected.")
        return "", detections

    collected  = set(id(d) for d in seed)
    cur_bottom = max(d["y2"] for d in seed)
    gap_limit  = body_h * 1.5
    changed    = True
    while changed:
        changed = False
        for d in detections:
            if id(d) in collected:
                continue
            wf = (d["x2"] - d["x1"]) / max(img_w, 1)
            hr = d["h"] / max(body_h, 1)
            if wf >= _HEADLINE_MIN_WIDTH_FRAC and hr >= _HEADLINE_MIN_HEIGHT_RATIO:
                if d["y1"] <= cur_bottom + gap_limit:
                    collected.add(id(d))
                    cur_bottom = max(cur_bottom, d["y2"])
                    changed = True

    hdets  = sorted([d for d in detections if id(d) in collected],
                    key=lambda d: (d["y1"], d["x1"]))
    htext  = " ".join(d["text"] for d in hdets).strip()
    remain = [d for d in detections if id(d) not in collected]
    print(f"[OCR] Headline: {htext[:80]!r}")
    return htext, remain


def _lines_to_paragraphs(lines: list) -> list:
    if not lines:
        return []

    all_heights = [d["h"] for line in lines for d in line if d["h"] > 0]
    median_h    = float(np.median(all_heights)) if all_heights else 10.0
    gap_thresh  = median_h * _PARA_GAP_FACTOR

    paragraphs = []
    current    = []

    for i, line in enumerate(lines):
        if not line:
            continue
        lt = _line_to_text(line)
        if lt:
            current.append(lt)
        if i < len(lines) - 1:
            this_bot = max(d["y2"] for d in line)
            next_top = min(d["y1"] for d in lines[i + 1])
            if next_top - this_bot > gap_thresh:
                if current:
                    paragraphs.append(" ".join(current))
                current = []

    if current:
        paragraphs.append(" ".join(current))

    return [p.strip() for p in paragraphs if p.strip()]


def _dets_to_text_block(dets: list, img_h: int) -> list:
    if not dets:
        return []
    lines = _group_lines(dets, img_h)
    return _lines_to_paragraphs(lines)


def _filter_garbage(paras: list, label: str) -> list:
    clean = []
    for p in paras:
        if not _is_garbage(p):
            clean.append(p)
        else:
            print(f"[OCR] Garbage ({label}): {p[:60]!r}")
    return clean


def _reconstruct_text(detections: list, img_h: int, img_w: int) -> str:
    if not detections:
        return ""

    body_h = _median_body_height(detections, img_w)

    boundaries     = _find_column_boundaries(detections, img_w)
    columns, spans = _assign_columns(detections, boundaries, img_w)
    print(f"[OCR] {len(columns)} column(s), {len(boundaries)} boundary(ies)")

    headline, remaining = _extract_headline(detections, img_w, img_h, body_h)

    if headline:
        rem_ids = set(id(d) for d in remaining)
        for ci in columns:
            columns[ci] = [d for d in columns[ci] if id(d) in rem_ids]

    photo_zones = _find_photo_zones(columns, spans, body_h)

    if photo_zones:
        remaining = _suppress_in_photo_zones(remaining, photo_zones)
        rem_ids   = set(id(d) for d in remaining)
        for ci in columns:
            columns[ci] = [d for d in columns[ci] if id(d) in rem_ids]

    all_col_parts = []
    for ci in sorted(columns.keys()):
        col_dets = columns[ci]
        if not col_dets:
            continue
        paras = _dets_to_text_block(col_dets, img_h)
        paras = _filter_garbage(paras, f"col{ci}")
        all_col_parts.extend(paras)

    parts = []
    if headline and not _is_garbage(headline):
        parts.append(headline)
    parts.extend(all_col_parts)

    result = "\n\n".join(parts)
    print(f"[OCR] Final output ({len(result)} chars): {result[:120]!r}...")
    return result


def extract_text(preprocessed, source_img=None) -> str:
    if isinstance(preprocessed, dict):
        binary    = preprocessed.get("print")
        gray_orig = preprocessed.get("gray_orig")
    elif isinstance(preprocessed, np.ndarray):
        binary    = preprocessed
        gray_orig = None
    else:
        print("[OCR] extract_text: unexpected input type")
        return ""

    if binary is None:
        print("[OCR] extract_text: no binary image")
        return ""

    ocr_input    = gray_orig if gray_orig is not None else cv2.bitwise_not(binary)
    img_h, img_w = ocr_input.shape[:2]

    try:
        engine      = _get_engine()
        raw_results = engine.ocr(ocr_input, cls=_USE_ANGLE_CLS)
    except Exception as e:
        print(f"[OCR] PaddleOCR error: {e}")
        return ""

    detections = _parse_results(raw_results, img_h, img_w)
    print(f"[OCR] {len(detections)} detection(s) above confidence {MIN_WORD_CONFIDENCE}")

    if not detections:
        print("[OCR] No text detected.")
        return ""

    return _reconstruct_text(detections, img_h, img_w)


def warmup_ocr_engine() -> None:
    print("[OCR] Warming up PaddleOCR engine...")
    try:
        engine = _get_engine()
        blank  = np.ones((64, 640), dtype=np.uint8) * 255
        engine.ocr(blank, cls=_USE_ANGLE_CLS)
        print("[OCR] Warm-up complete — engine ready.")
    except Exception as e:
        print(f"[OCR] Warm-up failed (non-fatal): {e}")