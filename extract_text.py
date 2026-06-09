#extract_text.py
import re
import numpy as np
import cv2

try:
    import enchant as _enchant_mod
    _EN_DICT = _enchant_mod.Dict("en_US")
except Exception:
    _EN_DICT = None

SAME_LINE_Y_THRESH  = 0.010
MIN_WORD_CONFIDENCE = 0.60
MIN_REAL_WORD_COUNT = 2
_PADDLE_LANG        = "en"
_USE_ANGLE_CLS      = True
_USE_GPU            = False

_VALID_SHORT = {
    "BJP","MVA","UBT","NCP","SP","INC","AAP","DMK","TMC",
    "PTI","ANI","AFP","NDA","UPA","CPI","CPM","RSS","CEC","CJI",
    "Mr","Mrs","Ms","Dr","St","Jr","Sr","CBI","EC","ECS","LOP",
    "SC","HC","MP","CM","PM","IPL","ICC","BCCI","SRH","RCB",
    "DVAC","FIR","DC","CSK","KKR","MI","RR","LSG","GT",
    "MW","KW","GW","KV","KM","HP","JAL","IBC","JPVL","APSEZ",
    "KFCL","JFIL","MMLP",
}

_COMMON_WORDS = {
    "the","a","an","and","but","or","in","on","at","of","for",
    "to","with","from","by","as","if","this","that","these",
    "those","its","his","her","our","their","your","my","we",
    "he","she","it","they","there","here","had","has","have",
    "was","were","is","are","be","been","being","do","did",
    "will","would","could","should","may","might","must","shall",
    "not","no","nor","so","yet","both","either","neither",
}

_VOWELS = set("aeiouAEIOU")

_ORDINAL_SUFFIX     = re.compile(r'^(st|nd|rd|th)$', re.IGNORECASE)
_CONTRACTION_SUFFIX = re.compile(r"^(t|s|re|ve|ll|m|d)$", re.IGNORECASE)
_APOSTROPHE_RE      = re.compile(r"['\u2019]")

_HEADLINE_MIN_WIDTH_FRACTION = 0.55
_HEADLINE_MIN_HEIGHT_RATIO   = 1.8

MIN_COL_DETECTIONS        = 4
MIN_COL_MEAN_WORD_WIDTH   = 0.02

CAPTION_MAX_LINES         = 4
CAPTION_PROXIMITY_RATIO   = 1.5


def _is_real_word(w):
    if _EN_DICT is None:
        return False
    clean = w.lower().strip(".,;:!?\"'()\u201c\u201d\u2018\u2019-")
    if not clean:
        return False
    if clean in _COMMON_WORDS:
        return True
    return _EN_DICT.check(clean)


def _is_garbage(text):
    if not text.strip():
        return True
    stripped  = text.strip()
    words_raw = stripped.split()
    if len(words_raw) == 1:
        w = words_raw[0]
        transitions = sum(1 for i in range(len(w) - 1) if w[i].islower() and w[i+1].isupper())
        if transitions >= 2:
            return True
    tokens = [w.strip(".,;:!?\"'()-|") for w in words_raw if w.strip(".,;:!?\"'()-|")]
    if not tokens:
        return True
    if len(tokens) == 1 and tokens[0].isupper() and len(tokens[0]) >= 3:
        return False
    real = [w for w in tokens
            if w.isalpha() and len(w) >= 3
            and (any(c in _VOWELS for c in w) or w.upper() in _VALID_SHORT)]
    if len(real) < MIN_REAL_WORD_COUNT:
        return True
    if len(real) / max(len(tokens), 1) < 0.30:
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
        use_angle_cls=_USE_ANGLE_CLS, lang=_PADDLE_LANG, use_gpu=_USE_GPU,
        det_model_dir=None, rec_model_dir=None, show_log=False,
        det_db_score_mode="fast", rec_batch_num=6,
    )
    print("[OCR] PaddleOCR ready.")
    return _ocr_engine


def _box_to_rect(box):
    xs = [int(p[0]) for p in box]
    ys = [int(p[1]) for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def _parse_results(raw_results, img_h, img_w):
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
        x1 = max(0, min(x1, img_w-1)); x2 = max(0, min(x2, img_w-1))
        y1 = max(0, min(y1, img_h-1)); y2 = max(0, min(y2, img_h-1))
        detections.append(dict(
            x1=x1, y1=y1, x2=x2, y2=y2,
            cx=(x1+x2)//2, cy=(y1+y2)//2,
            w=x2-x1, h=y2-y1,
            text=text, conf=conf,
        ))
    return detections


def _extract_headlines(detections, img_w, median_h):
    if not detections:
        return [], []
    headline_dets = []
    body_dets     = []
    for d in detections:
        det_w        = d["x2"] - d["x1"]
        width_frac   = det_w / max(img_w, 1)
        height_ratio = d["h"] / max(median_h, 1)
        if width_frac >= _HEADLINE_MIN_WIDTH_FRACTION and height_ratio >= _HEADLINE_MIN_HEIGHT_RATIO:
            headline_dets.append(d)
        else:
            body_dets.append(d)
    if not headline_dets:
        return [], detections
    headline_dets_sorted = sorted(headline_dets, key=lambda d: d["y1"])
    headline_bottom      = max(d["y2"] for d in headline_dets_sorted)
    body_only            = [d for d in body_dets if d["y1"] >= headline_bottom - median_h * 0.5]
    print(f"[OCR] Extracted {len(headline_dets_sorted)} headline detection(s).")
    return headline_dets_sorted, body_only


def _find_column_boundaries(detections, img_w):
    if not detections:
        return []
    y_min   = min(d["y1"] for d in detections)
    y_max   = max(d["y2"] for d in detections)
    total_h = y_max - y_min
    if total_h <= 0:
        return []
    MIN_GAP_PX = img_w * 0.03
    NUM_BANDS  = 24

    def vote_slice(y_start, y_end, n_bands):
        slice_dets = [d for d in detections if y_start <= d["cy"] <= y_end]
        if len(slice_dets) < 4:
            return []
        band_h    = max((y_end - y_start) / n_bands, 1)
        raw_votes = []
        for b in range(n_bands):
            by1       = y_start + b * band_h
            by2       = by1 + band_h
            band_dets = [d for d in slice_dets if d["y1"] < by2 and d["y2"] > by1]
            if len(band_dets) < 2:
                continue
            intervals = sorted([(d["x1"], d["x2"]) for d in band_dets])
            merged    = [list(intervals[0])]
            for x1, x2 in intervals[1:]:
                if x1 <= merged[-1][1] + MIN_GAP_PX:
                    merged[-1][1] = max(merged[-1][1], x2)
                else:
                    merged.append([x1, x2])
            for i in range(len(merged) - 1):
                raw_votes.append((merged[i][1] + merged[i+1][0]) / 2.0)
        return raw_votes

    full_votes  = vote_slice(y_min, y_max, NUM_BANDS)
    lower_start = y_min + total_h * 0.50
    lower_votes = vote_slice(lower_start, y_max, 12)

    def cluster(raw_votes, min_gap_px, min_votes):
        if not raw_votes:
            return []
        sv       = sorted(raw_votes)
        clusters = [[sv[0]]]
        for v in sv[1:]:
            if v - clusters[-1][-1] <= min_gap_px * 2:
                clusters[-1].append(v)
            else:
                clusters.append([v])
        return [int(sum(c) / len(c)) for c in clusters if len(c) >= min_votes]

    from_full  = set(cluster(full_votes,  MIN_GAP_PX, NUM_BANDS * 0.40))
    from_lower = set(cluster(lower_votes, MIN_GAP_PX, 3))
    combined   = sorted(from_full | from_lower)
    deduped    = []
    for b in combined:
        if not deduped or b - deduped[-1] > MIN_GAP_PX * 3:
            deduped.append(b)
    print(f"[OCR] Column boundaries: {deduped}")
    return deduped


def _boundaries_to_column_spans(boundaries, img_w, margin=8):
    spans = []
    edges = [0] + boundaries + [img_w]
    for i in range(len(edges) - 1):
        spans.append((edges[i] + margin, edges[i+1] - margin))
    return spans


def _find_photo_rects(detections, boundaries, img_w, img_h, median_h):
    MIN_GAP_HEIGHT = median_h * 8
    MIN_PHOTO_W    = img_w * 0.18

    content_ys = [d["y1"] for d in detections] + [d["y2"] for d in detections]
    if not content_ys:
        return []
    content_top = min(content_ys)

    col_count = len(boundaries) + 1
    cols      = {i: [] for i in range(col_count)}
    for d in detections:
        col = sum(1 for b in boundaries if d["cx"] > b)
        cols[col].append(d)

    gap_rects = []
    for col_dets in cols.values():
        if not col_dets:
            continue
        sorted_dets = sorted(col_dets, key=lambda d: d["cy"])
        cx1 = min(d["x1"] for d in col_dets)
        cx2 = max(d["x2"] for d in col_dets)
        if cx2 - cx1 < MIN_PHOTO_W:
            continue

        top_gap = sorted_dets[0]["y1"] - content_top
        if top_gap >= MIN_GAP_HEIGHT:
            dets_below = [d for d in sorted_dets if d["y1"] > content_top + top_gap * 0.5]
            if len(dets_below) >= 3:
                gap_y1 = int(content_top)
                gap_y2 = int(sorted_dets[0]["y1"])
                print(f"[OCR] Top gap col: y={gap_y1}-{gap_y2} ({top_gap:.0f}px)")
                gap_rects.append((cx1, gap_y1, cx2, gap_y2))

        for i in range(len(sorted_dets) - 1):
            gap_top    = sorted_dets[i]["y2"]
            gap_bottom = sorted_dets[i+1]["y1"]
            gap_size   = gap_bottom - gap_top
            if gap_size < MIN_GAP_HEIGHT:
                continue
            if len(sorted_dets) - i - 1 < 2 or i + 1 < 2:
                continue
            print(f"[OCR] Mid gap col: y={gap_top:.0f}-{gap_bottom:.0f} ({gap_size:.0f}px)")
            gap_rects.append((cx1, int(gap_top), cx2, int(gap_bottom)))

    if len(gap_rects) > 1:
        gutter_w = (img_w * 0.06) if not boundaries else min(
            boundaries[0],
            *(boundaries[i+1] - boundaries[i] for i in range(len(boundaries)-1)),
            img_w - boundaries[-1],
        ) * 0.5
        gutter_w = max(gutter_w, img_w * 0.02)

        def _y_overlap_fraction(y1, y2, oy1, oy2):
            overlap = max(0, min(y2, oy2) - max(y1, oy1))
            shorter = min(y2 - y1, oy2 - oy1)
            return overlap / max(shorter, 1)

        changed = True
        while changed:
            changed = False
            result  = []
            used    = [False] * len(gap_rects)
            for i in range(len(gap_rects)):
                if used[i]:
                    continue
                x1, y1, x2, y2 = gap_rects[i]
                for j in range(i+1, len(gap_rects)):
                    if used[j]:
                        continue
                    ox1, oy1, ox2, oy2 = gap_rects[j]
                    x_gap      = max(ox1 - x2, x1 - ox2, 0)
                    y_overlap  = _y_overlap_fraction(y1, y2, oy1, oy2)
                    if x_gap <= gutter_w and y_overlap >= 0.60:
                        x1 = min(x1, ox1); y1 = min(y1, oy1)
                        x2 = max(x2, ox2); y2 = max(y2, oy2)
                        used[j] = True
                        changed  = True
                result.append((x1, y1, x2, y2))
                used[i] = True
            gap_rects = result

    print(f"[OCR] Photo rects: {len(gap_rects)} -> {gap_rects}")
    return gap_rects


def _remove_inside_rects(detections, rects, margin=6):
    if not rects:
        return detections, 0
    kept    = []
    removed = 0
    for d in detections:
        inside = any(
            x1 - margin <= d["x1"] and d["x2"] <= x2 + margin and
            y1 - margin <= d["y1"] and d["y2"] <= y2 + margin
            for x1, y1, x2, y2 in rects
        )
        if inside:
            removed += 1
        else:
            kept.append(d)
    return kept, removed


def _build_column_left_edges(detections, boundaries, img_w, median_h):
    col_count = len(boundaries) + 1
    cols = {i: [] for i in range(col_count)}
    for d in detections:
        col = sum(1 for b in boundaries if d["cx"] > b)
        cols[col].append(d)

    col_left_edges = {}
    for col_idx, col_dets in cols.items():
        if len(col_dets) < MIN_COL_DETECTIONS:
            continue
        left_xs = sorted([d["x1"] for d in col_dets])
        trim = max(1, len(left_xs) // 10)
        trimmed = left_xs[trim:-trim] if len(left_xs) > trim * 2 else left_xs
        col_left_edges[col_idx] = float(np.median(trimmed))
    return col_left_edges


def _remove_caption_detections(photo_rects, detections, median_h, boundaries, img_w):
    if not photo_rects:
        return detections

    col_left_edges = _build_column_left_edges(detections, boundaries, img_w, median_h)

    heights = [d["h"] for d in detections if d["h"] > 0]
    body_median_h = float(np.median(heights)) if heights else median_h

    caption_ids = set()

    for px1, py1, px2, py2 in photo_rects:
        photo_w = px2 - px1
        photo_h = py2 - py1

        proximity_zone = py2 + CAPTION_PROXIMITY_RATIO * body_median_h

        candidates = []
        for d in detections:
            if d["y1"] < py2 - body_median_h * 0.3:
                continue
            if d["y1"] > proximity_zone:
                continue
            det_cx = (d["x1"] + d["x2"]) / 2
            if det_cx < px1 - photo_w * 0.1 or det_cx > px2 + photo_w * 0.1:
                continue
            candidates.append(d)

        if not candidates:
            continue

        candidates_sorted = sorted(candidates, key=lambda d: d["y1"])

        caption_group = []
        for d in candidates_sorted:
            if len(caption_group) >= CAPTION_MAX_LINES:
                break

            det_h = d["h"]
            is_smaller_font = det_h < body_median_h * 0.92

            det_w = d["x2"] - d["x1"]
            det_col = sum(1 for b in boundaries if d["cx"] > b)
            col_edge = col_left_edges.get(det_col)
            if col_edge is not None:
                col_span_dets = [c for c in detections
                                 if sum(1 for b in boundaries if c["cx"] > b) == det_col]
                if col_span_dets:
                    col_w = max(c["x2"] for c in col_span_dets) - min(c["x1"] for c in col_span_dets)
                    fills_column = det_w >= col_w * 0.70
                else:
                    fills_column = False
            else:
                fills_column = False

            if fills_column and not is_smaller_font:
                break

            caption_group.append(d)

        for d in caption_group:
            caption_ids.add(id(d))

    before  = len(detections)
    result  = [d for d in detections if id(d) not in caption_ids]
    skipped = before - len(result)
    if skipped:
        print(f"[OCR] Skipped {skipped} caption detection(s).")
    return result


def _assign_columns_to_spans(detections, col_spans):
    assigned = []
    for d in detections:
        best_col    = 0
        best_overlap = -1
        for col_idx, (span_x1, span_x2) in enumerate(col_spans):
            overlap = max(0, min(d["x2"], span_x2) - max(d["x1"], span_x1))
            if overlap > best_overlap:
                best_overlap = overlap
                best_col     = col_idx
        if best_overlap > 0:
            assigned.append((d, best_col))
    return assigned


def _group_into_lines(col_dets, img_h):
    if not col_dets:
        return []
    heights  = [d["h"] for d in col_dets if d["h"] > 0]
    median_h = float(np.median(heights)) if heights else 1.0
    y_thresh = max(img_h * SAME_LINE_Y_THRESH, median_h * 0.6)
    sorted_dets  = sorted(col_dets, key=lambda d: d["cy"])
    lines        = []
    current_line = [sorted_dets[0]]
    current_cy   = sorted_dets[0]["cy"]
    for det in sorted_dets[1:]:
        if abs(det["cy"] - current_cy) <= y_thresh:
            current_line.append(det)
            current_cy = sum(d["cy"] for d in current_line) / len(current_line)
        else:
            lines.append(sorted(current_line, key=lambda d: d["x1"]))
            current_line = [det]
            current_cy   = det["cy"]
    if current_line:
        lines.append(sorted(current_line, key=lambda d: d["x1"]))
    return lines


def _compute_column_char_width(col_dets):
    widths = []
    for d in col_dets:
        text_len = len(d["text"].replace(" ", ""))
        if text_len > 0:
            widths.append(d["w"] / text_len)
    if not widths:
        return 8.0
    widths.sort()
    return widths[len(widths) // 2]


def _should_merge_boxes(left_det, right_det, gap, median_char_width):
    left_text     = left_det["text"]
    right_text    = right_det["text"]
    left_stripped = left_text.rstrip()

    if left_stripped.endswith("-"):
        stem       = left_stripped[:-1]
        stem_alpha = re.sub(r'[^a-zA-Z]', '', stem)
        if stem_alpha and _is_real_word(stem_alpha):
            return False
        return True

    if gap <= 0:
        return True

    if gap <= 2 and _APOSTROPHE_RE.search(left_stripped) and left_stripped[-1] in ("'", "\u2019"):
        return True

    left_alpha  = re.sub(r'[^a-zA-Z]', '', left_text.rstrip(".,;:!?\"'()\u201c\u201d\u2018\u2019 "))
    right_alpha = re.sub(r'[^a-zA-Z]', '', right_text.lstrip(".,;:!?\"'()\u201c\u201d\u2018\u2019 "))

    if not left_alpha or not right_alpha:
        return False

    left_is_word  = _is_real_word(left_alpha)

    if left_alpha[-1].islower() and right_alpha[0].islower():
        tight_threshold = median_char_width * 1.2 if left_is_word else median_char_width * 1.8
        if gap <= tight_threshold:
            return True

    if not left_is_word and len(left_alpha) <= 4 and gap <= median_char_width * 1.8:
        return True

    return False


_INITIAL_FUSED_RE = re.compile(r'([A-Z]\.)([A-Z][a-z])')

def _boxes_to_text(line_boxes, median_char_width):
    if not line_boxes:
        return ""
    if len(line_boxes) == 1:
        return _INITIAL_FUSED_RE.sub(r'\1 \2', line_boxes[0]["text"])
    result = line_boxes[0]["text"]
    for i in range(1, len(line_boxes)):
        gap       = line_boxes[i]["x1"] - line_boxes[i-1]["x2"]
        left_det  = line_boxes[i-1]
        right_det = line_boxes[i]
        if _should_merge_boxes(left_det, right_det, gap, median_char_width):
            left_text = left_det["text"].rstrip()
            if left_text.endswith("-"):
                stem   = left_text[:-1]
                result = result[:-len(left_det["text"])] + stem if result.endswith(left_det["text"]) else result.rstrip()[:-1]
                result += right_det["text"]
            else:
                result += right_det["text"]
        else:
            result += " " + right_det["text"]
    return result


_FUSED_INITIAL_TOKEN_RE = re.compile(r'^([A-Z])([A-Z][a-z]{2,})$')

def _post_correct_tokens(raw_line):
    if not raw_line.strip():
        return raw_line
    tokens = raw_line.split()
    tokens = [
        _FUSED_INITIAL_TOKEN_RE.sub(r'\1. \2', t) if _FUSED_INITIAL_TOKEN_RE.match(t) else t
        for t in tokens
    ]
    if not tokens:
        return raw_line
    merged = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if i + 1 < len(tokens):
            nxt      = tokens[i + 1]
            tok_core = tok.rstrip(".,;:!?\"'\u201c\u201d\u2018\u2019").rstrip()
            nxt_core = nxt.lstrip(".,;:!?\"'\u201c\u201d\u2018\u2019").lstrip()
            if re.match(r'^\d+$', tok_core) and _ORDINAL_SUFFIX.match(nxt_core):
                merged.append(tok_core + nxt_core.lower())
                i += 2
                continue
            if _APOSTROPHE_RE.search(tok_core) and tok_core.endswith(("'", "\u2019")):
                if _CONTRACTION_SUFFIX.match(nxt_core):
                    merged.append(tok_core + nxt_core)
                    i += 2
                    continue
            nxt_apos = _APOSTROPHE_RE.match(nxt_core)
            if nxt_apos:
                rest = nxt_core[1:]
                if _CONTRACTION_SUFFIX.match(rest):
                    merged.append(tok_core + "'" + rest)
                    i += 2
                    continue
        merged.append(tok)
        i += 1
    return " ".join(merged)


def _rejoin_hyphenated_lines(lines):
    rejoined = []
    i = 0
    while i < len(lines):
        line      = lines[i]
        last_box  = line[-1]
        last_text = last_box["text"].rstrip()
        if last_text.endswith("-") and i + 1 < len(lines):
            next_line = lines[i+1]
            if next_line:
                stem           = _INITIAL_FUSED_RE.sub(r'\1 \2', last_text[:-1])
                stem_alpha     = re.sub(r'[^a-zA-Z]', '', stem.split()[-1])
                first_next_box = next_line[0]
                full_next_text = first_next_box["text"].strip()
                if stem and full_next_text and full_next_text[0].isalpha():
                    if stem_alpha and _is_real_word(stem_alpha):
                        rejoined.append(line)
                        i += 1
                        continue
                    next_tokens  = full_next_text.split()
                    continuation = next_tokens[0]
                    merged_box         = dict(last_box)
                    merged_box["text"] = stem + continuation
                    merged_box["x2"]   = first_next_box["x2"]
                    if len(next_tokens) > 1:
                        remainder_box         = dict(first_next_box)
                        remainder_box["text"] = " ".join(next_tokens[1:])
                        remainder_box["x1"]   = first_next_box["x1"]
                        new_next_line = [remainder_box] + next_line[1:]
                    else:
                        new_next_line = next_line[1:]
                    new_line = line[:-1] + [merged_box]
                    rejoined.append(new_line)
                    if new_next_line:
                        lines = lines[:i+1] + [new_next_line] + lines[i+2:]
                    else:
                        lines = lines[:i+1] + lines[i+2:]
                    i += 1
                    continue
        rejoined.append(line)
        i += 1
    return rejoined


def _rejoin_cross_column_hyphen(col_paragraphs_list):
    result = list(col_paragraphs_list)
    for i in range(len(result) - 1):
        if not result[i] or not result[i+1]:
            continue
        last_para  = result[i][-1]
        last_strip = last_para.rstrip()
        if not last_strip.endswith("-"):
            continue
        stem       = last_strip[:-1]
        stem_alpha = re.sub(r'[^a-zA-Z]', '', stem.split()[-1]) if stem.split() else ""
        if stem_alpha and _is_real_word(stem_alpha):
            continue
        next_paras = result[i+1]
        if not next_paras:
            continue
        next_words = next_paras[0].split()
        if not next_words or not next_words[0][0].isalpha():
            continue
        result[i][-1]  = stem + next_words[0]
        remainder      = " ".join(next_words[1:]).strip()
        result[i+1][0] = remainder
        if not remainder:
            result[i+1] = result[i+1][1:]
    return result


def _apply_symbol_repair(text):
    text = re.sub(r'\b(\d[\d,]*)\s*(?:MW)\b',    r'\1 MW',      text)
    text = re.sub(r'\b(\d[\d,]*)\s*(?:KW)\b',    r'\1 KW',      text)
    text = re.sub(r'\b(\d[\d,]*)\s*(?:GW)\b',    r'\1 GW',      text)
    text = re.sub(r'\b(\d[\d,]*)\s*(?:KV)\b',    r'\1 KV',      text)
    text = re.sub(r'\b(\d+)\s*(st|nd|rd|th)\b',  r'\1\2',       text, flags=re.IGNORECASE)
    text = re.sub(r'\brupees\s+(\d)',             r'₹\1',        text)
    text = re.sub(r'(?<!\w)[₹\u20b9]\s*(\d)',    r'₹\1',        text)
    text = re.sub(r'(\d)\s+crore\b',             r'\1 crore',   text, flags=re.IGNORECASE)
    text = re.sub(r'(\d)\s+lakh\b',              r'\1 lakh',    text, flags=re.IGNORECASE)
    text = re.sub(r'(\d)\s+per\s+cent\b',        r'\1 per cent', text, flags=re.IGNORECASE)
    return text


def _fix_punctuation_spacing(text):
    text = re.sub(r"('s)'(\w)",           r"\1 \2",  text)
    text = re.sub(r"(\w)'('s)\b",         r"\1\2",   text)
    text = re.sub(r'([,;:])([A-Za-z])',   r'\1 \2',  text)
    text = re.sub(r'([.!?])([A-Za-z])',   r'\1 \2',  text)
    text = re.sub(r'([A-Za-z])(["\u201c])([A-Z])', r'\1 \2\3', text)
    text = re.sub(r'(["\u201d\u2019])([A-Za-z])', r'\1 \2',  text)
    text = re.sub(r'(["\u201c])\s+([A-Za-z])', r'\1\2',     text)
    text = re.sub(r'([A-Za-z])(\d)',      r'\1 \2',  text)
    text = re.sub(r'(\d)\s+s\b',          r'\1s',    text)
    text = re.sub(r'(\d)([A-Za-z])(?!s\b)', r'\1 \2', text)
    text = re.sub(r'(\d),\s+(\d{2,3})\b', r'\1,\2',  text)
    text = re.sub(r"([a-z])'([a-z]{3,})", r"\1' \2", text)
    text = re.sub(r'  +',                 ' ',        text)
    return text


def _lines_to_paragraphs(lines, img_h, median_char_width):
    if not lines:
        return []
    heights = [d["y2"] - d["y1"] for line in lines for d in line]
    if not heights:
        return []
    median_h           = float(np.median(heights))
    para_gap_threshold = median_h * 1.6
    paragraphs         = []
    current            = []
    for i, line in enumerate(lines):
        raw_line  = _boxes_to_text(line, median_char_width)
        line_text = _post_correct_tokens(raw_line)
        if line_text.strip():
            current.append(line_text)
        if i < len(lines) - 1:
            this_bottom = max(d["y2"] for d in line)
            next_top    = min(d["y1"] for d in lines[i+1])
            gap         = next_top - this_bottom
            if gap > para_gap_threshold:
                if current:
                    paragraphs.append(" ".join(current))
                current = []
    if current:
        paragraphs.append(" ".join(current))
    return [p.strip() for p in paragraphs if p.strip()]


def _reconstruct_text(detections, img_h, img_w):
    if not detections:
        return ""

    heights  = [d["h"] for d in detections if d["h"] > 0]
    median_h = float(np.median(heights)) if heights else 10.0

    headline_dets, body_dets = _extract_headlines(detections, img_w, median_h)

    boundaries = _find_column_boundaries(body_dets if body_dets else detections, img_w)
    col_spans  = _boundaries_to_column_spans(boundaries, img_w)

    photo_rects  = _find_photo_rects(body_dets if body_dets else detections, boundaries, img_w, img_h, median_h)
    working_dets = list(body_dets if body_dets else detections)

    if photo_rects:
        working_dets, n_inside = _remove_inside_rects(working_dets, photo_rects)
        if n_inside:
            print(f"[OCR] Removed {n_inside} detection(s) inside photo region(s).")
        working_dets = _remove_caption_detections(photo_rects, working_dets, median_h, boundaries, img_w)

    if not working_dets:
        print("[OCR] No detections remain after photo/caption removal.")
        return ""

    heights  = [d["h"] for d in working_dets if d["h"] > 0]
    median_h = float(np.median(heights)) if heights else 10.0

    num_cols = len(col_spans)
    print(f"[OCR] {num_cols} column(s), {len(boundaries)} boundary(ies)")

    assigned = _assign_columns_to_spans(working_dets, col_spans)

    columns = {i: [] for i in range(num_cols)}
    for det, col_idx in assigned:
        columns[col_idx].append(det)

    sorted_cols = sorted(
        columns.items(),
        key=lambda kv: int(np.mean([d["cx"] for d in kv[1]])) if kv[1] else 0,
    )

    pruned_cols = []
    for col_idx, col_dets in sorted_cols:
        if not col_dets:
            continue
        if len(col_dets) < MIN_COL_DETECTIONS:
            print(f"[OCR] Dropped sparse column {col_idx} ({len(col_dets)} dets)")
            continue
        mean_word_w = np.mean([d["w"] for d in col_dets]) / max(img_w, 1)
        if mean_word_w < MIN_COL_MEAN_WORD_WIDTH:
            print(f"[OCR] Dropped narrow column {col_idx} (mean_word_w={mean_word_w:.3f})")
            continue
        pruned_cols.append((col_idx, col_dets))
    sorted_cols = pruned_cols

    headline_text = ""
    if headline_dets:
        h_med_cw = _compute_column_char_width(headline_dets)
        h_lines  = _group_into_lines(headline_dets, img_h)
        for line in h_lines:
            line_text = _boxes_to_text(sorted(line, key=lambda d: d["x1"]), h_med_cw)
            if line_text.strip():
                headline_text += line_text.strip() + " "
        headline_text = headline_text.strip()
        print(f"[OCR] Headline: {headline_text[:80]!r}")

    col_paragraphs_list = []
    for col_idx, col_dets in sorted_cols:
        if not col_dets:
            continue
        median_char_width = _compute_column_char_width(col_dets)
        lines             = _group_into_lines(col_dets, img_h)
        lines             = _rejoin_hyphenated_lines(lines)
        paragraphs        = _lines_to_paragraphs(lines, img_h, median_char_width)
        clean             = []
        for para in paragraphs:
            if _is_garbage(para):
                print(f"[OCR] Garbage discarded: {para[:50]!r}")
                continue
            para = _fix_punctuation_spacing(para)
            para = _apply_symbol_repair(para)
            clean.append(para)
        if clean:
            col_paragraphs_list.append(clean)

    col_paragraphs_list = _rejoin_cross_column_hyphen(col_paragraphs_list)
    all_paragraphs      = [p for col in col_paragraphs_list for p in col if p.strip()]

    if all_paragraphs:
        last = all_paragraphs[-1].rstrip()
        if last and last[-1] not in ".!?\"'\u201d\u2019":
            all_paragraphs[-1] = last + "..."

    if headline_text:
        all_paragraphs = [headline_text] + all_paragraphs

    return "\n\n".join(all_paragraphs)


def extract_text(preprocessed, source_img=None):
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
        print("[OCR] extract_text: no binary image in preprocessed dict")
        return ""

    ocr_input    = gray_orig if gray_orig is not None else cv2.bitwise_not(binary)
    img_h, img_w = ocr_input.shape[:2]

    try:
        engine      = _get_engine()
        raw_results = engine.ocr(ocr_input, cls=_USE_ANGLE_CLS)
    except Exception as e:
        print(f"[OCR] PaddleOCR inference error: {e}")
        return ""

    detections = _parse_results(raw_results, img_h, img_w)
    print(f"[OCR] PaddleOCR: {len(detections)} detection(s) above confidence {MIN_WORD_CONFIDENCE}")
    if not detections:
        print("[OCR] No text detected — check lighting / image quality.")
        return ""

    result = _reconstruct_text(detections, img_h, img_w)
    print(f"[OCR] Extracted: {result[:80]!r}{'...' if len(result) > 80 else ''}")
    return result


def warmup_ocr_engine():
    print("[OCR] Warming up PaddleOCR engine...")
    try:
        engine = _get_engine()
        blank  = np.ones((64, 640), dtype=np.uint8) * 255
        engine.ocr(blank, cls=_USE_ANGLE_CLS)
        print("[OCR] Warm-up complete — engine ready.")
    except Exception as e:
        print(f"[OCR] Warm-up failed (non-fatal): {e}")