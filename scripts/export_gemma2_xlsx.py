"""One Excel workbook with everything Gemma 2 27B did on AfriMMLU and AfriMGSM: accuracy tables and charts, every
question, full input, output and score, for all 5 prompts, nochat and chat, Kinyarwanda and English.

    python analysis/export_gemma_xlsx.py [--out results/readable/gemma2-27b.xlsx]

Reads the lm-eval sample logs only (no number typed by hand); the tables in the workbook are Excel formulas over the
question rows. Retrieval runs: the full logs (with passages) are used if present, i.e. on the cluster; otherwise the
stripped copies, and the Full input cell says the passage is missing. A workbook made from the full logs contains
KINNEWS text: keep it out of git (results/readable/ is already ignored).
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from all_results import open_any, pretty  # noqa: E402
from export_readable import args_list, first_ll  # noqa: E402
import json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
MODEL = "gemma2-27b"
RETRIEVAL = ["bm25-k1", "bm25-k3", "kinyacolbert-k1", "kinyacolbert-k3", "kinyacolbert-wkin-k1"]
NAME = re.compile(r"^(?:stripped_)?samples_(afrimmlu|afrimgsm)_.*?(kin|eng)_prompt_(\d)_(.+?)\.jsonl(?:\.gz)?$")
LANG = {"kin": "Kinyarwanda", "eng": "English"}
SUBJECTS = ["elementary_mathematics", "global_facts", "high_school_geography", "high_school_microeconomics",
            "international_law"]
COLORS = ["32245B", "CEA3FF", "AF7875", "F9DAB9", "182131"]   # the paper's figure colours
INK = "182131"
COLS = ["Key", "Question no.", "Language", "Format", "Prompt", "Retrieval", "Subject", "Question", "Full input",
        "Model output", "Correct answer", "Model answer", "Right (1/0)"]
MMLU_X = ["Option A", "Option B", "Option C", "Option D", "Score A", "Score B", "Score C", "Score D"]
MGSM_X = ["Same number (1/0)", "Marked wrong only for formatting (1/0)"]
MISSING = "(Input not in this copy: the log kept in git has the retrieved passage removed. Run this script on the cluster.)"
BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def number(x):
    """'$1,200.00.' -> 1200.0; None if it is not one plain number."""
    t = str(x).replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(t)
    except ValueError:
        return None


def newest_logs(folder: Path) -> dict:
    """{(bench, lang, prompt): path}; full logs win over stripped ones, then the newest wins."""
    best = {}
    for p in folder.glob("*/*samples_*.jsonl*"):
        m = NAME.match(p.name)
        if not m:
            continue
        key, rank = (m[1], m[2], int(m[3])), (not p.name.startswith("stripped_"), m[4])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, p)
    return {k: v[1] for k, v in best.items()}


def rows_of(path: Path, bench: str, lang: str, prompt: int, fmt: str, retrieval: str) -> list[list]:
    docs = defaultdict(dict)
    with open_any(path) as f:
        for line in f:
            s = json.loads(line)
            docs[s["doc_id"]][s.get("filter")] = s
    out = []
    for i in sorted(docs):
        s = docs[i].get("flexible-extract") or next(iter(docs[i].values()))
        doc, pairs, no = s["doc"], args_list(s), i + 1
        inp = str(pairs[0][0]) if pairs else MISSING
        head = [f"{LANG[lang]}|{fmt}|{prompt}|{retrieval}|{no}", no, LANG[lang], fmt, prompt, retrieval]
        if bench == "afrimmlu":
            choices = ast.literal_eval(doc["choices"])
            lls = [first_ll(r) for r in s["resps"]]
            pick, gold = max(range(4), key=lls.__getitem__), "ABCD".index(doc["answer"])
            right = int(s["acc"] > 0)
            assert right == (pick == gold), f"{path.name} question {no}: log score disagrees with the pick"
            text = "\n".join(f"{'ABCD'[j]}: {choices[j]}   (score {lls[j]:.2f}){'   <- picked' if j == pick else ''}"
                             for j in range(4))
            out.append(head + [doc["subject"], doc["question"], inp, text, "ABCD"[gold], "ABCD"[pick], right]
                       + choices + lls)
        else:
            got, gold = s["filtered_resps"][0], s["target"]
            right = int(s["exact_match"] > 0)
            same = int(right or (number(got) is not None and number(got) == number(gold)))
            out.append(head + ["math", doc["question"], inp, s["resps"][0][0].strip(), str(gold), str(got), right,
                               same, same - right])
    return out


# ------------------------------------------------------------------ styling helpers
FONT = "Arial"
thin = Side(style="thin", color="BFBFBF")


def put(ws, ref, v, bold=False, size=10, color="000000", fmt=None, wrap=False, fill=None, align=None, italic=False):
    c = ws[ref]
    c.value = v
    c.font = Font(name=FONT, bold=bold, size=size, color=color, italic=italic)
    if fmt:
        c.number_format = fmt
    if wrap or align:
        c.alignment = Alignment(wrap_text=wrap, vertical="top" if wrap else "center", horizontal=align)
    if fill:
        c.fill = PatternFill("solid", fgColor=fill)
    return c


def header(ws, row, names, col=1):
    for j, n in enumerate(names):
        put(ws, f"{L(col + j)}{row}", n, bold=True, color="FFFFFF", fill=INK, wrap=True, align="center" if j else "left")


def data_sheet(wb, title, names, rows):
    ws = wb.create_sheet(title)
    header(ws, 1, names)
    ws.row_dimensions[1].height = 42
    base, top = Font(name=FONT, size=9), Alignment(vertical="top")
    for r, row in enumerate(rows, start=2):
        for c, v in enumerate(row, start=1):
            cell = ws.cell(r, c)
            if isinstance(v, str):
                v = BAD.sub("", v)
                if len(v) > 32767:
                    raise ValueError(f"{title} row {r}: text too long for an Excel cell")
                cell.value = v
                cell.data_type = "s"          # text starting with "=" must not become a formula
            else:
                cell.value = v
            cell.font, cell.alignment = base, top
    widths = [4, 9, 12, 9, 8, 22, 24, 50, 50, 50, 10, 12, 8] + [18] * (len(names) - len(COLS))
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[L(j)].width = w
    ws.column_dimensions["A"].hidden = True
    ws.freeze_panes = "I2"
    ws.auto_filter.ref = f"A1:{L(len(names))}{len(rows) + 1}"
    for row in range(2, len(rows) + 2):
        ws.row_dimensions[row].height = 15
    if "Score A" in names:
        for j in range(names.index("Score A") + 1, names.index("Score D") + 2):
            for r in range(2, len(rows) + 2):
                ws.cell(r, j).number_format = "0.00"
    return ws


def bar(ws, anchor, title, first_col, last_col, head_row, rows, colors, ytitle="Accuracy", width=17, height=8.5,
        by_rows=True, ymax=1.0, labels=True, overlap=None):
    """Clustered columns. by_rows: each table row is a series, the header row gives the categories."""
    ch = BarChart()
    ch.type, ch.grouping = "col", "clustered"
    ch.title, ch.width, ch.height, ch.roundedCorners = title, width, height, False
    for r, color in zip(rows, colors):
        ch.add_data(Reference(ws, min_col=first_col - 1, max_col=last_col, min_row=r), from_rows=True, titles_from_data=True)
        ch.series[-1].graphicalProperties = GraphicalProperties(solidFill=color)
    ch.set_categories(Reference(ws, min_col=first_col, max_col=last_col, min_row=head_row))
    ch.y_axis.scaling.min, ch.y_axis.scaling.max = 0, ymax
    ch.y_axis.title, ch.y_axis.number_format = ytitle, "0%"
    ch.y_axis.majorGridlines.spPr = GraphicalProperties(ln=None)
    ch.y_axis.majorGridlines.spPr.ln = __import__("openpyxl").drawing.line.LineProperties(solidFill="E5E5E5")
    ch.x_axis.delete = ch.y_axis.delete = False
    ch.title.overlay = ch.y_axis.title.overlay = False
    ch.gapWidth = 60
    if len(colors) == 1:
        ch.legend = None
    else:
        ch.legend.position, ch.legend.overlay = "b", False
    if labels:
        ch.dataLabels = DataLabelList()
        ch.dataLabels.showVal = True
        for a in ("showSerName", "showCatName", "showLegendKey", "showPercent"):
            setattr(ch.dataLabels, a, False)
        ch.dataLabels.numFmt = "0%"
    ws.add_chart(ch, anchor)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "readable" / "gemma2-27b.xlsx"))
    a = ap.parse_args()

    # ---------------- read the logs
    data = {(b, r): [] for b in ("afrimmlu", "afrimgsm") for r in (False, True)}
    settings, sources, full_inputs = defaultdict(list), [], True
    jobs = []
    for lang in ("kin", "eng"):
        for fmt in ("nochat", "chat"):
            jobs.append((RAW / "baseline" / MODEL / (fmt if lang == "kin" else f"{fmt}_eng"), fmt, "none"))
    for name in RETRIEVAL:
        for fmt in ("nochat", "chat"):
            jobs.append((RAW / "rag" / name / MODEL / fmt, fmt, pretty(name)))
            jobs.append((RAW / "rag" / name / "afrimgsm" / MODEL / fmt, fmt, pretty(name)))
    for folder, fmt, retrieval in jobs:
        logs = newest_logs(folder)
        for bench in ("afrimmlu", "afrimgsm"):
            for lang in ("kin", "eng"):
                found = [logs.get((bench, lang, p)) for p in range(1, 6)]
                if not any(found):
                    continue
                if not all(found):
                    sys.exit(f"{folder}: {bench} {lang} does not have all 5 prompts")
                for p, path in enumerate(found, start=1):
                    rows = rows_of(path, bench, lang, p, fmt, retrieval)
                    if len(rows) != (500 if bench == "afrimmlu" else 250):
                        sys.exit(f"{path}: {len(rows)} questions")
                    data[(bench, retrieval != "none")] += rows
                    full_inputs &= rows[0][8] != MISSING
                settings[bench].append((LANG[lang], fmt, retrieval))
                sources.append((bench, LANG[lang], fmt, retrieval, str(folder.relative_to(ROOT))))
                print(f"{bench:9s} {lang} {fmt:7s} {retrieval}")

    wb = Workbook()
    sm = wb.active
    sm.title = "Summary"
    title = {"afrimmlu": "AfriMMLU", "afrimgsm": "AfriMGSM"}
    sheet = {(b, r): title[b] + (" retrieval" if r else "") for b in title for r in (False, True)}

    # ---------------- viewer (filled in below, placed second)
    vw = wb.create_sheet("Read one question")
    for b in title:
        wb.create_sheet(f"{title[b]} by question")
    pr = wb.create_sheet("Prompts")
    size = {}
    for (b, r), rows in data.items():
        if rows:
            data_sheet(wb, sheet[(b, r)], COLS + (MMLU_X if b == "afrimmlu" else MGSM_X), rows)
        size[(b, r)] = len(rows) + 1

    def rng(b, r, col):
        return f"'{sheet[(b, r)]}'!${col}$2:${col}${size[(b, r)]}"

    def avg(b, retrieval, value_col, *conds):
        r = retrieval != "none"
        return f"AVERAGEIFS({rng(b, r, value_col)}," + ",".join(f"{rng(b, r, c)},{v}" for c, v in conds) + ")"

    # ---------------- Summary
    put(sm, "A1", "Gemma 2 27B on AfriMMLU and AfriMGSM", bold=True, size=14, color=INK)
    put(sm, "A2", "Share of questions answered correctly. All numbers are formulas over the question sheets.", color="595959")
    sm.column_dimensions["A"].width = 40
    for c in range(2, 16):
        sm.column_dimensions[L(c)].width = 15
    sm.column_dimensions["D"].width = 22
    pos, row = {}, 4

    def table(b, value_col, heading, note, subset):
        nonlocal row
        put(sm, f"A{row}", heading, bold=True, size=12, color=INK)
        put(sm, f"A{row + 1}", note, color="595959")
        row += 2
        header(sm, row, ["Setting", "Language", "Format", "Retrieval"] + [f"Prompt {p}" for p in range(1, 6)]
               + ["Best", "Mean", "SD", "Questions"])
        sm.row_dimensions[row].height = 18
        head = row
        for lang, fmt, ret in subset:
            row += 1
            put(sm, f"A{row}", f"{lang}, {fmt}" + ("" if ret == "none" else f", {ret}"))
            for c, v in zip("BCD", (lang, fmt, ret)):
                put(sm, f"{c}{row}", v, align="center")
            for p in range(1, 6):
                f = avg(b, ret, value_col, ("C", f"$B{row}"), ("D", f"$C{row}"), ("F", f"$D{row}"), ("E", p))
                put(sm, f"{L(4 + p)}{row}", "=" + f, fmt="0.0%", align="center")
            for c, f in (("J", "MAX"), ("K", "AVERAGE"), ("L", "STDEV")):
                put(sm, f"{c}{row}", f"={f}(E{row}:I{row})", fmt="0.0%", bold=c != "L", align="center")
            r = ret != "none"
            put(sm, f"M{row}", f"=COUNTIFS({rng(b, r, 'C')},$B{row},{rng(b, r, 'D')},$C{row},{rng(b, r, 'F')},$D{row},{rng(b, r, 'E')},1)",
                fmt="0", align="center")
            for c in range(1, 14):
                sm.cell(row, c).border = Border(bottom=thin)
        pos[heading] = (head, head + 1, row)
        row += 2

    base = {b: [s for s in settings[b] if s[2] == "none"] for b in title}
    rag = {b: [s for s in settings[b] if s[2] != "none"] for b in title}
    table("afrimmlu", "M", "AfriMMLU, no retrieval", "Right = the correct option has the highest log-likelihood. Chance is 25%.", base["afrimmlu"])
    table("afrimgsm", "M", "AfriMGSM, no retrieval", "Right = IrokoBench's score: the last number in the output equals the gold answer as text.", base["afrimgsm"])
    table("afrimgsm", "N", "AfriMGSM, no retrieval, comparing numbers instead of text",
          "Not IrokoBench's score. Also counts answers such as $29.00 for 29, which the table above marks wrong.", base["afrimgsm"])
    put(sm, f"A{row}", "AfriMMLU by subject, mean over the 5 prompts", bold=True, size=12, color=INK)
    row += 1
    header(sm, row, ["Setting", "Language", "Format", "Retrieval"] + [s.replace("high_school_", "").replace("_", " ") for s in SUBJECTS])
    sm.row_dimensions[row].height = 30
    subj = row
    for lang, fmt, ret in base["afrimmlu"]:
        row += 1
        put(sm, f"A{row}", f"{lang}, {fmt}")
        for c, v in zip("BCD", (lang, fmt, ret)):
            put(sm, f"{c}{row}", v, align="center")
        for j, s in enumerate(SUBJECTS):
            f = avg("afrimmlu", ret, "M", ("C", f"$B{row}"), ("D", f"$C{row}"), ("G", f'"{s}"'))
            put(sm, f"{L(5 + j)}{row}", "=" + f, fmt="0.0%", align="center")
        for c in range(1, 10):
            sm.cell(row, c).border = Border(bottom=thin)
    row += 2
    for b in title:
        if rag[b]:
            table(b, "M", f"{title[b]} with retrieved passages (Kinyarwanda)",
                  "Compare with the Kinyarwanda rows of the table without retrieval.", rag[b])
    sm.freeze_panes = "B4"
    sm.sheet_view.showGridLines = False

    # charts, to the right of the tables
    for anchor, key, name in (("O4", "AfriMMLU, no retrieval", "AfriMMLU accuracy by prompt"),
                              ("O22", "AfriMGSM, no retrieval", "AfriMGSM accuracy by prompt")):
        h, r0, r1 = pos[key]
        # series names come from column D, so use a small helper block with the labels next to the values
        b = "afrimmlu" if "MMLU" in key else "afrimgsm"
        hc = 40 if b == "afrimmlu" else 50
        for p in range(1, 6):
            put(sm, f"{L(hc + p)}{h}", f"Prompt {p}", color="808080")
        for r in range(r0, r1 + 1):
            put(sm, f"{L(hc)}{r}", f"=A{r}", color="808080")
            for p in range(1, 6):
                put(sm, f"{L(hc + p)}{r}", f"={L(4 + p)}{r}", fmt="0%", color="808080")
        bar(sm, anchor, name, hc + 1, hc + 5, h, range(r0, r1 + 1), COLORS, width=24)
    for r in range(subj, subj + 5):
        put(sm, f"{L(40)}{r}", None if r == subj else f"=A{r}", color="808080")
        for j in range(5):
            put(sm, f"{L(41 + j)}{r}", f"={L(5 + j)}{r}", fmt="0%", color="808080")
    bar(sm, "O40", "AfriMMLU accuracy by subject (mean of 5 prompts)", 41, 45, subj, range(subj + 1, subj + 5), COLORS, width=24)
    # effect of retrieval: one column per setting, mean over prompts
    anchor_row = 58
    for b in title:
        if not rag[b]:
            continue
        h, r0, r1 = pos[f"{title[b]} with retrieved passages (Kinyarwanda)"]
        rets = ["none"] + list(dict.fromkeys(s[2] for s in rag[b]))
        top = h
        for j, ret in enumerate(rets):
            put(sm, f"{L(41 + j)}{top}", "no retrieval" if ret == "none" else ret, color="808080")
        for i, fmt in enumerate(("nochat", "chat"), start=1):
            put(sm, f"{L(40)}{top + i}", fmt, color="808080")
            for j, ret in enumerate(rets):
                src = pos[f"{title[b]}, no retrieval"] if ret == "none" else (h, r0, r1)
                for r in range(src[1], src[2] + 1):
                    if (sm[f"B{r}"].value, sm[f"C{r}"].value, sm[f"D{r}"].value) == ("Kinyarwanda", fmt, ret):
                        put(sm, f"{L(41 + j)}{top + i}", f"=K{r}", fmt="0.0%", color="808080")
        bar(sm, f"O{anchor_row}", f"{title[b]} Kinyarwanda: mean accuracy with and without passages", 41, 40 + len(rets), top,
            (top + 1, top + 2), COLORS, width=24, ymax=0.5)
        anchor_row += 18
    put(sm, f"{L(40)}2", "Chart data (linked to the tables on the left)", color="808080", italic=True)

    # ---------------- by question
    for b in title:
        ws = wb[f"{title[b]} by question"]
        kin = {r[1]: r for r in data[(b, False)] if r[2] == "Kinyarwanda" and r[3] == "nochat" and r[4] == 1}
        eng = {r[1]: r for r in data[(b, False)] if r[2] == "English" and r[3] == "nochat" and r[4] == 1}
        assert all(kin[i][10] == eng[i][10] for i in kin), "Kinyarwanda and English questions are not aligned"
        put(ws, "A1", f"{title[b]}: under how many of the 5 prompts was each question answered correctly?", bold=True, size=12, color=INK)
        names = ["Question no.", "Subject", "Question (Kinyarwanda)", "Question (English)", "Correct answer"]
        header(ws, 3, names + [f"{l}, {f}" + ("" if r == "none" else f", {r}") for l, f, r in settings[b]])
        ws.row_dimensions[3].height = 58
        n = len(kin)
        # rows of one setting are contiguous blocks of 5 x n rows, so each count needs only its own block
        start, at = {}, {False: 2, True: 2}
        for s in settings[b]:
            r = s[2] != "none"
            start[s] = at[r]
            at[r] += 5 * n
        for s in settings[b]:
            block = data[(b, s[2] != "none")][start[s] - 2: start[s] - 2 + 5 * n]
            assert {(x[2], x[3], x[5]) for x in block} == {s}
        for i, no in enumerate(sorted(kin), start=4):
            for c, v in zip("ABCDE", (no, kin[no][6], kin[no][7], eng[no][7], kin[no][10])):
                cell = put(ws, f"{c}{i}", v, size=9, wrap=c in "CD", align=None if c in "BCD" else "center")
                if isinstance(v, str):
                    cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=c in "CD", vertical="top", horizontal=cell.alignment.horizontal)
            for k, s in enumerate(settings[b]):
                q, a0 = sheet[(b, s[2] != "none")], start[s]
                a1 = a0 + 5 * n - 1
                put(ws, f"{L(6 + k)}{i}", f"=SUMIFS('{q}'!$M${a0}:$M${a1},'{q}'!$B${a0}:$B${a1},$A{i})", size=9, fmt="0", align="center")
            ws.row_dimensions[i].height = min(400, 12 * max(1 + len(t) // 50 + t.count("\n") for t in (kin[no][7], eng[no][7])) + 4)
        last = L(5 + len(settings[b]))
        ws.conditional_formatting.add(f"F4:{last}{3 + n}", ColorScaleRule(
            start_type="num", start_value=0, start_color="FFFFFF", end_type="num", end_value=5, end_color="CEA3FF"))
        for c, w in zip("ABCDE", (10, 24, 55, 55, 10)):
            ws.column_dimensions[c].width = w
        for k in range(len(settings[b])):
            ws.column_dimensions[L(6 + k)].width = 14
        ws.freeze_panes = "F4"
        ws.auto_filter.ref = f"A3:{last}{3 + n}"

    # ---------------- prompts
    put(pr, "A1", "The 5 prompts exactly as Gemma 2 received them, shown with question 1", bold=True, size=12, color=INK)
    header(pr, 3, ["Dataset", "Language", "Prompt", "nochat (raw prompt)", "chat (inside Gemma's chat template)"])
    r = 3
    for b in title:
        for lang in LANG.values():
            for p in range(1, 6):
                r += 1
                for c, v in zip("ABC", (title[b], lang, p)):
                    put(pr, f"{c}{r}", v, wrap=True)
                for c, fmt in (("D", "nochat"), ("E", "chat")):
                    t = next(x[8] for x in data[(b, False)] if (x[1], x[2], x[3], x[4]) == (1, lang, fmt, p))
                    put(pr, f"{c}{r}", t, size=9, wrap=True).data_type = "s"
                    lines = sum(1 + len(q) // 78 for q in t.split("\n"))
                    pr.row_dimensions[r].height = max(pr.row_dimensions[r].height or 0, min(400, 12.5 * lines + 6))
    for c, w in zip("ABCDE", (12, 14, 9, 80, 80)):
        pr.column_dimensions[c].width = w
    pr.freeze_panes = "A4"
    r += 2
    put(pr, f"A{r}", "Where each run was read from", bold=True, size=12, color=INK)
    for x in sources:
        r += 1
        put(pr, f"A{r}", title[x[0]]), put(pr, f"B{r}", x[1]), put(pr, f"C{r}", x[2]), put(pr, f"D{r}", x[3]), put(pr, f"E{r}", x[4])

    # ---------------- viewer
    put(vw, "A1", "Read one question", bold=True, size=14, color=INK)
    put(vw, "A2", "Pick from the yellow cells. The rest updates by itself.", color="595959")
    rets = ["none"] + list(dict.fromkeys(s[2] for b in title for s in rag[b]))
    picks = [("Dataset", "AfriMMLU", ["AfriMMLU", "AfriMGSM"]), ("Language", "Kinyarwanda", list(LANG.values())),
             ("Format", "nochat", ["nochat", "chat"]), ("Prompt", 1, [1, 2, 3, 4, 5]), ("Retrieval", "none", rets),
             ("Question no.", 1, None)]
    for i, (name, v, options) in enumerate(picks, start=4):
        put(vw, f"A{i}", name, bold=True)
        put(vw, f"B{i}", v, color="0000FF", fill="FFFF00", align="left")
        if options:
            dv = DataValidation(type="list", formula1='"' + ",".join(map(str, options)) + '"', allow_blank=False)
        else:
            dv = DataValidation(type="whole", operator="between", formula1="1", formula2="500")
            put(vw, "C9", "AfriMMLU 1 to 500, AfriMGSM 1 to 250", color="808080")
        vw.add_data_validation(dv)
        dv.add(f"B{i}")
    put(vw, "A10", "Row in sheet", color="808080")
    put(vw, "B10", "=IFERROR(MATCH(B5&\"|\"&B6&\"|\"&B7&\"|\"&B8&\"|\"&B9,INDIRECT(\"'\"&B4&IF(B8=\"none\",\"\",\" retrieval\")&\"'!A:A\"),0),\"No such run\")",
        color="808080", align="left")

    def look(col):
        return (f"=IF(ISNUMBER($B$10),INDEX(INDIRECT(\"'\"&$B$4&IF($B$8=\"none\",\"\",\" retrieval\")&\"'!{col}:{col}\"),$B$10),\"\")")
    for i, (name, col) in enumerate((("Subject", "G"), ("Correct answer", "K"), ("Model answer", "L"), ("Right (1/0)", "M")), start=4):
        put(vw, f"E{i}", name, bold=True)
        put(vw, f"F{i}", look(col), align="left")
    for ref, name, col in (("A12", "Full input", "I"), ("E12", "Model output", "J")):
        put(vw, ref, name, bold=True, color="FFFFFF", fill=INK)
        c0, c1 = ("A", "C") if ref == "A12" else ("E", "F")
        for c in "BC" if c0 == "A" else "F":
            vw[f"{c}12"].fill = PatternFill("solid", fgColor=INK)
        vw.merge_cells(f"{c0}13:{c1}60")
        put(vw, f"{c0}13", look(col), wrap=True)
    put(vw, "E9", "In AfriMMLU Gemma writes nothing: the output is its score for each option, and the highest score is its answer.", color="808080")
    for c, w in zip("ABCDEFG", (16, 24, 40, 3, 18, 62, 38)):
        vw.column_dimensions[c].width = w
    vw.sheet_view.showGridLines = False

    wb.calculation.fullCalcOnLoad = True
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"\nwrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not full_inputs:
        print("note: some retrieval inputs are missing (only the stripped logs are here)")


if __name__ == "__main__":
    main()