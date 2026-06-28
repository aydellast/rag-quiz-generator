"""Export hasil soal dan evaluasi ke TXT, JSON, CSV, Excel, PDF, dan PNG chart."""

from __future__ import annotations

import io
import json
import re
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF


# =============================================================================
# TEXT FORMATTER
# =============================================================================

def questions_to_text(
    questions: List[Dict[str, Any]],
    title: str = "HASIL GENERASI SOAL"
) -> str:
    lines = [f"=== {title} ===", ""]

    for idx, item in enumerate(questions, start=1):
        lines.append(f"Soal No. {item.get('no', idx)}")
        lines.append(f"Tipe: {item.get('tipe', '-')}")
        lines.append(f"Pertanyaan/Pernyataan: {item.get('soal', '')}")

        pilihan = item.get("pilihan")

        if isinstance(pilihan, dict) and pilihan:
            for opsi in ["A", "B", "C", "D"]:
                if pilihan.get(opsi):
                    lines.append(f"  {opsi}. {pilihan.get(opsi)}")

        elif isinstance(pilihan, list) and pilihan:
            for i, value in enumerate(pilihan):
                label = chr(65 + i)
                lines.append(f"  {label}. {value}")

        lines.append(f"Kunci Jawaban: {item.get('kunci', '')}")
        lines.append(f"Alasan/Pembahasan: {item.get('alasan', '')}")
        lines.append(f"Sumber Rujukan: {item.get('sumber_halaman', '-')}")
        lines.append("-" * 60)
        lines.append("")

    return "\n".join(lines)


def questions_to_dataframe(questions: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []

    for idx, item in enumerate(questions, start=1):
        pilihan = item.get("pilihan", {})

        if not isinstance(pilihan, dict):
            pilihan = {}

        rows.append(
            {
                "No": item.get("no", idx),
                "Tipe": item.get("tipe", ""),
                "Pertanyaan": item.get("soal", ""),
                "Pilihan A": pilihan.get("A", "-"),
                "Pilihan B": pilihan.get("B", "-"),
                "Pilihan C": pilihan.get("C", "-"),
                "Pilihan D": pilihan.get("D", "-"),
                "Kunci Jawaban": item.get("kunci", ""),
                "Alasan": item.get("alasan", ""),
                "Sumber Halaman": item.get("sumber_halaman", "-"),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# DOWNLOAD BYTES
# =============================================================================

def make_json_bytes(questions: List[Dict[str, Any]]) -> bytes:
    return json.dumps(
        questions,
        ensure_ascii=False,
        indent=2
    ).encode("utf-8")


def make_txt_bytes(questions: List[Dict[str, Any]]) -> bytes:
    return questions_to_text(questions).encode("utf-8")


def make_csv_bytes(questions: List[Dict[str, Any]]) -> bytes:
    return questions_to_dataframe(questions).to_csv(
        index=False
    ).encode("utf-8-sig")


def make_excel_bytes(
    questions: List[Dict[str, Any]],
    df_eval: Optional[pd.DataFrame] = None,
    df_semantic: Optional[pd.DataFrame] = None
) -> bytes:
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        questions_to_dataframe(questions).to_excel(
            writer,
            index=False,
            sheet_name="Bank Soal AI"
        )

        if df_eval is not None and not df_eval.empty:
            df_eval.to_excel(
                writer,
                index=False,
                sheet_name="Evaluasi Struktur"
            )

        if df_semantic is not None and not df_semantic.empty:
            df_semantic.to_excel(
                writer,
                index=False,
                sheet_name="Semantic BLEU"
            )

    output.seek(0)
    return output.getvalue()


# =============================================================================
# PDF HELPER
# =============================================================================

def _latin_safe(text: Any) -> str:
    """
    Membersihkan teks agar aman untuk FPDF.
    FPDF core font tidak mendukung seluruh Unicode.
    """
    if text is None:
        return ""

    text = str(text)

    replacements = {
        "\u00a0": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
        "–": "-",
        "—": "-",
        "−": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "•": "-",
        "…": "...",
        "→": "->",
        "↓": "v",
        "↑": "^",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "✅": "[OK]",
        "❌": "[X]",
        "📚": "",
        "📊": "",
        "🧪": "",
        "🚀": "",
        "🔎": "",
        "⬇️": "",
        "⚠️": "PERINGATAN:",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = text.encode("latin-1", "replace").decode("latin-1")

    return text


def _break_long_words(text: Any, max_len: int = 38) -> str:
    """
    Memecah token yang terlalu panjang.
    Ini mencegah error:
    FPDFException: Not enough horizontal space to render a single character
    """
    text = _latin_safe(text)
    text = re.sub(r"\s+", " ", text).strip()

    safe_words = []

    for word in text.split(" "):
        if len(word) > max_len:
            chunks = [
                word[i:i + max_len]
                for i in range(0, len(word), max_len)
            ]
            safe_words.extend(chunks)
        else:
            safe_words.append(word)

    return " ".join(safe_words)


def _pdf_write(pdf: FPDF, text: Any, h: int = 6) -> None:
    """
    Menulis teks ke PDF dengan aman.
    Selalu reset X ke margin kiri agar width tidak menjadi terlalu kecil.
    """
    usable_width = pdf.w - pdf.l_margin - pdf.r_margin

    if text is None:
        text = ""

    text = str(text)

    for paragraph in text.split("\n"):
        paragraph = _break_long_words(paragraph)

        pdf.set_x(pdf.l_margin)

        if paragraph.strip() == "":
            pdf.ln(h)
        else:
            pdf.multi_cell(usable_width, h, paragraph)


def make_pdf_bytes(
    questions: List[Dict[str, Any]],
    df_eval: Optional[pd.DataFrame] = None,
    df_semantic: Optional[pd.DataFrame] = None
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(left=15, top=15, right=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    _pdf_write(pdf, "RAG Quiz Generator - Hasil Soal", h=8)

    pdf.set_font("Helvetica", "", 10)
    _pdf_write(
        pdf,
        "Dokumen ini berisi hasil generate soal otomatis dari PDF materi "
        "menggunakan pipeline RAG, embedding, FAISS, dan LLM.",
        h=6
    )

    pdf.ln(4)

    if not questions:
        pdf.set_font("Helvetica", "", 11)
        _pdf_write(pdf, "Belum ada soal yang dihasilkan.", h=6)

    for idx, item in enumerate(questions, start=1):
        if pdf.get_y() > 245:
            pdf.add_page()

        no = item.get("no", idx)
        tipe = item.get("tipe", "-")
        soal = item.get("soal", "")
        pilihan = item.get("pilihan")
        kunci = item.get("kunci", "")
        alasan = item.get("alasan", "")
        sumber = item.get("sumber_halaman", "-")

        pdf.set_font("Helvetica", "B", 12)
        _pdf_write(pdf, f"Soal {no} - {tipe}", h=7)

        pdf.set_font("Helvetica", "", 10)
        _pdf_write(pdf, f"Pertanyaan/Pernyataan: {soal}", h=6)

        if isinstance(pilihan, dict) and pilihan:
            for opsi in ["A", "B", "C", "D"]:
                if pilihan.get(opsi):
                    _pdf_write(pdf, f"{opsi}. {pilihan.get(opsi)}", h=6)

        elif isinstance(pilihan, list) and pilihan:
            for i, value in enumerate(pilihan):
                label = chr(65 + i)
                _pdf_write(pdf, f"{label}. {value}", h=6)

        pdf.set_font("Helvetica", "B", 10)
        _pdf_write(pdf, f"Kunci Jawaban: {kunci}", h=6)

        pdf.set_font("Helvetica", "", 10)
        _pdf_write(pdf, f"Alasan/Pembahasan: {alasan}", h=6)
        _pdf_write(pdf, f"Sumber Rujukan: {sumber}", h=6)

        pdf.ln(4)

    if df_eval is not None and not df_eval.empty:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        _pdf_write(pdf, "Ringkasan Evaluasi Struktur", h=8)

        pdf.set_font("Helvetica", "", 9)

        for _, row in df_eval.iterrows():
            line = (
                f"No {row.get('no')}: "
                f"panjang_soal={row.get('panjang_soal')}, "
                f"panjang_kunci={row.get('panjang_kunci')}, "
                f"panjang_alasan={row.get('panjang_alasan')}, "
                f"jumlah_pilihan={row.get('jumlah_pilihan')}, "
                f"kunci_di_pilihan={row.get('kunci_di_pilihan')}, "
                f"ada_sumber={row.get('ada_sumber')}"
            )
            _pdf_write(pdf, line, h=5)

    if df_semantic is not None and not df_semantic.empty:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        _pdf_write(pdf, "Ringkasan Evaluasi Semantic Similarity dan BLEU", h=8)

        pdf.set_font("Helvetica", "", 9)

        for _, row in df_semantic.iterrows():
            sim_soal = row.get("similarity_soal", 0)
            sim_kunci = row.get("similarity_kunci", 0)
            bleu_soal = row.get("bleu_soal", 0)
            bleu_kunci = row.get("bleu_kunci", 0)

            line = (
                f"No {row.get('no')}: "
                f"sim_soal={float(sim_soal):.3f}, "
                f"sim_kunci={float(sim_kunci):.3f}, "
                f"bleu_soal={float(bleu_soal):.3f}, "
                f"bleu_kunci={float(bleu_kunci):.3f}"
            )
            _pdf_write(pdf, line, h=5)

    data = pdf.output(dest="S")

    if isinstance(data, str):
        return data.encode("latin-1", errors="replace")

    return bytes(data)


# =============================================================================
# CHART EXPORT
# =============================================================================

def make_eval_chart_png(
    df_eval: pd.DataFrame,
    df_semantic: Optional[pd.DataFrame] = None
) -> bytes:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Evaluasi Kualitas Soal Ujian (RAG + HuggingFace)",
        fontsize=14,
        fontweight="bold"
    )

    if df_eval is not None and not df_eval.empty:
        x = df_eval["no"].values
        width = 0.25

        axes[0, 0].bar(
            x - width,
            df_eval["panjang_soal"],
            width,
            label="Soal"
        )
        axes[0, 0].bar(
            x,
            df_eval["panjang_kunci"],
            width,
            label="Kunci"
        )
        axes[0, 0].bar(
            x + width,
            df_eval["panjang_alasan"],
            width,
            label="Alasan"
        )

        axes[0, 0].set_title("Panjang Soal, Kunci, dan Alasan")
        axes[0, 0].set_xlabel("Nomor Soal")
        axes[0, 0].set_ylabel("Karakter")
        axes[0, 0].legend()

        axes[0, 1].bar(
            df_eval["no"],
            df_eval["jumlah_pilihan"]
        )
        axes[0, 1].set_title("Jumlah Pilihan Jawaban")
        axes[0, 1].set_xlabel("Nomor Soal")
        axes[0, 1].set_ylabel("Jumlah")
        axes[0, 1].set_ylim(0, 5)
    else:
        axes[0, 0].axis("off")
        axes[0, 1].axis("off")

    if df_semantic is not None and not df_semantic.empty:
        x = df_semantic["no"].values

        axes[1, 0].bar(
            x - 0.2,
            df_semantic["similarity_soal"],
            0.4,
            label="Similarity Soal"
        )
        axes[1, 0].bar(
            x + 0.2,
            df_semantic["similarity_kunci"],
            0.4,
            label="Similarity Kunci"
        )
        axes[1, 0].set_title("Semantic Similarity vs Ground Truth")
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].legend()

        axes[1, 1].bar(
            x - 0.2,
            df_semantic["bleu_soal"],
            0.4,
            label="BLEU Soal"
        )
        axes[1, 1].bar(
            x + 0.2,
            df_semantic["bleu_kunci"],
            0.4,
            label="BLEU Kunci"
        )
        axes[1, 1].set_title("BLEU Score vs Ground Truth")
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].legend()
    else:
        axes[1, 0].axis("off")
        axes[1, 1].axis("off")

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    return buf.getvalue()