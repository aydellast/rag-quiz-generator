"""Evaluasi kualitas soal: self-evaluation, semantic similarity, BLEU."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def compute_self_evaluation(questions: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for idx, item in enumerate(questions, start=1):
        teks_soal = str(item.get("soal", "") or "")
        teks_kunci = str(item.get("kunci", "") or "")
        teks_alasan = str(item.get("alasan", "") or "")
        pilihan = item.get("pilihan", {}) or {}
        sumber = str(item.get("sumber_halaman", "") or "")

        jumlah_pilihan = len(pilihan) if isinstance(pilihan, dict) else 0
        kunci_di_pilihan = None
        if isinstance(pilihan, dict) and jumlah_pilihan > 0:
            kunci_clean = teks_kunci.strip().upper()
            kunci_di_pilihan = kunci_clean in pilihan or any(
                kunci_clean == str(v).strip().upper() for v in pilihan.values()
            )

        rows.append(
            {
                "no": idx,
                "tipe": item.get("tipe", "-"),
                "panjang_soal": len(teks_soal),
                "panjang_kunci": len(teks_kunci),
                "panjang_alasan": len(teks_alasan),
                "jumlah_pilihan": jumlah_pilihan,
                "kunci_di_pilihan": kunci_di_pilihan,
                "ada_sumber": bool(sumber and sumber.strip() not in ["-", "null", "None"]),
            }
        )
    return pd.DataFrame(rows)


def _text_bleu(reference: str, candidate: str) -> float:
    if not reference or not candidate:
        return 0.0
    smoothie = SmoothingFunction().method1
    return float(sentence_bleu([reference.split()], candidate.split(), smoothing_function=smoothie))


def evaluate_with_ground_truth(
    generated: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> pd.DataFrame:
    """Membandingkan soal hasil AI dengan ground truth.

    Format ground truth minimal: [{"soal": "...", "kunci": "..."}, ...]
    Jumlah yang dibandingkan mengikuti minimum panjang kedua list.
    """
    n = min(len(generated), len(ground_truth))
    if n == 0:
        return pd.DataFrame()

    model = SentenceTransformer(embedding_model_name)
    rows = []

    for i in range(n):
        gen_soal = str(generated[i].get("soal", "") or "")
        gt_soal = str(ground_truth[i].get("soal", "") or "")
        gen_kunci = str(generated[i].get("kunci", "") or "")
        gt_kunci = str(ground_truth[i].get("kunci", "") or "")

        soal_emb = model.encode([gen_soal, gt_soal])
        kunci_emb = model.encode([gen_kunci, gt_kunci])

        sim_soal = cosine_similarity([soal_emb[0]], [soal_emb[1]])[0][0]
        sim_kunci = cosine_similarity([kunci_emb[0]], [kunci_emb[1]])[0][0]

        rows.append(
            {
                "no": i + 1,
                "similarity_soal": float(sim_soal),
                "similarity_kunci": float(sim_kunci),
                "bleu_soal": _text_bleu(gt_soal, gen_soal),
                "bleu_kunci": _text_bleu(gt_kunci, gen_kunci),
            }
        )

    return pd.DataFrame(rows)


def summary_text(df_eval: pd.DataFrame) -> str:
    if df_eval.empty:
        return "Tidak ada data evaluasi."

    lines = ["RINGKASAN EVALUASI OTOMATIS"]
    lines.append(f"Rata-rata panjang soal: {df_eval['panjang_soal'].mean():.0f} karakter")
    lines.append(f"Rata-rata panjang kunci: {df_eval['panjang_kunci'].mean():.0f} karakter")
    lines.append(f"Rata-rata panjang alasan: {df_eval['panjang_alasan'].mean():.0f} karakter")

    df_pg = df_eval[df_eval["jumlah_pilihan"] > 0]
    if not df_pg.empty:
        valid = int((df_pg["kunci_di_pilihan"] == True).sum())
        total = int(df_pg["kunci_di_pilihan"].notna().sum())
        pct = (valid / total * 100) if total else 0
        lines.append(f"Kunci valid pada opsi PG: {valid}/{total} ({pct:.0f}%)")

    ada_sumber = int((df_eval["ada_sumber"] == True).sum())
    lines.append(f"Soal dengan sumber halaman: {ada_sumber}/{len(df_eval)} ({ada_sumber/len(df_eval)*100:.0f}%)")
    return "\n".join(lines)
