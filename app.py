import json
import os
import tempfile
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from modules.evaluation import (
    compute_self_evaluation,
    evaluate_with_ground_truth,
    summary_text,
)
from modules.export_utils import (
    make_csv_bytes,
    make_eval_chart_png,
    make_excel_bytes,
    make_json_bytes,
    make_pdf_bytes,
    make_txt_bytes,
    questions_to_text,
)
from modules.generator import DEFAULT_MODEL_ID, generate_questions_from_context
from modules.rag import build_vector_store_from_pdf, retrieve_context


load_dotenv()

st.set_page_config(
    page_title="RAG Quiz Generator",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Quiz Generator dari PDF Materi")
st.caption("Kelompok TextPy - Proyek UAS NLP | RAG + FAISS + HuggingFace Inference API")


# =============================================================================
# SESSION STATE
# =============================================================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0

if "questions" not in st.session_state:
    st.session_state.questions = []

if "df_eval" not in st.session_state:
    st.session_state.df_eval = pd.DataFrame()

if "df_semantic" not in st.session_state:
    st.session_state.df_semantic = pd.DataFrame()

if "last_context" not in st.session_state:
    st.session_state.last_context = ""

if "chart_png" not in st.session_state:
    st.session_state.chart_png = None


# =============================================================================
# SIDEBAR
# =============================================================================

st.sidebar.header("⚙️ Pengaturan RAG")

model_id = st.sidebar.text_input(
    "HF Model ID",
    value=os.getenv("HF_MODEL_ID", DEFAULT_MODEL_ID),
    help=(
        "Contoh: Qwen/Qwen2.5-7B-Instruct. "
        "Bisa diganti lewat HF_MODEL_ID di HuggingFace Variables."
    ),
)

embedding_model = st.sidebar.text_input(
    "Embedding model",
    value=os.getenv(
        "EMBEDDING_MODEL_ID",
        "sentence-transformers/all-MiniLM-L6-v2",
    ),
)

chunk_size = st.sidebar.slider(
    "Chunk size",
    min_value=500,
    max_value=2000,
    value=1000,
    step=100,
)

chunk_overlap = st.sidebar.slider(
    "Chunk overlap",
    min_value=0,
    max_value=500,
    value=200,
    step=50,
)

top_k = st.sidebar.slider(
    "Top-k retrieval",
    min_value=1,
    max_value=8,
    value=3,
)

st.sidebar.header("📝 Pengaturan Soal")

tingkat_kesulitan = st.sidebar.radio(
    "Tingkat Kesulitan",
    [
        "LOTS (Mengingat/Hafalan)",
        "HOTS (Analisis/Penalaran)",
    ],
)

tipe_soal = st.sidebar.selectbox(
    "Jenis Soal",
    [
        "Pilihan Ganda (PG)",
        "Isian Singkat",
        "Benar / Salah",
    ],
)

jumlah_soal = st.sidebar.slider(
    "Jumlah Soal",
    min_value=1,
    max_value=10,
    value=3,
)

topik_query = st.sidebar.text_input(
    "Topik / query retrieval",
    value="materi utama yang paling penting untuk dibuat soal",
)

temperature = st.sidebar.slider(
    "Temperature LLM",
    min_value=0.0,
    max_value=1.0,
    value=0.1,
    step=0.1,
)

max_tokens = st.sidebar.slider(
    "Max output tokens",
    min_value=500,
    max_value=4000,
    value=2200,
    step=100,
)


# =============================================================================
# TOKEN WARNING
# =============================================================================

if not (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")):
    st.warning(
        "HF_TOKEN belum terdeteksi. Lokal: isi .env. "
        "HuggingFace Spaces: masukkan di Settings → Variables and secrets → New secret."
    )


# =============================================================================
# UPLOAD PDF + INDEXING
# =============================================================================

col_left, col_right = st.columns([1.1, 0.9])

with col_left:
    st.subheader("1️⃣ Upload dan proses PDF")

    uploaded_file = st.file_uploader(
        "Unggah PDF materi",
        type=["pdf"],
    )

    if uploaded_file is not None:
        st.info(
            f"File diterima: {uploaded_file.name} "
            f"({uploaded_file.size / 1024:.1f} KB)"
        )

        if st.button("🔎 Proses PDF dan Bangun Vector Store", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name

            with st.spinner(
                "Membaca PDF, chunking, embedding, dan membuat FAISS index..."
            ):
                try:
                    vector_store, chunks = build_vector_store_from_pdf(
                        temp_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        embedding_model_name=embedding_model,
                    )

                    st.session_state.vector_store = vector_store
                    st.session_state.chunks_count = len(chunks)
                    st.session_state.questions = []
                    st.session_state.df_eval = pd.DataFrame()
                    st.session_state.df_semantic = pd.DataFrame()
                    st.session_state.last_context = ""
                    st.session_state.chart_png = None

                    st.success(
                        f"PDF berhasil diproses. Total chunk: {len(chunks)}"
                    )

                except Exception as e:
                    st.session_state.vector_store = None
                    st.error(f"Gagal memproses PDF: {e}")

            try:
                os.remove(temp_path)
            except Exception:
                pass


with col_right:
    st.subheader("2️⃣ Generate soal")
    st.write("Setelah PDF diproses, klik tombol generate di bawah.")

    if st.session_state.vector_store is not None:
        st.success(
            f"Vector store siap. Total chunk: {st.session_state.chunks_count}"
        )
    else:
        st.info("Belum ada vector store. Proses PDF dulu.")

    generate_clicked = st.button(
        "🚀 Generate Soal Sekarang",
        disabled=st.session_state.vector_store is None,
    )

    if generate_clicked:
        with st.spinner(
            "Mengambil konteks relevan dan memanggil HuggingFace LLM..."
        ):
            try:
                context = retrieve_context(
                    st.session_state.vector_store,
                    query=topik_query,
                    top_k=top_k,
                )

                st.session_state.last_context = context

                questions = generate_questions_from_context(
                    context=context,
                    tingkat_kesulitan=tingkat_kesulitan,
                    tipe_soal=tipe_soal,
                    jumlah_soal=jumlah_soal,
                    model_id=model_id,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                if not questions:
                    st.error(
                        "LLM tidak mengembalikan JSON soal yang valid. "
                        "Coba turunkan jumlah soal atau ganti model HF."
                    )
                else:
                    st.session_state.questions = questions
                    st.session_state.df_eval = compute_self_evaluation(questions)
                    st.session_state.df_semantic = pd.DataFrame()
                    st.session_state.chart_png = None

                    st.success(f"Berhasil membuat {len(questions)} soal.")

            except Exception as e:
                st.error(f"Terjadi kesalahan saat generate soal: {e}")


# =============================================================================
# OUTPUT
# =============================================================================

if st.session_state.questions:
    st.divider()

    st.subheader("📌 Hasil Generate Soal")

    st.text_area(
        "Preview hasil",
        value=questions_to_text(st.session_state.questions),
        height=430,
    )

    with st.expander("🔍 Lihat konteks hasil retrieval yang diberikan ke LLM"):
        st.text_area(
            "Retrieved context",
            value=st.session_state.last_context,
            height=300,
        )

    st.subheader("📊 Evaluasi Otomatis Struktur Soal")

    st.dataframe(
        st.session_state.df_eval,
        use_container_width=True,
    )

    st.code(
        summary_text(st.session_state.df_eval),
        language="text",
    )

    st.subheader("🧪 Evaluasi Semantic Similarity & BLEU (Opsional)")

    st.write(
        "Upload ground truth JSON jika ada. Format minimal: "
        "`[{\"soal\": \"...\", \"kunci\": \"...\"}]`. "
        "Jika belum ada, bagian ini bisa dilewati dan pakai evaluasi manusia di laporan."
    )

    gt_file = st.file_uploader(
        "Upload ground_truth.json",
        type=["json"],
        key="ground_truth",
    )

    if gt_file is not None and st.button("Hitung Semantic Similarity & BLEU"):
        try:
            gt_data: List[Dict[str, Any]] = json.loads(
                gt_file.getvalue().decode("utf-8")
            )

            df_semantic = evaluate_with_ground_truth(
                st.session_state.questions,
                gt_data,
                embedding_model_name=embedding_model,
            )

            st.session_state.df_semantic = df_semantic
            st.session_state.chart_png = None

            if df_semantic.empty:
                st.warning("Ground truth kosong atau tidak sesuai format.")
            else:
                st.success(
                    "Evaluasi semantic similarity dan BLEU berhasil dihitung."
                )

        except Exception as e:
            st.error(f"Gagal membaca/menghitung ground truth: {e}")

    if not st.session_state.df_semantic.empty:
        st.dataframe(
            st.session_state.df_semantic,
            use_container_width=True,
        )

    st.subheader("📈 Visualisasi Evaluasi")

    chart_png = None

    try:
        chart_png = make_eval_chart_png(
            st.session_state.df_eval,
            st.session_state.df_semantic,
        )

        st.session_state.chart_png = chart_png

        # Pakai use_column_width supaya aman di Streamlit versi lama.
        st.image(
            chart_png,
            caption="Grafik evaluasi otomatis",
            use_column_width=True,
        )

    except Exception as e:
        st.warning(f"Grafik evaluasi gagal dibuat: {e}")
        st.session_state.chart_png = None

    st.subheader("📥 Download Hasil")

    df_sem = (
        st.session_state.df_semantic
        if not st.session_state.df_semantic.empty
        else None
    )

    df_eval = (
        st.session_state.df_eval
        if not st.session_state.df_eval.empty
        else None
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    c1.download_button(
        "TXT",
        data=make_txt_bytes(st.session_state.questions),
        file_name="hasil_soal.txt",
        mime="text/plain",
    )

    c2.download_button(
        "JSON",
        data=make_json_bytes(st.session_state.questions),
        file_name="hasil_soal.json",
        mime="application/json",
    )

    c3.download_button(
        "CSV",
        data=make_csv_bytes(st.session_state.questions),
        file_name="hasil_soal.csv",
        mime="text/csv",
    )

    c4.download_button(
        "Excel",
        data=make_excel_bytes(
            st.session_state.questions,
            df_eval=df_eval,
            df_semantic=df_sem,
        ),
        file_name="hasil_soal.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
    )

    try:
        pdf_bytes = make_pdf_bytes(
            st.session_state.questions,
            df_eval=df_eval,
            df_semantic=df_sem,
        )

        c5.download_button(
            "PDF",
            data=pdf_bytes,
            file_name="hasil_soal.pdf",
            mime="application/pdf",
        )

    except Exception as e:
        c5.warning("PDF gagal dibuat.")
        st.warning(f"Detail error PDF: {e}")

    if st.session_state.chart_png:
        c6.download_button(
            "PNG Chart",
            data=st.session_state.chart_png,
            file_name="evaluasi_soal.png",
            mime="image/png",
        )

else:
    st.divider()
    st.info(
        "Hasil soal akan muncul di sini setelah PDF diproses dan tombol generate ditekan."
    )