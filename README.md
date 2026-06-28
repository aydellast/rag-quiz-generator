---
title: RAG Quiz Generator
emoji: 📚
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# 📚 RAG Quiz Generator

Aplikasi **Generator Soal Otomatis dari PDF Materi** menggunakan pipeline **Retrieval-Augmented Generation (RAG)**.

## Fitur

- Upload PDF materi pembelajaran.
- Ekstraksi teks PDF.
- Chunking dengan overlap.
- Embedding menggunakan `sentence-transformers/all-MiniLM-L6-v2`.
- Vector search menggunakan FAISS.
- Generate soal memakai Hugging Face Inference API.
- Jenis soal: Pilihan Ganda, Isian Singkat, Benar/Salah.
- Tingkat kesulitan: LOTS dan HOTS.
- Evaluasi otomatis struktur soal.
- Evaluasi opsional Semantic Similarity dan BLEU jika ada ground truth JSON.
- Download TXT, JSON, CSV, Excel, PDF, dan PNG chart.

## Environment Variables / Secrets

Tambahkan di Hugging Face Spaces → Settings → Variables and secrets:

- Secret: `HF_TOKEN` = token Hugging Face kalian.
- Variable opsional: `HF_MODEL_ID` = `Qwen/Qwen2.5-7B-Instruct`
- Variable opsional: `EMBEDDING_MODEL_ID` = `sentence-transformers/all-MiniLM-L6-v2`

Jangan upload file `.env` ke repository.
