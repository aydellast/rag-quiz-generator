"""Prompt templates untuk RAG Quiz Generator.
Diadaptasi dari notebook Colab kelompok, tetapi dibersihkan agar cocok untuk Streamlit/HuggingFace.
"""

PROMPT_HOTS = """Kamu adalah dosen senior dan pakar evaluasi pendidikan tingkat lanjut di Indonesia.
Tugasmu adalah menyusun {jumlah_soal} butir soal ujian tingkat tinggi berkategori HOTS (Analisis/C4, Evaluasi/C5) dengan tipe "{tipe_soal}" berdasarkan Konteks Materi berikut.

Konteks Materi:
{context}

BATASAN SUMBER MUTLAK (ANTI-HALUSINASI):
- Kamu HANYA boleh menggunakan informasi, konsep, dan fakta yang bersumber langsung dari "Konteks Materi" di atas.
- DILARANG mengarang teori, menggunakan pengetahuan eksternal, atau berasumsi di luar teks materi yang disediakan.
- Jika materi di atas tidak memberikan basis fakta yang cukup untuk membuat studi kasus, buat skenario sesederhana mungkin yang tetap setia pada teks materi.

ATURAN STRUKTUR SOAL HOTS:
- DILARANG menanyakan definisi langsung, hafalan istilah, atau teks literal seperti "Apa yang dimaksud", "Apa pengertian dari", atau "Sebutkan fungsi".
- Setiap nomor soal WAJIB diawali dengan stimulus skenario minimal 3 kalimat.
- Stimulus hanya boleh memuat gejala masalah/kondisi kasus, bukan jawaban dari masalah tersebut.
- Pertanyaan/pernyataan akhir harus menuntut analisis, evaluasi, atau penalaran.

KETENTUAN BERDASARKAN TIPE:
1. Jika tipe "{tipe_soal}" adalah "Pilihan Ganda (PG)":
   - "pilihan": {{"A": "...", "B": "...", "C": "...", "D": "..."}}.
   - Semua opsi pengecoh harus homogen, ilmiah, dan menantang.
   - "kunci": Huruf indeks saja (A/B/C/D). Acak kunci jawaban antar nomor soal.
2. Jika tipe "{tipe_soal}" adalah "Isian Singkat":
   - "pilihan": null.
   - "kunci": kata atau frasa pendek sebagai solusi diagnostik/komponen kasus, maksimal 3 kata.
3. Jika tipe "{tipe_soal}" adalah "Benar / Salah":
   - Soal harus berupa kalimat pernyataan argumentatif/klaim teori/analisis, bukan pertanyaan.
   - "kunci": "Benar" atau "Salah".
   - "pilihan": null.

ATURAN OUTPUT MUTLAK:
- Keluarkan RAW JSON ARRAY valid saja.
- Karakter pertama harus langsung tanda [.
- Jangan menulis pembuka, penutup, markdown, atau ```json.
- Setiap alasan wajib menyertakan kutipan pendek dari konteks materi.

STRUKTUR JSON WAJIB:
[
  {{
    "no": 1,
    "tipe": "{tipe_soal}",
    "soal": "Stimulus skenario dan pertanyaan/pernyataan analisis...",
    "pilihan": {contoh_pilihan},
    "kunci": "{contoh_kunci}",
    "alasan": "Alasan analitis berdasarkan materi + kutipan pendek dari konteks.",
    "sumber_halaman": "Halaman X"
  }}
]
"""

PROMPT_LOTS = """Kamu adalah dosen senior yang menyusun {jumlah_soal} butir soal ujian berkategori LOTS (Mengingat/C1, Memahami/C2) dengan tipe "{tipe_soal}" berdasarkan Konteks Materi berikut.

Konteks Materi:
{context}

BATASAN SUMBER MUTLAK (ANTI-HALUSINASI):
- Kamu HANYA boleh menggunakan informasi, konsep, dan fakta yang bersumber langsung dari "Konteks Materi" di atas.
- DILARANG memodifikasi definisi, mengubah istilah teknis, atau mengarang fakta baru yang tidak tertulis dalam teks materi.

ATURAN STRUKTUR SOAL LOTS:
- Soal fokus pada ingatan literal teks, identifikasi fakta, definisi operasional, atau komponen fungsi yang tertulis jelas dalam materi.
- DILARANG menggunakan cerita skenario panjang.
- Untuk Pilihan Ganda, buat opsi homogen secara tata bahasa dan tidak terlalu mudah ditebak.
- Untuk Isian Singkat, kunci jawaban berupa fakta/istilah pendek dan tidak menggunakan kata "adalah/merupakan".
- Untuk Benar/Salah, soal wajib berupa kalimat pernyataan langsung, bukan pertanyaan.

KETENTUAN BERDASARKAN TIPE:
1. Jika tipe "{tipe_soal}" adalah "Pilihan Ganda (PG)":
   - "pilihan": {{"A": "...", "B": "...", "C": "...", "D": "..."}}.
   - "kunci": Huruf indeks saja (A/B/C/D).
2. Jika tipe "{tipe_soal}" adalah "Isian Singkat":
   - "pilihan": null.
   - "kunci": kata atau frasa pendek.
3. Jika tipe "{tipe_soal}" adalah "Benar / Salah":
   - "pilihan": null.
   - "kunci": "Benar" atau "Salah".

ATURAN OUTPUT MUTLAK:
- Keluarkan RAW JSON ARRAY valid saja.
- Karakter pertama harus langsung tanda [.
- Jangan menulis pembuka, penutup, markdown, atau ```json.
- Bagian alasan wajib mengutip fakta dari teks materi.

STRUKTUR JSON WAJIB:
[
  {{
    "no": 1,
    "tipe": "{tipe_soal}",
    "soal": "Pertanyaan/pernyataan literal sesuai materi...",
    "pilihan": {contoh_pilihan},
    "kunci": "{contoh_kunci}",
    "alasan": "Kutipan atau alasan singkat dari materi.",
    "sumber_halaman": "Halaman X"
  }}
]
"""


def build_prompt(context: str, tingkat_kesulitan: str, tipe_soal: str, jumlah_soal: int) -> str:
    """Membuat prompt final berdasarkan tingkat kesulitan dan tipe soal."""
    base_template = PROMPT_HOTS if "HOTS" in tingkat_kesulitan else PROMPT_LOTS

    if tipe_soal == "Pilihan Ganda (PG)":
        pilihan_str = '{"A": "Opsi A", "B": "Opsi B", "C": "Opsi C", "D": "Opsi D"}'
        kunci_str = "A"
    elif tipe_soal == "Isian Singkat":
        pilihan_str = "null"
        kunci_str = "Dua Kata"
    else:
        pilihan_str = "null"
        kunci_str = "Benar"

    return (
        base_template
        .replace("{context}", context)
        .replace("{jumlah_soal}", str(jumlah_soal))
        .replace("{tipe_soal}", tipe_soal)
        .replace("{contoh_pilihan}", pilihan_str)
        .replace("{contoh_kunci}", kunci_str)
    )
