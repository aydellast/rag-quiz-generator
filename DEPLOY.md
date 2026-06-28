# Tutorial Deploy ke Hugging Face Spaces

## 1. Siapkan token Hugging Face

1. Buka https://huggingface.co/settings/tokens
2. Klik **New token**.
3. Pilih token tipe **Read** atau **Fine-grained** dengan akses inference.
4. Copy token yang diawali `hf_...`.
5. Jangan taruh token di kode atau GitHub.

## 2. Test lokal dulu

```bash
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Isi `.env`:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
HF_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
EMBEDDING_MODEL_ID=sentence-transformers/all-MiniLM-L6-v2
```

Jalankan:

```bash
streamlit run app.py
```

## 3. Push ke GitHub

```bash
git init
git add .
git commit -m "initial rag quiz generator"
git branch -M main
git remote add origin https://github.com/USERNAME/rag-quiz-generator.git
git push -u origin main
```

Pastikan `.env` tidak ikut terupload.

## 4. Buat Hugging Face Space

1. Buka https://huggingface.co/spaces
2. Klik **Create new Space**.
3. Isi nama Space, misalnya `rag-quiz-generator`.
4. Pilih SDK: **Docker**.
5. Visibility boleh Public sesuai kebutuhan tugas.
6. Buat Space.

## 5. Upload / connect repo

Ada dua cara:

### Cara A: upload file manual
Upload semua file project ke Space:
- `app.py`
- `requirements.txt`
- `Dockerfile`
- `README.md`
- folder `modules/`
- `ground_truth_example.json` opsional

### Cara B: pakai Git
Clone Space repo lalu copy semua file project ke repo Space, kemudian push.

```bash
git clone https://huggingface.co/spaces/USERNAME/NAMA_SPACE
cd NAMA_SPACE
# copy semua file project ke folder ini
git add .
git commit -m "deploy rag quiz generator"
git push
```

## 6. Masukkan HF_TOKEN di Space

Di halaman Space:

1. Klik **Settings**.
2. Buka **Variables and secrets**.
3. Klik **New secret**.
4. Isi:
   - Name: `HF_TOKEN`
   - Value: token `hf_...`
5. Klik save.

Tambahkan variable opsional:

- Name: `HF_MODEL_ID`
- Value: `Qwen/Qwen2.5-7B-Instruct`

- Name: `EMBEDDING_MODEL_ID`
- Value: `sentence-transformers/all-MiniLM-L6-v2`

Setelah secret/variable ditambah, Space akan restart otomatis.

## 7. Test aplikasi

1. Tunggu status menjadi **Running**.
2. Upload PDF kecil/menengah dulu, misalnya 20-50 halaman.
3. Klik proses PDF.
4. Generate 1-3 soal dulu.
5. Jika berhasil, baru naikkan jumlah soal.

## Catatan error umum

- Jika error token: pastikan `HF_TOKEN` di Secrets sudah benar.
- Jika error model: ganti `HF_MODEL_ID` ke model lain yang tersedia di Hugging Face Inference Providers.
- Jika loading lama: pakai embedding `sentence-transformers/all-MiniLM-L6-v2`, jangan `BAAI/bge-m3` dulu.
- Jika PDF scan tidak terbaca: file perlu OCR, karena app ini membaca PDF teks digital.
