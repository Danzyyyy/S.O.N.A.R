# Fitur Upload File S.O.N.A.R

Fitur upload memungkinkan pengguna mengunggah dokumen **SOP** (`.md`, `.pdf`, `.txt`) maupun **dataset komentar media sosial** (`.csv`) langsung melalui halaman web S.O.N.A.R (`GET /upload`), endpoint FastAPI (`POST /api/upload`), atau dashboard Streamlit (`app.py`), lalu langsung masuk ke pipeline ingest OpenSearch tanpa perlu menjalankan perintah ingest manual dari terminal.

---

## 1. Format File, Batas Ukuran, dan Validasi

| Jenis | Ekstensi | Folder Penyimpanan | Target Index OpenSearch | Pipeline yang Dipakai |
| :--- | :--- | :--- | :--- | :--- |
| **SOP** | `.md`, `.pdf`, `.txt` | `KNOWLEDGE_BASE_PATH` (default `/app/knowledge-base`) | `knowledge-base` | `app.ingest.extract_text` + `app.chunking.split_markdown_sections` + `chunk_to_metadata` |
| **Dataset Komentar** | `.csv` | `data/uploads/` (override via `UPLOAD_CSV_DIR`) | `social-media-sentiments` | `ingest.load_documents_from_csv` + `app.preprocessing.normalize_comment` + `split_long_comment` + `ingest.ingest_csv_to_opensearch` |

### Aturan Validasi
- **Ekstensi yang diterima:** hanya `.md`, `.pdf`, `.txt`, dan `.csv` (case-insensitive). Ekstensi lain ditolak dengan **HTTP 400**.
- **Batas ukuran file:** maksimal **10 MB** per file (`10.485.760` byte). File kosong (`0` byte) atau lebih dari 10 MB ditolak dengan **HTTP 400**.
- **Header wajib CSV:** file `.csv` wajib memiliki 8 kolom berikut:
  `id`, `comment`, `timestamp`, `platform`, `username`, `sentiment`, `topic`, `likes`.
  Jika salah satu kolom wajib hilang atau CSV tidak dapat dibaca, upload ditolak dengan **HTTP 400** (dan file tidak disimpan ke `data/uploads/`).
- **Format timestamp CSV:** kolom `timestamp` memakai format tanggal `YYYY-MM-DD` (misalnya `2026-12-15`), mengikuti mapping index `social-media-sentiments`. Timestamp yang menyertakan jam dengan pemisah spasi, misalnya `2026-12-15 09:20:00`, gagal diindeks dan dilaporkan pada `failed_rows`.
- **Toleransi error per baris CSV:** jika ada satu atau beberapa baris CSV yang bermasalah (misalnya `comment` kosong, `id`/`likes` bukan angka, atau gagal saat embedding/indexing), baris lain tetap diproses dan masuk ke OpenSearch. Detail baris yang gagal dikembalikan pada field `failed_rows` di response JSON.
- **Tidak menghapus index lama:** proses ingest selalu bersifat *upsert* berdasarkan `doc_id` tanpa menghapus index atau data yang sudah ada.

---

## 2. Perilaku `doc_id` Prefix untuk CSV

Dataset komentar v2 yang sudah ada di index `social-media-sentiments` menggunakan `doc_id` berbentuk `comment-1` sampai `comment-1498` (atau `comment-<id>--01`, `comment-<id>--02` untuk komentar > 600 karakter).

Agar upload CSV baru **tidak menimpa data v2** maupun **tidak diam-diam menimpa batch upload sebelumnya** (termasuk ketika file CSV dengan nama yang sama diupload dua kali):
- Setiap upload CSV otomatis diberi prefix unik dari slug nama file + timestamp UTC (hingga milidetik):
  `comment-<slug-file>-<YYYYMMDDHHMMSSmmm>`
- Format `doc_id` yang diindeks ke OpenSearch:
  - Komentar 1 chunk (<= 600 karakter): `comment-<slug-file>-<timestamp>-<id>`
  - Komentar terpecah (> 600 karakter): `comment-<slug-file>-<timestamp>-<id>--01`, `...--02`, dst.
- File CSV mentah juga disimpan ke `data/uploads/<slug-file>-<timestamp>.csv` sehingga tidak pernah menimpa `data/social_media_comments.csv`, `data/processed/`, maupun hasil upload sebelumnya.
- Setiap komentar yang masuk tetap melewati pipeline preprocessing D-04 & D-05: teks asli disimpan pada field `text`, hasil normalisasi kamus slang (96 istilah aktif) disimpan pada `metadata.normalized_text` dan dipakai untuk embedding, dengan `metadata.preprocessed = true`.

Untuk file **SOP**, `doc_id` mengikuti pola `split_markdown_sections`: `<slug-sop>--01`, `<slug-sop>--02`, dst. Mengunggah ulang file SOP dengan nama file yang sama akan memperbarui (upsert) chunk SOP tersebut.

---

## 3. Cara Pakai Endpoint (`POST /api/upload`)

Endpoint berjalan pada container `fastapi_app` (default `http://localhost:8000/api/upload`) dan menerima `multipart/form-data` dengan field `file`.

### Contoh `curl` Upload SOP (`.md` / `.pdf` / `.txt`)

```bash
curl -X POST "http://localhost:8000/api/upload" \
  -F "file=@knowledge-base/contoh-sop.md"
```

### Contoh `curl` Upload Dataset Komentar (`.csv`)

```bash
curl -X POST "http://localhost:8000/api/upload" \
  -F "file=@data/contoh_komentar.csv"
```

### Contoh Response JSON Sukses (HTTP 200)

```json
{
  "status": "success",
  "filename": "contoh_komentar.csv",
  "saved_path": "data/uploads/contoh-komentar-20261201032510123.csv",
  "file_type": "csv",
  "index_name": "social-media-sentiments",
  "documents_ingested": 5,
  "chunks_ingested": 5,
  "index_count_before": 1550,
  "index_count_after": 1555,
  "doc_id_prefix": "comment-contoh-komentar-20261201032510123",
  "failed_rows": []
}
```

### Contoh Response Error (HTTP 400)

```json
{
  "detail": "Kolom wajib CSV tidak lengkap. Kolom yang hilang: likes. Kolom wajib: id, comment, timestamp, platform, username, sentiment, topic, likes."
}
```

---

## 4. Cara Pakai UI di Dashboard Streamlit (`app.py`)

Dashboard Streamlit berjalan standalone di host (bukan di dalam container Docker):

```bash
streamlit run app.py
```

Secara default, Streamlit mengirim request upload ke `http://localhost:8000/api/upload`. Anda dapat mengubah alamat API menggunakan environment variable `API_BASE_URL`:

```bash
# PowerShell
$env:API_BASE_URL="http://localhost:8000"
streamlit run app.py
```

### Langkah di UI:
1. Buka sidebar kiri bagian **Upload SOP / Dataset CSV**.
2. Pilih file `.md`, `.pdf`, `.txt`, atau `.csv` pada komponen *file uploader*.
3. Klik tombol **Upload & Ingest ke OpenSearch**.
4. Setelah selesai, ringkasan hasil upload akan ditampilkan langsung di sidebar (nama file, jenis file, index tujuan, jumlah dokumen dan chunk yang masuk, perubahan count index, `doc_id_prefix` untuk CSV, serta daftar `failed_rows` jika ada). Jika terjadi error (misalnya ekstensi ditolak atau kolom CSV tidak lengkap), pesan error dari API ditampilkan apa adanya.

---

## 5. Cara Pakai UI Web S.O.N.A.R (`GET /upload`)

Halaman upload adalah HTML inline di `app/main.py` (proyek tidak memakai Jinja2/templates) dan mengikuti gaya visual gelap UI chat. Aksesnya tersedia dari:

1. Menu **Upload Dokumen** di sidebar UI chat (`http://localhost:8000/`), sejajar dengan menu Data Operasional.
2. Ikon paperclip pada kotak input chat.
3. Alamat langsung `http://localhost:8000/upload`.

### Langkah di UI web

1. Buka halaman **Upload Dokumen**.
2. Klik area upload untuk memilih file, atau seret file ke area tersebut. Format yang diterima adalah `.md`, `.txt`, `.pdf` untuk SOP dan `.csv` untuk dataset komentar, maksimal 10 MB.
3. Periksa nama dan ukuran file yang tampil, lalu klik **Upload & Ingest ke OpenSearch**.
4. Halaman mengirim file sebagai `multipart/form-data` dengan field `file` ke endpoint lama `POST /api/upload`; perilaku validasi dan pipeline ingest endpoint tidak berubah.
5. Jika berhasil, halaman menampilkan nama file, jenis file, index tujuan, jumlah dokumen dan chunk yang terindeks, perubahan jumlah index, lokasi file tersimpan, serta `doc_id_prefix` untuk CSV. Baris CSV yang gagal, bila ada, ditampilkan dari `failed_rows`.
6. Jika gagal, pesan `detail` dari API ditampilkan apa adanya di halaman, misalnya untuk ekstensi yang tidak didukung, file kosong, file melebihi 10 MB, atau kolom wajib CSV yang hilang.
