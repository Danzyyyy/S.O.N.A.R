# Preprocessing Komentar S.O.N.A.R — D-04 (dan aturan chunking D-05)

Tugas D-04: terapkan normalisasi slang D-03 secara konsisten di
pipeline ingest komentar, dan dokumentasikan langkahnya.
Implementasi: `app/preprocessing.py`, dipakai oleh
`ingest.py::ingest_csv_to_opensearch`.

## Langkah preprocessing (berurutan)

1. Lowercase.
2. Hapus URL (`http://...`, `https://...`, `www....`).
3. Hapus emoji, rapatkan whitespace.
4. Ganti slang/singkatan memakai kamus `data/slang_dict.json`
   (109 entri) dengan pencocokan kata utuh (word boundary) dan
   kunci terpanjang dulu, supaya "dgn" menang atas "dg" dan "tpi"
   menang atas "tp".

Saat kamus dimuat (`load_slang_dict`), dua kelompok entri diabaikan:
- 8 entri yang memetakan kata ke dirinya sendiri ("jika", "bisa",
  "keren", "sering", "tadi", "parah", "om", "mantap") — no-op.
- 5 kata ganti orang ("aku", "gw", "gue", "gua", "lu") — sengaja
  dipertahankan apa adanya supaya kutipan komentar tetap sesuai
  ucapan asli penulis. Jadi kamus aktif yang dipakai: 96 istilah.

## Mentah vs hasil (contoh nyata dari dataset v2)

| id | Mentah | Hasil preprocessing |
|----|--------|---------------------|
| 1 | Om ded kalo bahas yg gak mengancam posisi prabowo cepet bgt. Giliran karhutla (krn prabowo punya lahan sawit) br 4bulan sejak karhutla br dibahas wkwkwk. Apalagi mbg gak mungkin. | om ded kalau bahas yang tidak mengancam posisi prabowo cepet banget. giliran karhutla (karena prabowo punya lahan sawit) baru 4bulan sejak karhutla baru dibahas tertawa. apalagi mbg tidak mungkin. |
| 155 | semoga yang pengen beli hp semoga cepet kebeli ya amiiinn ?? | semoga yang pengin beli handphone semoga cepet kebeli ya amiiinn ?? |
| 2 | Giliran memakzulkan gak sampai 1 minggu | giliran memakzulkan tidak sampai 1 minggu |

Catatan: "mbg" dan "cepet" tidak ada di kamus, jadi dibiarkan apa
adanya. Kata "yg" masih muncul di 336 baris dan "gak" di 89 baris
file bersih — file bersih hasil D-02 hanya didedup, belum
dinormalisasi, jadi D-04 ini memang mengubah teks yang di-embedding.

## Yang di-embedding vs yang disimpan

- Yang di-embedding: teks hasil normalisasi (retrieval memakai
  bentuk baku, jadi "gak bisa bayar" dan "tidak bisa bayar"
  ketemu di ruang embedding yang sama).
- Yang disimpan di field `text` dan ditampilkan di chat: teks
  asli (kutipan netizen tetap verbatim).
- Teks hasil normalisasi disimpan di `metadata.normalized_text`,
  jadi mentah vs hasil bisa dibandingkan baris per baris dari
  index. Metadata juga membawa `preprocessed: true`.

## Aturan chunking komentar — D-05

- Komentar <= 600 karakter: satu dokumen, id `comment-<id>`.
- Komentar > 600 karakter: dipecah per kalimat menjadi potongan
  maksimal 600 karakter; satu kalimat yang masih terlalu panjang
  dipotong per kata. Tanpa overlap.
- Dokumen hasil pecahan ber-id `comment-<id>--01`, `--02`, dst.,
  dengan metadata `chunk_index` / `chunk_count`.
- Statistik dataset v2 (1.498 baris, rata-rata 146 karakter):
  50 komentar > 500 karakter, 11 > 1.000, 3 > 1.800, terpanjang
  2.988 karakter. Estimasi total dokumen setelah chunking:
  sekitar 1.550.
- Alasan ambang 600: komentar rata-rata jauh di bawah itu, jadi
  hanya ekor panjang yang terpecah; satu komentar panjang tidak
  lagi mendominasi konteks retrieval (batas konteks 7.000 karakter,
  top 5 komentar).
