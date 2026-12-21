"""Test set slang paralel S.O.N.A.R — normalisasi query.

12 pertanyaan yang SAMA dengan app/eval_testset.py (target chunk dan
must_contain tidak berubah), ditulis ulang dalam bahasa sehari-hari
menggunakan slang yang TERBUKTI ada di kamus D-04 — hanya pemetaan yang
terkonfirmasi di docs/PREPROCESSING_D04.md dan contoh nyatanya:

  yg -> yang, gak -> tidak, kalo -> kalau, krn -> karena,
  br -> baru, bgt -> banget, dgn -> dengan, tpi -> tapi,
  hp -> handphone, pengen -> pengin

JANGAN tambah varian slang lain sebelum memeriksa data/slang_dict.json
di laptop — pemetaan yang tidak ada di kamus tidak akan dinormalisasi
dan variannya jadi tidak menguji apa-apa.

Cara pakai: jalankan test set formal (QA_TESTSET) dan test set slang ini
berdampingan, masing-masing dengan normalisasi query OFF lalu ON, lewat
harness M22. Kalau normalisasi bekerja, metrik slang naik mendekati
metrik formal; metrik formal tidak boleh turun.
"""

QA_TESTSET_SLANG = [
    # --- SOP Investigasi Insiden ---
    {
        "question": "Kapan sih insiden dibilang Level 3 (Critical)?",
        "must_contain": [
            "Level 3 (Critical)",
            "sentimen negatif > 50%",
            "War Room",
            "Holding Statement",
        ],
    },
    {
        "question": "Kalo bukti komentarnya gak cukup buat narik kesimpulan akar masalah, sistemnya harus ngapain?",
        "must_contain": [
            "Bukti komentar media sosial pada basis data belum mencukupi",
            "dilarang menyimpulkan secara spekulatif",
            "Document Grader",
            "is_relevant",
        ],
    },
    {
        "question": "Kapan status krisis dibilang Selesai (Closed)?",
        "must_contain": [
            "Selesai (Closed)",
            "80%",
            "volume komplain baru kembali ke batas baseline normal",
        ],
    },
    {
        "question": "Kenaikan komplain berapa persen sih yg bikin ingesti ad-hoc ke-trigger?",
        "must_contain": [
            ">30% peningkatan volume komplain dalam 1 jam",
            "ad-hoc",
            "Jadwal Ingesti",
        ],
    },
    # --- SOP Penanganan Insiden QRIS ---
    {
        "question": "Kapan insiden QRIS dibilang prioritas tinggi kalo diliat dari tingkat kegagalannya?",
        "must_contain": [
            "Failure Rate",
            "melebihi 5% dari total volume transaksi per 15 menit",
        ],
    },
    {
        "question": "Berapa lama SLA auto-reversal buat transaksi QRIS yg statusnya indeterminate?",
        "must_contain": [
            "auto-reversal",
            "SLA maksimal 1x24 jam",
            "indeterminate",
        ],
    },
    {
        "question": "Apa aja yg diperiksa pas diagnosis akar masalah QRIS timeout?",
        "must_contain": [
            "network timeout",
            "Core Banking",
            "API Switching QRIS",
            "message queue",
        ],
    },
    {
        "question": "Berapa lama SLA rilis holding statement PR pas insiden QRIS kedeteksi?",
        "must_contain": [
            "Holding Statement Tim PR",
            "< 30 menit",
            "dana Anda aman",
        ],
    },
    # --- SOP Penanganan Bug / Keluhan Aplikasi v2.4 ---
    {
        "question": "Kapan investigasi bug v2.4 ke-trigger kalo diliat dari rating harian di Google Play Store?",
        "must_contain": [
            "3.8 bintang",
            "Google Play Store",
            "Penurunan Rating Harian",
        ],
    },
    {
        "question": "Berapa batas crash-free users yg bikin investigasi bug aplikasi ke-trigger?",
        "must_contain": [
            "98.5%",
            "Firebase Crashlytics",
            "Crash-free users",
        ],
    },
    {
        "question": "Tim mobile engineer harus ngapain kalo bug bikin fungsi utama aplikasi mati?",
        "must_contain": [
            "Hotfix Release",
            "v2.4.1",
            "1x24 jam",
        ],
    },
    {
        "question": "Mitigasi sementara apa yg disaranin ke pengguna yg kena kendala abis update v2.4?",
        "must_contain": [
            "bersihkan cache aplikasi",
            "restart perangkat",
            "patch v2.4.1",
        ],
    },
]
