"""Test set berlabel (golden set) S.O.N.A.R — Modul 22.

12 pertanyaan dari 3 SOP S.O.N.A.R (4 soal per SOP):
- sop-investigasi-insiden.md (SOP/PDS-SONAR/2026/001)
- sop-penanganan-insiden-qris.md
- sop-penanganan-keluhan-aplikasi.md (bug v2.4)

Tiap item {"question", "must_contain"}: kata kunci diambil VERBATIM dari
teks SOP (langkah investigasi, SLA penanganan, syarat bukti keluhan,
prosedur QRIS). must_contain dipakai sebagai proxy relevansi oleh
app/evaluation.py (is_relevant: chunk relevan bila memuat >= separuh
kata kunci).

SENGAJA SOP-DULU: dataset komentar saat ini topiknya UMUM (bukan insiden),
jadi komentar tidak dipakai sebagai ground truth. Bila nanti ada dataset
komentar topik insiden, tambah entri baru di sini — jangan pakai komentar
umum sebagai jawaban benar untuk pertanyaan insiden.

Keterbatasan jujur: 12 soal terlalu kecil untuk klaim statistik umum.
Angka baseline hanya sinyal awal + regression check antar perubahan
retrieval, bukan "sistem ini X% akurat".
"""

QA_TESTSET = [
    # --- SOP Investigasi Insiden (SOP/PDS-SONAR/2026/001) ---
    {
        "question": "Kapan sebuah insiden diklasifikasikan sebagai Level 3 (Critical)?",
        "must_contain": [
            "Level 3 (Critical)",
            "sentimen negatif > 50%",
            "War Room",
            "Holding Statement",
        ],
    },
    {
        "question": "Apa yang harus dilakukan sistem jika bukti komentar belum mencukupi "
        "untuk menarik kesimpulan akar masalah?",
        "must_contain": [
            "Bukti komentar media sosial pada basis data belum mencukupi",
            "dilarang menyimpulkan secara spekulatif",
            "Document Grader",
            "is_relevant",
        ],
    },
    {
        "question": "Kapan status krisis dinyatakan Selesai (Closed)?",
        "must_contain": [
            "Selesai (Closed)",
            "80%",
            "volume komplain baru kembali ke batas baseline normal",
        ],
    },
    {
        "question": "Berapa ambang lonjakan komplain yang memicu ingesti ad-hoc?",
        "must_contain": [
            ">30% peningkatan volume komplain dalam 1 jam",
            "ad-hoc",
            "Jadwal Ingesti",
        ],
    },
    # --- SOP Penanganan Insiden QRIS ---
    {
        "question": "Kapan insiden transaksi QRIS diklasifikasikan sebagai insiden "
        "prioritas tinggi berdasarkan tingkat kegagalan?",
        "must_contain": [
            "Failure Rate",
            "melebihi 5% dari total volume transaksi per 15 menit",
        ],
    },
    {
        "question": "Berapa SLA auto-reversal untuk transaksi QRIS berstatus indeterminate?",
        "must_contain": [
            "auto-reversal",
            "SLA maksimal 1x24 jam",
            "indeterminate",
        ],
    },
    {
        "question": "Apa saja yang diperiksa saat diagnosis akar masalah QRIS timeout?",
        "must_contain": [
            "network timeout",
            "Core Banking",
            "API Switching QRIS",
            "message queue",
        ],
    },
    {
        "question": "Berapa SLA rilis holding statement PR saat insiden QRIS terdeteksi?",
        "must_contain": [
            "Holding Statement Tim PR",
            "< 30 menit",
            "dana Anda aman",
        ],
    },
    # --- SOP Penanganan Bug / Keluhan Aplikasi v2.4 ---
    {
        "question": "Kapan investigasi bug v2.4 dipicu berdasarkan rating harian "
        "di Google Play Store?",
        "must_contain": [
            "3.8 bintang",
            "Google Play Store",
            "Penurunan Rating Harian",
        ],
    },
    {
        "question": "Berapa batas crash-free users yang memicu investigasi bug aplikasi?",
        "must_contain": [
            "98.5%",
            "Firebase Crashlytics",
            "Crash-free users",
        ],
    },
    {
        "question": "Apa yang harus dilakukan tim mobile engineer jika bug mematikan "
        "fungsi utama aplikasi?",
        "must_contain": [
            "Hotfix Release",
            "v2.4.1",
            "1x24 jam",
        ],
    },
    {
        "question": "Apa mitigasi sementara yang disarankan ke pengguna yang mengalami "
        "kendala pasca update v2.4?",
        "must_contain": [
            "bersihkan cache aplikasi",
            "restart perangkat",
            "patch v2.4.1",
        ],
    },
]
