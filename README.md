# Pengaruh Penyesuaian Ambang Keputusan (*Threshold Tuning*) terhadap Generalisasi Performa dan *Trade-Off* Presisi-Recall pada Model IndoBERT untuk Deteksi Ujaran Kebencian Bahasa Indonesia

**Tugas Besar CAK4NBB3 — Natural Language Processing (Kelompok 3, Tema E2)**

## Anggota Kelompok
| No | Nama | NIM | Fokus Utama |
| :-: | :--- | :--- | :--- |
| 1 | Natanael Adrie Christiawan | `103012400334` | Prapemrosesan, *Stratified Splitting*, *Fine-Tuning* IndoBERT, Ekstraksi Probabilitas, Baseline **K0** |
| 2 | Alif Rahman Rasyad Adi | `103012300220` | Algoritma *Threshold Tuning* (**K1** Macro-F1 & **K2** Youden's J), Tabel Perbandingan, Visualisasi ROC/PR/Sweep |
| 3 | Muhammad Amir Ashshiddiq | `103012340364` | Evaluasi Generalisasi Uji, $\Delta$ Metrik, *Confusion Matrix* & *Error Analysis*, Analisis *Overconfidence*, Uji *Paired Bootstrap* |

---

## Ringkasan Eksperimen
- **Dataset:** *Indonesian Twitter Hate Speech & Abusive Language Dataset* (`re_dataset.csv`, Ibrohim & Budi, 2019) — **13.169 data** (`HS=0`: 7.608 / 57,8%; `HS=1`: 5.561 / 42,2%).
- **Split Tetap (*Stratified*, `seed=42`):** `9.219` latih (70%) / `1.975` validasi (15%) / `1.975` uji (15%).
- **Model & Pelatihan:** `indobenchmark/indobert-base-p1`, `AdamW` (`lr=2e-5`, `batch_size=32`, `max_length=128`, `3 epoch`, *checkpoint* terbaik dipilih pada Epoch 2 berdasarkan *validation loss* terendah `0.2679`).
- **Kondisi yang Diuji (bobot model identik, ambang dicari eksklusif di set validasi):**
  - **K0 (Baseline):** Ambang baku $\tau = 0.50$
  - **K1 (Macro-F1):** *1D Grid Search* (interval `0.01`) memaksimalkan Macro-F1 validasi $\rightarrow \tau^*_{F1} = 0.29$
  - **K2 (Youden's J):** Titik maksimum kurva ROC ($J = \text{TPR} - \text{FPR}$) validasi $\rightarrow \tau^*_{Youden} = 0.2805$

### Hasil Utama pada Set Uji ($N = 1.975$)

| Kondisi | Threshold ($\tau$) | Macro-F1 | Precision (HS=1) | Recall (HS=1) | PR-AUC | FPR | FNR | $p$-value Macro-F1 vs K0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K0 (Baseline)** | `0.5000` | **0.8859** | **0.8919** | 0.8405 | 0.9471 | 0.0745 | 0.1595 | — |
| **K1 (Macro-F1)** | `0.2900` | 0.8812 | 0.8495 | **0.8801** | 0.9471 | 0.1139 | **0.1199** | `0.2989` (Tidak sig.) |
| **K2 (Youden's J)** | `0.2805` | 0.8787 | 0.8446 | **0.8801** | 0.9471 | 0.1183 | **0.1199** | `0.1246` (Tidak sig.) |

**Temuan Kunci:**
1. **Hipotesis 1 tidak terdukung secara statistik:** Penyesuaian ambang K1 tidak meningkatkan Macro-F1 uji secara signifikan ($\Delta = -0.0047$, 95% CI `[-0.0137, +0.0042]`, $p = 0.2989$). Sebesar **71,95%** probabilitas uji berada di zona ekstrem ($\le 0.05$ atau $\ge 0.95$; **80,51%** di $\le 0.10$ atau $\ge 0.90$), sehingga pergeseran ambang `0.50 -> 0.29` hanya mengubah **3,95%** (78/1.975) sampel uji.
2. **Hipotesis 2 terdukung secara signifikan:** Optimasi Youden's J (K2) meningkatkan Recall HS=1 sebesar **+3,96%** ($p = 0.0001$) dan menurunkan FNR sebesar **-3,96%**, dengan mengorbankan Precision sebesar **-4,72%** ($p = 0.0001$) dan menaikkan FPR sebesar **+4,38%**.

---

## Struktur Repositori
```text
.
├── CAK4NBB3_Kelompok-03_Eksperimen_Threshold_Tuning_IndoBERT.ipynb
├── re_dataset.csv
├── output/
│   ├── val_predictions.csv & test_predictions.csv   # Logit & probabilitas posterior P(HS=1|x)
│   ├── training_history.json                        # Riwayat loss & metrik per epoch
│   ├── split_and_data_audit.json                    # Audit duplikasi, konflik label, & overlap split
│   ├── comparison_val_metrics.csv                   # Tabel metrik K0-K2 (validasi)
│   ├── comparison_test_metrics.csv                  # Tabel metrik K0-K2 (uji)
│   ├── delta_metrics_test.csv                       # Perubahan metrik (Δ) terhadap baseline K0
│   ├── bootstrap_k1_vs_k0.csv                       # Paired bootstrap K1 vs K0 (B=10.000)
│   ├── bootstrap_k2_vs_k0.csv                       # Paired bootstrap K2 vs K0 (B=10.000)
│   ├── bootstrap_k2_vs_k1.csv                       # Paired bootstrap K2 vs K1 (B=10.000)
│   ├── flips_k0_to_k1.csv & flips_k0_to_k2.csv      # Sampel uji yang berubah label (Flip Analysis)
│   ├── errors_fp_k0.csv & errors_fn_k0.csv          # Analisis kesalahan FP & FN pada K0
│   ├── calibration_overconfidence_summary.json      # Ringkasan Brier Score, ECE, & polarisasi
│   └── figures/                                     # 8 grafik hasil eksperimen (200 DPI)
├── .gitignore
└── README.md
```

> **Catatan Bobot Model:** Folder `output/indobert_finetuned/` (`model.safetensors`, ~475 MB) tidak disertakan di repositori ini karena melebihi batas ukuran file GitHub (100 MB) dan disimpan terpisah di Google Drive kelompok. Seluruh analisis K0–K2 dapat direproduksi secara instan menggunakan vektor probabilitas di `output/val_predictions.csv` dan `output/test_predictions.csv`.

---

## Cara Menjalankan

### 1. Reproduksi Cepat di Lokal (CPU, Tanpa *Re-Training* & Tanpa GPU)
1. Clone repositori ini:
   ```bash
   git clone https://github.com/all-if-r/indobert-hatespeech-threshold-tuning.git
   cd indobert-hatespeech-threshold-tuning
   ```
2. Pastikan pustaka analisis terpasang (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`).
3. Buka `CAK4NBB3_Kelompok-03_Eksperimen_Threshold_Tuning_IndoBERT.ipynb` dan jalankan **Run All**. Dengan `SKIP_TRAINING_IF_SAVED = True`, notebook otomatis memuat probabilitas tersimpan di `output/` dan menjalankan seluruh eksperimen K0–K2 dalam ~20–30 detik.

### 2. Menjalankan di Google Colab
- **Mode analisis instan (CPU):** Unggah `re_dataset.csv` dan folder `output/` ke `MyDrive/TUBES_NLP_KELOMPOK3/`, buka notebook di Colab, lalu klik **Run All**.
- **Mode *fine-tuning* ulang dari awal (GPU T4):** Ubah runtime ke **T4 GPU**, unggah `re_dataset.csv` ke `MyDrive/TUBES_NLP_KELOMPOK3/` (atau `/content/re_dataset.csv`), set `SKIP_TRAINING_IF_SAVED = False` di Cell 4, lalu klik **Run All**.
