# Saya — versi Indonesia dari Laya

Model keputusan bertipe (`choice` / `noul` / `score`) Bahasa Indonesia:
kepala keputusan Laya (`type_emb` + transformer head 2 layer + scorer +
act_head) ditransplantasi ke `indobenchmark/indobert-base-p1`, lalu
di-fine-tune pada mixture 15 task latih Indonesia dan diuji zero-shot pada
task yang tidak pernah dilatih (termasuk 34.916 komentar judol).

Bobotnya ada di Hugging Face: **[keinan21/saya-base-v2](https://huggingface.co/keinan21/saya-base-v2)**
(layout checkpoint Laya sequential; tidak ada bobot 266MB di repo ini).

```python
import laya
model = laya.load("keinan21/saya-base-v2")
```

## Hasil utama (holdout zero-shot, detail di `docs/11-ringkasan-hasil.md`)

| task | donor laya-ml | Saya v2 (sequential) |
|---|---:|---:|
| judol AUC (penuh 34.916) | 0,731 (subset) | **0,771** |
| judol MCC / ECE | 0,057 / 0,650 | **0,268 / 0,052** |
| bahasa_id akurasi | 0,224 | 0,326 |
| nli_wrete AUC | 0,900 | 0,540 |

Ablasi yang sudah dijalankan dan **ditolak** (angka lengkap di
`results-summary/` dan folder `eval/` di HF): layout parallel pada BERT
(AUC judol 0,643) dan paket format-data (kalibrasi runtuh, ECE 0,448).
Model di HF adalah run sequential terbaiknya.

## Isi repo ini

| path | isi |
|---|---|
| `notebooks/saya-training.ipynb` | Notebook pelatihan lengkap: transplantasi kepala, gerbang, mixture 15 dataset, warmup, DDP 2×T4, evaluasi, zip hasil |
| `docs/09-pivot-keputusan-umum.md` | Keputusan pivot, kerangka eksperimen, tabel risiko |
| `docs/10-daftar-task-mixture.md` | Daftar task mixture v1/v2, lisensi, kandidat dataset |
| `docs/11-ringkasan-hasil.md` | Hasil semua run (termasuk yang gagal), diagnosis, dan rencana perbaikan |
| `results-summary/` | Metrik ringkas per run (`v2`, `v3-format`, `v4-parallel`) |

Repo riset pendahulu yang lebih luas (katalog awal, notebook battle multi-model,
dan referensi) ada di repo `keinan21/saya-id`. Repo ini sengaja hanya berisi
Saya dan hasilnya.
