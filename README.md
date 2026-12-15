# DragonCare Backend (FastAPI + TFLite)

REST API untuk menerima foto batang atau buah naga, lalu mengembalikan
hasil klasifikasi kondisi tanaman dari model machine learning yang sudah
dilatih. Backend **tidak melatih ulang model**; ia hanya menjalankan
inferensi memakai artefak `.tflite` hasil training.

Repositori ini adalah bagian backend. Aplikasi Flutter-nya ada di repo
terpisah: <https://github.com/ArjnCrly/PBL-Semester-5-Kelompok-1>.

```
Flutter app  --POST /api/predict (multipart)-->  backend ini (FastAPI + TFLite)
             <--kelas + confidence (JSON)-------
```

- Kontrak API lengkap: [`docs/api.md`](docs/api.md)
- Dokumentasi interaktif (Swagger UI): `http://127.0.0.1:5000/docs`
- Menjalankan dengan Docker: [`docs/docker.md`](docs/docker.md)

## Daftar isi

1. [Prasyarat](#1-prasyarat)
2. [Struktur repositori](#2-struktur-repositori)
3. [Instalasi](#3-instalasi)
4. [Menyiapkan model](#4-menyiapkan-model)
5. [Konfigurasi environment](#5-konfigurasi-environment)
6. [Menjalankan server](#6-menjalankan-server)
7. [Endpoint](#7-endpoint)
8. [Pengujian](#8-pengujian)
9. [Menghubungkan aplikasi Flutter](#9-menghubungkan-aplikasi-flutter)
10. [Troubleshooting](#10-troubleshooting)

## 1. Prasyarat

- Python 3.11 atau 3.12 (disarankan)
- `pip` dan virtual environment
- Koneksi internet hanya saat memasang dependency dan mengunduh model
- (opsional) Docker untuk menjalankan tanpa memasang Python

## 2. Struktur repositori

```text
.
├── app/
│   ├── __init__.py          # application factory FastAPI, CORS, middleware
│   ├── config.py            # konfigurasi via environment variable
│   ├── dependencies.py      # dependency injection (ModelService)
│   ├── errors.py            # handler error agar JSON selalu seragam
│   ├── middleware.py        # pembatas ukuran body (413)
│   ├── schemas.py           # model Pydantic = kontrak respons
│   ├── routes/
│   │   └── prediction.py    # /api/health, /api/model/info, /api/predict
│   └── services/
│       ├── image_service.py # validasi & preprocessing gambar
│       └── model_service.py # pemuatan model & inferensi
├── models/                  # artefak model + metadata (lihat bagian 4)
├── tests/                   # unittest dengan model asli
├── docs/
│   ├── api.md               # kontrak API lengkap
│   └── docker.md            # panduan Docker
├── scripts/
│   ├── download_models.sh   # unduh artefak model dari Google Drive
│   ├── run_backend.sh       # jalankan server
│   └── healthcheck.py       # healthcheck container
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt         # dependency runtime
├── requirements-dev.txt     # httpx (test client) + gdown
└── run.py
```

## 3. Instalasi

```bash
git clone https://github.com/danielassaqovi/dragoncare-backend.git
cd dragoncare-backend

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip

pip install -r requirements.txt -r requirements-dev.txt
```

Dependency runtime: `fastapi`, `uvicorn[standard]`, `python-multipart`
(pembaca multipart untuk field `image`), `ai-edge-litert` (runtime TFLite),
`numpy`, `Pillow`. `requirements-dev.txt` berisi `httpx` (dibutuhkan
`fastapi.testclient`) dan `gdown` untuk mengunduh model.

> **Catatan migrasi dari Flask.** Kerangka web sekarang FastAPI, tetapi
> kontrak HTTP tidak berubah: field form, bentuk JSON, dan kode error tetap
> sama, sehingga aplikasi Flutter tidak perlu diubah.

## 4. Menyiapkan model

File `.tflite` berukuran ±6 MB per model sehingga **tidak di-commit** ke
Git. Yang ikut Git hanya metadata JSON (class mapping & metrics) agar
urutan kelas dan hasil evaluasi tetap terdokumentasi.

Cara termudah:

```bash
./scripts/download_models.sh
```

Skrip mengunduh dari folder Google Drive, melewati file yang sudah ada,
dan melaporkan file yang tidak ditemukan.

<details>
<summary>Unduh manual (klik untuk membuka)</summary>

Folder sumber:
<https://drive.google.com/drive/folders/1Q_qds6RbJJjrTbcNIP5ry8C9a-Kialy3>

| Organ  | Model                 | Metadata                                          |
| ------ | --------------------- | ------------------------------------------------- |
| Batang | `model_batang.tflite` | `class_mapping_batang.json`, `metrics_batang.json`  |
| Buah   | `model_buah.tflite`   | `class_mapping_buah.json`, `metrics_buah.json`     |

```bash
gdown --folder "https://drive.google.com/drive/folders/1Q_qds6RbJJjrTbcNIP5ry8C9a-Kialy3" -O models_download

cp models_download/*/model_batang.tflite      models/
cp models_download/*/class_mapping_batang.json models/
cp models_download/*/metrics_batang.json      models/
cp models_download/*/model_buah.tflite        models/
cp models_download/*/class_mapping_buah.json  models/
cp models_download/*/metrics_buah.json        models/
```

Alternatif per file:

```bash
# batang
gdown 1uRKxDOQhFb2tkME_EBfrcnKEosCeiHKc -O models/model_batang.tflite
gdown 1U7RWrp0Y-QwCSyH3VADL35vjo0ozi-Cs -O models/class_mapping_batang.json
gdown 1Flonv49Fvj7SEnlBelCh_1Yhx8g5Ei0r -O models/metrics_batang.json
# buah
gdown 1PSNnLqd1K9a3CaSEyLsfwwSPTa8NydvJ -O models/model_buah.tflite
gdown 1XYkaFJ2fDgG2xecmcRolCMrTu7y5PHIc -O models/class_mapping_buah.json
gdown 1_WPTWkwBMLQuHZnIn0NRjL6rNkBeuUPO -O models/metrics_buah.json
```

</details>

Verifikasi:

```bash
ls -lh models/
# model_batang.tflite, model_buah.tflite,
# class_mapping_batang.json, class_mapping_buah.json,
# metrics_batang.json, metrics_buah.json
```

### Detail model

- Format **TensorFlow Lite** (`.tflite`), arsitektur MobileNetV3Large.
- Input `[1, 224, 224, 3]`, `float32`, piksel **RGB 0-255**.
- Layer `rescaling` (`x/127.5 - 1`) berada **di dalam** graf model.
  Backend tidak menambahkan normalisasi lain — menambahkannya akan
  menurunkan akurasi secara signifikan.
- Output berupa probabilitas Softmax.
- Batang: 5 kelas (Kanker Batang, Karat, Kudis, Luka Bakar, Sehat),
  akurasi test 92,63%.
- Buah: 3 kelas (Busuk Hitam, Jamur, Sehat), akurasi test 97,22%.
- Urutan kelas mengikuti `class_mapping_*.json` dan tidak boleh diubah.

File `.keras` juga tersedia di Drive, tetapi backend memakai `.tflite`
karena runtime-nya jauh lebih ringan dan tidak memerlukan TensorFlow
penuh.

## 5. Konfigurasi environment

```bash
cp .env.example .env
```

| Variable                | Default  | Keterangan                                        |
| ----------------------- | -------- | ------------------------------------------------- |
| `APP_HOST`              | `0.0.0.0`| Agar bisa diakses dari HP di jaringan yang sama    |
| `APP_PORT`              | `5000`   | Port backend                                      |
| `APP_DEBUG`             | `false`  | Jangan `true` untuk production                    |
| `APP_DOCS_ENABLED`      | `true`   | Matikan untuk menutup `/docs` dan `/openapi.json`  |
| `MODEL_DIR`             | `models` | Lokasi artefak model                              |
| `DEFAULT_ORGAN`         | `batang` | Dipakai jika request tanpa field `organ`           |
| `MAX_CONTENT_LENGTH_MB` | `10`     | Batas ukuran upload                               |
| `CORS_ALLOWED_ORIGINS`  | _(kosong)_ | Daftar origin dipisah koma; kosong = CORS mati  |

Nama lama `FLASK_HOST`, `FLASK_PORT`, dan `FLASK_DEBUG` **masih diterima**
agar skrip dan catatan lama tetap berjalan; nilai `APP_*` menang bila
keduanya diisi.

`run.py` otomatis membaca `.env` bila ada (variabel shell yang sudah disetel tetap menang). Untuk skrip bash manual:

```bash
set -a; source .env; set +a
```

## 6. Menjalankan server

Cara termudah:

```bash
./scripts/run_backend.sh
```

Skrip otomatis memakai `.venv/bin/python` bila ada, dan membentuk CORS
dari `WEB_PORT` bila variabel itu diisi:

```bash
WEB_PORT=8090 ./scripts/run_backend.sh
```

Di Windows PowerShell:

```powershell
.\scripts\run_backend.ps1 -WebPort 8090
```

Manual:

```bash
source .venv/bin/activate
python run.py
```

Atau langsung dengan Uvicorn:

```bash
uvicorn run:app --host 0.0.0.0 --port 5000 --workers 1
```

Atau dengan Docker:

```bash
docker compose up --build
```

Model dimuat **satu kali saat startup**. Jika model tidak ditemukan,
server tetap berjalan dan `/api/health` melaporkan `model_loaded: false`
beserta error per organ — aplikasi klien mendapat pesan yang jelas,
bukan koneksi putus.

### Kenapa endpoint `predict` bukan `async def`

Inferensi TFLite adalah operasi CPU-blocking. FastAPI menjalankan fungsi
`def` biasa di threadpool, sehingga event loop tetap bisa melayani
`/api/health` selama model bekerja. Mengubahnya menjadi `async def` akan
membekukan seluruh server saat satu prediksi berjalan.

## 7. Endpoint

| Endpoint             | Fungsi                                              |
| -------------------- | --------------------------------------------------- |
| `GET /`              | Info singkat layanan (nama, versi, tautan docs)      |
| `GET /api/health`    | Status server + status pemuatan tiap model          |
| `GET /api/model/info`| Metadata model yang benar-benar dimuat              |
| `POST /api/predict`  | Klasifikasi gambar (`image` wajib, `organ` opsional)|
| `GET /docs`          | Swagger UI (dokumentasi interaktif)                  |
| `GET /openapi.json`  | Skema OpenAPI 3.1                                    |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "organ=batang" \
  -F "image=@foto_batang.jpg"
```

Semua respons error memakai bentuk yang sama:

```json
{ "success": false, "error": { "code": "INVALID_IMAGE", "message": "..." } }
```

Kode error: `NO_IMAGE`, `EMPTY_FILE`, `FILE_TOO_LARGE`, `INVALID_IMAGE`,
`UNSUPPORTED_FORMAT`, `INVALID_ORGAN`, `INVALID_REQUEST`,
`MODEL_NOT_LOADED`, `INFERENCE_ERROR`, `NOT_FOUND`, `METHOD_NOT_ALLOWED`,
`INTERNAL_ERROR`.

Contoh respons lengkap, arti tiap kode, dan aturan preprocessing ada di
[`docs/api.md`](docs/api.md).

## 8. Pengujian

```bash
python -m unittest discover -s tests -v
```

Pengujian dijalankan dengan **model asli**, bukan model dummy, dan
mencakup:

- status health & metadata model,
- prediksi batang (5 kelas) dan buah (3 kelas),
- kontrak JSON respons sukses (kunci wajib, urutan probabilitas),
- request tanpa file, file kosong, gambar rusak, format GIF,
- organ tidak valid, endpoint tidak ada, metode HTTP salah,
- penolakan body > batas ukuran (413),
- ketersediaan `/docs` dan kelengkapan `/openapi.json`,
- verifikasi preprocessing menghasilkan piksel mentah 0-255.

Uji manual saat server berjalan:

```bash
curl http://127.0.0.1:5000/api/health
curl http://127.0.0.1:5000/api/model/info
curl -X POST http://127.0.0.1:5000/api/predict -F "image=@foto.jpg"
```

## 9. Menghubungkan aplikasi Flutter

Aplikasi Flutter ada di repo terpisah:
<https://github.com/ArjnCrly/PBL-Semester-5-Kelompok-1>

| Lingkungan                | Base URL                      |
| ------------------------- | ----------------------------- |
| Android Emulator          | `http://10.0.2.2:5000`        |
| HP Android fisik (Wi-Fi)  | `http://IP-LAN-KOMPUTER:5000` |
| Flutter Web / desktop     | `http://127.0.0.1:5000`       |

```bash
flutter run --dart-define=API_BASE_URL=http://192.168.1.10:5000
```

**Lewat kabel USB** (tanpa Wi-Fi, paling andal saat demo):

```bash
adb reverse tcp:5000 tcp:5000
flutter run --dart-define=API_BASE_URL=http://127.0.0.1:5000
```

`adb reverse` membuat `127.0.0.1:5000` di HP mengarah ke port 5000
komputer.

**Flutter Web** memerlukan CORS karena berbeda origin:

```bash
# terminal 1 (Linux/macOS/Git Bash)
WEB_PORT=8090 ./scripts/run_backend.sh

# atau di Windows PowerShell
.\scripts\run_backend.ps1 -WebPort 8090

# terminal 2 (di repo Flutter)
flutter run -d web-server --web-port 8090 \
  --dart-define=API_BASE_URL=http://127.0.0.1:5000
```

Buka `http://localhost:8090`. Live camera di browser hanya berjalan pada
context aman (`localhost` atau HTTPS).

## 10. Troubleshooting

| Gejala | Penyebab umum | Solusi |
| --- | --- | --- |
| `model_loaded: false` | File `.tflite` belum ada | Jalankan `./scripts/download_models.sh` |
| `MODEL_NOT_LOADED` | Model gagal dimuat | Lihat log startup backend |
| `CONNECTION_ERROR` di Flutter | Backend mati / URL salah | Cek `curl /api/health`, cocokkan port |
| Error CORS di browser | Origin tidak terdaftar | Jalankan backend dengan `WEB_PORT` yang sama |
| Emulator tidak terhubung | Memakai `localhost` | Gunakan `10.0.2.2` |
| HP fisik tidak terhubung | Beda jaringan / firewall | Samakan Wi-Fi, buka port 5000 |
| `Address already in use` | Port terpakai | Ganti `APP_PORT` |
| `INVALID_IMAGE` | File rusak / bukan gambar | Kirim JPEG/PNG/WEBP valid |
| `FILE_TOO_LARGE` | Upload melebihi batas | Perkecil gambar / naikkan batas |
| `UNSUPPORTED_FORMAT` | Format di luar JPEG/PNG/WEBP | Konversi gambar |
| `Form data requires "python-multipart"` | Dependency belum terpasang | `pip install -r requirements.txt` |
| Hasil selalu sama | Foto tidak representatif | Gunakan foto objek yang jelas |

Backend telah diuji end-to-end dengan aplikasi Flutter pada perangkat
Samsung SM-A556E (Android), termasuk prediksi batang dengan confidence
0,9944.
