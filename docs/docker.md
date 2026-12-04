# Menjalankan Backend dengan Docker

Panduan ini menjelaskan cara menjalankan backend DragonCare (FastAPI +
TFLite) memakai Docker, tanpa memasang Python atau conda di komputer.

## Kapan sebaiknya memakai Docker

Cocok bila:

- ingin demo/penilaian yang bisa dijalankan sekali perintah,
- ingin lingkungan yang identik di laptop lain (Windows/macOS/Linux),
- tidak ingin mengurus versi NumPy, LiteRT, atau `libgomp`,
- ingin men-deploy ke server tanpa menyiapkan Python manual.

Tidak perlu Docker bila Anda hanya mengembangkan Flutter — `flutter run`
tetap dijalankan di host, bukan di dalam container.

## Prasyarat

1. Docker Engine / Docker Desktop terpasang.
2. File model `.tflite` sudah ada di `models/` (lihat README bagian 4).
   File ini **tidak** ada di Git.

```bash
ls -lh models/*.tflite
# model_batang.tflite  model_buah.tflite
```

## Menjalankan

```bash
docker compose up --build
```

Buka:

| URL | Isi |
| --- | --- |
| <http://127.0.0.1:5000/api/health> | Status server & model |
| <http://127.0.0.1:5000/docs> | Swagger UI |
| <http://127.0.0.1:5000/openapi.json> | Skema OpenAPI |

Uji prediksi:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "organ=batang" \
  -F "image=@tests/fixtures/batang_sakit.jpg"
```

Hentikan:

```bash
docker compose down
```

## Mengubah port

```bash
BACKEND_PORT=5002 docker compose up
```

Port 5000 di dalam container tidak berubah; hanya port host yang digeser.

## Mengaktifkan CORS untuk Flutter Web

```bash
CORS_ALLOWED_ORIGINS=http://localhost:8090 docker compose up
```

Atau set `WEB_PORT` saat memakai skrip non-Docker
(`WEB_PORT=8090 ./scripts/run_backend.sh`).

## Tanpa docker compose

```bash
docker build -t dragoncare-backend .
docker run --rm -p 5000:5000 dragoncare-backend
```

Dengan variabel environment:

```bash
docker run --rm -p 5000:5000 \
  -e DEFAULT_ORGAN=buah \
  -e CORS_ALLOWED_ORIGINS=http://localhost:8090 \
  dragoncare-backend
```

## Memakai model dari host (tanpa rebuild)

Model di-`COPY` ke image saat build agar container mandiri. Jika Anda
sering mengganti model, lepas komentar bagian `volumes` pada
`docker-compose.yml` dan hapus baris `COPY models ./models` di
`Dockerfile`:

```yaml
volumes:
  - ./models:/app/models:ro
```

## Detail image

| Aspek | Nilai |
| --- | --- |
| Base image | `python:3.11-slim` |
| Ukuran image | ±530 MB (tanpa model besar tambahan) |
| User | `appuser` (UID 10001), bukan root |
| Server | Uvicorn, 1 worker |
| Healthcheck | `python scripts/healthcheck.py` setiap 30 detik |

### Kenapa hanya 1 worker

Setiap worker memuat model sendiri. Dua worker berarti model dan runtime
TFLite dimuat dua kali (RAM bertambah) sementara throughput tidak naik
berarti karena inferensi CPU-bound. Untuk beban lebih besar, lebih baik
menambah replika container di belakang reverse proxy.

Healthcheck sengaja gagal bila `model_loaded` bernilai `false`, sehingga
container yang hidup tetapi tidak bisa memprediksi tidak dilaporkan
`healthy`.

## Troubleshooting

| Gejala | Penyebab | Solusi |
| --- | --- | --- |
| `COPY failed: ... models` | Folder `models/` tidak ada | Buat folder & unduh model |
| Container `unhealthy` | Model gagal dimuat | `docker compose logs backend` |
| `model_loaded: false` | `.tflite` tidak ikut build | Pastikan file ada sebelum `--build` |
| Port sudah dipakai | Ada layanan lain di 5000 | `BACKEND_PORT=5002 docker compose up` |
| Build lama | Cache dependency | `docker compose build --no-cache` |
| CORS ditolak browser | Origin tidak cocok | Set `CORS_ALLOWED_ORIGINS` yang tepat |
