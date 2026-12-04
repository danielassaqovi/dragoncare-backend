# API Reference — DragonCare

Dokumen ini adalah **rujukan resmi** kontrak REST API DragonCare.
Kode implementasinya ada di `app/routes/prediction.py` (FastAPI).

- Base URL default: `http://127.0.0.1:5000`
- Format request: `multipart/form-data` (hanya untuk prediksi)
- Format respons: `application/json`, selalu memiliki field `success`
- Tidak ada autentikasi
- Dokumentasi interaktif: `GET /docs` (Swagger UI), `GET /openapi.json`

Kontrak di bawah ini **tidak berubah** sejak backend masih memakai Flask,
sehingga klien Flutter lama tetap kompatibel.

---

## `GET /`

Info singkat layanan, berguna untuk cek cepat bahwa base URL benar.

**Respons 200**

```json
{
  "success": true,
  "name": "DragonCare API",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/api/health"
}
```

---

## `GET /api/health`

Status server dan status pemuatan tiap model. Berguna untuk memastikan
backend siap sebelum aplikasi Flutter dipakai.

**Respons 200**

```json
{
  "success": true,
  "message": "Backend is running",
  "model_loaded": true,
  "models": {
    "batang": { "loaded": true, "error": null },
    "buah": { "loaded": true, "error": null }
  }
}
```

`model_loaded` bernilai `true` hanya jika **semua** model berhasil dimuat.
Jika satu model gagal, server tetap hidup dan `error` berisi alasannya.

---

## `GET /api/model/info`

Metadata model yang **benar-benar dimuat** (bukan yang dikonfigurasi),
sehingga cocok untuk memverifikasi bahwa artefak yang dipakai sudah benar.

**Respons 200**

```json
{
  "success": true,
  "models": [
    {
      "organ": "batang",
      "model_file": "model_batang.tflite",
      "format": "tflite",
      "input_shape": [1, 224, 224, 3],
      "output_shape": [1, 5],
      "input_size": 224,
      "input_channels": 3,
      "num_classes": 5,
      "class_names": [
        "Batang - Kanker Batang",
        "Batang - Karat",
        "Batang - Kudis",
        "Batang - Luka Bakar",
        "Batang - Sehat"
      ],
      "preprocessing": "input RGB 0-255, resize 224x224, normalisasi di dalam model",
      "metrics": { "accuracy": 0.9263, "test_size": 1234 }
    }
  ],
  "errors": {}
}
```

---

## `POST /api/predict`

Klasifikasi satu gambar batang atau buah naga.

**Request** (`multipart/form-data`)

| Field   | Wajib | Keterangan                                              |
| ------- | ----- | ------------------------------------------------------- |
| `image` | ya    | File JPEG / PNG / WEBP, maksimum 10 MB (dapat dikonfigurasi) |
| `organ` | tidak | `batang` atau `buah`; default `batang`                  |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "organ=batang" \
  -F "image=@assets/images/batang_sakit.jpg"
```

**Respons 200**

```json
{
  "success": true,
  "prediction": {
    "organ": "batang",
    "class_name": "Batang - Sehat",
    "class_index": 4,
    "confidence": 0.9944,
    "probabilities": [
      { "class_name": "Batang - Sehat", "probability": 0.9944 },
      { "class_name": "Batang - Kanker Batang", "probability": 0.0021 }
    ]
  },
  "message": "Prediction completed"
}
```

Catatan kontrak:

- `probabilities` diurutkan dari nilai tertinggi, mencakup **semua** kelas.
- `probabilities[0].class_name` selalu sama dengan `class_name`.
- Jumlah elemen `probabilities` = jumlah kelas model (batang 5, buah 3).
- `confidence` adalah probabilitas kelas terpilih, rentang 0–1.

---

## Bentuk respons error

Semua error — termasuk 404, 405, 413, dan exception tak terduga —
memakai bentuk yang sama, sehingga klien cukup memeriksa satu pola:

```json
{
  "success": false,
  "error": {
    "code": "INVALID_IMAGE",
    "message": "Uploaded file is not a valid image"
  }
}
```

| Kode                 | HTTP | Penyebab                                          |
| -------------------- | ---- | ------------------------------------------------- |
| `NO_IMAGE`           | 400  | Field `image` tidak ada atau nama file kosong      |
| `EMPTY_FILE`         | 400  | File terkirim tetapi berukuran 0 byte              |
| `FILE_TOO_LARGE`     | 413  | Body request melebihi `MAX_CONTENT_LENGTH_MB`      |
| `INVALID_IMAGE`      | 400  | Byte bukan gambar valid, atau tidak bisa di-decode |
| `UNSUPPORTED_FORMAT` | 400  | Format di luar JPEG / PNG / WEBP                   |
| `INVALID_ORGAN`      | 400  | `organ` bukan `batang` / `buah`                    |
| `INVALID_REQUEST`    | 400  | Validasi request gagal karena alasan lain          |
| `MODEL_NOT_LOADED`   | 503  | Model organ tersebut gagal dimuat                  |
| `INFERENCE_ERROR`    | 500  | Interpreter gagal menjalankan inferensi            |
| `NOT_FOUND`          | 404  | Endpoint tidak ada                                 |
| `METHOD_NOT_ALLOWED` | 405  | Metode HTTP salah untuk endpoint tersebut          |
| `INTERNAL_ERROR`     | 500  | Exception tak terduga (detail hanya di log server) |

Detail internal (stack trace) **tidak pernah** dikirim ke klien; hanya
dicatat di log server.

---

## Aturan preprocessing (penting untuk klien)

Model MobileNetV3Large DragonCare sudah memuat layer `rescaling`
(`x/127.5 - 1`) **di dalam** graf model. Karena itu:

1. Klien mengirim gambar apa adanya (JPEG/PNG/WEBP).
2. Backend melakukan `EXIF transpose` → konversi RGB → resize 224×224.
3. Backend **tidak** menambahkan normalisasi; piksel tetap 0–255 `float32`.

Menambahkan normalisasi di sisi klien maupun backend akan menurunkan
akurasi secara signifikan.
