# Panduan mulai untuk Jonathan

Aplikasi desktop ini akan memutar ulang rekaman EEG dan menampilkan lintasan
pergelangan tangan 3D. Pengguna bisa membandingkan posisi asli dengan prediksi
model sambil melihat sinyal EEG dan keluaran model yang tersedia.

| Repo | Tanggung jawab |
| --- | --- |
| `physio-ssl-trajectory` | Menyiapkan data, melatih dan mengevaluasi model, lalu mengekspor bundle. |
| `eeg-trajectory-demo` | Membaca bundle, memutar rekaman, menjalankan inferensi, dan menampilkan hasil. |

Wayan menangani bundle, playback, inferensi, data sintetis, state panel, tes core,
dan koordinasi dengan tim riset. Lo menangani main window, EEG panel, transport
controls, serta visualisasi dan tes UI. Robot arm, inverse kinematics, dan drone
swarm juga ada di bagian lo untuk milestone berikutnya. Sepakati perubahan bentuk
data, metode, atau signal bersama Wayan sebelum implementasi.
[Peta ownership dan alur Git](ownership.md)

## Setup di Windows

Pasang Git, Python 3.12, dan `uv`. Akses clone mengikuti akses GitHub lo ke repo.
Jalankan dari PowerShell.

```powershell
git clone https://github.com/WayanRadit29/eeg-trajectory-demo.git
cd eeg-trajectory-demo
uv sync
uv run pytest
```

`uv sync` menyiapkan `.venv` dengan dependensi proyek. Tes yang tersedia
mencakup scaffold dan kontrak data. `uv run trajdemo` saat ini menampilkan
status scaffold di terminal. Untuk tugas UI pertama, koordinasikan penambahan
`PySide6` dan `pytest-qt` bersama Wayan karena keduanya menyentuh
`pyproject.toml` dan `uv.lock`.

## Bacaan awal

1. Baca bagian **Playback API and signals** dan **Visualization inputs** untuk
   melihat data yang diterima widget dan request yang dikirim balik.
   [Interface contract](interface-contract.md)
2. Lihat definisi payload di
   [ui/contracts.py](../src/trajdemo/ui/contracts.py),
   [playback/interface.py](../src/trajdemo/playback/interface.py),
   [scene/base.py](../src/trajdemo/scene/base.py), dan
   [inference/session.py](../src/trajdemo/inference/session.py).
3. Baca tabel array trial untuk memahami bentuk data dan satuannya.
   [Data contract](data-contract.md)

| Objek | Cara memakainya di UI |
| --- | --- |
| `EEGFrame` | EEG panel menerima potongan sinyal, nama channel sesuai urutan baris, posisi cursor, dan penanda event. |
| `PlaybackSnapshot` | Transport bar menampilkan posisi slider, panjang trial, speed, serta status play, seek, dan lag. Saat pengguna mengklik tombol, widget mengirim request ke controller atau adapter. |
| `SceneFrame` | Slot scene menerima satu titik ground truth dan prediksi opsional pada indeks sampel yang sama. Koordinat masih dalam meter sebelum transformasi scene. |
| `StepOutput` | State panel milik Wayan menerima hasil satu patch yang sudah selesai, termasuk mask validitas dan keluaran opsional seperti phase atau uncertainty. Main window menyediakan tempat panel dan meneruskan payload melalui adapter saat integrasi. |

## Tugas pertama

1. Buat main window PySide6 di `src/trajdemo/ui/main_window.py` dengan empat
   area yang terlihat saat window dibuka dan di-resize. Gunakan placeholder
   untuk EEG panel, 3D scene, dan state panel. Pasang transport bar sebagai
   widget yang bisa berinteraksi.
2. Buat `src/trajdemo/ui/transport_bar.py` dengan Play, Pause, Restart, Step,
   slider seek, pilihan speed, trial, model, mode, dan scene. Gunakan nama signal
   dan payload pada kontrak. Slider mengirim indeks sampel integer dan pilihan
   speed mengirim multiplier float. Perubahan dari snapshot hanya memperbarui
   tampilan.
3. Pakai dummy data dalam memori. Contohnya, buat snapshot dengan
   `current_sample=220`, `total_samples=400`, `inference_end=220`,
   `speed=1.0`, dan `playing=False`. Siapkan pilihan trial dan model bertanda
   sintetis. Sambungkan request widget ke fungsi yang mencatat payload agar lo
   bisa memeriksa koneksinya.
4. Buat launcher lokal di modul main window agar tampilan bisa dibuka melalui
   `uv run python -m trajdemo.ui.main_window` setelah tugas ini selesai.
   Entry point bersama `app.py` bisa dihubungkan saat integrasi.
5. Tambahkan `tests/test_ui_smoke.py` dengan `pytest-qt`. Buat window,
   pasang dummy snapshot, lalu cek layout dan signal widget.

Kalau perlu contoh untuk mengisi placeholder, pada cursor 220 EEG frame bisa
berisi dua channel dengan 20 sampel dari slice `[200:220]`. Scene frame bisa
memakai `sample_index=219` dan `pred_xyz=None`. Contoh `StepOutput` untuk
patch itu membawa indeks 200–219 dan boleh punya `phase=None`. Kontrak memaknai
cursor 220 sebagai 220 sampel yang sudah dikonsumsi, sehingga indeks terakhir
yang tercakup adalah 219.

Scope tugas pertama adalah layout, widget, dan koneksi ke mock. Playback engine
dan inferensi dikerjakan Wayan. Robot arm, inverse kinematics, dan drone swarm
masuk milestone visual berikutnya.

Tugas siap direview ketika semua poin berikut terpenuhi.

- Main window bisa dibuka dengan launcher modul, empat area terlihat saat
  window di-resize, dan tampilan bisa dicoba dengan dummy data dalam memori.
- Dummy snapshot memperbarui nilai slider dan indikator speed tanpa
  memancarkan request balik.
- Play mengirim `play_requested`. Slider dan pilihan speed mengirim payload
  sesuai kontrak. Pilihan trial, model, mode, dan scene terhubung ke mock.
- Smoke test membuka window, menemukan empat area, dan mengecek minimal satu
  signal transport beserta perilaku update programatis. `uv run pytest`
  menjalankan tes baru dan tes yang sudah ada.
