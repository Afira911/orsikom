# Pemetaan 11 parameter ke Timeloop (M4, Orang 1)

Dokumen ini menjelaskan bagaimana `DesignConfig` diterjemahkan menjadi masukan `timeloop-model`
(`src/cfbo/evaluators/timeloop_spec.py`), apa yang dihitung di sisi host, dan apa yang berbeda
dari `analytical_v2`. Semua sintaks YAML diamati bekerja pada contoh 04 bawaan dan pada 7 kasus
smoke di Timeloop sungguhan; `tests/fixtures/timeloop_smoke/` menyimpan masukan, `result.json`,
dan stats asli kasus-kasus itu, dan tes mencocokkan keluaran modul persis dengan berkas tersebut.

## Hierarki

`MainMemory` (DRAM) → `GlobalBuffer` (L2) → `PE_row` × `PE_col` (spasial) → `RegisterFile` (L1) → `MACC`.

## Tabel pemetaan

| Parameter | Dipetakan ke |
|---|---|
| `tm1, tn1, tk1` | faktor temporal `RegisterFile`: `M=tm1 N=tn1 K=tk1` |
| `tm2` | `ux` (spasial `PE_row`, dimensi M) × faktor `GlobalBuffer` M = `tm2/ux` |
| `tn2` | `uy` (spasial `PE_col`, dimensi N) × faktor `GlobalBuffer` N = `tn2/uy` |
| `tk2` | faktor `GlobalBuffer` K = `tk2` (K tidak dipetakan spasial) |
| (sisa dimensi) | faktor `MainMemory`: `n_d = D / (t_d1·t_d2)` |
| `loop_order` | `permutation` di `MainMemory` dan `GlobalBuffer`, ditulis **terbalik** (brief: luar→dalam; Timeloop: dalam→luar) |
| `px`, `py` | `meshX` pada container `PE_row` dan `PE_col` |
| `b_l1` (B/PE) | `RegisterFile.depth = b_l1` (lebar 8 bit) |
| `b_l2` (KB) | `GlobalBuffer.depth = b_l2·1024/8` (lebar 64 bit) |

`ux` = pembagi terbesar `tm2` yang ≤ `px`; `uy` = pembagi terbesar `tn2` yang ≤ `py`.

## Penyimpangan dari `analytical_v2` (harus disebut di naskah)

1. **Faktorisasi spasial.** Timeloop butuh faktorisasi persis, jadi `ux` bukan `min(px, tm2)`.
   Hasilnya sama bila `tm2 ≤ px` atau `px` membagi `tm2`; selain itu `c_M` bisa lebih besar.
2. **Satu lebar data.** Arsitektur Timeloop memakai 8 bit untuk semua tensor; presisi per tensor
   (1/1/4 B) tidak dapat dinyatakan di spesifikasi. Koreksi dilakukan di host (`timeloop.py`):
   energi `GlobalBuffer` dan `MainMemory` per tensor dikalikan `byte/1`; `RegisterFile` tidak
   dikalikan (sama dengan `analytical_v2`, energi RF per akses tanpa faktor lebar). Ini perkiraan
   linear (energi per akses diasumsikan tetap untuk word lebih lebar). Kapasitas selalu diperiksa
   `ConstraintChecker` dengan presisi 4 B, bukan oleh Timeloop.
3. **Latensi.** Arsitektur Timeloop tanpa batas bandwidth, jadi siklusnya hanya compute. Latensi
   yang dilaporkan = `max(siklus Timeloop, byte_GlobalBuffer/128, byte_MainMemory/16)` dengan byte =
   akses Timeloop × byte per tensor dan bandwidth dari `configs/arch.yaml`. Tanpa suku ini
   `loop_order` tidak memengaruhi latensi. Dapat dimatikan (`bandwidth_bound=False`).
4. **Area** diambil dari `ConstraintChecker` (sama untuk semua backend); area Timeloop hanya
   diperiksa terbaca (kriteria 3).
5. **Koefisien energi** Timeloop/Accelergy (ERT 40nm) berbeda dari koefisien asumsi di `arch.yaml`;
   hanya peringkat yang layak dibandingkan antar backend, bukan nilai absolut.

## Bukti validasi (7 kasus smoke, `tests/fixtures/timeloop_smoke`)

Optimum ResNet (`case_00_opt`) dan satu config campuran (hitungan DRAM 7·4·4, L2 2·2·144, semua > 1,
PE 8×8) dengan keenam `loop_order`.

| Pemeriksaan | Hasil |
|---|---|
| Siklus Timeloop vs `analytical_v2` (kasus compute-bound: opt, MNK, NMK) | 129.024 dan 1.806.336, **sama persis** |
| Utilisasi `case_00_opt` | 87,5% = 28·32/1024 (efek `ux=28` dari `px=32`) |
| Byte DRAM (akses Timeloop × byte per tensor) vs `DRAM_B` analitik, tiga kelas loop terdalam | 5.046.272 / 4.745.216 / 6.569.984, **sama persis** |
| Enam `loop_order` → vektor akses | 3 kelas berbeda: MNK=NMK, KMN=MKN, KNM=NKM (kelas ditentukan loop terdalam, sesuai teori reuse) |
| Urutan energi antar kelas (K < N < M) | sama di Timeloop (1 B dan 4 B) dan `analytical_v2` |
| Rasio energi N/K, M/K | Timeloop 4 B: 2,13× dan 2,29×; `analytical_v2`: 3,87× dan 4,12× |
| Byte SRAM | kelas N dan M selisih ≈1%; kelas K: Timeloop 16,7 juta vs 10,9 juta (Timeloop menghitung juga fill dari DRAM; dugaan, belum diperiksa) |

Tiga titik energi (satu per kelas) belum cukup untuk korelasi; korelasi butuh banyak kandidat
(kriteria 2) dan dihitung setelah gerbang.

## Asumsi yang wajib ditulis di naskah (brief v3.3 §5)

Energi dan latensi yang dilaporkan untuk backend `timeloop` bukan keluaran Timeloop murni.

1. **Koreksi presisi linear.** Timeloop dijalankan dengan satu lebar data 8 bit. Energi per tensor
   di `GlobalBuffer` dan `MainMemory` dikalikan lebar tensor dalam byte (A = 1, B = 1, C = 4) di
   host. Asumsinya energi per akses sebanding linear dengan lebar word. `RegisterFile` tidak
   dikoreksi. Pada kelas loop terdalam N dan M, energi output sekitar 79-90% dari total, sehingga
   hasil sensitif terhadap asumsi ini.
2. **Batas bandwidth di host.** latensi = max(siklus Timeloop, byte GlobalBuffer / 128,
   byte MainMemory / 16), dengan byte dihitung dari jumlah akses Timeloop dan bandwidth dari
   `configs/arch.yaml`. Bandwidth itu parameter model ini, bukan hasil simulasi Timeloop. Pada 4
   dari 7 kasus smoke suku bandwidth menggandakan latensi.
3. **Validitas** ditentukan `ConstraintChecker` (presisi 1/1/4 B), bukan Timeloop. Diagnosis yang
   diberikan ke LLM berasal dari checker itu, bukan dari log Timeloop.
4. **Gap ke optimum referensi tidak dilaporkan** untuk `timeloop`: optimum referensi hanya sah
   untuk `analytical_v2`.

Contoh kalimat naskah: "Energy and cycle counts are obtained from timeloop-model with a uniform
8-bit datapath. Per-tensor energy at the global buffer and main memory is scaled linearly by
tensor precision, and latency is bounded by fixed buffer and DRAM bandwidths; both adjustments
are modelling assumptions applied outside Timeloop."

## Tag image, galat worker, dan run paralel

* `CFBO_TIMELOOP_IMAGE_TAG` **wajib**. Tanpa tag, evaluator menolak dibuat. Satu eksperimen hanya
  boleh memuat satu tag; `aggregate` memeriksa kolom `backend` (`timeloop@<tag>`). Catat tag dan ID
  image di `PROGRESS.md`: `docker inspect --format '{{.Image}}' <nama_kontainer>`.
* Galat worker (`status: error`) melempar `TimeloopRunError` dan run menjadi `aborted`. Perbaiki
  penyebabnya lalu `--resume` dengan tag image yang sama.
* **Run paralel: satu folder bersama per kontainer.** Nama folder kasus hanya bergantung pada
  workload dan config, jadi dua proses yang berbagi `CFBO_TIMELOOP_HOST_DIR` dapat menghapus
  `result.json` satu sama lain. Tiap proses paralel butuh `CFBO_TIMELOOP_CONTAINER`,
  `CFBO_TIMELOOP_HOST_DIR`, dan salinan `timeloop_worker.py` sendiri. Kode tidak mencegah
  pelanggaran aturan ini.

## Menjalankan gerbang

1. Salin `scripts/timeloop_worker.py` ke folder bersama host↔kontainer.
2. Set `CFBO_TIMELOOP_CONTAINER`, `CFBO_TIMELOOP_HOST_DIR`, `CFBO_TIMELOOP_CONTAINER_DIR`,
   `CFBO_TIMELOOP_IMAGE_TAG` (lihat docstring `scripts/timeloop_gate.py`).
3. `python scripts/timeloop_gate.py --criterion-1 yes` (hanya bila contoh bawaan sudah dijalankan).
   Laporan: `gate_report.md`; putusan `timeloop` hanya bila kriteria 1–5 lulus.

## Keterbatasan

* Pesan penolakan asli Timeloop belum pernah teramati, jadi semua galat worker membatalkan run dan
  kode `TIMELOOP_MAPPING_REJECTED` saat ini tidak pernah dihasilkan. Bila muncul penolakan
  sungguhan, pengelompokannya disepakati berdua dulu (brief v3.3 §5).
* ~4 detik per evaluasi (≈6.000 evaluasi benchmark ≈ 6,7 jam berurutan); penyebab belum diukur.
* GEMM sebagai im2col: tanpa reuse sliding window (keterbatasan brief §3).
