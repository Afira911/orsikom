# PROGRESS — CF-LLM-BO (repo `orsikom`)

_Dirapikan 2026-12-25 saat masuk M10 · Brief v3.3. Aturan: bagian 1–7 adalah ringkasan terkini (siapa pun yang mengubah statusnya memperbaruinya); catatan sesi baru ditambahkan di bagian Arsip paling bawah dan tidak menimpa isi lama._

## 1. Status milestone
| M | Pemilik | Status |
|---|---|---|
| M0–M3, M5, M6, M9 | O1/O2 | Selesai, merged |
| M4 gerbang Timeloop | O1 | Selesai, merged (PR #13, #17). Gerbang LULUS (`docs/timeloop_gate_report.md`), putusan **backend = timeloop** |
| M7 klien LLM, prompt, agen | O2 | Selesai, merged (PR #15). Smoke test Gemini asli lulus |
| M8 `llm_only`, `llm_bo_nofb`, `cf_llm_bo` | O2 | Selesai, merged (PR #18). Diuji dengan klien scripted dan `analytical_v2`, **belum** dengan Timeloop/Gemini penuh |
| M10 integrasi, sanity, pilot | berdua | **Sedang berjalan** (checklist di §4) |
| M11 full benchmark | berdua | Menunggu gerbang pilot |
| M12 naskah | berdua | Bab 1–3 belum disinkronkan dengan kode (§6) |

Kondisi kode terakhir diperiksa (2026-12-25, `main` @ 7e02d39): `ruff check` bersih, `pytest -q` 724 lulus.

## 2. Konfigurasi run saat ini
- Backend: `timeloop` (di `sanity.yaml`, `pilot.yaml`, `full.yaml`). Evaluasi ±4 dtk/config.
- Image Timeloop: `timeloopaccelergy/timeloop-accelergy-pytorch` · tag `latest-amd64-4cf9fa1b52a9` · ID `sha256:4cf9fa1b52a90eee67c6585872fc47e90e83c2ca8e067244e4d1f4ca84e8dce8` (`CFBO_TIMELOOP_IMAGE_TAG` wajib; image ini berbeda dari yang disebut brief awal, jadi naskah harus menyebut image ini).
- LLM: `gemini-4-hydrogen`, `thinking_level: MEDIUM` (temperature diabaikan model), `google-genai` 3.12.0. Model dikunci resmi setelah pilot.
- Seeds pilot 42, 123; full 10 seed (brief §7). Scripted client ditolak di pilot/full.

## 3. Keputusan
**Final (v3.2/v3.3):** diagnosis FACTORS dan definisi "di luar domain" = `options_ok`; alur bersama `CheckedEvaluator`; model `gemini-4-hydrogen`; backend `timeloop`; uji utama RQ1 = repair rate dan VMR tahap LLM; cache LLM per run dan per percobaan; kunci `thinking_level` di YAML dan meta.json (kontrak §7, disetujui Orang 2).
**Gerbang 0:** Orang 2 menyetujui semua butir (dilaporkan 2026-12-25). Persetujuan Orang 1: [ ] belum dicatat.
**Terbuka (putuskan sebelum pilot, lalu catat di brief §10 dan naikkan `BRIEF_VERSION` di PR yang sama):**
1. Kurva konvergensi: aturan v3.3 = gambar satu workload tanpa median bila ada satu run (metode apa pun) yang tak pernah valid. Usul Orang 2: hanya **metode** yang punya run tak pernah valid yang tak digambar mediannya; metode lain tetap digambar dan metode yang dihilangkan disebut di gambar. Menunggu keputusan Orang 1; butuh patch `plots.py` + tes.
2. `vmr_llm` untuk `llm_only` mencakup 60 evaluasi (cf/nofb 20): disepakati dengan syarat caption menyebut "`llm_only` = 60 evaluasi". Caption belum diimplementasikan.

## 4. Checklist M10 (brief §8)
- [x] CI/lint/tes hijau di `main` (724 tes)
- [x] Smoke test Gemini asli lulus; `google-genai` dikunci
- [x] ID image Timeloop tercatat (§2)
- [ ] Gerbang Timeloop diulang dengan evaluator v3.3 (`python scripts/timeloop_gate.py --criterion-1 yes`)
- [ ] `cfbo sanity` dengan Timeloop, lalu `cfbo aggregate --strict` (belum pernah dijalankan pada run Timeloop asli)
- [ ] `cfbo sanity` dengan Gemini asli (n_llm=3)
- [ ] Audit independen: 5 baris acak dihitung ulang lewat skrip terpisah
- [ ] Periksa manual 10 respons repair (tabel: iter, diagnosis, config sebelum, sesudah, hasil)
- [ ] Keputusan terbuka §3 dicatat
- [ ] `cfbo pilot` 20 run: `completed`, 0 `aborted`; fallback ≤5% per run; semua lolos `aggregate --strict`
- [ ] Laporan pilot: VMR, repair rate dengan vs tanpa diagnosis, best EDP, % fallback, token, biaya, waktu, apakah tahap BO memperbaiki tahap LLM per run
- [ ] Model LLM dikunci; tag `pilot-1`

## 5. Temuan terbuka dan utang teknis
| # | Temuan | Pemilik |
|---|---|---|
| 1 | `--resume` menerima tag image berbeda (baru ditolak `aggregate --strict`). Usul: bandingkan kolom `backend` baris lama dengan `evaluator.name` saat resume | Orang 2 |
| 2 | Resume setelah iterasi `api_error` memanggil API lagi untuk attempt itu; jawabannya bisa berbeda dari yang sudah di-cache | Orang 2 (risiko diterima) |
| 3 | Pesan penolakan asli Timeloop belum pernah teramati; semua galat worker membatalkan run (`aborted`) | Orang 1 |
| 4 | Run Timeloop paralel butuh satu kontainer, folder bersama, dan salinan `timeloop_worker.py` per proses (`docs/timeloop_mapping.md`) | Orang 1 |
| 5 | Optimum referensi dan metrik gap hanya berlaku untuk `analytical_v2`; di run Timeloop gap kosong | — |
| 6 | Tile sangat besar dari LLM membuat fitur encoder >1 dan severity sangat besar (GP tetap jalan; penalti sesuai rumus) | catatan |

## 6. Catatan untuk naskah
- Backend `timeloop` bersifat hibrida: koreksi presisi 1/1/4 B dan batas bandwidth dihitung di host; area dari rumus Python `ConstraintChecker`. Tulis ini jelas (asumsi ada di `docs/timeloop_mapping.md`), jangan "Timeloop + Accelergy murni". Koefisien `arch.yaml` adalah asumsi model.
- Diagnosis berasal dari `ConstraintChecker`, bukan "diekstrak dari log Timeloop".
- Hasil antar-backend tidak sebanding: hanya peringkat yang layak dibandingkan (ERT Timeloop ≠ koefisien `arch.yaml`).
- `llm_only` = 60 evaluasi tahap LLM; cf/nofb = 20 (caption gambar VMR).
- Bab 1–3 masih memuat rasio 18/42, `heuristic_sim`, 10 parameter, dan klaim "log Timeloop"; sinkronkan setelah pilot (brief §9). Judul ≤10 kata tanpa akronim; cek komposisi referensi jurnal.

## 7. Estimasi waktu dan biaya (kasar, dari satu panggilan smoke dan ±4 dtk/config)
Smoke: 3.310 token keluaran (termasuk pikiran) dan 16,5 dtk per panggilan; prompt tumbuh sepanjang run, jadi angka sebenarnya lebih besar. Bila semua berurutan:
| | Panggilan LLM | Token keluaran | Waktu LLM | Config Timeloop | Waktu Timeloop |
|---|---|---|---|---|---|
| Pilot (20 run) | ±400 | ±1,3 juta | ±1,8 jam | 1.200 | ±1,3 jam |
| Full (100 run) | ±2.000 | ±6,6 juta | ±9 jam | 6.000 | ±6,7 jam |
Belum termasuk retry. Pecah per workload atau jalankan paralel (lihat §5 #4).

---

# Arsip catatan sesi (kronologis)

Catatan kemajuan per sesi. Tambahkan di bawah; jangan menimpa isi lama.

> Perapian 2026-12-25: urutan disusun menurut tanggal commit git, judul diseragamkan dengan status akhir, isi catatan tidak diubah.
> Bagian "Belum selesai", "Risiko", dan "Perlu keputusan" di arsip menggambarkan keadaan saat catatan ditulis; keadaan terkini hanya di bagian atas file ini.

## 2026-12-19 — Brief v3.0 · Orang 1 · M0 Bootstrap — MERGED

**Diubah/dibuat**
- `pyproject.toml` (paket `cfbo`, src-layout, deps dan dev sesuai M0, script `cfbo = cfbo.cli:main`, konfigurasi pytest `pythonpath=["src"]` dan ruff)
- `.gitignore` (`results/*` kecuali `summary.csv`, `stats.csv`, `reference_optimum.json`)
- `.github/workflows/ci.yml` (`ruff check .` + `pytest -q`)
- `README.md`, `BRIEF_CF-LLM-BO.md`, `CLAUDE.md` (salinan identik brief)
- `src/cfbo/` kerangka semua modul §7 (stub berdocstring; `cli.main` gagal keras dengan exit 2)
- `configs/`, `scripts/`, `docs/` (`.gitkeep`)
- `tests/test_smoke.py` (39 tes)

**Verifikasi**: `ruff check .` → All checks passed; `pytest -q` → 39 passed.

**Belum selesai**
- M1 (`contracts.py`, `configs/arch.yaml`, workload YAML, `tests/fakes.py`) — M2 diblokir sampai M1 merged.
- Folder ini belum berupa repo git; `git init`, remote, dan PR belum dilakukan.

**Risiko**
- `google-genai` tidak terpasang di lingkungan sesi ini (jaringan mati), jadi `pip install -e ".[dev]"` dan CI belum teruji di sini. Tes smoke sengaja tidak meng-import `google.genai`.
- CI memakai Python 3.11; lokal diuji dengan 3.13.

**Langkah manual GitHub**
1. Buat repo baru, tambahkan Orang 2 sebagai collaborator (Settings → Collaborators).
2. Push `main`.
3. Settings → Branches → protect `main`: require PR, 1 approval, require status check `test` hijau, larang push langsung.
4. Mulai tiap milestone dari branch `feat/M<n>-<topik>`.

## 2026-12-19 — Brief v3.0 · Orang 1 · M1 Kontrak — MERGED (PR #1)

**Diubah/dibuat**
- `src/cfbo/contracts.py`: `DesignConfig`, `Workload`, `ArchSpec` (+ `PrecisionBytes`, `AreaSpec`, `AnalyticalSpec`), `Diagnostic`, `EvalResult`, `Proposal`, `RunState` (+ `Step`), `LLMResponse`, protocol `Evaluator`/`LLMClient`/`Optimizer`, fungsi `violation_severity`
- `configs/arch.yaml`, `configs/workloads/{resnet50_conv3x,bert_ffn}.yaml` (nilai §3–5)
- `tests/fakes.py` (`FakeEvaluator`, `ScriptedClient`), `tests/__init__.py`
- Tes: `tests/test_contracts.py`, `tests/test_configs.py`, `tests/test_fakes.py`
- `pyproject.toml`: `pythonpath = ["src", "."]` agar `tests.fakes` dapat di-import

**Verifikasi**: `ruff check .` → All checks passed; `pytest -q` → 98 passed. Tes ditulis lebih dulu (merah: 3 error collection), lalu implementasi.

**Keputusan interpretasi — WAJIB DIPERIKSA REVIEWER (brief tidak eksplisit)**
1. `LLMClient.complete` mengembalikan `LLMResponse{text, model, prompt_tokens, completion_tokens, latency_s}`, dan klien punya atribut `is_scripted: bool` (dipakai CLI untuk menolak scripted di pilot/full). Brief hanya menulis `complete(prompt, temperature)`.
2. `Diagnostic`: untuk semua kode selain `TIMELOOP_MAPPING_REJECTED`, `required/capacity/unit/excess_ratio` wajib terisi dan `excess_ratio == required/capacity−1` (toleransi 1e-9). Pasangan code↔level dipaksa (mis. `L1_RF_OVERFLOW`↔`L1_RF`). Diagnosis TIMELOOP boleh tanpa angka dan menyumbang 0 ke `violation_severity`.
3. `EvalResult`: selain invarian brief (valid ⇒ diagnostics kosong & edp terisi; ¬valid ⇒ edp null) saya menambah `violation_severity == Σ excess_ratio`. Energi/latensi/area untuk invalid tidak dipaksa null.
4. `Proposal`: `is_repair=True` ⇒ `parent_iter` wajib; arah sebaliknya tidak dipaksa.
5. `RunState.add` menolak konfigurasi duplikat (ValueError) dan memberi `iter` mulai 1; `recent_invalid(5)` urut kronologis (lama → baru); `top_valid(5)` urut EDP naik; `y_worst` = log10 EDP valid terburuk atau None.
6. Koefisien `analytical` di `arch.yaml` adalah asumsi model dari brief; angka pembanding sqrt (256 KB, 512 B) dan faktor 10 akses RF/MAC dijadikan kunci bernama.
7. Belum ada fungsi pemuat YAML (I/O tidak boleh di modul murni); pemuatnya menyusul di runner/cli (Orang 2). Tes memuat lewat `yaml.safe_load` + `model_validate`.

**Belum selesai**
- Review dan approval Orang 2, merge `feat/M1-kontrak` ke `main`.
- Repo git belum dibuat; belum ada commit/PR.

**Risiko**
- Kontrak ini dipakai M2–M9 kedua orang; perubahan setelah merge butuh PR berdua.

_Pembaruan: M1 sudah merged ke `main` (PR #1, merge commit 0be97bd)._

## 2026-12-19 — Brief v3.0 · Orang 1 · M2 Ruang + kendala — MERGED (PR #2)

**Diubah/dibuat** (branch `feat/M2-ruang-kendala`, dari `main` @ 0be97bd)
- `src/cfbo/space.py`: `DesignSpace` (`sample`, `candidates(n, rng, exclude)`, `contains`, `encode → (n,16)`, `describe`, `size`, `pairs`) + fungsi bantu `divisors`, `factor_pairs`, `count_factor_pairs`
- `src/cfbo/constraints.py`: `ConstraintChecker(workload, arch)` dengan `check(cfg) → list[Diagnostic]` dan `area_mm2(cfg)`
- `tests/conftest.py` (fixture `arch`, `resnet`, `bert` dari `configs/`), `tests/test_space.py`, `tests/test_constraints.py`
- Tes ditulis lebih dulu (merah: 2 error collection), lalu implementasi.

**Verifikasi**: `ruff check .` → All checks passed; `pytest -q` → 153 passed (98 lama + 55 baru).

**Cek kewarasan (bukan M3; skrip di luar repo)**: 40.000 sampel/workload, seed 12345: VMR ResNet 25,11% (brief ≈25%), BERT 15,70% (brief ≈16%); AREA_BUDGET_EXCEEDED 19,2% (brief ≈19%). Tidak ada deviasi >2 poin persen. Frekuensi per kode (sampel yang melanggar, bisa tumpang tindih): ResNet L1 56,9% · L2 23,6% · PE 16,7% · AREA 19,2%; BERT L1 65,9% · L2 48,1% · PE 16,7% · AREA 19,2%. Profil resmi tetap `scripts/profile_space.py` di M3.

**Ukuran ruang (dihitung tangan di tes, cocok dengan kode)**: ResNet 906.992.640 titik; BERT 1.905.314.400 titik (±1–2 miliar, sesuai M3).

**Keputusan interpretasi — WAJIB DIPERIKSA REVIEWER (brief tidak eksplisit)**
1. **`contains` ketat**: `contains(cfg)` bernilai False bila t1·t2 tidak membagi D (selain opsi PE/b_l1/b_l2 harus terdaftar). Akibatnya usulan LLM dengan TM∤M akan diperlakukan sebagai "di luar domain" (retry lalu fallback, §6), dan `FACTOR_DIVISIBILITY_ERROR` tidak pernah sampai ke diagnosis LLM; kode itu hanya muncul bila `ConstraintChecker` dipakai pada config dari luar ruang. Alternatif: M7 (parse) hanya mengecek opsi kategorikal sehingga config TM∤M dievaluasi lalu diberi diagnosis FACTORS. **Perlu keputusan berdua sebelum M7**, karena mengubah apa yang LLM lihat pada RQ1.
2. **Angka FACTOR_DIVISIBILITY_ERROR**: satu `Diagnostic` per dimensi yang melanggar; `required = ceil(D/T)·T` (ukuran terlapis), `capacity = D`, `unit = "elements"`, `excess_ratio = required/capacity − 1 > 0`; dimensi disebut di `raw_message` (mis. `"TM=15 does not divide M=784"`). Brief mendefinisikan `raw_message` untuk pesan mentah Timeloop; di sini dipakai juga untuk FACTORS karena `breakdown` dibatasi {A,B,C}.
3. L1: `required`, `breakdown` dalam byte; L2: dalam KB (`unit="KB"`, breakdown juga KB); `tensor` = penyumbang terbesar, seri dipecah menurut urutan A, B, C.
4. Batas inklusif: `required == capacity` valid. Area dibandingkan float apa adanya (`A <= A_max`, tanpa toleransi).
5. Urutan diagnosis tetap: FACTOR, PE, L1, L2, AREA. Presisi (1/1/4 B) dan batas (`pe_max`, `a_max_mm2`) dibaca dari `ArchSpec`.
6. `sample`: seragam atas daftar pasangan (t1,t2) per dimensi dan atas tiap opsi kategorikal (urutan tarikan RNG: M, N, K, loop, PE, b_l1, b_l2).
7. `candidates(n, rng, exclude)`: `exclude` berisi `config_hash` (cocok dengan `RunState.tried_hashes`); ValueError bila n > size(); RuntimeError bila ruang hampir habis (tanpa hasil sebagian).
8. `encode`: tepat 6 loop_order (16 fitur); nilai dijamin ∈ [0,1] hanya untuk config anggota ruang. `describe()` berbahasa Inggris (untuk prompt) dan berisi daftar pembagi tiap dimensi.

**Belum selesai**
- Review/approval Orang 2 dan merge `feat/M2-ruang-kendala`.
- Keputusan #1 di atas (sebelum M7).
- M3 (analytical_v2 + optimum referensi) berikutnya.

**Risiko**
- Keputusan #1 memengaruhi desain eksperimen (diagnosis faktor tak terlihat oleh LLM); sebaiknya diputuskan sebelum pilot.

## 2026-12-19 — Brief v3.0 · Orang 2 · M5 Store + runner + random + CLI — MERGED (PR #3)

**Diubah/dibuat** (branch `feat/M5-store-runner`, dari `main` @ 7839ef2)
- `src/cfbo/store.py`: `EVAL_COLUMNS`/`LLM_LOG_KEYS`/`META_KEYS`, `RunStore` (evals.csv ditulis per baris dengan flush+fsync; meta.json atomik via tmp+fsync+rename; llm_log.jsonl), `format_eval_row`/`parse_eval_row`, validator `validate_eval_row`/`validate_evals_rows`/`validate_meta`/`validate_llm_log_entry` (untuk dipakai juga oleh `aggregate --strict`, M9)
- `src/cfbo/optimizers/base.py` (`METHOD_IDS`, `iteration_rng`), `optimizers/random_search.py` (`RandomSearch`)
- `src/cfbo/runner.py`: `RunSpec` (+`spec_hash`), `run_one`, `build_optimizer`, `ExperimentConfig` (pydantic, kunci tak dikenal ditolak), `load_experiment/load_arch/load_workload`, `specs_for`, `collect_git_info`
- `src/cfbo/cli.py`: `cfbo sanity|pilot|full --config [--resume] [--results-dir] [--configs-dir]`; `aggregate|analyze|ref-optimum` gagal keras (exit 2) sampai M3/M9
- `configs/experiments/{sanity,pilot,full}.yaml` (angka §7)
- Tes (ditulis lebih dulu; merah = 4 error collection): `tests/test_store.py`, `test_random_search.py`, `test_runner.py`, `test_cli.py`. Tidak ada tes lama yang diubah; tidak ada file milik Orang 1 yang disentuh; `contracts.py` tidak diubah.

**Verifikasi**: `ruff check .` → All checks passed; `pytest -q` → 301 passed (153 lama + 148 baru). Uji mutasi manual: 8 perusakan kode (tanpa fsync, budget −1, resume tanpa cek hash, abaikan exclude, RNG tanpa iter, pengecualian ditelan, validator abaikan error_codes, pilot terima scripted) semuanya ditangkap tes. Demo: run 60 evaluasi diputus di #23 lalu `resume` → evals.csv, meta.json, llm_log.jsonl identik byte-per-byte dengan run tanpa henti; dibaca ulang dengan pandas: 60 baris, iter 1..60, 0 duplikat.

**Keputusan interpretasi — WAJIB DIPERIKSA REVIEWER (brief tidak eksplisit)**
1. `method_idx` = urutan tabel §6: random 0, vanilla_gp_bo 1, llm_only 2, llm_bo_nofb 3, cf_llm_bo 4. `Optimizer.propose(state, it)` tak menerima RNG, jadi tiap optimizer menurunkan `default_rng(SeedSequence([seed, method_idx, it]))` sendiri (`iteration_rng`).
2. **meta.json menambah kunci `config_hash`** (sha256 dari `RunSpec`: exp_id, metode, workload, arsitektur, seed, budget, backend, n_llm, vanilla_n_init, llm, gp). Perlu agar "tolak resume bila hash konfigurasi di meta berbeda" dapat dilakukan; §7 tidak mencantumkannya. Commit git tidak ikut hash (dicatat di meta, tidak dicegah). "library versions" → `library_versions`; "started/finished_utc" → `started_utc`, `finished_utc`.
3. Penulisan CSV: bool `True`/`False`; float `repr` (round-trip persis); `diagnostics_json` dan `error_codes` untuk run valid = string kosong (bukan `[]`); `llm_model/prompt_tokens/completion_tokens/llm_retries` dibaca dari `Proposal.llm_meta` dengan empat kunci bernama sama (**M7 harus mengisi kunci ini**).
4. `wall_time_s` = durasi propose+evaluate per iterasi; `clock` dan `now` dapat disuntik. Resume byte-identik hanya bila jam konstan (tes); dengan jam asli hanya kolom `wall_time_s` yang berbeda. `eval_time_s` tidak ada di CSV, jadi state hasil resume memakai 0,0 (tidak dipakai optimizer).
5. Ketat, tanpa perbaikan diam-diam: baris CSV terpotong → `StoreError`/`ResumeError`, bukan dibuang. meta.json ditulis sebelum header CSV agar run setengah jadi dapat di-resume; meta boleh tertinggal satu baris dari CSV (CSV dianggap benar), tetapi tidak boleh mendahuluinya.
6. Pengecualian apa pun (termasuk `KeyboardInterrupt`) → status `aborted` + `abort_reason` lalu dilempar ulang. Duplikat dari optimizer → `ValueError` → aborted (tidak diabaikan).
7. `convergence_warnings`: runner membaca atribut opsional `optimizer.convergence_warnings` (duck-typed, hook untuk M6) dan menjumlahkannya dengan nilai di meta saat resume. `fallback_count` dihitung dari baris `fallback_random`.
8. `specs_for`: pengaturan yang tak relevan di-null-kan di meta (random tanpa llm/gp, dst.); `llm_only` memakai `n_llm = budget`.
9. `llm_log.jsonl` `mode` ∈ {`EXPLORE`, `REPAIR`} (dari teks §6).
10. CLI: flag tambahan `--results-dir` dan `--configs-dir`; berhenti di run pertama yang aborted (exit 1); pemeriksaan awal (YAML, provider scripted, metode belum ada, run sudah ada tanpa `--resume`, backend) terjadi sebelum ada berkas dibuat (exit 2). **Asumsi antarmuka milik Orang 1**: `AnalyticalEvaluator(workload, arch)` di `cfbo.evaluators.analytical` dan `TimeloopEvaluator(workload, arch)` di `cfbo.evaluators.timeloop`; sesuaikan `default_evaluator_factory` bila berbeda.
11. YAML eksperimen memakai `backend: analytical_v2` sampai putusan gerbang M4; `exp_id`: `sanity`, `pilot-1`, `full-1`.

**Belum selesai**
- Review Orang 1 dan merge. `cfbo sanity/pilot/full` belum bisa jalan nyata: `analytical_v2` (M3) belum merged dan hanya `random` yang punya optimizer (M6–M8); metode lain gagal keras sebelum run apa pun dimulai.
- **Keputusan `contains` ketat vs hanya-kategorikal (progress M2 #1) masih terbuka** dan harus diputuskan berdua sebelum M7; M5 tidak bergantung padanya.
- Konfirmasi definisi angka FACTORS (M2 #2) belum saya sepakati.

**Risiko**
- `tests/test_constraints.py` (Orang 1) gagal `ruff format --check`; tidak memengaruhi CI (`ruff check`), tidak saya ubah.
- Pustaka `google-genai` belum diuji di sini; M5 tidak memakainya.

## 2026-12-20 — Brief v3.0 · Orang 1 · M3 analytical_v2 + optimum referensi — MERGED (PR #4)

**Diubah/dibuat** (branch `feat/M3-analytical-v2`, dari `main` @ 6e2ad28; 3 commit: M2b, M3 evaluator, M3 profil + optimum)
- `space.py`: `DesignSpace.options_ok(cfg)` (M2b, keputusan M2 #1 opsi 2). `contains` tetap ketat dan kini memakai `options_ok`. **Parser LLM (M7, Orang 2) harus memakai `options_ok`, bukan `contains`, untuk "di luar domain".**
- `evaluators/base.py`: `CheckedEvaluator` (alur bersama semua backend: `ConstraintChecker` lebih dulu → bila ada pelanggaran hasil invalid tanpa menyentuh backend → selain itu `_ppa`), `Ppa`, `MappingRejected` (→ diagnosis `TIMELOOP_MAPPING_REJECTED` dengan `raw_message` apa adanya). Kesalahan tak terduga backend tidak ditelan; PPA nol/negatif/NaN/inf → `ValueError`.
- `evaluators/analytical.py`: `AnalyticalEvaluator(workload, arch, *, clock=...)` (`name="analytical_v2"`, `version="brief-3.0"`; runner membaca `version` untuk `backend_version`), `compute_metrics`, `refetch_factors`. Semua koefisien dari `ArchSpec`.
- `evaluators/reference.py`: pencarian menyeluruh tervektorisasi + verifikasi + rekaman JSON. `analysis/profile.py`: profil ruang. `scripts/profile_space.py`, `scripts/ref_optimum.py`.
- `results/reference_optimum.json` (dikecualikan dari `.gitignore`, sesuai M0).
- Tes baru: `test_evaluator_base.py`, `test_analytical.py`, `test_profile.py`, `test_reference.py` (+3 tes `options_ok`). `tests/test_constraints.py` dan dua berkas tes baru dirapikan dengan `ruff format`.

**Verifikasi**: `ruff check .` → All checks passed; `ruff format --check .` → 53 files already formatted; `pytest -q` → 364 passed (301 + 3 M2b + 60 M3). Tes ditulis lebih dulu (merah: error collection) lalu implementasi; semua angka hitung tangan (f_X enam loop_order, contoh E1/E3, kasus skala ResNet, pengaruh sqrt b_l1/b_l2, PE tak otomatis menurunkan latensi) lulus pada percobaan pertama.

**Profil resmi** (`scripts/profile_space.py`, 40.000 sampel/workload, seed 12345; tidak ada deviasi >2 poin persen dari brief §5):
| | ResNet | BERT | brief §5 |
|---|---|---|---|
| VMR | 25,11% | 15,70% | ≈25% / ≈16% |
| batas area aktif | 19,20% | 19,20% | ≈19% |
| loop_order mengubah EDP (di antara valid) | 99,85% | 99,98% | >99% |
| porsi bound compute / SRAM / DRAM | 74,4 / 7,0 / 18,6% | 65,4 / 9,2 / 25,4% | – |
| log10(EDP) valid min / median / maks | 7,64 / 10,19 / 12,99 | 9,75 / 12,29 / 14,78 | – |
Frekuensi pelanggaran (porsi sampel; tumpang tindih): ResNet PE 16,7 · L1 56,9 · L2 23,6 · AREA 19,2%; BERT PE 16,7 · L1 65,9 · L2 48,1 · AREA 19,2%. FACTORS 0% (sampel selalu faktor-konsisten).

**Optimum referensi** (pencarian menyeluruh eksak, label `exact`, tanpa pemangkasan; 8,9 s dan 12,4 s):
| | ResNet | BERT |
|---|---|---|
| ukuran ruang | 906.992.640 | 1.905.314.400 |
| valid (eksak) | 228.880.344 (VMR 25,24%) | 297.762.456 (VMR 15,63%) |
| EDP optimum (µJ·cycle) | 3,83082e7 (log10 7,5833) | 3,28354e9 (log10 9,5163) |
| energi / latensi | 296,908 µJ / 129.024 cycle | 2783,49 µJ / 1.179.650 cycle |
| area | 1,8253 mm² | 3,5917 mm² |
| titik tepat di optimum | 24 | 10 |
Config ResNet: `{"tm1":2,"tn1":4,"tk1":1,"tm2":28,"tn2":32,"tk2":1152,"loop_order":"MNK","px":32,"py":32,"b_l1":64,"b_l2":256}`; BERT: `{"tm1":4,"tn1":3,"tk1":1,"tm2":128,"tn2":32,"tk2":768,"loop_order":"MNK","px":32,"py":32,"b_l1":64,"b_l2":1024}`.
Verifikasi (1.000 config acak per workload): kernel vektor vs evaluator skalar galat relatif maks 0,0 (<1e-9, lolos); optimum evaluator vs vektor 0,0; tak ada config acak valid yang mengalahkan optimum (0/250 dan 0/145). Galat tepat 0 wajar: kernel vektor dan skalar memakai urutan operasi yang sama; tes pada 1.000 config lintas keenam loop_order juga lolos dengan ambang 1e-9.
Pengamatan (bukan penyetelan): optimum memakai PE maksimum 32×32 dan tile L1 kecil (b_l1=64). Latensi ResNet 129.024 vs batas bawah MACs/1024 = 112.896; selisihnya karena utilisasi PE tak penuh (ux=min(32,tm2=28)=28).

**Keputusan interpretasi — WAJIB DIPERIKSA REVIEWER (brief tidak eksplisit)**
1. **Alur bersama di `base.py`**: `ConstraintChecker` selalu lebih dulu, sehingga satu config tidak bisa invalid karena alasan berbeda di backend berbeda (menjawab pertanyaan Orang 2 soal konsistensi backend; `TimeloopEvaluator` M4 akan memakai `CheckedEvaluator` yang sama). `area_mm2` hasil valid diambil dari checker kecuali backend menimpanya.
2. **Latensi seri**: bila dua suku latensi sama, `bound` dipilih menurut urutan compute → SRAM → DRAM (hanya memengaruhi label profil, bukan EDP).
3. **Evaluator skalar menolak tile yang tak membagi** hanya lewat checker (invalid FACTORS); `compute_metrics` dipanggil langsung dengan tile seperti itu melempar `ValueError`.
4. **`eval_time_s`** diukur dengan `time.perf_counter` (dapat disuntik lewat `clock`); tidak ikut hash atau hasil deterministik lain.
5. **Koefisien `analytical` tetap asumsi model** (brief §5); naskah wajib menyebutnya model analitik dengan asumsi, bukan Timeloop.
6. **`ref-optimum`**: `cfbo ref-optimum` di `cli.py` masih gagal keras (exit 2). `cli.py` milik Orang 2, jadi tidak saya ubah. Fungsinya siap: `cfbo.evaluators.reference.find_optimum/verify_optimum/optimum_record`, dan skrip `scripts/ref_optimum.py` melakukan hal yang sama. **Usul**: Orang 2 menyambungkan subperintah itu ke fungsi tersebut (atau mengizinkan PR kecil dari saya).
7. `results/reference_optimum.json` memuat `arch_sha256` supaya optimum dapat dikaitkan dengan versi `arch.yaml`; bila `arch.yaml` berubah, optimum harus dihitung ulang.

**Belum selesai**
- Review/approval Orang 2 dan merge `feat/M3-analytical-v2`.
- Penyambungan `cfbo ref-optimum` di `cli.py` (Orang 2; lihat #6).
- M4 (gerbang Timeloop, maks. 3 hari) belum dimulai; butuh Docker dan jaringan, yang tidak tersedia di lingkungan sesi ini.
- M9 (analisis) belum dimulai.

**Risiko**
- Backend tetap `analytical_v2` sampai gerbang M4 diputuskan; bila Timeloop lulus, optimum referensi tetap hanya berlaku untuk `analytical_v2`.
- `google-genai` dan CI GitHub belum teruji dari sisi saya (lihat catatan M0).

## 2026-12-20 — Brief v3.1 · Orang 2 · satu sumber `BRIEF_VERSION` — MERGED (PR #7; PR #5 kosong)

**Temuan Orang 1 benar, dan penyebabnya ketemu**: PR #5 (`fix/brief-version-single-source`) ter-merge dalam keadaan kosong (branch kedua tidak punya commit baru), jadi perbaikan versi tidak pernah masuk `main`. Dibuat ulang terhadap `main` terbaru.

**Diubah**
- `store.py`, `runner.py`, `cli.py` mengimpor `cfbo.BRIEF_VERSION`; tidak ada lagi konstanta kembar. `src/cfbo/__init__.py` (file Orang 1, atas usulannya) → `"3.1"`.
- `tests/test_brief_version.py` (baru): konstanta harus sama dengan judul brief dan baris terakhir tabel §10. Terbukti gagal bila judul brief dinaikkan tanpa konstanta. Tes M5 tidak lagi memakai literal `"3.0"`.
- Sengaja tidak diubah: `AnalyticalEvaluator.version = "brief-3.0"` (versi rumus §5, yang tidak berubah di v3.1).

**Verifikasi**: `ruff check .` dan `ruff format --check .` bersih; `pytest -q` → 367 passed.

**Catatan untuk v3.2**: karena tes di atas, PR yang menaikkan judul brief harus menaikkan `cfbo.BRIEF_VERSION` di PR yang sama.

## 2026-12-20 — Brief v3.1 · Orang 2 · `cfbo ref-optimum` tersambung (M3 #6) — MERGED (PR #8)

- `cli.py`: subperintah `ref-optimum [--configs-dir] [--workloads ...] [--out] [--n-verify] [--seed] [--chunk-size]` memanggil `find_optimum/verify_optimum/optimum_record` (Orang 1, murni) dan hanya mengurus muat konfigurasi, cetak, dan tulis JSON. Berkas ditulis hanya bila semua workload lolos verifikasi (exit 1 bila gagal; exit 2 untuk konfigurasi/workload salah). `aggregate` dan `analyze` tetap gagal keras sampai M9.
- Verifikasi: `ruff check .` dan `ruff format --check .` bersih; `pytest -q` → 371 passed (5 tes baru dengan stub). Dijalankan sungguhan: `cfbo ref-optimum --n-verify 200` menghasilkan JSON identik dengan `scripts/ref_optimum.py --n-verify 200` (di luar field waktu), ±16 s untuk dua workload.
- Usul untuk Orang 1: `scripts/ref_optimum.py` kini duplikat. Jadikan pembungkus tipis (`raise SystemExit(cfbo.cli.main(["ref-optimum", *sys.argv[1:]]))`) atau hapus, supaya hanya ada satu jalur. Catatan: opsi `--arch`/`--workloads-dir` pada skrip diganti `--configs-dir`/`--workloads` pada CLI agar seragam dengan subperintah lain.

## 2026-12-20 — Brief v3.2 · Orang 1 · Brief v3.2 (keputusan M2 #1 dan #2) — MERGED (PR #10)

Branch `docs/brief-v3.2` (dari `main` @ dc4baba + commit chore di branch lain). Mengubah `BRIEF_CF-LLM-BO.md`, salinannya `CLAUDE.md`, dan `BRIEF_VERSION` → `"3.2"` (satu konstanta; `tests/test_brief_version.py` mengikatnya ke judul dan baris terakhir §10).
Isi perubahan: (a) §4 alur bersama `CheckedEvaluator`; (b) §4 angka FACTOR_DIVISIBILITY_ERROR (`required = ceil(D/T)·T`, `capacity = D`, `unit "elements"`, `raw_message "T<d>=<T> does not divide <d>=<D>"`) dan catatan skala severity kecil sebagai keputusan sadar; (c) §6 definisi "di luar domain" = `options_ok`, tile yang tak membagi tetap dievaluasi dan didiagnosis; (d) §7 `options_ok` di daftar API `DesignSpace`; (e) §10 baris 3.2.
Angka penalti di §4 dihitung ulang: 1,5·(0,1 + log10(1,014)) ≈ 0,159 dan 1,5·(0,1 + log10(21)) ≈ 2,133.

## 2026-12-20 — Brief v3.1 · Orang 1 · Review `cfbo ref-optimum` (PR #8) dan jawaban atas PR #7/#8 — SELESAI

**Review PR #8 — tanpa temuan.** `cfbo ref-optimum` memanggil `find_optimum`/`verify_optimum`/`optimum_record` apa adanya. Saya menjalankan `python -m cfbo.cli ref-optimum --out <scratch>` pada `main` @ dc4baba dan membandingkan JSON-nya dengan `results/reference_optimum.json` (hasil M3): kedua workload **identik** di luar `wall_time_s` (EDP 3,83082e7 dan 3,28354e9; verifikasi ok). Pada `main` yang sama: `ruff check .` bersih, `ruff format --check .` 54 berkas terformat, `pytest -q` → 371 passed.

**Jawaban untuk Orang 2**
1. `AnalyticalEvaluator.version = "brief-3.0"` **sengaja tidak ikut naik**: itu versi rumus §5, dan rumus §5 tidak berubah di v3.1 maupun v3.2 (yang berubah hanya §3/§4 diagnosis dan catatan ruang, tanpa menyentuh angka model). Ia masuk `meta.json` sebagai `backend_version`, terpisah dari `brief_version`. Bila rumus atau koefisien §5/`arch.yaml` berubah, nilainya harus dinaikkan.
2. `scripts/ref_optimum.py` dihapus (duplikat dari `cfbo ref-optimum`; tidak ada yang mengimpornya, hanya satu komentar di `tests/test_cli.py` dan catatan sejarah di PROGRESS). `scripts/profile_space.py` tetap, karena brief M3 menyebutnya dan belum ada subperintah CLI-nya.

## 2026-12-20 — Brief v3.1 · Orang 2 · M6 GP-BO + vanilla — MERGED (PR #11)

**Dibuat/diubah** (branch `feat/M6-gp-bo`, dari `main` @ dc4baba)
- `src/cfbo/optimizers/gp_bo.py`: `GPBOOptimizer`, `VanillaGPBO`, dan fungsi murni `penalized_target`, `training_targets`, `expected_improvement`, `acquisition`. GP Matern ν=2,5 isotropik + WhiteKernel, `normalize_y=True`, 3 restart; pool 2.000 config belum dicoba; EI (ξ=0,01); constrained = EI × P(valid) dari RandomForest (100 pohon, `min_samples_leaf=2`, `class_weight=balanced`; satu kelas → P=1); belum ada titik valid → kandidat acak.
- `optimizers/random_search.py`: parameter `stage` (label saja; kandidat tak berubah). `runner.py`: `vanilla_gp_bo` terdaftar di `_FACTORIES` (CLI tidak lagi menolaknya).
- Tes: `tests/test_gp_bo.py` (baru, ditulis lebih dulu; merah = error collection) + tambahan di `test_random_search.py`, `test_runner.py`, `test_cli.py`.

**Perbaikan cacat M5 yang ditemukan lewat tes resume M6**: hook `convergence_warnings` menghitung dua kali iterasi yang evaluasinya gagal (propose-nya diulang saat resume), sehingga `meta.json` hasil resume berbeda dari run tanpa henti walau `evals.csv` identik. Kini runner hanya menghitung peringatan sampai iterasi terakhir yang sudah tertulis. Tes M5 yang dulu mengunci hitungan ganda (`6 + 5`) saya ubah menjadi 5 lalu 10 (= run tanpa henti).

**Verifikasi**: `ruff check .` dan `ruff format --check .` bersih; `pytest -q` → 410 passed (±19 dtk; ±16 dtk di antaranya tes M6). Uji mutasi: 16 perusakan kode M6 (offset penalti, tanda EI, kelayakan dimatikan, pool tanpa exclude, RNG tanpa iter, peringatan tak dihitung, init −1, `normalize_y`, `min_samples_leaf`, restart, ν Matern, `class_weight`, dst.) semuanya tertangkap setelah 3 tes konfigurasi ditambah. Satu mutan ekuivalen (y_best dari semua titik) memang tak dapat dibedakan: target invalid ≥ `y_worst` ≥ y_best valid.
- Resume byte-identik untuk `vanilla_gp_bo` (diputus di tengah tahap GP): `evals.csv` dan `meta.json` identik dengan run tanpa henti.
- Uji kewarasan (fungsi sintetis halus, 5 seed, budget 30): rata-rata best log10 EDP vanilla 3,61; constrained 4,01 (3 seed); acak 5,67; GP menang 5/5.
- **Run nyata `analytical_v2`** (budget 60, init 10, pool 2.000; 2 workload × seed 42,123; ±14 dtk): semua `completed`, 60 config unik, init 10 lalu GP. VMR GP 0,55–0,68 vs acak 0,15–0,30. **Jarak best log10 EDP ke optimum referensi: resnet vanilla 1,056 vs acak 1,031; bert vanilla 1,330 vs acak 1,445. GP-BO belum terlihat jelas lebih baik dari acak pada 2 seed ini; ini bukan kesimpulan, hanya pengingat bahwa perbandingan sebenarnya ada di pilot.** `convergence_warnings` per run nyata 1–19 (peringatan asli scikit-learn).

**Keputusan interpretasi — WAJIB DIPERIKSA REVIEWER (brief tidak eksplisit)**
1. Tanda tangan: `GPBOOptimizer(space, seed, method_idx, *, use_feasibility, pool_size, ei_xi, penalty_lambda)`, bukan `GPBOOptimizer(use_feasibility)` saja; M8 menyusun tahap LLM lalu `GPBOOptimizer(..., method_idx=3|4, use_feasibility=True)`. `GPBOOptimizer` hanya mengurus satu langkah BO; tahap init/LLM dikomposisi di luar. `VanillaGPBO` = `n_init` acak (stage `init`) + GP-EI.
2. Titik invalid ikut melatih GP di kedua mode (target berpenalti); yang membedakan hanya akuisisi (EI vs EI × P(valid)). Penalti memakai `y_worst` terkini, dihitung ulang tiap iterasi.
3. Label: GP → (`bo`, `gp`); belum ada titik valid → (`bo`, `random`), `surrogate_trained=False`; init vanilla → (`init`, `random`).
4. RNG: pool dari `iteration_rng(seed, method_idx, it)`, lalu seed GP dan seed RF dari aliran yang sama. Pool dibatasi sisa ruang; ruang habis → `RuntimeError` (tanpa fallback).
5. `y_best` = minimum target titik valid; ξ dalam satuan log10 EDP; std=0 → bagian positif. `predicted_log_edp` = rerata GP pada ruang target berpenalti.
6. `ConvergenceWarning` dihitung dan tidak diteruskan; peringatan lain diteruskan; filter global tidak diubah. Galat fit GP lainnya tidak ditelan (run menjadi aborted).
7. Uji kewarasan memakai evaluator sintetis halus di `test_gp_bo.py`, **bukan `FakeEvaluator`** seperti tertulis di brief: `FakeEvaluator` berbasis hash dan tak punya struktur yang dapat dipelajari GP, sehingga uji itu tak bermakna. `tests/fakes.py` tidak diubah.

**Belum selesai / terbuka**
- Review Orang 1. Setelah M7 siap, M8 (`llm_bo_nofb`, `cf_llm_bo`) memakai `GPBOOptimizer` ini.
- v3.2 (M2 #1/#2) sudah ter-merge (PR #10) dan `BRIEF_VERSION` sudah 3.2; M6 tidak terpengaruh karena pool GP memakai `DesignSpace.candidates` (strict). Parser LLM dengan `options_ok` baru relevan di M7.

## 2026-12-20 — Brief v3.2 · Orang 1 · M9 Analisis — MERGED (PR #12)

Branch `feat/M9-analisis`. M9 dikerjakan lebih dulu karena M4 (Orang 1) dan M6 (Orang 2) sedang berjalan dan M9 tidak bergantung pada keduanya.

**Diubah/dibuat**
- `src/cfbo/analysis/aggregate.py`: `discover_runs`, `aggregate(strict, expected)`, `typed_evals`, `write_all_evals`, `analyze_experiment`, `expected_run_ids`.
- `src/cfbo/analysis/metrics.py`: VMR, best valid EDP, iterasi valid pertama, repair rate, best-so-far, kurva median+IQR, gap ke optimum referensi, `summarize`, `load_reference`.
- `src/cfbo/analysis/stats.py`: Wilcoxon berpasangan per (workload, seed), Holm per keluarga, `default_comparisons` (uji utama RQ1 ditandai `primary`).
- `src/cfbo/analysis/plots.py`: konvergensi per workload, batang VMR, batang repair rate; PDF vektor deterministik.
- `src/cfbo/analysis/__main__.py`: `python -m cfbo.analysis aggregate|analyze` (lihat keputusan 2).
- `.gitignore` (`results/<exp_id>/summary.csv` dan `stats.csv` bisa di-commit; pola lama hanya meloloskan `results/summary.csv`): sengaja TIDAK ada di PR ini, dikirim sebagai patch/PR terpisah.
- Tes baru: `tests/synth_runs.py` (pembangun run sintetis lewat `RunStore` asli), `test_aggregate.py` (27), `test_metrics.py` (24), `test_stats.py` (22), `test_plots.py` (10), `test_analyze.py` (10).

**Verifikasi**
- `ruff check .` → All checks passed; `ruff format --check .` → 58 files already formatted.
- `pytest -q` → 464 passed (sebelumnya 371).
- Uji mutasi: 13 kerusakan kode disuntikkan (pembagi repair rate, ffill best-so-far, basis log gap, Holm tanpa monotonisitas, Holm menghitung NaN, pasangan menurut urutan, strict tanpa cek fallback/status/jumlah baris, batas fallback `>=`, dst.); semuanya ditangkap tes.
- Integrasi nyata: `cfbo full` untuk `random` (analytical_v2, 2 workload × 10 seed × 60 evaluasi) lalu `analyze --config` dengan `results/reference_optimum.json`: exit 0, 20 run, 1200 evaluasi, semua keluaran dan PDF terbentuk. Sanity (hanya random): VMR median 0,242 (resnet) dan 0,142 (bert); gap median 1,25 dan 1,61 dekade; tidak ada run di bawah optimum eksak.

**Keputusan yang butuh persetujuan Orang 2** (brief tidak menetapkannya)
1. Keluaran di `results/<exp_id>/`: `all_evals.csv`, `summary.csv`, `stats.csv`, `figures/*.pdf`, ditambah `run_metrics.csv` (tidak ada di §7; per-run, berisi token, fallback, `bo_improved` untuk laporan M10; tidak di-commit).
2. `cli.py` milik Orang 2, jadi tidak diubah. `cfbo aggregate/analyze` masih exit 2. Penyambungan: panggil `cfbo.analysis.__main__.main` dengan sisa argumen (opsi sama: `--exp-id --results-dir --config --strict`/`--lenient --reference`).
3. Kurva konvergensi: median/IQR hanya atas run yang sudah punya titik valid; panel bawah memuat jumlah run yang belum punya; bagian kurva dengan run belum valid digambar putus-putus (median bisa naik karena run baru masuk, itu artefak, bukan kemunduran). Iterasi tanpa titik valid sama sekali kosong.
4. Repair rate = valid/upaya per run; tidak terdefinisi bila tanpa upaya repair (NaN, bukan 0). `summary.csv` memuat median per run dan nilai pooled; gambar memakai median per run.
5. Statistik: pasangan = (workload, seed); dua sisi; pasangan dengan nilai kosong dibuang (`n_dropped`), tanpa imputasi; Holm per keluarga (RQ1: cf vs nofb pada repair rate dan VMR, keduanya `primary`; RQ2: cf vs empat metode lain pada best log10 EDP). Bila metode belum lengkap (sanity) uji yang tak mungkin dilewati dengan peringatan.
6. `--strict` menolak: skema §7, status bukan completed, jumlah baris ≠ `n_evals_done`, meta tak cocok path/baris, `fallback_count` ≠ jumlah baris `fallback_random`, `llm_log` rusak, backend campuran, run hilang/berlebih terhadap grid YAML. Hanya peringatan: fallback > 5% (§6), pohon git kotor, commit campuran.
7. Best EDP di bawah optimum referensi berlabel `exact` dianggap galat (`MetricsError`); gap kosong bila backend run ≠ backend referensi.
8. Modul `aggregate` dan `plots.save_pdf` melakukan I/O (tepi sisi analisis); fungsi `metrics`/`stats` dan pembuat `Figure` murni.

**Belum selesai**
- Penyambungan `cfbo aggregate/analyze` di `cli.py` (Orang 2).
- Belum diuji pada hasil metode LLM/GP (M6–M8 belum ada); kolom token, fallback, repair, `bo_improved` baru teruji pada data sintetis.
- Tabel naskah: angka yang sudah digambar tidak perlu diulang di tabel (jurnal menolak duplikasi).

**Risiko**
- Definisi 3 dan 5 memengaruhi apa yang dilaporkan di naskah; sebaiknya disepakati sebelum pilot.
- Tidak bisa `git push` dari sesi ini; PR harus dibuka dari patch terlampir.

## 2026-12-22 — Brief v3.2 · Orang 1 · M4 Gerbang Timeloop (branch `feat/M4-timeloop-gate`) — MERGED (PR #13; lanjutan di PR #17)

**Yang diubah/ditambah**
- `src/cfbo/evaluators/timeloop_spec.py`: faktor loop per level dari 11 parameter; penulis `arch.yaml`/`map.yaml`/`prob.yaml`. Keluarannya cocok persis (byte demi byte) dengan masukan 7 kasus smoke yang SUDAH dijalankan di Timeloop sungguhan.
- `src/cfbo/evaluators/timeloop_stats.py`: parser `timeloop-model.stats.txt` (akses per level dan per tensor; `OutputStats.accesses` kosong di image ini). Total akses cocok dengan `summarize.py`.
- `src/cfbo/evaluators/timeloop.py`: `TimeloopEvaluator(workload, arch)` (antarmuka M5), memakai `CheckedEvaluator`; runner `docker exec` dibangun dari variabel lingkungan `CFBO_TIMELOOP_*`; name `timeloop@<tag>`. Tanpa Timeloop tiruan di kode produksi.
- `src/cfbo/evaluators/timeloop_gate.py` + `scripts/timeloop_gate.py`: pemeriksa kriteria 2-5, laporan, putusan. `scripts/timeloop_worker.py`: worker kontainer (Python 3.10, stdlib + pytimeloop).
- `docs/timeloop_mapping.md`: tabel pemetaan, penyimpangan dari `analytical_v2`, bukti validasi.
- Tes: `test_timeloop_spec.py`, `test_timeloop_stats.py`, `test_timeloop_evaluator.py`, `test_timeloop_gate.py` (49 tes) + `tests/fixtures/timeloop_smoke/` (masukan, `result.json`, dan stats ASLI dari 7 kasus).

**Verifikasi**
- `ruff check .` → All checks passed; `ruff format --check .` → 69 files already formatted.
- `pytest -q` → 552 passed (sebelumnya 503).
- Uji mutasi: 5 kerusakan disuntikkan (permutasi tak dibalik, RF ikut dikalikan 4 B, bandwidth SRAM salah, `ux=min(px,tm2)`, regex energi tak berjangkar). 4 terdeteksi; yang kelima setara secara perilaku (`re.match` sudah berjangkar).
- Bukti dari Timeloop sungguhan (7 kasus, GEMM ResNet 784×128×1152): siklus sama persis dengan `analytical_v2` pada kasus compute-bound; byte DRAM sama persis pada ketiga kelas loop terdalam; enam `loop_order` memberi 3 vektor akses berbeda (kriteria 5 terbukti pada GEMM); urutan energi antar kelas sama (K < N < M). Lihat `docs/timeloop_mapping.md`.

**Keputusan yang butuh persetujuan Orang 2** (menyentuh klaim naskah)
1. **Satu lebar data di Timeloop (8 bit)**; presisi 1/1/4 B dikoreksi di host dengan pengali linear pada energi GlobalBuffer dan MainMemory per tensor (RegisterFile tidak dikalikan, sama dengan `analytical_v2`). Tanpa koreksi, energi output 7× terlalu kecil pada kelas loop N/M. Ini perkiraan, bukan keluaran Timeloop murni.
2. **Latensi = max(siklus Timeloop, byte GB/128, byte DRAM/16)** dihitung di host dari akses Timeloop dengan bandwidth `arch.yaml`; arsitektur Timeloop tanpa batas bandwidth sehingga siklus murninya hanya compute. Pada 4 dari 7 kasus smoke ini menggandakan latensi. Dapat dimatikan (`bandwidth_bound=False`).
3. Galat Timeloop per kasus (`status: error`) → `TIMELOOP_MAPPING_REJECTED` dengan pesan mentah; kegagalan infrastruktur → `TimeloopRunError` (tidak ditelan). Pesan penolakan asli belum pernah teramati.

**Belum selesai**
- Kriteria 2 (20 kandidat valid per workload), 3, 4, dan 5 pada kandidat acak belum dijalankan di Timeloop sungguhan (butuh `python scripts/timeloop_gate.py --criterion-1 yes` di host dengan kontainer hidup). Kriteria 1 dikonfirmasi manual.
- Korelasi peringkat dengan `analytical_v2` belum dihitung (baru 3 titik berbeda; butuh data kriteria 2).
- Putusan backend belum dibuat; `configs/experiments/*.yaml` tetap `analytical_v2`.
- Waktu per evaluasi ~4 detik (penyebab belum diukur).

**Risiko**
- Koreksi presisi linear mengasumsikan energi per akses tetap untuk word lebih lebar; pada kelas N/M energi output ≈ 79-90% total, jadi hasilnya sensitif terhadap asumsi ini.
- Koefisien energi Timeloop (ERT 40nm) berbeda dari koefisien asumsi `arch.yaml`: hanya peringkat yang layak dibandingkan.
- Tidak bisa `git push` dari sesi ini; cabang dikirim sebagai patch.
- Catatan: `PROGRESS.md` di `main` memuat sisa penanda konflik merge (`<<<<<<< HEAD`, `=======`, `>>>>>>> M9...` sekitar baris 213, 240, 278); tidak saya ubah, perlu dirapikan oleh pemilik M9.

## 2026-12-22 — Brief v3.2 · Orang 2 · M7 LLM client, prompt, parser, agen — MERGED (PR #15)

**Dibuat** (branch `feat/M7-llm-agent`, dari `main` setelah M6/M9 ter-merge)
- `src/cfbo/llm/client.py`: `ScriptedClient` (`is_scripted=True`; item pengecualian dilempar), `ResponseCache`/`CachingClient` (kunci sha256 atas JSON `[prompt, model, temperature]`), `GeminiClient` (membungkus `google-genai`, satu panggilan per `complete`, tanpa retry sendiri), `LLMAPIError(retryable, status)`, `LLMConfigError`.
- `src/cfbo/llm/prompts.py`: `build_prompt` (EXPLORE/REPAIR × nofb/cf), `render_diagnosis`. `src/cfbo/llm/parse.py`: `parse_response` (ok / json_error / out_of_domain / duplicate). `src/cfbo/llm/agent.py`: `LLMProposer`. `src/cfbo/llm/smoke.py` + `scripts/llm_smoke.py`.
- Tes (ditulis lebih dulu; merah = 5 error collection): `test_llm_client/prompts/parse/agent/smoke.py`, `tests/llm_helpers.py`, dan 5 berkas golden di `tests/snapshots/` (prompt empat varian + satu varian retry).

**Verifikasi**: `ruff check .` dan `ruff format --check .` bersih; `pytest -q` → 647 passed (±28 dtk). Uji mutasi: 18 perusakan kode M7 (jumlah retry, backoff, galat tak-dapat-diulang, log API, diagnosis dimatikan/bocor ke nofb, top-5, duplikat, parser memakai `contains`, retry bawaan SDK, penyamaran kunci, kunci cache, RNG fallback per iterasi) semuanya tertangkap, setelah satu tes ditambah untuk RNG fallback. **Tidak ada panggilan jaringan ke Gemini yang dilakukan**; `GeminiClient` diuji terhadap objek respons/galat SDK asli (tipe `google.genai`) lewat klien SDK tiruan. Panggilan nyata pertama = `scripts/llm_smoke.py` oleh Orang 2 dengan kunci sendiri.

**Temuan penting**
1. **SDK `google-genai` secara bawaan mencoba ulang hingga 5 kali diam-diam** (408/429/5xx, jeda eksponensial s.d. 60 dtk). Itu bertentangan dengan kebijakan brief ("retry 3×, lalu hentikan") dan tidak akan muncul di `llm_log.jsonl`. `GeminiClient` mematikannya (`HttpRetryOptions(attempts=1)`); retry dikelola dan dicatat agen. Dikunci tes.
2. **Pustaka HTTP SDK bergantung versi** (`httpx` di versi lama; `httpx2` di 3.12.0, kelasnya bukan turunan `httpx`). Klien mengumpulkan kelas pengecualian transport dari pustaka yang terpasang, tidak mengimpor `httpx` langsung. Versi SDK tercatat di `library_versions` pada meta.json; `pyproject.toml` memuat `google-genai` tanpa batas versi, jadi **sebaiknya dikunci setelah smoke test berhasil** (usul, bukan perubahan).
3. **Model awal di brief tampaknya deprecated** (lihat catatan terbuka di bawah).

**Keputusan interpretasi — WAJIB DIPERIKSA REVIEWER (brief tidak eksplisit)**
1. "Retry 3×" = 1 percobaan awal + 3 retry. Anggaran retry parse dan retry API terpisah. Kegagalan API tidak pernah jatuh ke `fallback_random`; setelah anggaran habis (atau galat tak-dapat-diulang seperti 401) `LLMAPIError` dilempar dan run menjadi aborted.
2. Retry API ada di agen (bukan klien) agar setiap percobaan masuk `llm_log` (`parse_status=api_error`, `response_raw=null`, token null). Backoff 1, 2, 4 dtk (dapat disuntik).
3. Fallback acak bertanda (`llm`, `fallback_random`) memakai `is_repair=False` dan `parent_iter=None` walau modenya REPAIR, supaya `repair rate` M9 tidak menghitung keberhasilan sampel acak sebagai keberhasilan LLM; fallback dilacak terpisah (`fallback_count`).
4. `llm_meta`: token dijumlahkan atas semua percobaan yang menghasilkan respons; `completion_tokens` = token kandidat + token pikiran (thinking, ditagih sebagai keluaran); `llm_model` = model yang **benar-benar menjawab** (`model_version` dari respons), bukan yang diminta; `llm_retries` = jumlah percobaan − 1 (parse + API).
5. Parser: pembungkus ```json ... ``` dan spasi ditoleransi; teks lain di luar objek = `json_error`. Jawaban dengan tile bukan bilangan bulat (4.0, "4", true) = `out_of_domain`. Config dengan TM∤M **diterima** (v3.2) dan akan didiagnosis FACTORS. `space.options_ok` penentu akhir; ada tes paritas atas >1000 kombinasi.
6. Umpan balik retry identik untuk nofb dan cf dan tidak pernah memuat informasi diagnosis (dites). Prompt dalam bahasa Inggris; rumus dirender dari `ArchSpec` (satu sumber dengan checker). Semua baris diagnosis diawali `DIAGNOSIS`; membuangnya dari prompt cf menghasilkan prompt nofb persis (dites untuk 4 kombinasi).
7. Kunci API hanya dari `GEMINI_API_KEY` dan diteruskan eksplisit ke SDK (tidak jatuh ke `GOOGLE_API_KEY` milik SDK). Tak pernah ada di `repr`, galat, log, atau cache; pesan galat SDK disamarkan dan rantai pengecualian asli disembunyikan (`from None`).
8. `LLMProposer` mewajibkan sink llm_log (`log=` atau `bind_log`); tanpa itu `propose` gagal keras. **M8 harus memasangnya dari runner** (`RunStore.append_llm_log`). Setelah resume, `llm_log.jsonl` dapat memuat (iter, attempt) berulang untuk iterasi yang sempat gagal; dengan cache, isinya identik.
9. Lokasi cache **belum diputuskan**: `CachingClient` menerima `ResponseCache(dir)`; usul M8: `<results>/llm_cache/` (sudah di-gitignore lewat `results/`). Yang di-cache hanya respons sukses, dengan kunci model yang *diminta*.
10. Snapshot prompt memakai diagnosis dari `ConstraintChecker` sungguhan, jadi perubahan format diagnosis di `constraints.py` akan mematahkan snapshot (disengaja). Perbarui dengan `UPDATE_SNAPSHOTS=1` setelah ditinjau.
11. Ukuran prompt terukur (60 iterasi, kedua workload): rata-rata ±6,7 rb karakter (nofb) dan ±8,4–8,6 rb (cf); iterasi 1 ±2,4 rb, iterasi 60 ±10,3 rb (nofb) / ±12 rb (cf).

**Terbuka / perlu keputusan berdua**
- **Model Gemini**: hasil pencarian menyebut `gemini-3.5-flash` deprecated dan permintaan dialihkan ke `gemini-3.6-flash` (halaman lain menunjukkan hal berbeda; belum diverifikasi lewat API). Memilih model = ubah brief dan `configs/experiments/*.yaml` (persetujuan Orang 1). Kode M7 tidak terikat model. Klien mencatat model yang menjawab, jadi pengalihan diam-diam akan terlihat di `llm_log`/CSV dan di peringatan smoke test.
- M8 (belum dikerjakan): `llm_only`, `llm_bo_nofb`, `cf_llm_bo`, pemasangan sink log, klien (provider `gemini`/`scripted`, cache) ke runner/CLI.

**Catatan perbaikan (M7)**: `PROGRESS.md` di `main` ternyata memuat penanda konflik yang ter-commit (`<<<<<<< HEAD` / `=======` / `>>>>>>> M9: analisis ...`, dibawa dari commit M9 dan M4) di antara catatan M6 dan M9. Tidak ada teks yang dihapus; hanya baris penanda dibuang dan urutan catatan dipertahankan.

## 2026-12-25 — Brief v3.3 (DISETUJUI, merged lewat PR #16)

**Persetujuan Gerbang 0 (Orang 2, diteruskan oleh Orang 1, dicatat 2026-12-25):** model `gemini-4-hydrogen` dengan thinking `MEDIUM`; backend `timeloop`; uji utama RQ1 = repair rate dan VMR tahap LLM; M4/M9 disetujui.

- Brief + CLAUDE.md, `BRIEF_VERSION`, dan tiga YAML eksperimen: model `gemini-4-hydrogen`, backend `timeloop`, uji utama RQ1 (repair rate, VMR tahap LLM), cache per run.
- Belum diimplementasikan: perbaikan M4/M9, M8 (cache, thinking level). Jangan jalankan sanity/pilot sebelum itu.
- Temuan: dengan `CachingClient`, 4 percobaan di llm_log hanya menghasilkan 2 panggilan model (prompt retry berulang terkena cache).

## 2026-12-25 — Brief v3.3 · Orang 2 · M8 dan sambungan CLI — MERGED (PR #18)

Branch `feat/M8-llm-methods` (dari `main` @ e000225). Dikerjakan oleh AI atas permintaan pengguna sebagai Orang 2. Kotak Gerbang 0 tidak dicentang; persetujuan berdua tetap harus dicatat.

**Diubah**
- `optimizers/llm_methods.py`: `llm_only`, `llm_bo_nofb`, `cf_llm_bo`; runner memasang sink llm_log.
- `llm/client.py`: cache di `<run>/llm_cache/`, kunci memuat iter dan attempt (`CachingClient.at`); protokol `LLMClient` di `contracts.py` tidak berubah. `ScriptedSanityClient` (baru) untuk `provider: scripted` di sanity: config acak dari hash prompt, bukan LLM.
- `thinking_level` (LOW|MEDIUM|HIGH|XHIGH) wajib di `llm` YAML, dikirim `GeminiClient`, dicatat di meta.json.
- `cli.py`: `aggregate`/`analyze` diteruskan ke `cfbo.analysis`; kunci API dicek sebelum ada berkas hasil.
- Fixture tes milik Orang 1 (`synth_runs.py`, `test_analyze.py`) ditambah `thinking_level`. Tes cache lama disesuaikan dengan kunci v3.3.

**Perlu persetujuan berdua**
- Kontrak §7 berubah: kunci baru `thinking_level` di skema YAML `llm` dan di meta.json. Brief belum saya ubah.

**Verifikasi**: `ruff check .` bersih; `pytest -q` → 710 passed. `cfbo sanity` (scripted, analytical_v2, 5 metode × 15 evaluasi) lalu `cfbo analyze` exit 0.

**Belum selesai**
- `scripts/llm_smoke.py` dengan kunci asli, lalu kunci versi `google-genai` (terpasang saat tes: 3.12.0).
- Belum diuji dengan Timeloop. `aggregate --strict` masih menolak run Timeloop sampai tugas 1 Orang 1 selesai.

**Risiko**
- Resume setelah iterasi yang sempat `api_error` memanggil API lagi untuk attempt itu; jawabannya bisa berbeda dari jawaban attempt berikutnya yang sudah di-cache. Baris evals.csv yang sudah tertulis tidak terpengaruh.

## 2026-12-25 — Brief v3.3 · Orang 1 · tindak lanjut M4/M9 dan review M6/M7 — MERGED (PR #17)

**Dibuat** (branch `fix/M4-M9-brief-v3.3`, dari `main` setelah PR #16)
- `analysis/aggregate.py`: `meta.backend=timeloop` diterima dengan baris `timeloop@<tag>`; semua baris diperiksa (bukan hanya baris pertama); tag campuran dalam run atau eksperimen ditolak `--strict`.
- `evaluators/timeloop.py`: galat worker melempar `TimeloopRunError` (run `aborted`); `CFBO_TIMELOOP_IMAGE_TAG` wajib.
- `analysis/metrics.py`, `stats.py`, `plots.py`: kolom `vmr_llm`; uji utama RQ1 = `repair_rate` dan `vmr_llm`; `vmr` pindah ke keluarga `RQ1-sekunder`; gambar `vmr_llm.pdf`; kurva konvergensi mulai saat semua run punya titik valid.
- `docs/timeloop_mapping.md`: asumsi presisi/bandwidth untuk naskah, aturan run paralel, keterbatasan diperbarui.
- `.gitignore`: `results/<exp_id>/summary.csv` dan `stats.csv` sebelumnya terabaikan; ditambah keluaran lokal Timeloop.
- Tes lama yang diubah karena perilaku berubah sesuai brief v3.3: galat worker (dulu `TIMELOOP_MAPPING_REJECTED`), gaya garis putus-putus kurva, daftar PDF.

**Belum selesai**
- Docker/Timeloop sungguhan tidak dijalankan (hanya fixture hasil smoke asli).
- ID image Timeloop: tag = latest-amd64-4cf9fa1b52a9 · ID = sha256:4cf9fa1b52a90eee67c6585872fc47e90e83c2ca8e067244e4d1f4ca84e8dce8 (timeloopaccelergy/timeloop-accelergy-pytorch).

**Perlu keputusan berdua**
1. "Semua run sudah valid" dibaca per workload atas semua metode dalam satu gambar. Bila satu run tak pernah valid, gambar workload itu tanpa median (alasannya tertulis di gambar).
2. `llm_only` bertahap LLM di semua 60 evaluasi, jadi `vmr_llm`-nya tidak sebanding dengan cf/nofb (20).
3. Entri v3.3 sebelumnya masih berjudul "DRAF, menunggu persetujuan" walau PR #16 sudah di-merge.

**Review M6** (dibaca + satu uji): tidak ada temuan yang menghalangi. Catatan kecil: tile sangat besar dari LLM membuat fitur encoder > 1 dan severity sangat besar (uji ekstrem `tm2=10^30`: GP tetap jalan, prediksi log10 EDP ≈ 30,7); penaltinya sesuai rumus brief.

**Review M7** (file milik Orang 2, tidak diubah)
1. Terbukti: cache membuat 4 percobaan hanya 2 panggilan model (kunci belum memuat iter+attempt, brief §6).
2. `GeminiClient` belum mengirim thinking level `MEDIUM`, dan meta.json belum mencatatnya.
3. Untuk M8: optimizer gabungan harus meneruskan `convergence_warnings`, kalau tidak meta mencatat 0.

**Temuan di runner (M5, Orang 2)**
- Terbukti: `--resume` menerima tag image lain (`abc` lalu `def`) dan run selesai; baru ditolak `aggregate --strict`. Usul: saat resume, bandingkan kolom `backend` baris lama dengan `evaluator.name`.

## 2026-12-25 — Orang 2 · Smoke test Gemini lulus — SELESAI
`gemini-4-hydrogen`, thinking MEDIUM: parse ok, prompt 1105 token, completion 3310 token, latensi 16,5 dtk. Percobaan sebelumnya kena 503 (server penuh). `google-genai` dikunci ke 3.12.0.

## 2026-12-27 - timeout Gemini 60 -> 300 detik

- Sanity: 504 di llm_only iter 15; respons berhasil 15-60 detik. Run yang selesai sebelum perubahan ini tidak memanggil LLM.

## 2026-12-25 — Brief v3.4 · Orang 1 · kurva konvergensi dan `vmr_llm` — MENUNGGU REVIEW ORANG 2

**Keputusan**
1. Kurva: hanya metode yang punya run tanpa titik valid sampai akhir yang tidak digambar mediannya, dan metode itu disebut di gambar. Ini menggantikan penghapusan median semua metode pada workload tersebut.
2. `vmr_llm`: setuju dipakai apa adanya; caption wajib menulis "`llm_only` = 60 evaluasi".

**Diubah:** `analysis/plots.py`, `tests/test_plots.py`, brief §7 dan §10, `CLAUDE.md`, `BRIEF_VERSION` = 3.4. Gambar `vmr_llm.pdf` juga memuat jumlah evaluasi `llm_only` dari data.

**Tafsiran yang perlu dicek reviewer:** metode yang tersisa tetap mulai serentak saat semua run mereka valid.

## 2026-12-27 — Brief v3.5: model `gemini-3.5-flash-lite` — MENUNGGU PERSETUJUAN ORANG 2 (lewat review PR)

- Alasan: kuota gratis `gemini-4-hydrogen` 20 permintaan/hari; Flash-Lite 500 RPD (dibaca dari AI Studio).
- Thinking tetap `MEDIUM` (default model ini `MINIMAL`); `temperature` diabaikan.
- Sanity diulang dari nol. Run lama (Hydrogen) disimpan di `results/sanity-hydrogen/`, tidak di-resume.
- PR #19 hanya meng-commit berkas `brief-v3.4.patch` tanpa menerapkannya. Perubahan v3.4 diterapkan di commit ini dan berkas patch dihapus.

## 2026-12-28 — Brief v3.6: prompt tanpa rumus kendala — MENUNGGU PERSETUJUAN (lewat review PR)

- Alasan: `pilot-1` (20 run, 1.200 evaluasi) hanya menghasilkan 5 usulan LLM invalid dari 400.
- Diubah: `llm/prompts.py`, `DesignSpace.describe()`, snapshot dan tes prompt, brief, `pilot.yaml` (`pilot-2`), `probe.yaml` baru.
- Belum: uji kecil dan `pilot-2` dengan Gemini + Timeloop asli.
- Catatan: `aggregate --strict` versi 3.6 menolak meta v3.5; untuk mengolah ulang `pilot-1`, checkout tag `pilot-1`.
