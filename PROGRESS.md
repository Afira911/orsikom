# PROGRESS

Catatan kemajuan per sesi. Tambahkan di bawah; jangan menimpa isi lama.

## 2026-12-19 — Brief v3.0 · Orang 1 · M0 Bootstrap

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

## 2026-12-19 — Brief v3.0 · Orang 1 (penulis) · M1 Kontrak — MENUNGGU REVIEW ORANG 2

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

## 2026-12-19 — Brief v3.0 · Orang 1 · M2 Ruang + kendala — MENUNGGU REVIEW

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
