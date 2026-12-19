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
