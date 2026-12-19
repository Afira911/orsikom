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
