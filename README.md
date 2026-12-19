# CF-LLM-BO

Constraint-Feedback LLM-Assisted Bayesian Optimization untuk ruang desain tiling dan
hierarki memori akselerator *systolic array*. Acuan tunggal proyek ada di
[`BRIEF_CF-LLM-BO.md`](BRIEF_CF-LLM-BO.md) (salinannya `CLAUDE.md`); brief itu menang atas
README ini.

## Instalasi

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Kunci API Gemini hanya dari variabel lingkungan `GEMINI_API_KEY`; jangan pernah di-commit.

## Pengembangan

```bash
ruff check .
pytest -q
```

## Struktur

- `src/cfbo/` — kode paket (lihat brief §7)
- `configs/` — arsitektur, workload, eksperimen (YAML)
- `scripts/` — skrip bantu (profil ruang, smoke LLM)
- `docs/` — dokumentasi (mis. pemetaan Timeloop)
- `tests/` — tes
- `results/` — keluaran run (diabaikan git, kecuali berkas ringkasan)

## Alur kerja

Branch `feat/M<n>-<topik>`, commit `M<n>: ...`, PR + 1 approval + CI hijau ke `main`.
Catatan kemajuan per sesi ada di `PROGRESS.md`.
