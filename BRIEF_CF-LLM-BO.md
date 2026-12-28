# BRIEF CF-LLM-BO v3.6 — satu-satunya acuan (PRD + skema + alur kerja + tugas)

## 0. Cara pakai
Simpan file ini di root repo baru (kalau pakai Claude Code, salin juga sebagai `CLAUDE.md`). Tiap sesi, tempel/rujuk file ini lalu tulis satu kalimat:

> "Baca BRIEF_CF-LLM-BO.md. Saya **Orang 1** (atau **Orang 2**). Kerjakan milestone **M<n>**."

Kamu (AI) wajib: (1) menyebut versi brief, peran, dan milestone; (2) hanya mengerjakan tugas dan file milik peran itu (§8); (3) menulis tes dulu, lalu implementasi; (4) menjalankan `ruff check .` dan `pytest -q` dan menampilkan outputnya sebelum menyatakan selesai; (5) mengakhiri dengan laporan (yang diubah · perintah+output · belum selesai · risiko) dan menambah catatan ke `PROGRESS.md` (buat bila belum ada, jangan menimpa isi lama).
Brief ini menang atas ingatan, kebiasaan, atau saranmu. Jika menurutmu ada yang salah: jelaskan, berhenti, tunggu persetujuan dua orang. Brief hanya berubah lewat kesepakatan berdua (naikkan versi di §10).

## 1. Tujuan penelitian
Ruang desain tiling dan hierarki memori akselerator *systolic array* penuh pemetaan tidak valid. Metode **CF-LLM-BO** (Constraint-Feedback LLM-Assisted Bayesian Optimization) memberi LLM **diagnosis pelanggaran terstruktur** (level memori, tensor terdampak, besar kelebihan) untuk memperbaiki kandidat pada 20 evaluasi pertama, lalu GP-BO terkendala mengeksploitasi 40 evaluasi sisanya. Anggaran: **60 evaluasi/run**, objektif **min EDP = E×L** dengan batas area.
- RQ1: apakah diagnosis terstruktur menaikkan *repair rate* dan *valid mapping ratio* (VMR) dibanding LLM tanpa diagnosis, saat kendala tidak diberikan di prompt?
- RQ2: apakah CF-LLM-BO menemukan EDP valid lebih rendah daripada pembanding pada 60 evaluasi?
Hipotesis boleh gagal; hasil dilaporkan apa adanya. Dilarang menyetel metode setelah melihat hasil full benchmark. Di luar lingkup: RTL, gem5, multi-objektif, handoff adaptif, transfer lintas workload.

## 2. Keputusan tetap (sudah disetujui tim)
M ResNet = 784 · model `analytical_v2` bila Timeloop gagal di gerbang Hari 3 · rumus area baru · 5 metode · 10 seed · model LLM `gemini-3.5-flash-lite` · backend pilot dan full `timeloop` · hasil per-run (bukan satu master CSV).

## 3. Workload dan ruang desain
| id | M | N | K |
|---|---|---|---|
| resnet50_conv3x | 784 | 128 | 1152 | (ResNet-50 conv3_x, 3×3×128→128, sebagai GEMM/im2col; keterbatasan: tanpa reuse sliding window) |
| bert_ffn | 512 | 3072 | 768 | (FFN BERT-Base, seq 512) |

Config x = (tm1,tn1,tk1, tm2,tn2,tk2, loop_order, px,py, b_l1, b_l2) — **11 parameter**.
- t*1 = ukuran tile L1; t*2 = **jumlah** tile L1 per tile L2. TM=tm1·tm2, TN=tn1·tn2, TK=tk1·tk2; TM|M, TN|N, TK|K.
- loop_order ∈ {MNK, MKN, NMK, NKM, KMN, KNM} (luar→dalam), berlaku di level L2 dan DRAM.
- (px,py) ∈ {(8,8),(16,8),(16,16),(32,16),(32,32),(64,32)}; b_l1 (B/PE) ∈ {64,128,256,512,1024,2048}; b_l2 (KB) ∈ {32,64,128,256,512,1024}.

## 4. Kendala dan diagnosis
Presisi: input 1 B, weight 1 B, output 4 B.
| Kode | Valid jika |
|---|---|
| FACTOR_DIVISIBILITY_ERROR | TM\|M, TN\|N, TK\|K |
| PE_ARRAY_EXCEEDED | px·py ≤ 1024 |
| L1_RF_OVERFLOW | tm1·tk1 + tk1·tn1 + 4·tm1·tn1 ≤ b_l1 |
| L2_SRAM_OVERFLOW | (TM·TK + TK·TN + 4·TM·TN)/1024 ≤ b_l2 |
| AREA_BUDGET_EXCEEDED | A ≤ 5,0 mm², A = 1,15·[P·0,0008 + P·(b_l1/1024)·0,004 + b_l2·0,002], P=px·py |
**ConstraintChecker (Python) satu-satunya penentu validitas**, sama untuk semua backend; Timeloop hanya menghitung PPA kandidat valid (semua backend memakai alur `evaluators/base.py::CheckedEvaluator`: checker dulu, backend hanya untuk yang lolos). Jika Timeloop menolak yang lolos checker → TIMELOOP_MAPPING_REJECTED (simpan pesan mentah); bila >1% evaluasi, perbaiki model kendala.
Diagnostic per pelanggaran: `code, level (L1_RF|L2_SRAM|PE_ARRAY|AREA|FACTORS|TIMELOOP), tensor ("A"|"B"|"C"|null; penyumbang terbesar), required, capacity, unit, excess_ratio = required/capacity−1, breakdown {A,B,C}|null, raw_message|null`. `violation_severity = Σ excess_ratio`.
Angka FACTOR_DIVISIBILITY_ERROR: satu Diagnostic per dimensi d∈{M,N,K} yang tile L2-nya T tidak membagi D; `required = ceil(D/T)·T` (ukuran terlapis), `capacity = D`, `unit = "elements"`, `tensor = null`, `breakdown = null`, `raw_message = "T<d>=<T> does not divide <d>=<D>"` (mis. `TM=15 does not divide M=784`). Skalanya kecil (TM=15, M=784 → excess_ratio ≈ 0,014, penalti GP ≈ y_worst + 0,16 vs ≈ +2,1 untuk overflow memori rasio 20); ini dibiarkan sengaja. Titik FACTORS hanya dapat masuk data latih GP lewat tahap LLM (pool GP selalu faktor-konsisten) dan aturan penaltinya sama untuk `llm_bo_nofb` dan `cf_llm_bo` (yang berbeda hanya prompt tahap 1), sehingga skala ini bukan beda perlakuan antara keduanya.

## 5. Backend
Satu eksperimen = satu backend. 
**Gerbang Timeloop (batas 3 hari, M4):** pakai Timeloop bila (1) Docker `timeloopaccelergy/accelergy-timeloop-infrastructure` menjalankan contoh bawaan; (2) 20 kandidat valid/workload dievaluasi tanpa error; (3) energi, cycle, area terbaca; (4) input sama → output sama; (5) mengubah loop_order mengubah jumlah akses pada ≥1 kasus. Jika gagal → `analytical_v2`, dan naskah menyebutnya model analitik. Dilarang adapter "Timeloop" palsu.

**Putusan v3.3:** gerbang lulus (`docs/timeloop_gate_report.md`); sanity, pilot, dan full memakai `timeloop`. Nama evaluator `timeloop@<tag>`; `meta.backend` = `timeloop`; satu eksperimen hanya boleh memuat satu tag. `CFBO_TIMELOOP_IMAGE_TAG` wajib diisi dan ID image dicatat di `PROGRESS.md`. Galat worker membatalkan run (bukan dicatat sebagai mapping ditolak) sampai pesan penolakan asli Timeloop teramati dan disepakati. Presisi 1/1/4 B dan batas bandwidth dihitung di host: ini asumsi, wajib ditulis di naskah. Gap ke optimum referensi tidak dilaporkan untuk `timeloop`.

**analytical_v2** (semua koefisien di `configs/arch.yaml`, tanpa angka tersembunyi; ini **asumsi model**, cari sumbernya atau nyatakan asumsi):
- n_d = D/(t_d1·t_d2) (tile L2 per dimensi); ux=min(px,tm2), uy=min(py,tn2); c_M=ceil(tm2/ux), c_N=ceil(tn2/uy), c_K=tk2.
- Faktor muat-ulang tensor X dengan dimensi tak relevan r: f_X = count_r jika ada loop di dalam r (menurut loop_order) ber-count>1, selain itu 1. A=(M,K), B=(K,N), C=(M,N).
- DRAM_B = M·K·f_A(n) + K·N·f_B(n) + 4·M·N·(2·f_C(n)−1)
- SRAM_B = n_M·n_N·n_K·[TM·TK·f_A(c) + TK·TN·f_B(c) + 4·TM·TN·(2·f_C(c)−1)]
- MACs = M·N·K · E_pJ = 80·DRAM_B + 8·√(b_l2/256)·SRAM_B + 0,15·√(b_l1/512)·10·MACs + 0,8·MACs
- compute = n_M·n_N·n_K·c_M·c_N·c_K·tm1·tn1·tk1 · latency = max(compute, SRAM_B/128, DRAM_B/16) cycle
- EDP = (E_pJ/1e6)·latency (µJ·cycle)
Pengujian awal (40.000 sampel acak/workload): VMR ≈ 25% (ResNet), ≈ 16% (BERT); batas area aktif ≈ 19%; loop_order mengubah EDP pada >99% kandidat valid. Laporkan bila hasil kamu menyimpang >2 poin persen; jangan menyetel koefisien.

## 6. Lima metode dan protokol
| id | isi |
|---|---|
| random | acak factor-consistent |
| vanilla_gp_bo | 10 init acak + 50 GP-EI |
| llm_only | 60 evaluasi LLM dengan diagnosis |
| llm_bo_nofb | 20 LLM **tanpa diagnosis** + 40 constrained GP-BO |
| cf_llm_bo | 20 LLM dengan diagnosis + 40 constrained GP-BO |
Tanpa duplikat dalam satu run; tiap evaluasi (valid/invalid) memakai 1 anggaran. RNG per iterasi: `default_rng(SeedSequence([seed, method_idx, iter]))` (resume deterministik); `method_idx` = urutan tabel di atas (random 0, vanilla_gp_bo 1, llm_only 2, llm_bo_nofb 3, cf_llm_bo 4). Karena `Optimizer.propose(state, it)` tidak menerima RNG, tiap optimizer menurunkannya sendiri dari (seed, method_idx, it).

**Protokol LLM:** Gemini (paket `google-genai`, kunci dari env `GEMINI_API_KEY`, jangan tercetak), model `gemini-3.5-flash-lite` (tier gratis: 15 RPM, 250K TPM, 500 RPD; cek halaman deprecation sebelum pilot; kunci model setelah pilot). Model ini mengabaikan `temperature`; nilai 0,7 tetap dikirim dan dicatat, tetapi tidak boleh diklaim berpengaruh di naskah. Thinking level: `MEDIUM`, dicatat di meta.json. Prompt memuat: dimensi workload, domain (`DesignSpace.describe()`), tujuan EDP, top-5 valid, 5 invalid terakhir, daftar config yang sudah dicoba, skema JSON jawaban (11 kunci config, tanpa teks lain). Prompt **tidak** memuat rumus §4 maupun daftar pembagi, untuk semua metode LLM; hanya disebut bahwa kendala ada dan tidak dirinci. Varian tanpa diagnosis: invalid hanya ditandai "invalid" (tanpa kode error atau angka required/capacity) — **ini satu-satunya beda nofb vs cf**. Mode REPAIR bila evaluasi t−1 invalid (`parent_iter=t−1`), selain itu EXPLORE.
- API/jaringan gagal: retry 3× lalu **hentikan run** (`aborted`, bisa `--resume`). Tanpa fallback diam-diam.
- "Di luar domain" = opsi kategorikal tak terdaftar (`loop_order`, (px,py), `b_l1`, `b_l2`) atau nilai tile bukan bilangan bulat positif (`DesignSpace.options_ok`). Tile dengan t1·t2 yang tidak membagi D **bukan** di luar domain: tetap dievaluasi dan mendapat diagnosis FACTOR_DIVISIBILITY_ERROR dari ConstraintChecker, sehingga informasi faktor hanya mengalir lewat diagnosis (menjaga bahwa diagnosis adalah satu-satunya beda nofb vs cf). `DesignSpace.contains` (ketat: tile juga harus membagi) hanya untuk `sample`, `candidates`, dan pool GP.
- JSON rusak/di luar domain/duplikat: retry 3× dengan pesan kesalahan, lalu sampel acak bertanda `fallback_random`. Run dengan fallback >5% diulang.
- Semua percobaan ke `llm_log.jsonl`; cache respons **per run** di `<folder run>/llm_cache/`, kunci sha256(iter+attempt+prompt+model+temperature), sehingga seed, metode, dan percobaan retry tidak berbagi jawaban. `ScriptedClient` hanya untuk tes dan ditolak di pilot/full.

**GP-BO:** GP Matern ν=2,5 isotropik + WhiteKernel, `normalize_y=True`, 3 restart; pool 2.000 kandidat belum dicoba; EI ξ=0,01 (minimisasi). Target valid log10(EDP); invalid `y_worst + 1,5·(0,1 + log10(1+severity))`, y_worst = log10 EDP valid terburuk. Belum ada titik valid → kandidat acak. Constrained (nofb, cf): akuisisi EI×P(valid) dengan RandomForest(100 pohon, min_samples_leaf=2, class_weight=balanced); satu kelas → P=1. Vanilla: EI saja. Encoder 16 fitur: 6× log2(t)/log2(D) (0 bila D=1), 6 one-hot loop_order, 4 log2 min-max (px,py,b_l1,b_l2). ConvergenceWarning dihitung dan dicatat di meta.json, tidak dibungkam global.

## 7. Eksperimen, metrik, kontrak data
Seeds: 42, 123, 2026, 7, 11, 101, 202, 303, 404, 505. Sanity: 5 metode × resnet × seed 42 × 15 evaluasi (n_llm=3, vanilla init=5). Pilot: 5×2 workload×seed 42,123 (20 run). Full: 5×2×10 = 100 run = 6.000 evaluasi (±2.000 panggilan LLM).
Metrik: VMR; best valid EDP (median, IQR); repair rate = repair valid / repair attempt; iterasi sampai valid pertama; kurva best-so-far log10(EDP) **per workload**; gap ke optimum referensi (hanya analytical_v2, pencarian menyeluruh); Wilcoxon signed-rank berpasangan per (workload, seed) + koreksi Holm; uji utama RQ1 = cf_llm_bo vs llm_bo_nofb pada repair rate dan **VMR tahap LLM** (porsi valid dari semua baris `stage=llm`); VMR 60 evaluasi hanya metrik sekunder. Kurva konvergensi per workload: metode yang punya run tanpa titik valid sampai akhir tidak digambar mediannya dan disebut di gambar; metode lainnya mulai pada iterasi ketika semua run mereka sudah punya titik valid. Caption gambar `vmr_llm` wajib menulis "`llm_only` = 60 evaluasi".

**Kode** (`src/cfbo/`): `contracts.py` · `space.py` (DesignSpace: `sample, candidates(n,rng,exclude), contains, options_ok, encode→(n,16), describe, size`) · `constraints.py` · `evaluators/{base,analytical,timeloop}.py` · `llm/{client,prompts,parse,agent}.py` · `optimizers/{base,random_search,gp_bo,llm_methods}.py` · `store.py` · `runner.py` · `analysis/{aggregate,metrics,stats,plots}.py` · `cli.py` (`cfbo sanity|pilot|full|aggregate|analyze|ref-optimum`, flag `--config --resume`). Modul murni tanpa I/O dan tanpa global state; I/O hanya di store/runner/cli. Python ≥3.11, type hints, ruff bersih, CI pytest+ruff.
**Tipe:** `DesignConfig` (11 field; JSON kanonik kunci tetap tanpa spasi; hash sha256), `Workload`, `ArchSpec`, `Diagnostic` (§4), `EvalResult{valid, diagnostics, violation_severity, energy_uj, latency_cycles, area_mm2, edp, backend, eval_time_s}` (invarian: valid ⇒ diagnostics kosong & edp terisi; ¬valid ⇒ edp null), `Proposal{cfg, stage, candidate_source, is_repair, parent_iter, predicted_log_edp, predicted_p_valid, surrogate_trained, llm_meta}` (`llm_meta`: dict atau null; kunci yang dibaca runner: `llm_model, prompt_tokens, completion_tokens, llm_retries`, menjadi kolom evals.csv bernama sama), `RunState` (riwayat, `tried_hashes`, `top_valid(5)`, `recent_invalid(5)`, `y_worst`). Protocol: `Evaluator.evaluate(cfg)`, `LLMClient.complete(prompt, temperature)`, `Optimizer.propose(state, it)`.
**Hasil:** `results/<exp_id>/<workload>/<method>/seed_<seed>/{evals.csv, llm_log.jsonl, meta.json}`; gabungan `all_evals.csv`, `summary.csv`, `stats.csv`, `figures/*.pdf`. Run id = `<exp_id>/<workload>/<method>/seed_<seed>`.
**evals.csv (urutan tetap):** run_id, method, workload, seed, iter(mulai 1), stage(init|llm|bo|random), candidate_source(random|llm|gp|fallback_random), is_repair, parent_iter, config_json, valid, error_codes(dipisah "|"), energy_uj, latency_cycles, area_mm2, edp, log10_edp, violation_severity, diagnostics_json, surrogate_trained, predicted_log_edp, predicted_p_valid, backend, llm_model, prompt_tokens, completion_tokens, llm_retries, wall_time_s. Nilai kosong = string kosong. Penulisan: bool `True`/`False`; float `repr` (round-trip persis); `error_codes` dan `diagnostics_json` kosong (bukan `[]`) bila valid; `diagnostics_json` = daftar Diagnostic dalam JSON ringkas. Pembaca (`aggregate --strict`) menolak baris yang melanggar ini.
**llm_log.jsonl:** run_id, iter, attempt, mode, prompt, response_raw, parse_status(ok|json_error|out_of_domain|duplicate|api_error), parsed_config, model, temperature, prompt_tokens, completion_tokens, latency_s, timestamp_utc, prompt_sha256. `mode` ∈ {EXPLORE, REPAIR}.
**meta.json:** brief_version, config_hash, git_commit, git_dirty, exp_id, run_id, method, workload, seed, budget, n_llm, backend, backend_version, llm_model, temperature, pool_size, penalty_lambda, ei_xi, library_versions, started_utc, finished_utc, status(running|completed|aborted), abort_reason, fallback_count, convergence_warnings, n_evals_done. `config_hash` = sha256 dari spesifikasi run (exp_id, metode, workload, arsitektur, seed, budget, backend, n_llm, vanilla_n_init, llm, gp) dan dicek oleh `--resume`; commit git tidak ikut hash. Pengaturan yang tak relevan untuk suatu metode bernilai null (mis. random tanpa llm/gp); `llm_only` memakai n_llm = budget.
**Eksperimen YAML** (pydantic, kunci tak dikenal ditolak): `exp_id, backend, methods, workloads, seeds, budget, n_llm, vanilla_n_init, llm{provider,model,temperature}, gp{pool_size,ei_xi,penalty_lambda}`.

## 8. Peran, urutan, dan tugas
**Kepemilikan file.** Orang 1: `space, constraints, evaluators/, analysis/, configs/arch+workloads, scripts/`, tes terkait. Orang 2: `llm/, optimizers/, store, runner, cli, configs/experiments`, tes terkait. `contracts.py` milik bersama (ubah lewat PR berdua). Git: `main` terlindungi, PR + 1 approval + CI hijau; branch `feat/M<n>-<topik>`; commit `M3: ...`; tag `pilot-1`, `full-1` sebelum run resmi.

**Urutan:** M0 → M1 → (O1: M2 → M3 → M4, M9) ∥ (O2: M5 → M6 → M7 → M8) → M10 → M11.

**M0 Bootstrap (berdua, satu orang).** Buat `pyproject.toml` (paket `cfbo`, src-layout, deps: numpy, scipy, scikit-learn, pandas, pyyaml, pydantic>=2, matplotlib, google-genai; dev: pytest, ruff; script `cfbo = cfbo.cli:main`), `.gitignore` (results/*, kecuali summary.csv, stats.csv, reference_optimum.json), kerangka folder §7, CI (`ruff check .` + `pytest -q`), `README.md` singkat, tes smoke. Beri daftar langkah manual GitHub (protect main, collaborator).

**M1 Kontrak (berdua; satu menulis, satu review).** Implementasikan `contracts.py` (§7), `configs/arch.yaml` + dua workload YAML dengan nilai §3–5, `tests/fakes.py` (FakeEvaluator deterministik dari hash config dengan sebagian invalid yang punya Diagnostic nyata; ScriptedClient). Tes: roundtrip JSON, hash stabil, invarian ditolak bila dilanggar, perilaku RunState, arch.yaml termuat.

**M2 Ruang + kendala (O1).** `space.py`: pasangan (t1,t2) = semua yang t1·t2 membagi D; `sample` seragam per dimensi; `candidates` tanpa duplikat dan tanpa `exclude`; `size()` dengan rumus. `constraints.py`: `ConstraintChecker(workload, arch).check(cfg)` + `area_mm2`. Tes: tiap kode punya satu kasus dengan angka dihitung tangan (tulis perhitungan di komentar); kasus batas (required == capacity valid); banyak pelanggaran sekaligus; `sample` tak pernah FACTOR_DIVISIBILITY_ERROR; encode ∈ [0,1] dan KMN ≠ KNM; `size()` = enumerasi pada workload kecil buatan.

**M3 analytical_v2 + optimum referensi (O1).** Evaluator sesuai §5 (invalid → tanpa PPA). Tes: MACs=M·N·K; contoh kecil f_X untuk keenam loop_order dihitung tangan; loop_order mengubah EDP; area bisa >A_max di dalam domain; menambah PE tak otomatis menurunkan latensi memori; hasil deterministik. `scripts/profile_space.py`: 40.000 sampel/workload → VMR, frekuensi tiap kode, porsi bound compute/SRAM/DRAM, rentang log10(EDP); bandingkan dengan §5. `cfbo ref-optimum`: pencarian menyeluruh (±1–2 miliar titik) tervektorisasi per chunk; verifikasi optimum lewat evaluator utama dan kecocokan formula vektor vs evaluator pada 1.000 config acak (galat relatif <1e-9); simpan `results/reference_optimum.json` (bila >2 jam/workload: pangkas eksak atau beri label "best-known").

**M4 Gerbang Timeloop (O1, maks. 3 hari).** Ikuti gerbang §5: jalankan contoh resmi dulu; template arsitektur/problem GEMM/mapping (gunakan `timeloop-model`, bukan mapper); tabel pemetaan 11 parameter → constraint di `docs/timeloop_mapping.md`; `evaluators/timeloop.py` (name `timeloop@<tag>`). Laporkan lima kriteria satu per satu dan putusan "backend = timeloop" atau "backend = analytical_v2".

**M5 Store + runner + random + CLI (O2; pakai FakeEvaluator sampai M3 merged).** `store.py` (tulis evals.csv bertahap dengan flush+fsync, llm_log, meta; validator skema), `optimizers/base.py` + `random_search.py`, `runner.run_one(...)` (budget persis, RNG per iterasi, resume dari evals.csv — tolak bila hash konfigurasi di meta berbeda; pengecualian → status `aborted`, jangan ditelan), `cli.py` (pilot/full menolak provider scripted). Tes: jumlah evaluasi = budget; tanpa duplikat; resume di iterasi k menghasilkan CSV identik dengan run tanpa henti; pengecualian → aborted; semua baris lolos validator.

**M6 GP-BO + vanilla (O2).** `GPBOOptimizer(use_feasibility)` sesuai §6. Tes: penalti > y_worst dan tumbuh logaritmik; tanpa titik valid tidak error; satu-kelas aman; tanpa duplikat; deterministik per seed; pada fungsi sintetis dengan FakeEvaluator, GP-BO rata-rata lebih baik dari acak atas 5 seed (uji kewarasan, bukan klaim paper).

**M7 LLM client, prompt, agen (O2).** `client.py` (GeminiClient, ScriptedClient, cache), `prompts.py` (explore/repair × dengan/tanpa diagnosis), `parse.py`, `agent.py` (`LLMProposer`) sesuai §6; `scripts/llm_smoke.py` untuk satu panggilan nyata dan laporkan model yang dipakai. Tes (mock): snapshot empat prompt; diff dengan/tanpa diagnosis hanya pada bagian diagnosis; timeout, 429, JSON rusak, di luar domain, duplikat masing-masing berperilaku benar; tak ada jalur diam-diam ke heuristik; kunci API tak muncul di log.

**M8 Tiga metode LLM (O2).** `llm_methods.py`: `llm_only`, `llm_bo_nofb`, `cf_llm_bo` sebagai komposisi LLMProposer + GPBOOptimizer; **tanpa duplikasi logika** selain flag `use_diagnostics`. Peralihan stage tepat setelah n_llm (sanity 3, benchmark 20). Tes: dengan ScriptedClient sama, nofb dan cf menghasilkan urutan proposal tahap 1 identik dan prompt berbeda hanya di diagnosis; tepat n_llm evaluasi berstage llm; `is_repair`/`parent_iter` benar; repair rate dapat dihitung dari CSV.

**M9 Analisis (O1; mulai dengan CSV sintetis, jangan menunggu run asli).** `aggregate` (`--strict` menolak baris yang melanggar §7), `metrics`, `stats` (Wilcoxon + Holm), `plots` (konvergensi per workload median+IQR, batang VMR, batang repair rate; PDF vektor); keluaran summary.csv, stats.csv, figures/. Iterasi tanpa titik valid ditampilkan kosong beserta jumlah run terdampak. Tes: CSV buatan dengan jawaban diketahui. Tabel hanya untuk angka yang tidak digambar (jurnal menolak duplikasi gambar–tabel).

**M10 Integrasi + sanity + pilot (berdua).** (1) `cfbo sanity` dengan backend hasil gerbang, ScriptedClient lalu Gemini asli; (2) audit independen: 5 baris acak dari evals.csv dihitung ulang lewat skrip terpisah; (3) periksa manual 10 respons repair (tabel: iter, diagnosis, config sebelum, sesudah, hasil); (4) `cfbo pilot` (20 run) dan laporkan VMR, repair rate dengan vs tanpa diagnosis, best EDP per metode, persen fallback, token, estimasi biaya dan waktu full, dan untuk tiap run apakah tahap BO memperbaiki hasil tahap LLM. **Sejak v3.6:** `pilot-1` (v3.5) disimpan dan dilaporkan (usulan LLM invalid 5 dari 400). Sebelum `pilot-2`, jalankan sekali uji kecil `cfbo sanity --config configs/experiments/probe.yaml`. Yang dinilai hanya total usulan LLM invalid di kedua lengan, bukan metode mana yang lebih baik: lanjut ke `pilot-2` bila ≥10 dari 80; bila kurang, berhenti dan bahas berdua. **Gerbang pilot:** CI hijau; 20 run completed, 0 aborted; fallback ≤5% per run dan semua tercatat; semua baris lolos `aggregate --strict`; prompt nofb vs cf berbeda hanya di diagnosis; 10 respons repair diperiksa; biaya masuk akal; model LLM dikunci. EDP cf_llm_bo yang kalah **bukan** alasan menyetel metode atau evaluator; itu temuan.

**M11 Full benchmark (berdua).** Hanya setelah gerbang pilot disetujui berdua. Working tree bersih, tag `full-1`; `cfbo full` (boleh per workload); jangan ubah kode saat berjalan — bila ada bug, perbaiki dan ulang seluruh benchmark; run aborted dilanjutkan `--resume`; lalu `aggregate --strict` dan `analyze`. Target: 100 run completed.

## 9. Aturan kerja (semua sesi)
- Jangan klaim "jalan/lulus" tanpa output perintah. Jangan mengarang angka, hasil, referensi, atau format output Timeloop/Gemini.
- Jangan melemahkan tes agar lulus. Dilarang fallback diam-diam (LLM, backend, parsing); setiap penyimpangan dicatat di log.
- API key hanya dari environment variable; jangan commit key, `results/` besar, `__pycache__`. Dependensi baru wajib disebut alasannya.
- **Berhenti dan tanya** bila: brief ambigu atau bertentangan (kutip kalimatnya); butuh mengubah file milik peran lain atau kontrak §7; Timeloop butuh hak admin atau melewati batas 3 hari; model Gemini tak tersedia atau biaya tidak jelas; hasil profil menyimpang jauh dari §5.
- Catatan jurnal (ITJRD) untuk tahap naskah: judul ≤10 kata tanpa akronim; abstrak ≤200 kata tanpa sitasi; ≥20 referensi (≥80% artikel jurnal, ≥80% 5 tahun terakhir); baca teks lengkap P21–P24 sebelum menulis klaim pembeda; klaim naskah harus sama dengan kode (diagnosis berasal dari ConstraintChecker, bukan "diekstrak dari log Timeloop", kecuali benar-benar diimplementasikan).

## 10. Riwayat versi
| Versi | Tanggal | Perubahan |
|---|---|---|
| 2.0 | 2026-12-13 | Disetujui tim: workload ResNet 784, analytical_v2, diagnosis terstruktur, ablasi tanpa feedback, 10 seed |
| 3.0 | 2026-12-19 | Repo baru; semua acuan digabung dalam satu file; penyimpanan per-run; ConstraintChecker terpisah |
| 3.1 | 2026-12-19 | Penyelarasan dengan M5 (Orang 2, disetujui Orang 1): `config_hash` di meta.json; penamaan `library_versions`, `started_utc`, `finished_utc`; definisi `method_idx`; kunci `llm_meta`; konvensi penulisan CSV; `mode` llm_log. |
| 3.2 | 2026-12-20 | Keputusan M2 #1 dan #2 (disetujui Orang 1 dan Orang 2): definisi "di luar domain" memakai `options_ok` (tile yang tak membagi tetap dievaluasi dan didiagnosis); angka dan skala FACTOR_DIVISIBILITY_ERROR; alur bersama `CheckedEvaluator` (ConstraintChecker dulu untuk semua backend); `options_ok` di daftar API §7 |
| 3.3 | 2026-12-25 | Model `gemini-4-hydrogen` (temperature diabaikan; thinking `MEDIUM`); backend `timeloop` dan aturannya; uji utama RQ1 = repair rate dan VMR tahap LLM; awal kurva konvergensi; cache LLM per run dan per percobaan. |
| 3.4 | 2026-12-25 | Median kurva konvergensi hanya dihilangkan untuk metode yang punya run tanpa titik valid (disebut di gambar); caption `vmr_llm` wajib menulis "`llm_only` = 60 evaluasi". |
| 3.5 | 2026-12-27 | Model LLM `gemini-3.5-flash-lite` menggantikan `gemini-4-hydrogen` (kuota gratis Hydrogen 20 permintaan/hari tidak cukup untuk pilot); thinking tetap `MEDIUM`; sanity diulang. |
| 3.6 | 2026-12-28 | Rumus kendala dan daftar pembagi dihapus dari prompt semua metode LLM (pilot-1: usulan invalid 5/400, efek diagnosis tak terukur); RQ1 disesuaikan; uji kecil `probe-v36` lalu `pilot-2`. |
