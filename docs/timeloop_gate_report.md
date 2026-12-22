# Laporan gerbang Timeloop (M4)

## Kriteria 1: Docker menjalankan contoh bawaan: LULUS
Dikonfirmasi manual (tidak diperiksa oleh kode).

## Kriteria 2: kandidat valid dievaluasi tanpa error: LULUS
40/40 tanpa error (resnet50_conv3x 20/20, bert_ffn 20/20)

## Kriteria 3: energi, siklus, dan area terbaca: LULUS
40/40 hasil dengan energi, siklus, dan area Timeloop terbaca (> 0)

## Kriteria 4: input sama menghasilkan output sama: LULUS
3/3 config identik pada dua evaluasi

## Kriteria 5: mengubah loop_order mengubah jumlah akses: LULUS
3 vektor akses berbeda dari 6 loop_order: MNK=NMK; MKN=KMN; NKM=KNM

**Putusan backend: timeloop**
