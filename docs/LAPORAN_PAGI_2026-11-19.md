# Laporan pagi: agen RED agentik (19 November 2026)

Dibuat saat pemilik tidur. Semua pekerjaan di bawah hanya membaca kode, menulis kode, dan menjalankan tes offline. Tidak ada koneksi ke server Caldera, Ollama, atau VM, dan tidak ada operasi yang dijalankan. Tidak ada yang di-commit.

## Status

| Bagian | Hasil | Sudah diuji di server? |
|---|---|---|
| Aksi dari profil adversary, dengan daftar terlarang (`red/caldera/action_scope.py`, `data/scopes/README.md`) | Selesai, 21 tes OK | Tidak |
| Loop dengan fakta, tujuan, dan gerbang tahap (`facts.py`, `stages.py`, `runner.py`, `memory.py`) | Selesai, 32 tes OK. Perilaku default tetap sama | Tidak |
| Rancangan agentik (`docs/AGENTIC_DESIGN.md`) | Selesai, tanpa perubahan kode | Tidak berlaku |
| Riset akar masalah 500 dan timeout (`docs/SERVER_FINDINGS.md`) | Selesai, baris kode sudah dicek | Belum |
| Klien: `auto_close=false` saat membuat operasi | Diterapkan, 1 tes OK | Belum |
| Klien: platform di body submit, timeout dibungkus `CalderaError` | Diterapkan sebelumnya | Belum |

Hasil tes terakhir: **124 dari 124 OK**, dengan env Caldera dikosongkan. Tes yang gagal sebelumnya (`AutoFlow` di `tests/test_caldera_manual.py`) tidak termasuk, karena file itu masih ditahan.

## Temuan yang perlu diperbaiki sebelum loop dipakai

1. **`red/caldera/executor.py`, `STAGE_TACTICS`** memuat `lateral-movement`, `credential-access`, dan `exfiltration`. Ini bertentangan dengan daftar terlarang. Tabel ini hanya dipakai untuk petunjuk di prompt, tetapi tetap perlu disamakan.
2. **`red/caldera/mapping.py`** memetakan T1485, T1486, T1489, dan T1210 ke kelas RL. Kalau aksi-aksi ini lolos allow-list, RL bisa memilih aksi perusak. Filter terlarang harus berlaku sebelum RL memilih.
3. **`executor.select_link`** memilih indeks 0 jika jawaban LLM tidak valid. Loop baru tidak memakai fungsi ini, tetapi jalur `p` masih memakainya.
4. **7 ID ability** di profil adversary tidak ditemukan di sumber lokal. Belum diketahui apakah ada di server.

## Keputusan yang menunggu Anda

1. **Host agen sendiri** tidak dihitung sebagai "host lain"? Usulan: ya, dikecualikan.
2. **Tahap yang diizinkan:** `recon`, `execution`, `privilege-escalation`. Usulan: ya. Tahap lain ditolak.
3. **Taktik terlarang diperluas** dengan `stealth`, `multiple`, dan `defense-impairment`. Akibatnya profil Defense Evasion tidak punya aksi yang boleh. Usulan: ya.
4. **Profil adversary** dibaca dari file lokal, dengan verifikasi terhadap adversary di server. Usulan: ya.
5. **Batas waktu total per run** selain batas langkah. Usulan: tambahkan, dan cek file STOP di antara langkah.
6. **Contoh output asli dari VM** (`ipconfig`, `netstat`, `whoami /groups`, `net view`, `arp`) tanpa data sensitif, serta bahasa Windows yang dipakai. Diperlukan untuk memastikan aturan ekstraksi fakta.

## Langkah pagi, sebelum run apa pun

1. Restart menu di terminal `pts/4`. Menu lama masih memakai kode lama.
2. Selesaikan operasi lama di GUI Caldera dengan Finish atau Cancel.
3. Pastikan VM Windows menyala, ping ke `192.168.56.20` berhasil, dan agen Sandcat `alive` serta `trusted`.
4. Buat snapshot VM Windows.
5. Jawab enam keputusan di atas.
6. Setelah itu, satu run terkendali dengan batas 1 langkah, boleh dilakukan hanya dengan persetujuan Anda. Lihat hasilnya di GUI dan di `runs/caldera/`.

## Yang tidak boleh dilakukan tanpa persetujuan

- Menjalankan `g` atau operasi apa pun ke VM.
- Mengubah daftar terlarang atau tahap yang diizinkan.
- Commit atau push.
