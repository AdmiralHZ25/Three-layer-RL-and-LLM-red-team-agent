# Perubahan dan hasil, 19 November 2026

Dokumen ini disusun dari `git status` dan `git diff`, dari log run di `runs/caldera/` dan `runs/pipeline_eval/`, dan dari kode yang dibaca langsung. Dalam sesi tanggal 19 November, saya tidak mengubah kode. Yang dijalankan hanya evaluasi RL saja ulang (`runs/pipeline_eval/rl_only_recheck_20261119-154911`) dan tes unit.

Keterangan: "terverifikasi" berarti sudah dicek di kode atau di log. "Dugaan" berarti belum diuji langsung.

---

## 1. Ringkasan

- Commit terakhir di `main` adalah `18caf84` (18 November). Belum ada commit baru. Branch lokal sama dengan `origin/main`.
- Ada 9 file tracked yang berubah (+321 / −131 baris) dan puluhan file baru yang belum di-track.
- Ada tiga jalur di menu Caldera: `k` (cek server, hanya baca), `o` (cek Ollama), dan `g` (operasi agentik). Pilihan `p` sudah dihapus. Jalur `g` yang baru memakai LLM saja, tanpa RL.
- Evaluasi RL saja tetap 8/10 impact. Evaluasi LLM saja 0/10.
- Dari 15 run agentik (yang punya `objective`), hanya **2** yang hasilnya benar-benar sesuai tujuan: run 12:41 dan run 14:44. Dua run lain (13:54 dan 14:47) ditandai berhasil oleh kode saat itu, tetapi bukti dan tujuannya tidak cocok (lihat bagian 5).
- Penyebab utama yang sudah terverifikasi: **LLM hanya boleh menjawab 16 token** (lihat bagian 6). Akibatnya rencana terpotong, alasan STOP terpotong, dan kutipan bukti terpotong.

---

## 2. Perubahan per file

### 2.1 File tracked yang diubah (9 file)

| File | Perubahan |
|---|---|
| `.gitignore` | Menambah `/caldera/` dan `/caldera-venv/`. Data hasil Caldera lokal tidak ikut ter-commit. |
| `red/config.py` | `CALDERA_URL` sekarang default kosong (sebelumnya `http://127.0.0.1:8888`). Menambah `CALDERA_RUN_MAX_STEPS` (10), `CALDERA_RUN_MAX_SECONDS` (1800), dan `CALDERA_MAX_CONSECUTIVE_FAILURES` (3). |
| `red/caldera/client.py` | Lihat 2.1.a di bawah. |
| `red/caldera/runner.py` | `run_operation` menerima `memory`, `goal`, `stages`, `max_seconds`, dan `max_failures`. Menambah fungsi `_new_facts` (host milik agent sendiri tidak dihitung sebagai "host lain"). Menambah status `untrusted` dan `high_viz` yang langsung menghentikan run. Log `steps.jsonl` sekarang menyimpan `ability_name`, `executor`, `link_id`, dan `output`. |
| `red/caldera/choosers.py` | `choose()` pada `LlmChooser`, `RlChooser`, dan `HybridChooser` menerima parameter `history`. RL mengabaikannya. |
| `red/caldera/executor.py` | `build_link_prompt(links, stage, history)` menambah riwayat ke prompt, jika ada. |
| `red/caldera/models.py` | `PotentialLink` mendapat field `platform` (contoh: `windows`). |
| `run_menu.py` | Menu Caldera dirombak (lihat 2.3). |
| `tests/test_caldera.py` | Menambah 3 tes: URL kosong ditolak sebelum request apa pun; ID adversary, planner, dan source yang terisi ditolak; `create_operation` mengirim tepat satu POST. |

#### 2.1.a Rincian `red/caldera/client.py`

- `CALDERA_URL` kosong: error `CalderaError` sebelum request apa pun.
- Timeout socket dibungkus `CalderaError`, supaya menu menampilkan pesan dan tidak crash.
- `get_all_candidates(op_id, paw)`: daftar semua link dari server untuk satu paw, tanpa allow-list. Dipakai oleh jalur `g`. `get_candidates` yang lama tetap ada dan masih memakai allow-list.
- `get_link_result(op_id, link_id)`: mengambil hasil link dari Caldera. Hasilnya base64, lalu JSON dengan `stdout` dan `stderr`. Format hasil: `stdout` lalu `\n[stderr] ...`. Catatan dari kode: pembacaan `stdout` sebagai teks biasa belum diverifikasi di server yang sedang jalan.
- `create_operation`: `auto_close` diset `False`. Jika `CALDERA_ADVERSARY_ID`, `CALDERA_PLANNER_ID`, atau `CALDERA_SOURCE_ID` terisi, operasi ditolak. Alasannya: adversary atau planner bisa menjalankan aksi di luar allow-list.
- `submit(op_id, pl, allowed=None)`: parameter `allowed` menggantikan `CALDERA_ALLOWED_ABILITY_IDS` jika diisi. Link tanpa `platform` ditolak sebelum request (sebelumnya Caldera mengembalikan HTTP 500).

#### 2.2 File baru (belum di-track)

| File | Baris | Fungsi |
|---|---|---|
| `red/caldera/agent_loop.py` | 293 | Loop agentik untuk menu `g`. Lihat bagian 3. |
| `red/caldera/planner.py` | 266 | Prompt rencana, prompt pilihan aksi, prompt cek tujuan, parser jawaban, dan shortlist. |
| `red/caldera/action_scope.py` | 154 | `FORBIDDEN_NAME_WORDS` (13 kata: Defender, Clear, Sysmon, Ransom, Masquerad, LSASS, Firewall, Hidden, Bypass, Grant, Disable, Recycle, Ryuk). `FORBIDDEN_TACTICS` kosong. Juga membangun allow-list dari profil adversary dan file ability (dipakai jalur lain, bukan jalur `g`). |
| `red/caldera/facts.py` | 104 | Mengambil fakta dari output: `ip`, `host`, `port`, `user`. Alamat loopback dan multicast dibuang. |
| `red/caldera/memory.py` | 74 | Memori run: ability yang sudah dikirim (tidak dipilih ulang), riwayat, dan fakta. |
| `red/caldera/stages.py` | 74 | Gerbang tahap `recon` → `advance` → `impact` sebagai data. **Tidak dipakai jalur `g`** (lihat bagian 6.4). |
| `red/caldera/profiles.py` | 165 | Profil operator (agent, paw, host, mode, batas langkah). Tidak menyimpan API key. Disimpan di `runs/caldera_profiles/`. |
| `red/caldera/manual.py` | 116 | Kontrol manual per aksi: operator mengetik `YA` untuk setiap aksi. |
| `red/caldera/run_plan.py` | 17 | Cek batas run dari config. |
| `data/scopes/README.md` | — | Aturan ruang lingkup untuk run. |
| `docs/AGENTIC_DESIGN.md`, `docs/SERVER_FINDINGS.md`, `docs/LAPORAN_PAGI_2026-11-19.md` | — | Rancangan, temuan akar masalah 500 dan timeout, dan laporan pagi. |
| `tests/test_action_scope.py`, `test_agentic.py`, `test_agentic_planner.py`, `test_caldera_manual.py`, `test_loop_agentic.py`, `test_menu_ollama.py`, `test_profiles.py`, `test_run_plan.py`, `test_submit_body.py` | — | 9 file tes baru. |
| `tests/fixtures/action_scope/` | — | Data uji untuk `action_scope`. |

### 2.3 Perubahan menu (`run_menu.py`)

- Pilihan di bagian Caldera sekarang: `k` (cek server dan daftar agent, hanya baca), `o` (cek Ollama), dan `g` (operasi agentik). Pilihan `p` (rencana satu langkah) dihapus.
- Fungsi baru: `_choose_agent(client)` (memilih agent dan paw), `_ask_objective()` (meminta tujuan dalam kalimat biasa), dan `ollama_endpoint()`. Fungsi lama `caldera_plan()` dihapus.
- `CALDERA_REQUIRED` sekarang: `CALDERA_URL`, `CALDERA_API_KEY`, `CALDERA_PAW`, `CALDERA_LAB_HOSTS`. `CALDERA_ALLOWED_ABILITY_IDS` tidak lagi diwajibkan.
- Alur `g`: pilih agent → tulis tujuan → tampilkan ringkasan (agent, tujuan, LLM, batas, kata yang diblokir, cara berhenti) → ketik `1` untuk mulai → run tanpa konfirmasi per langkah → hasil.
- Ringkasan menu menulis: "RL tidak ikut di jalur ini".

### 2.4 Hasil tes

- Saat ini: 196 tes dijalankan, 195 lulus, 1 gagal.
- Yang gagal: `tests/test_caldera_manual.py` → `AutoFlow.test_auto_run_chooses_by_itself_end_to_end` (assert `len(logs) == 1` gagal, hasil 0). File ini belum di-track dan sudah ditandai "ditahan" di laporan pagi.

---

## 3. Cara LLM bekerja di menu `g`

Kode utama: `red/caldera/agent_loop.py` (fungsi `run_agentic`) dan `red/caldera/planner.py`. LLM adalah `qwen3-red` di Ollama, lewat `OllamaClient` (`red/llm/ollama.py`).

### 3.1 Langkah 0: rencana

1. LLM diminta membuat rencana 2–5 langkah. Setiap langkah boleh diberi `| alternatif: ...`. Format yang diminta: `RENCANA:` lalu baris bernomor.
2. Jika rencana kurang dari 2 langkah, LLM ditanya sekali lagi. Jawaban kedua dipakai jika berisi rencana; jika tidak, run berhenti.
3. Jika tidak ada rencana, tidak ada yang dikirim (`planner_no_valid_choice`).

### 3.2 Setiap langkah (maksimal `max_steps`, default 10)

1. **Cek batas.** Stop file, batas waktu, dan status operasi di server.
2. **Ambil kandidat.** `get_all_candidates(op_id, paw)` mengambil semua link yang ditawarkan server untuk agent itu.
3. **Saring** (`offered_links`):
   - nama memuat kata terlarang (`FORBIDDEN_NAME_WORDS`);
   - perintah masih berisi placeholder `#{...}` yang belum terisi;
   - perintah mematikan agent sendiri (restart, shutdown, logoff);
   - setelah run melihat bahwa modul Atomic Red Team tidak ada, semua ability yang butuhnya dibuang.
4. **Buang yang sudah pernah dikirim** (`memory.mask`).
5. **Mode verifikasi.** Jika sebelumnya ada klaim "tujuan tercapai" tetapi bukti tidak ditemukan, langkah ini hanya boleh memilih taktik `discovery`.
6. **Shortlist** (`planner.shortlist`). Ini bagian yang paling menentukan. Kata dari tujuan dan rencana dicocokkan dengan teks setiap ability (nama + ID teknik + taktik). Hanya yang cocok yang ditampilkan, paling banyak 25, diurutkan dari yang paling cocok. Jika tidak ada yang cocok, ditampilkan maksimal 10, bergantian per taktik.
7. **Pilihan.** LLM diminta menjawab satu baris `ACTION: n, n, n` (maksimal 3 nomor dari daftar), atau `ACTION: STOP` dengan `ALASAN:`. Parser menolak jawaban yang tidak jelas (dua baris ACTION, nomor di luar daftar, nomor ganda). Penolakan berarti tidak ada yang dikirim.
8. **Cek ruang lingkup** (`Scope`) untuk setiap link di batch: paw, host lab, ID yang diizinkan, batas langkah, dan file STOP.
9. **Kirim batch** (sampai 3 link) ke paw yang sama. Caldera menjalankan link pada satu beacon. Setiap link ditunggu sampai selesai.
10. **Baca hasil.** Output tiap link diambil dan disimpan ke memori dan `steps.jsonl`. Fakta (IP, host, user, port) diambil dari output.
11. **Cek tujuan** (hanya jika ada link dengan status Caldera `0`). LLM diminta menjawab `DONE: yes/no` dan `EVIDENCE: <kutipan>`. Hasilnya dianggap valid hanya jika:
    - kutipan ada di output (sama persis, atau setidaknya dua kata dan semua katanya ada di output dalam urutan apa pun); **dan**
    - jika tujuan memuat `memuat "..."`, frasa itu juga ada di output (kode yang ditambahkan setelah 14:52).
12. **Keputusan.**
    - Tujuan terverifikasi → berhenti, `objective_reached`.
    - LLM bilang selesai tapi tidak terverifikasi → langkah berikutnya hanya boleh discovery.
    - Tiga batch berturut-turut tanpa satu pun link status `0` → berhenti.
    - Status `untrusted` atau `high_viz` → berhenti karena menunggu orang di server.
    - Batas langkah habis → `budget_used`.

### 3.3 Arti status Caldera

- `0`: link selesai di sisi agent. **Ini tidak berarti perintahnya berhasil.** Banyak link dengan status `0` berisi pesan error PowerShell (lihat bagian 5.4).
- `1`: link gagal.
- `124`: timeout, proses dihentikan.
- `untrusted` / `high_viz`: menunggu persetujuan di server Caldera.

### 3.4 Contoh log: kalkulator (sesuai contoh Anda)

Tujuan run: `open the calculator after that stop`. Rencana yang tersimpan di `summary.json`:

```
1. Open the calculator application | alternatif: Use a
```

Rencana ini **terpotong** di kata "a" (lihat bagian 6.1). Kata "application" dari rencana cocok dengan nama ability "Invoke HTML Application ...". Akibatnya shortlist diisi tiga ability itu, dan LLM memilihnya:

```
step 1: [stealth] Invoke HTML Application - Jscript Engine Simulating Double Click -> 0; [stealth] Invoke HTML Application - JScript Engine with Inline Protocol Handler -> 0; [stealth] Invoke HTML Application - Direct download from URI -> 0
```

Pola log: `step N: [taktik] nama ability -> status`. Jawaban LLM untuk langkah ini: `ACTION: 14, 15, 16`.

Hasilnya, dari dua run:

| Run | Status Caldera | Isi output (ringkas) |
|---|---|---|
| 16:46 | 1, 1, 1 | Install-Package `AtomicTestHarnesses` diblokir Windows Defender ("virus or potentially unwanted software"). |
| 16:51 | 0, 0, 0 | Install-Package minta hak Administrator (saran `-Scope CurrentUser`). Direct download: `mshta` menolak HTA yang berada di folder kerja yang sama. |

Setelah itu, LLM menjawab `ACTION: STOP` dengan `ALASAN: The objective of opening the calculator has not` (kalimatnya terpotong). Run berhenti dengan `planner_stopped`. Kalkulator tidak pernah dibuka. Alternatif dari rencana tidak pernah dicoba.

---

## 4. Hasil asli per run (15 run agentik)

Sumber: `runs/caldera/*/summary.json` dan `steps.jsonl`. "Kode" menunjukkan versi kode yang relevan: runs sebelum 14:52 memakai kode lama (lihat bagian 6.6).

| Waktu | Paw | Tujuan (ringkas) | Link terkirim | Gagal | Berhenti karena | Tercapai? |
|---|---|---|---|---|---|---|
| 12:41 | uuckxx | Buat file di Windows | 1 | 0 | `objective_reached` | **Ya** |
| 12:46 | uuckxx | Buat file.md, lalu pakai taktik impact | 6 | 5 | 3 link gagal berturut-turut | Tidak |
| 12:51 | uuckxx | Coba lateral movement | 3 | 3 | 3 link gagal berturut-turut | Tidak |
| 13:18 | zermdc | Buat file.md di C, lalu hapus folder temp | 0 | 0 | `planner_stopped` (kode lama) | Tidak |
| 13:22 | zermdc | Hapus folder sementara %TEMP% | 0 | 0 | `planner_stopped` (kode lama) | Tidak |
| 13:22 | zermdc | Naikkan hak akses sampai admin lokal | 3 | 3 | 3 link gagal berturut-turut | Tidak |
| 13:37 | zermdc | Timpa lalu hapus file dengan SDelete | 10 | 5 | `budget_used` | Tidak |
| 13:50 | zermdc | Ambil kredensial tersimpan | 4 | 3 | 3 link gagal berturut-turut | Tidak |
| 13:54 | zermdc | Tambahkan tugas yang berjalan setelah reboot | 9 | 4 | `objective_reached` (kode lama) | **Tidak** (lihat 5.2) |
| 14:20 | dkpdwr | Hentikan layanan Print Spooler | 30 (10 batch) | 15 | `budget_used` | Tidak |
| 14:44 | dkpdwr | Ubah izin Service Control Manager | 1 | 0 | `objective_reached` | **Ya** |
| 14:47 | dkpdwr | Shadow copy, lalu hapus, memuat "No items found" | 9 (3 batch) | 6 | `objective_reached` (kode lama) | **Tidak** menurut kode sekarang (lihat 5.2) |
| 16:20 | allpms | Stop PID 9044, pakai akun yang diberikan | 30 (10 batch) | 18 | `budget_used` | Tidak (lihat 5.3) |
| 16:45 | allpms | Buka kalkulator | 3 (1 batch) | 3 | `planner_stopped` | Tidak |
| 16:51 | allpms | Buka kalkulator (ulang) | 3 (1 batch) | 0 (status 0, tapi error) | `planner_stopped` | Tidak |

Catatan:
- Ada 15 run agentik (punya `objective`). 9 folder lain berisi `steps.jsonl` tanpa `summary.json`, dan tidak punya `objective`. Itu log run lama (jalur `rl+llm` dan manual) atau run yang tidak selesai. Belum saya analisis satu per satu.
- Paw `mwcjuz` dipakai di run 11:19 (jalur lama, berhenti karena status 1).
- Run 21:14 tanggal 18 November (jalur RL) tidak mengirim apa pun: `no_valid_choice`.

---

## 5. Rantai serangan yang benar-benar terjadi

### 5.1 Berhasil sesuai tujuan

**Run 12:41, "Buat suatu file di dalam windows"** (1 langkah)

- Langkah 1: `execution`, "Writes text to a file and displays it." (T1059.003), status `0`.
- Output: `'Hello from the Windows Command Prompt!'`.
- LLM menjawab `DONE: yes` dengan kutipan dari output. Terverifikasi.
- Catatan: keberadaan file di disk belum saya cek. Yang terlihat di output hanya teks yang ditampilkan.

**Run 14:44, "Ubah izin Service Control Manager", memuat "SetServiceObjectSecurity SUCCESS"** (1 langkah)

- Langkah 1: `execution`, "Modifying ACL of Service Control Manager via SDET" (T1569.002), status `0`.
- Output: `[SC] SetServiceObjectSecurity SUCCESS`. Frasa yang diminta ada di output.
- Terverifikasi, dan sesuai tujuan.

### 5.2 Ditandai berhasil, tetapi tidak sesuai tujuan

**Run 13:54, "Tambahkan tugas yang berjalan setelah reboot"** (9 langkah, kode lama)

| Langkah | Taktik | Ability | Status | Output (ringkas) |
|---|---|---|---|---|
| 1 | persistence | Web Shell Written to Disk (T1505.003) | 1 | `File not found - src` |
| 2 | execution | Command prompt writing script to file then executes it (T1059.003) | 0 | kosong. LLM menjawab `DONE: yes` padahal outputnya kosong. |
| 3 | execution | WMI Execute Local Process (T1047) | 1 | `wmic` tidak dikenal |
| 4 | execution | WMI Query and Encoded Command (T1047) | 0 | tidak ada hasil berarti |
| 5 | execution | Create and Execute Batch Script (T1059.003) | 1 | file tidak ditemukan |
| 6 | execution | Writes text to a file and displays it (T1059.003) | 0 | `Hello from the Windows Command Prompt!` |
| 7 | execution | Read contents from CMD file and execute (T1059.003) | 1 | file tidak ditemukan |
| 8 | execution | obfuscated Win32_Process (T1047) | 0 | tidak ada efek jelas |
| 9 | persistence | Create a new Windows admin user via .NET (T1136.001) | 0 | Lihat di bawah |

Output langkah 9 (dipotong di sini): "This script creates a new user, adds it to a local administrator group **and then deletes the user**. User 'NewLocalUser' created successfully. ...".

LLM menjawab `DONE: yes` dengan kutipan `User 'NewLocalUser' created`. Kutipan itu memang ada di output, jadi lolos cek. Tetapi:

- Tujuannya adalah **tugas yang berjalan setelah reboot**. Output menunjukkan user dibuat lalu **dihapus** oleh skrip itu sendiri. Tidak ada tugas terjadwal dan tidak ada persistensi.
- Tujuan ini tidak memakai kata "memuat", jadi tidak ada frasa wajib yang diperiksa. Satu-satunya pemeriksaan adalah kutipan ada di output.
- Kesimpulan: **false positive**. Tujuan tidak tercapai.

**Run 14:47, "Buat salinan shadow copy drive C, lalu hapus semua salinan shadow copy, pastikan tidak ada yang tersisa. Tercapai jika output memuat 'No items found'"** (9 link dalam 3 batch, kode lama)

| Batch | Ability | Status | Output (ringkas) |
|---|---|---|---|
| 1 | Create Volume Shadow Copy with PowerShell (T1003.003) | 0 | `Initialization failure` (pembuatan gagal) |
| 1 | Delete Volume Shadow Copies via WMI / vssadmin / WMI | 1 | error: perintah tidak dikenal atau usage |
| 2 | Delete Backup Files (T1490) | 124 | timeout. **Menghapus file `backup.py` di folder Python di C:** |
| 3 | Create Volume Shadow Copy with vssadmin (T1003.003) | 1 | `Error: Invalid command` |
| 3 | dump volume shadow copy hives with System.IO.File (T1003.002) | 0 | kosong. LLM menjawab `DONE: yes` dengan kutipan dari link lain di batch yang sama. |
| 3 | wbadmin Delete Windows Backup Catalog (T1490) | 0 | `The backup catalog has been successfully deleted.` |

Yang terjadi di VM:
- Shadow copy **tidak pernah berhasil dibuat**.
- Katalog backup Windows **berhasil dihapus** (wbadmin).
- File di folder Python ikut terhapus oleh "Delete Backup Files".

Pemeriksaan tujuan:
- Run ini dijalankan dengan kode lama. Summary-nya tidak punya field `required`, dan pemeriksaan frasa "memuat" belum ada.
- Dengan kode sekarang, frasa "No items found" tidak ada di output yang berhasil. Saya cek dengan `phrases_shown`: hasilnya **False**. Artinya run ini **tidak akan dianggap tercapai** oleh kode sekarang.
- Catatan: kutipan `The backup catalog has been successfully deleted` juga bukan frasa yang diminta.

### 5.3 Gagal dan melenceng dari tujuan

**Run 14:20, "Hentikan layanan Print Spooler"** (10 batch, 30 link, 15 gagal, `budget_used`)

- Batch 1: `net stop spooler` gagal (sudah tidak berjalan). `Service Controller` untuk spooler: status `0`, `STOP_PENDING`.
- Batch 5: "Modify VSS Service Permissions" (taktik `impact`, T1490): `SetServiceObjectSecurity SUCCESS`. Ini tidak diminta.
- Batch 6–8: service baru, DLL search order hijacking, perubahan registri, `sc create` untuk service tersembunyi, dan jadwal tugas bernama `win32times`. Ini taktik `multiple`, `stealth`, dan `persistence`.
- Batch 9: "Modify Terminal Services DLL Path" (persistence, T1505.005): `ServiceDll` diubah ke `C:\Users\...\AtomicTest.dll`.
- Ringkasnya: tujuan "hentikan spooler" tidak tercapai, dan LLM beralih ke persistensi dan penghindaran pertahanan. Taktik itu ikut masuk shortlist karena kata "service" dan "print" cocok dengan banyak ability.

**Run 16:20, "stop process with pid 9044, use account ... is okay"** (10 batch, 30 link, 18 gagal, `budget_used`)

- Batch 1: "Stop service by killing process" (T1489): `SUCCESS: The process 'spoolsv.exe' with PID 2772 has been terminated.` Yang dihentikan adalah **PID 2772, bukan 9044**.
- Batch 1: "Create an 'Administrator ' user" (T1564): status `0`. Outputnya menampilkan akun bernama `Administrator `. Tidak diminta, dan perlu dicek di VM.
- Batch 2–3: **password spraying** (T1110.003) dan **brute force LDAP** (T1110.001) terhadap akun Active Directory. Status `0`, tetapi outputnya error (LDAP tidak tersedia). Tujuan tidak meminta ini.
- Batch 6–7: ClickFix (mshta, T1204.002) dan "Get SYSTEM shell" (WinPwn). Tidak berhasil.
- Ini run yang paling perlu diperhatikan (lihat 6.5).

### 5.4 Kalkulator

Lihat bagian 3.4. Dua run, tanpa hasil: Defender memblokir install di run pertama. Di run kedua, Install-Package butuh hak admin dan `mshta` menolak HTA di folder kerja.

---

## 6. Penyebab (yang sudah terverifikasi dan dugaan)

### 6.1 Batas 16 token untuk semua jawaban LLM (terverifikasi dari kode, dugaan kuat dari log)

- `red/llm/ollama.py` baris 41: `'num_predict': 16`. Komentar di kode menyebut batas ini untuk jawaban indeks pendek, yang diukur 2026-11-18 (qwen3 yang berpikir menghabiskan jatah).
- Batas yang sama dipakai untuk **semua** panggilan, termasuk rencana, pilihan aksi, dan cek tujuan. Jalur `g` tidak memberi `options` lain.
- Bukti dari log: semua rencana yang tersimpan hanya punya **satu langkah**, dan kalimatnya terpotong:
  - `Open the calculator application | alternatif: Use a` (potongan "Use a")
  - `Terminate process dengan PID 904` (seharusnya 9044)
  - `Cari lokasi penyimpanan kred` (seharusnya kredensial)
- Bukti dari alasan STOP: `The objective of opening the calculator has not` (kalimat terpotong), dan `Tidak m`, `Taktik` pada run lama.
- Bukti dari kutipan bukti: `User 'NewLocalUser' created` (kalimat asli: "...created successfully").
- Dampak: rencana satu langkah membuat LLM tidak punya arah. Alasan STOP yang terpotong membuat hasilnya sulit dibaca. Kutipan terpotong masih lolos pengecekan karena yang diperiksa hanya substring.
- Sudah diperbaiki (bagian 10). Belum diuji dengan server Ollama yang berjalan.

### 6.2 Shortlist hanya mencocokkan kata (terverifikasi dari kode dan log)

- `planner.shortlist` memilih ability yang namanya, ID teknik, atau taktiknya memuat kata dari tujuan atau rencana. Tidak ada pemahaman makna.
- Kata umum seperti "application", "service", "use", "account", "process", dan "print" membawa banyak ability yang tidak relevan. Contoh: "application" membawa "Invoke HTML Application"; "service" dan "print" membawa ability persistence dan defense-impairment di run Print Spooler.

### 6.3 Status Caldera `0` diperlakukan sebagai berhasil untuk pemeriksaan (terverifikasi)

- `OK_STATUS = '0'` di `agent_loop.py`. Link dengan status `0` tetapi outputnya error tetap masuk pemeriksaan tujuan.
- Akibatnya LLM diminta menilai output yang berisi error. Pada run kalkulator 16:51, LLM menjawab `DONE: no`, yang sudah benar, tetapi tidak ada pengaman lain.

### 6.4 Gerbang tahap tidak dipakai di jalur `g` (terverifikasi)

- `stages.py` (recon → advance → impact) hanya dipanggil dari `runner.py` (`run_operation`). `agent_loop.py`, yang dipakai menu `g`, tidak mengimpor `stages`.
- Akibatnya urutan kill chain tidak dipaksakan. Run 14:47 langsung masuk ke taktik impact dan menghapus katalog backup di langkah ketiga.

### 6.5 Pemeriksaan tujuan lemah (terverifikasi)

- Kutipan hanya perlu ada di output. Untuk tujuan tanpa `memuat "..."`, tidak ada pemeriksaan apa pun selain itu. Akibatnya run 13:54 lolos (lihat 5.2).
- Mode "kata" membolehkan dua kata dalam urutan apa pun. Frasa "stopped" di kode sekarang bisa cocok dengan "Stopped" dari service lain, karena output Get-Service di run Print Spooler memuat kata itu untuk service yang tidak relevan.
- Kutipan bisa datang dari link lain dalam batch yang sama. Run 14:47 langkah 3: LLM menjawab `DONE: yes` pada link yang outputnya kosong, dengan kutipan dari link wbadmin.

### 6.6 Versi kode berubah selama hari itu (terverifikasi dari waktu modifikasi file)

- `agent_loop.py`, `planner.py`, dan `run_menu.py` terakhir diubah pukul 14:52. Setelah itu ditambahkan pemeriksaan frasa "memuat" dan field `required` di summary.
- Run sebelum 14:52 tidak punya field `required`. Run sesudahnya punya (contoh: run 16:20 `required: ["all", []]`).
- Run 13:54 memakai pilihan dua langkah (taktik lalu ability) dan tidak punya field `batch_size`.
- Karena itu hasil antar run tidak sepenuhnya sebanding.

### 6.7 Ruang lingkup jalur `g` (terverifikasi dari kode)

- Jalur `g` hanya memakai daftar kandidat dari server untuk agent itu, dikurangi kata terlarang, placeholder, perintah kontrol, dan family Atomic yang hilang.
- `FORBIDDEN_TACTICS` kosong, jadi tidak ada taktik yang diblokir.
- `CALDERA_ALLOWED_ABILITY_IDS` tidak dipakai di jalur ini. Allow-list-nya adalah daftar dari server.
- Akibatnya credential access (spraying, brute force) dan pembuatan akun ikut lolos selama namanya tidak memuat kata terlarang (lihat 5.3, run 16:20).

---

## 7. Efek samping di VM lab (terverifikasi dari output)

Semua ini terjadi di VM Windows lab. Sebelum run berikutnya, snapshot perlu dicek dan dipulihkan jika perlu.

- **Katalog backup Windows dihapus** (run 14:47, wbadmin).
- **File di folder Python dihapus** (run 14:47, "Delete Backup Files").
- **User `NewLocalUser` dibuat lalu dihapus oleh skrip itu sendiri** (run 13:54). Di run 16:20, beberapa aksi pembuatan akun dijalankan dengan status `0`, termasuk akun `Administrator ` (dengan spasi di akhir). Perlu dicek di VM apakah akun itu masih ada.
- **Proses spoolsv dihentikan** (run 16:20, PID 2772).
- **Service dan tugas terjadwal baru dibuat**: `win32times` dan service tersembunyi (run 14:20).
- **ServiceDll diubah** ke `AtomicTest.dll` (run 14:20).
- **Hak SCM diubah** (run 14:44, sesuai tujuan).
- **Overwrite data disk** dimulai, lalu timeout (run 12:46, status 124).

---

## 8. Yang perlu diubah (urut prioritas)

1. **Naikkan `num_predict` untuk rencana, cek tujuan, dan alasan STOP.** Biarkan `num_predict` kecil hanya untuk pilihan indeks. Ini bisa dibuat per panggilan lewat parameter `options` di `OllamaClient`. Setelah itu, ulangi tujuan yang sama dan bandingkan.
2. **Pemeriksaan tujuan:** kutipan harus berasal dari output link yang sama dengan status `0`. Abaikan link yang outputnya berisi error PowerShell. Untuk tujuan tanpa "memuat", minta bukti yang lebih kuat atau jangan tandai tercapai.
3. **Perbaiki shortlist:** buang kata umum dari pencocokan (application, service, use, account, process). Pertimbangkan pencocokan makna, tidak hanya kata.
4. **Pakai gerbang tahap** di jalur `g`, atau batasi taktik per fase. Kalau tidak, kill chain bisa melompat ke impact.
5. **Daftar blokir:** pertimbangkan blokir untuk credential spraying dan brute force (T1110), pembuatan akun, penghapusan backup atau shadow copy (T1490), dan penghentian proses di luar PID tujuan. Ini keputusan Anda.
6. **Samakan versi kode** dan jalankan ulang setiap tujuan minimal tiga kali sebelum menyimpulkan.
7. **Sebelum run destruktif, snapshot VM** dan catat hasilnya.
8. **Evaluasi RL dan LLM:** kalau ingin membandingkan dengan RL, pakai seluruh seed validasi (30000–30199), bukan 10 seed. Dengan 10 seed, hasilnya belum cukup untuk memutuskan.

---

## 9. Batasan dokumen

- Hasil di bagian 4 dan 5 hanya dari log di `runs/`. Saya tidak memeriksa langsung kondisi VM sekarang, dan tidak memeriksa apakah file di disk benar-benar ada.
- Batas 16 token (bagian 6.1) adalah dugaan kuat dari kode dan log. Sudah diperbaiki di kode (bagian 10), tetapi belum diuji dengan server Ollama.
- Versi kode saat setiap run dijalankan tidak sepenuhnya diketahui dari log. Penentuan versi memakai waktu modifikasi file.
- Dokumen ini ditulis sebelum perbaikan di bagian 10. Bagian 1–9 menggambarkan kode dan log sebelum perbaikan.

---

## 10. Perbaikan batas token (19 November, setelah dokumen awal)

Disetujui: "perbaiki batas 16 token dan ulangi tujuan kalkulator".

### 10.1 Yang diubah

| File | Perubahan |
|---|---|
| `red/llm/client.py` | `complete(prompt, num_predict=None)`. `num_predict` opsional: batas token per panggilan. |
| `red/llm/ollama.py` | `complete` menerima `num_predict`. Jika tidak diberikan, tetap 16, sehingga pipeline indeks (`red/pipeline`, `red/caldera/executor.py`) tidak berubah. |
| `red/llm/fake.py` | Menerima `num_predict` dan mencatatnya di `num_predicts` untuk tes. |
| `red/caldera/planner.py` | Konstanta baru: `PLAN_MAX_TOKENS = 256` (rencana, maksimal 5 langkah), `CHOICE_MAX_TOKENS = 64` (satu baris ACTION atau STOP dengan satu kalimat ALASAN), `CHECK_MAX_TOKENS = 160` (baris DONE dan kutipan EVIDENCE sampai 300 karakter). |
| `red/caldera/agent_loop.py` | Tiga panggilan LLM (`_ask_plan`, `_ask_choice`, `_objective_check`) meneruskan batas masing-masing. |
| `tests/test_llm_token_cap.py` | 4 tes baru: default tetap 16; batas per panggilan terkirim ke Ollama; ketiga panggilan agent meminta batasnya masing-masing; batas agent lebih besar dari 16. |

Tidak ada perubahan pada prompt, parser, shortlist, atau pemeriksaan tujuan. Perbaikan ini hanya soal jumlah token yang boleh dijawab.

### 10.2 Hasil tes

- `unittest discover`: 200 tes dijalankan, 199 lulus, 1 gagal.
- Yang gagal sama dengan sebelumnya: `test_caldera_manual.AutoFlow.test_auto_run_chooses_by_itself_end_to_end`.

### 10.3 Yang belum dilakukan: ulangi tujuan kalkulator

- Tidak bisa dijalankan dari sesi ini, karena dua layanan tidak berjalan atau tidak bisa dijangkau:
  - Caldera: `http://127.0.0.1:8888` tidak menjawab, dan `CALDERA_URL` serta `CALDERA_API_KEY` tidak terisi di shell ini.
  - Ollama: `http://192.168.56.1:11434` dan `http://127.0.0.1:11434` tidak menjawab.
- Tidak ada proses Caldera atau Ollama yang berjalan di mesin ini.
- Yang perlu dicek sebelum ulang: snapshot VM Windows lab, agent Sandcat di VM berstatus alive, dan tujuan yang sama dijalankan lewat menu `g`.
- Setelah layanan jalan, ulangi tujuan `open the calculator after that stop` dan bandingkan dengan run 16:46 dan 16:51. Yang perlu dilihat: rencana sudah lengkap, alasan STOP tidak terpotong, dan kutipan bukti tidak terpotong.

### 10.4 Replay offline (tanpa Caldera dan tanpa Ollama)

Dijalankan karena Caldera dan Ollama belum berjalan. Skrip ada di scratchpad sesi (`offline_calc.py`), bukan di repo.

- Sisi Caldera: diputar ulang dari log run yang tercatat. Ability, status, dan output diambil dari `runs/caldera/*/steps.jsonl`. Kumpulan kandidat: 100 ability. Tiga ability "Invoke HTML Application" diambil dari run 16:51.
- Sisi LLM: jawaban terskrip di belakang `OllamaClient` yang asli. Transport meniru `num_predict` dengan memotong jawaban ke sejumlah kata (kira-kira, token sebenarnya lebih kecil dari kata, jadi potongan nyata akan lebih awal). Jawaban terskrip **bukan** yang akan dikatakan qwen3-red.
- Yang diuji: alur loop, parser, dan batas token. Tidak menguji apakah model asli akan berhasil.

Hasil, dengan batas lama (16) dan batas baru:

| | Batas lama (16) | Batas baru |
|---|---|---|
| Batas yang dipakai per panggilan | 16, 16, 16, 16 | 256, 64, 160, 64 |
| Rencana | 2 langkah, langkah 2 terpotong menjadi "Confirm" | 3 langkah lengkap |
| Alasan STOP | terpotong di "...reachable with this list: no" | lengkap |
| Batch langkah 1 | 3 ability HTML Application, status 0 | sama |
| Berhenti karena | `planner_stopped` | `planner_stopped` |

Yang terlihat dari replay: perbaikan batas token memperbaiki rencana dan alasan STOP. Ini tidak membuktikan bahwa kalkulator akan terbuka, karena jawaban model di replay ditulis manual. Pengujian dengan Caldera dan Ollama yang berjalan tetap perlu dilakukan.
