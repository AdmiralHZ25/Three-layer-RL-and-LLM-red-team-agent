# Desain agentik agen RED untuk operasi Caldera

Status: rancangan. Dokumen ini tidak mengubah kode.

Penanda yang dipakai:
- **ADA**: sudah ada di kode. Nama berkas dan fungsi disebut.
- **BARU**: usulan, belum ada di kode.
- **VERIFY**: harus dicek pada server Caldera 5.3 yang berjalan atau pada VM lab. Pemeriksaan untuk dokumen ini hanya membaca sumber Caldera lokal (`caldera/app`). Tidak ada koneksi ke server, Ollama, atau VM.

Basis: commit `18caf84` dan perubahan yang belum di-commit pada `red/caldera/` dan `tests/`.

## 1. Ringkasan

- Agen menjalankan satu operasi Caldera ad-hoc untuk satu paw (satu VM lab). Tiap langkah: ambil kandidat, buang yang tidak boleh, pilih satu, periksa scope, kirim, baca hasil, catat.
- Keamanan dijaga oleh kode: allow-list, daftar larangan, scope, budget, dan file STOP. LLM dan RL tidak menjadi penjaga terakhir.
- Tujuan run dipilih pemilik: fakta host lain ditemukan (usulan default), atau fakta integritas tinggi. Jika tidak tercapai, run berhenti karena budget, kandidat habis, atau tahap habis.
- Tahap berurutan: `recon`, `execution`, `privilege-escalation`. Tidak ada jalur ke tahap lain.
- Teks output tidak pernah menjadi perintah, target, atau ability. Fakta hanya dipakai untuk tujuan dan gerbang tahap.

## 2. Definisi agentik di proyek ini

| Unsur | Arti di proyek ini | Status | Kode |
|---|---|---|---|
| Persepsi | Membaca hasil aksi: status link dan teks output. Teks diringkas untuk memori dan diurai menjadi fakta. | ringkasan ADA, fakta BARU | `client.get_link_result`, `memory.summarize_output`, `facts.extract_facts` |
| Memori | Dua jenis: aksi yang sudah dikirim (`sent`, `steps`) dan fakta yang sudah ditemukan (`facts`). | `sent` dan `steps` ADA, `facts` BARU | `red/caldera/memory.py` |
| Tujuan | Kriteria berhenti. Yang gagal: budget, STOP, kandidat habis, status link. Yang berhasil: `goal_met`. | gagal ADA, `goal_met` BARU | `red/caldera/runner.py`, `goal.py` |
| Perencanaan | Memilih satu indeks dari kandidat yang sudah difilter. Hanya memilih, tidak membuat aksi. | ADA | `red/caldera/choosers.py` |
| Tindakan | Kirim satu link, lalu tunggu status akhirnya. | ADA | `client.submit`, `client.wait` |
| Umpan balik | Status, ringkasan output, dan fakta menentukan: lanjut atau berhenti, tahap berikutnya, tujuan tercapai atau belum. | status ADA, fakta dan tahap BARU | `runner.py`, `stage.py` |

Batas definisi: ini loop tertutup yang terbatas (amati, ingat, pilih, kirim, amati lagi). Agen tidak menulis perintah sendiri, tidak menambah ability, dan tidak memperluas target di luar daftar lab.

## 3. Alur loop

### 3.1 Pra-run, sebelum operasi dibuat (BARU)

- **P1.** Muat profil dengan `profiles.load_profile`. Profil hanya berisi field resmi (ADA).
- **P2.** Ambil indeks ability dengan `client.list_abilities`. Tiap `ability_id` di profil harus ada di indeks, taktiknya termasuk `ALLOWED_TACTICS`, dan tidak kena larangan (bagian 8). Jika ada masalah, berhenti dengan `profile_refused`. Tidak ada operasi yang dibuat.
- **P3.** Ambil identitas agen dengan `candidates.agent_identity` (dari `client.list_agents`). `paw` harus sama dengan `CALDERA_PAW`, agen harus `trusted`, dan host atau IP-nya harus ada di daftar lab. Pemeriksaan `paw` dan host sudah ada di `client.check_paw` (ADA). Pemeriksaan `trusted` belum ada.
- **P4.** Siapkan `run_dir`, `RunMemory`, `Goal`, dan tahap awal `recon`. Budget 1 sampai 20 (`Scope.MAX_STEPS_LIMIT`, ADA).

### 3.2 Satu langkah

Urutan ini sama dengan `red/caldera/runner.py`. Yang BARU ditandai.

1. File STOP ada? Berhenti: `stop_file`. (ADA)
2. Server menandai operasi selesai? Berhenti: `operation_finished`. (ADA)
3. `goal_met`? Berhenti: `goal_met`. (BARU)
4. `client.get_candidates(op_id, paw)`. Hanya ability di `CALDERA_ALLOWED_ABILITY_IDS` yang kembali. Daftar kosong: `no_allowed_candidate`. (ADA)
   Catatan: GET potential-links mengubah daftar potential link operasi di server. Karena itu langkah 1 sampai 3 selalu dicek lebih dulu.
5. Filter platform, larangan, dan tahap (`candidates.filter_candidates`). Setiap yang dibuang dicatat dengan alasan. (BARU)
6. `memory.mask`: buang ability yang sudah dikirim. (ADA)
7. Daftar kosong: jika tahap aktif tidak punya kandidat dan gerbang tahap belum lolos, berhenti dengan `stage_exhausted:<tahap>`. Selain itu `no_allowed_candidate`. (BARU untuk bagian tahap)
8. `chooser.choose(links, stage, tick=langkah, horizon=budget, history=...)`. Parameter `history` hanya dikirim bila memori ada. Indeks `None`: berhenti `no_valid_choice`, tidak ada kiriman. (ADA)
9. `scope.check_link(link)`: ability ada di allow-list scope, target ada di lab, dan bukan larangan. Gagal: berhenti `scope: <alasan>`, tidak ada kiriman. (ADA; cek larangan BARU)
10. `client.submit(op_id, link)`, lalu `client.wait(op_id, link_id)`. Hasilnya status string. (ADA)
11. Jika memori ada: `client.get_link_result`, lalu `memory.record`. Ringkasan output disimpan dan ability ditandai sudah dikirim. (ADA)
12. Jika status `'0'`: `facts.extract_facts` pada teks penuh (dipotong 64 KiB), lalu `memory.add_facts`. Status lain tidak menghasilkan fakta. (BARU)
13. Jika status `'0'`: `stage.gate_passed` untuk tahap aktif. Jika lolos, pindah ke `stage.next_stage`. Jika tahap terakhir lolos, berhenti: `stages_complete`. (BARU)
14. Tulis `steps.jsonl`: langkah, status, aksi, pilihan chooser, ringkasan output, fakta baru, tahap, dan jumlah yang dibuang per alasan. Kunci baru hanya ada bila memori ada (bagian 11.5). (ADA sebagian)
15. Status bukan `'0'`: berhenti `link status <status>`. (ADA)

### 3.3 Setelah loop

- Budget habis tanpa berhenti lebih awal: `budget_used`. (ADA)
- Operasi selalu di-finish, termasuk saat chooser atau scope gagal (`client.operation`, ADA).
- `summary.json` ditulis. (ADA)

## 4. Kandidat

### 4.1 Sumber

- Daftar aksi dipilih pemilik. Bentuk yang sudah ada: field `ability_ids` pada profil lokal di `runs/caldera_profiles/<nama>.json` (ADA). Bentuk usulan: profil adversary di Caldera dibaca hanya-baca (GET adversaries/{id}, field `atomic_ordering`, VERIFY), lalu dipakai untuk memverifikasi atau mengisi `ability_ids`. Di server, GET mengembalikan `atomic_ordering` sebagai daftar objek ability, bukan daftar id (`caldera/app/service/rest_svc.py`, `_explode_display_results`). Yang diambil adalah `ability_id` dari tiap objek. Lihat pertanyaan 1.
- Operasi tetap ad-hoc: `adversary_id`, `planner`, dan `source` kosong. `create_operation` menolak nilai yang diisi (ADA). Alasannya dari sumber Caldera: planner atomic menjalankan `atomic_ordering` dari adversary operasi (`caldera/app/planners/atomic.py`). Daftar potential link juga tidak memuat ability yang sudah ada di adversary operasi (`caldera/app/service/rest_svc.py`, `build_potential_abilities`). Adversary yang dilampirkan akan berjalan di luar allow-list.
- Operasi ad-hoc membuat Caldera mengembalikan semua ability yang bisa dijalankan agen. Karena itu filter F1 wajib ada di sisi klien.

### 4.2 Urutan filter

| Kode | Aturan | Status | Alasan yang dicatat |
|---|---|---|---|
| F1 | `ability_id` ada di `CALDERA_ALLOWED_ABILITY_IDS`. Daftar env kosong berarti tidak ada kandidat, tanpa request. | ADA (`client.get_candidates`) | tidak dicatat |
| F2 | `platform` link (huruf kecil) sama dengan platform agen dari GET /agents. Caldera sudah memfilter lewat `agent.capabilities` di server; ini pemeriksaan kedua. | BARU | `platform` |
| F3 | Tidak kena larangan (bagian 8). | BARU | `denied:<kategori>` |
| F4 | Taktik link termasuk tahap aktif (bagian 7). | BARU | `stage` |
| F5 | `ability_id` belum ada di `memory.sent`. | ADA (`memory.mask`) | `sent` |
| F6 | Saat kirim: ability di allow-list scope, target di lab, bukan larangan. | ADA; cek larangan BARU (`scope.check_link`) | `scope` |

Catatan:
- Memori mengunci `ability_id`, bukan pasangan (paw, `ability_id`). Itu aman untuk satu paw. Jika paw lebih dari satu, kuncinya harus diubah.
- Caldera hanya membuat link untuk agen `trusted` (`planning_svc.generate_and_trim_links`). Pemeriksaan P3 menegaskan hal itu di awal run.

### 4.3 Aturan filter

- Filter hanya membuang. Tidak ada filter yang menambah kandidat.
- Chooser hanya melihat kandidat yang lolos semua filter.
- Alasan pembuangan berupa string tetap, supaya bisa dihitung di `steps.jsonl` dan diuji.

## 5. Fakta

### 5.1 Bentuk data

`Fact` berisi `kind`, `value`, `step`, dan `ability_id`. Kind yang dipakai: `host`, `ip`, `port`, `user`, `privilege`.

### 5.2 Sumber

Teks output penuh dari `client.get_link_result` (stdout, dan stderr pada baris terpisah). Fakta hanya dibuat dari link dengan status `'0'`. Output dari link yang gagal tidak menghasilkan fakta.

### 5.3 Aturan ekstraksi

Setiap aturan diuji dengan contoh positif dan negatif. Contoh memakai alamat dokumentasi (192.0.2.0/24) dan nama fiktif. Pola regex di bawah sudah dicek pada contoh-contoh ini.

**R1, ip.** Setiap token IPv4 dengan oktet 0 sampai 255, dengan batas bukan digit atau titik. Buang: 0.0.0.0/8, 127.0.0.0/8, 169.254.0.0/16, 224.0.0.0/4, dan 255.255.255.255.

```
(?<![\d.])((?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3})(?![\d.])
```
- Positif: `IPv4 Address. . . : 192.0.2.10(Preferred)` menghasilkan ip `192.0.2.10`.
- Negatif: `Version 10.0.19045.1` dan `1.2.3.4.5` tidak menghasilkan fakta.

**R2, host.** Hanya dari baris berlabel atau baris berawalan nama NetBIOS. Label Inggris dan Indonesia.

```
^\s*(?:Host Name|Nama Host)[ .]*:\s*([A-Za-z0-9-]{1,15})\s*$
^\\\\([A-Za-z0-9-]{1,15})(?:\s|$)
```
- Positif: `   Host Name . . . . : WS-01` menghasilkan host `WS-01`. `Nama Host . . . : WS-02` menghasilkan host `WS-02`. Baris `\\WS-03    Komputer` (keluaran net view) menghasilkan host `WS-03`.
- Negatif: `Shared resources at \\WS-02` tidak menghasilkan fakta, karena baris tidak diawali `\\`.

**R3, port.** Hanya baris LISTENING dari `netstat -ano`. Nilai fakta adalah alamat lokal dan port, misalnya `0.0.0.0:445`.

```
^\s*TCP\s+(\S+):(\d{1,5})\s+\S+\s+(?:LISTENING|MENDENGARKAN)\s+\d+\s*$
```
- Positif: `  TCP    0.0.0.0:445    0.0.0.0:0    LISTENING    4` menghasilkan port `0.0.0.0:445`.
- Negatif: baris ESTABLISHED tidak menghasilkan fakta.
- Kata `MENDENGARKAN` adalah dugaan untuk Windows berbahasa Indonesia. VERIFY dengan contoh dari VM.

**R4, user.** Dari baris pertama yang tidak kosong pada keluaran `whoami`. Bentuk `DOMAIN\user` atau `user` saja.

```
^(?:(?P<dom>[A-Za-z0-9_. -]{1,15})\\)?(?P<user>[A-Za-z0-9_.$-]{1,64})$
```
- Positif: `WS-01\alice` menghasilkan user `WS-01\alice`. `NT AUTHORITY\SYSTEM` menghasilkan user `NT AUTHORITY\SYSTEM`.
- Negatif: `ERROR: access denied` tidak menghasilkan fakta.

**R5, privilege.** Dari keluaran `whoami /groups`. SID tingkat integritas dibaca langsung, tanpa menyimpulkan dari ketiadaan:
- `S-1-16-4096` menghasilkan `low`.
- `S-1-16-8192` menghasilkan `medium`.
- `S-1-16-12288` menghasilkan `high`.
- Bila lebih dari satu, nilai tertinggi yang dipakai. Tanpa SID tersebut, tidak ada fakta.

Regex: `S-1-16-(4096|8192|12288)\b`.

### 5.4 Aturan umum

- Teks dipotong 64 KiB sebelum diurai. Sisanya diabaikan dan dicatat sebagai terpotong.
- Maksimal 50 fakta per langkah. Lebihnya dibuang dan dicatat.
- Duplikat dalam satu langkah dibuang. Kunci duplikat: `kind`, lalu nilai (host dan user dalam huruf kecil; ip dan port apa adanya).
- Batas nilai: host maksimal 15 karakter, user 64, port 1 sampai 65535.
- Tidak menebak. Baris yang tidak cocok tidak menghasilkan fakta. Output yang tidak dikenali menghasilkan nol fakta.
- Fakta tidak pernah menjadi perintah, target, atau ability. Fakta dipakai hanya untuk `goal_met`, gerbang tahap, dan riwayat prompt sebagai data berlabel.
- Teks output bisa mengandung instruksi palsu. Ekstraksi tidak menjalankan atau menafsirkan teks sebagai perintah.

### 5.5 Host lain

Fakta host atau ip disebut "lain" bila bukan milik agen. Milik agen: `host` dan `host_ip_addrs` dari GET /agents untuk paw ini (`candidates.agent_identity`). Selain itu, ip harus berada di subnet lab yang ditetapkan di konfigurasi (nilainya tidak ditulis di dokumen ini).

Host lain yang ditemukan hanya dicatat sebagai fakta. Ia tidak menjadi target. Target tetap dari `CALDERA_LAB_HOSTS` lewat scope.

### 5.6 Fakta dari Caldera

`client.get_state` membaca report Caldera (`facts`). Itu tidak dipakai di sini, karena fakta Caldera bergantung pada parser yang didefinisikan per ability (VERIFY). Ekstraksi di sisi klien lebih mudah diuji dengan contoh tetap.

## 6. Tujuan dan kriteria berhenti

### 6.1 Tujuan (Goal)

| `kind` | Tercapai bila | Catatan |
|---|---|---|
| `other_host` (usulan default) | ada fakta host atau ip milik lab yang bukan agen | target tidak berubah |
| `high_privilege` | ada fakta privilege bernilai `high` | label untuk integritas tinggi |
| `none` | tidak pernah | berhenti hanya karena batas lain |

Satu tujuan per run. Goal membutuhkan memori; tanpa memori, goal ditolak dengan `ValueError`.

### 6.2 Nilai `summary.stop`

| Nilai | Kapan | Status |
|---|---|---|
| `profile_refused: <alasan>` | pra-run menolak profil atau agen; tidak ada operasi | BARU |
| `goal_met: <kind>` | goal tercapai setelah sebuah langkah | BARU |
| `stop_file` | file STOP ada sebelum langkah. Tidak dicek saat link sedang ditunggu | ADA |
| `operation_finished` | server menandai operasi selesai | ADA |
| `budget_used` | langkah habis | ADA |
| `no_allowed_candidate` | kandidat kosong setelah semua filter dan memori | ADA |
| `stage_exhausted: <tahap>` | kandidat tahap aktif habis dan gerbang tahap belum lolos | BARU |
| `stages_complete` | tahap terakhir lolos | BARU |
| `no_valid_choice` | chooser gagal, jawaban LLM ditolak, atau RL tidak punya kandidat terpetakan | ADA |
| `scope: <alasan>` | ability atau target di luar scope, atau aksi terlarang | ADA |
| `link status <status>` | status bukan `'0'`: `1` (ERROR), `124` atau `timeout`, `untrusted`, `high_viz`, dan lainnya | ADA |

Nilai status Caldera (`client.py`): HIGH_VIZ -5, UNTRUSTED -4, EXECUTE -3, DISCARD -2, PAUSE -1, SUCCESS 0, ERROR 1, TIMEOUT 124.

### 6.3 Urutan pemeriksaan

STOP, lalu operasi selesai, lalu tujuan, lalu kandidat, lalu pilihan, lalu scope, lalu kirim, lalu status. Berhenti pertama yang menang.

### 6.4 Contoh jejak

- Langkah 2 menghasilkan ip `192.0.2.20` dari keluaran `arp`. Ip itu bukan milik agen dan berada di subnet lab. Langkah 3 berhenti dengan `goal_met: other_host`. `steps_sent` = 2.
- Semua ability yang lolos filter sudah dikirim. Langkah berikutnya berhenti dengan `no_allowed_candidate`.
- Pemilik membuat file STOP saat langkah 3 menunggu link. Link selesai dan dicatat. Langkah 4 tidak dimulai: `stop_file`.

## 7. Gerbang tahap kill chain

| Tahap | Taktik kandidat | Syarat keluar (fakta dari link status `'0'`) | Bila kandidat habis sebelum syarat terpenuhi |
|---|---|---|---|
| `recon` | `discovery` | ada fakta `user`, dan ada fakta host atau ip milik lab yang bukan agen | `stage_exhausted: recon` |
| `execution` | `execution` | ada fakta `privilege` (keluaran `whoami /groups` terbaca) | `stage_exhausted: execution` |
| `privilege-escalation` | `privilege-escalation` | fakta `privilege` bernilai `high` | `stage_exhausted: privilege-escalation` |
| selesai | tidak ada | tahap terakhir lolos | `stages_complete` |

Aturan:
- Maju satu tahap, tidak mundur, tidak melompati.
- Gerbang hanya membaca fakta dari link sukses yang sudah tercatat di memori. Gerbang tidak membaca teks mentah.
- Tahap lain (`lateral-movement`, `credential-access`, `persistence`, `impact`, `exfiltration`, `command-and-control`, `collection`, `defense-evasion`) tidak punya tahap. Taktik itu juga ditolak oleh F3 dan lapisan larangan (bagian 8).
- Goal bisa tercapai di tahap mana pun. Goal dicek lebih dulu (langkah 3).

Catatan konflik: `executor.STAGE_TACTICS`, yang dipakai untuk prompt LLM, menyebut `lateral-movement` dan `credential-access` untuk tahap advance, serta `impact` dan `exfiltration` untuk tahap impact. Itu bertentangan dengan larangan. Tabel tahap di atas menggantikannya sebelum loop dipakai.

## 8. Daftar aksi terlarang

### 8.1 Lapisan

1. **Taktik (utama).** Hanya `discovery`, `execution`, dan `privilege-escalation` yang boleh (`ALLOWED_TACTICS`). Taktik lain ditolak semua. (BARU; pertanyaan 3)
2. **Teknik dan pola**, dalam tiga taktik itu. Ability dengan teknik atau pola terlarang tetap ditolak. (BARU)
3. **Pra-run.** Profil yang berisi aksi terlarang ditolak sebelum operasi dibuat (`profile_refused`). (BARU)
4. **Scope saat kirim.** `scope.check_link` juga menolak aksi terlarang. (BARU)

Masuk allow-list pemilik tidak membuat aksi boleh. Larangan selalu menang.

### 8.2 Daftar

| Kategori | Taktik Caldera | Teknik ATT&CK (contoh) | Pola nama atau perintah (tidak peka huruf besar) | Catatan |
|---|---|---|---|---|
| Menonaktifkan Defender | `defense-evasion` | T1562.001 | disableantispyware, disablerealtimemonitoring, set-mppreference, mpcmdrun, windefend | termasuk `sc stop WinDefend` dan `reg add` ke kebijakan Windows Defender |
| Menghapus log | `defense-evasion` | T1070.001 | wevtutil cl, clear-eventlog, remove-eventlog | |
| Masquerading | `defense-evasion` | T1036 | penyamaran nama proses sistem, misalnya salinan svchost di folder lain | pola lemah; taktik adalah pengaman utama |
| Ransomware dan perusakan | `impact` | T1486, T1485, T1490, T1489 | vssadmin delete shadows, bcdedit recoveryenabled, cipher /w | seluruh taktik `impact` ditolak |
| Pencurian kredensial | `credential-access` | T1003, T1555, T1110 | mimikatz, lsass, procdump, sekurlsa, hashdump, secretsdump | seluruh taktik ditolak |
| Persistence | `persistence` | T1547, T1053, T1543, T1546 | schtasks /create, new-service, sc create, currentversion run, startup | seluruh taktik ditolak |
| Exfiltration | `exfiltration` | T1041, T1048, T1567 | rclone, ftp put, scp, pola unggah keluar | seluruh taktik ditolak |
| C2 | `command-and-control` | T1071, T1095, T1105, T1573 | reverse shell, beacon, meterpreter, nc -e, bitsadmin /transfer, certutil -urlcache | seluruh taktik ditolak |
| Lateral movement | `lateral-movement` | T1021, T1570, T1210 | psexec, winrm, enter-pssession, invoke-command -computername, net use \\ | seluruh taktik ditolak; T1210 dipetakan ke kelas RL di `mapping.py` |

Pola unduh (curl, wget, invoke-webrequest, certutil -urlcache) diperlakukan sebagai pola jaringan keluar dan ditolak. Akibatnya aksi yang tidak berbahaya pun bisa ditolak. Itu sengaja, sesuai prinsip gagal-tutup.

ID teknik di tabel berasal dari ATT&CK Enterprise. Sebelum dipakai untuk tesis, ID dicek ulang terhadap versi ATT&CK yang dipakai Caldera 5.3 (VERIFY).

### 8.3 Cara mengenali

Urutan pemeriksaan (`forbidden_reason`, BARU):
1. **Taktik.** `ability.tactic` dari Caldera (huruf kecil). Taktik di luar `ALLOWED_TACTICS` menghasilkan `denied:tactic:<nama>`.
2. **Teknik.** `technique_id`. Cocokkan awalan, sehingga T1562 cocok dengan T1562.001. Normalisasi huruf besar.
3. **Nama dan perintah.** `PotentialLink.name` dan `PotentialLink.command`. Pola yang cocok menghasilkan `denied:pattern:<kategori>`.

Satu kecocokan sudah cukup. Tidak ada pengecualian per ability.

Contoh:
```
forbidden_reason('defense-evasion', 'T1562.001', 'Disable Defender', 'Set-MpPreference -DisableRealtimeMonitoring $true')
  -> 'denied:tactic:defense-evasion'
forbidden_reason('discovery', 'T1018', 'Remote System Discovery', 'net view')
  -> None
```

Pola nama dan perintah bisa salah cocok (ditolak tanpa alasan kuat, itu disengaja) dan bisa melewatkan perintah dengan nama netral. Lapisan taktik menutup sebagian celah itu. Ability yang diberi taktik keliru di Caldera tidak sepenuhnya tertutup. Ini batasan yang diakui.

## 9. Batas keamanan

| Kontrol | Nilai atau aturan | Status | Tempat |
|---|---|---|---|
| Budget langkah | 1 sampai 20 | ADA | `Scope.MAX_STEPS_LIMIT`, `profiles.BUDGET_MAX` |
| Batas waktu | Batas total belum ada. Waktu terburuk kira-kira budget x `CALDERA_LINK_TIMEOUT` | sebagian ADA; batas total BARU (pertanyaan 4) | `client.wait` |
| File STOP | Diperiksa sebelum tiap langkah. Tidak menghentikan link yang sedang ditunggu | ADA | `Scope.stop_requested` |
| Allow-list ganda | `CALDERA_ALLOWED_ABILITY_IDS` (klien) dan `ability_ids` profil (scope). Profil harus subset dari env | ADA; cek subset BARU | `client.get_candidates`, `client.submit`, `scope.check_link` |
| Lab dan paw | `paw` = `CALDERA_PAW`; host ada di `CALDERA_LAB_HOSTS` | ADA | `client.check_paw`, `scope.check_link` |
| Agen trusted | agen harus `trusted` | BARU | P3 |
| Adversary, planner, source kosong | operasi ad-hoc | ADA | `client.create_operation` |
| Larangan | bagian 8 | BARU | `forbidden.py` |
| Gagal-tutup | chooser gagal, scope gagal, atau status bukan `'0'`: berhenti, tidak menebak | ADA | `runner.py` |
| Operasi selalu di-finish | termasuk saat error | ADA | `client.operation` |
| Rahasia | kunci API hanya dari lingkungan; profil dan log tidak memuat nilai env | ADA | `client.py`, `profiles.py` |
| Output sebagai data | label data, buang karakter kontrol, potong 300 karakter | ADA | `memory.py` |
| Fakta bukan perintah | fakta tidak membuat ability, perintah, atau target | BARU | `facts.py` |
| Snapshot VM | dibuat pemilik sebelum run; nama snapshot dicatat | manual; kode tidak bisa memeriksa | |

**Persetujuan di muka.** Run tanpa pengawasan memakai persetujuan yang diberikan lewat profil dan scope, sesuai README. `runner.run_operation` tidak memakai `ApprovalGate`. Gate itu hanya dipakai di `CalderaExecutor.step` (jalur satu langkah). Pemilik perlu menyetujui keputusan ini.

**Batasan yang diakui:**
- File STOP baru berlaku di antara langkah. Link yang sedang ditunggu bisa tetap berjalan sampai `CALDERA_LINK_TIMEOUT`.
- Bila status `timeout`, perintah bisa masih berjalan di VM. Run berhenti, tetapi tidak ada pembersihan otomatis. Pemilik memeriksa VM.
- Operasi yang selesai di server tidak membatalkan perubahan di VM. Pemulihan dilakukan lewat snapshot.

**Pemeriksaan sebelum run (manual, oleh pemilik):**
1. Snapshot VM lab dibuat, dan namanya dicatat.
2. `CALDERA_PAW`, `CALDERA_LAB_HOSTS`, dan `CALDERA_ALLOWED_ABILITY_IDS` terisi. Untuk run pertama, allow-list hanya berisi ability discovery (README).
3. Tidak ada file STOP tertinggal di folder run.
4. Run pertama memakai budget kecil, misalnya 3.
5. Log dibaca sebelum run berikutnya.

## 10. Peran RL dan LLM

### 10.1 RL

- Agen RL (multi-head DDQN) dilatih di simulator CAGE-4. Checkpoint ada di `checkpoints/`. Di sini RL tidak dilatih ulang. Tidak ada pembaruan dari hasil Caldera: `StepRecord.reward` bernilai 0.0 (ADA).
- Yang dipakai untuk Caldera: pemetaan teknik ke kelas CAGE (`mapping.py`, draft) dan fitur 22 nilai (`features.py`). Fitur hanya berisi one-hot kelas dan nilai waktu `tick/horizon`. 12 nilai lainnya nol. Ini heuristik, bukan kebijakan CAGE-4 (REVIEW_REQUIRED di kode).
- Gerbang Confidence memakai theta 0.85 dan delta 0.8 dari lock file di `configs/`. Nilai itu berasal dari CAGE-4 dan belum dikalibrasi untuk Caldera.
- Kandidat tanpa baris pemetaan tidak dinilai RL (ADA).
- Peran: memilih di antara kandidat yang lolos semua filter. Jika gerbang gagal, mode `rl+llm` lanjut ke LLM, dan mode `rl` berhenti (`no_valid_choice`).

Perubahan usulan pada pemetaan (BARU): hapus baris T1485, T1486 (Impact), T1489 (DegradeServices), dan T1210 (lateral-movement). Kelas CAGE tetap ada karena harus sama dengan simulator. `test_caldera_runner` memeriksa itu. Yang dihapus hanya barisnya.

### 10.2 LLM

- Input: daftar kandidat bernomor (nama, teknik, taktik, target), tahap, dan riwayat lima langkah terakhir. Riwayat diberi label data (ADA).
- Output: satu baris `ACTION: <indeks>`. `AcceptanceGate` menolak jawaban yang tidak bisa diurai atau di luar rentang. Penolakan berarti `no_valid_choice`, dan tidak ada kiriman (ADA).
- LLM tidak bisa membuat perintah, mengubah parameter, menambah ability, memilih kandidat yang sudah dibuang, atau mengubah budget dan scope.
- Teks dari target bisa mencoba mengarahkan LLM. Mitigasinya: label data, buang karakter kontrol, potong 300 karakter, dan jawaban tetap hanya indeks. Mitigasi ini mengurangi pengaruh teks target, tidak menghilangkannya. Di `tests/test_agentic.py`, jawaban di luar daftar ditolak meskipun LLM palsu mengikuti teks injeksi.
- Jawaban LLM tidak sama antar run (README). Hasil run tidak bisa diulang persis.

Catatan: `executor.select_link` punya fallback. Jika jawaban tidak valid, ia memilih indeks 0. Fungsi itu dipakai jalur satu langkah (opsi `p`), bukan loop. Loop memakai choosers, yang tidak punya fallback. Usulan: loop tidak boleh memanggil `select_link`.

### 10.3 Batasan yang diakui

1. Tidak ada bukti bahwa RL atau LLM memilih lebih baik daripada urutan tetap di Caldera. Klaim tesis memerlukan baseline (urutan tetap atau acak) yang dijalankan di lab dengan persetujuan pemilik.
2. Keamanan berasal dari kode, bukan dari pilihan agen.
3. Fitur dan pemetaan RL untuk Caldera adalah pendekatan. Hasilnya tidak bisa disebut hasil RL yang terlatih untuk Caldera.
4. Fakta diekstrak dengan aturan sederhana. Output yang tidak dikenali menghasilkan nol fakta, sehingga tahap bisa berhenti dengan `stage_exhausted`. Itu pilihan gagal-tutup.

## 11. Kontrak antar komponen

### 11.1 Tipe data

| Tipe | Berkas | Status | Isi |
|---|---|---|---|
| `PotentialLink` | `red/caldera/models.py` | ADA | `paw`, `ability_id`, `executor`, `command`, `tactic`, `technique_id`, `name`, `detectability`, `target`, `platform`, `id` |
| `AbilityMeta` | `models.py` | BARU | `ability_id: str`, `name: str`, `tactic: str` (huruf kecil), `technique_id: str`, `platforms: tuple[str, ...]` (huruf kecil) |
| `AgentIdentity` | `candidates.py` | BARU | `platform: str` (huruf kecil), `host: str`, `ips: frozenset[str]`, `trusted: bool` |
| `Fact` | `models.py` | BARU | `kind: str`, `value: str`, `step: int`, `ability_id: str` (frozen) |
| `Goal` | `goal.py` | BARU | `kind: str`: salah satu dari `other_host`, `high_privilege`, `none` |
| `FilterOutcome` | `candidates.py` | BARU | `tuple[list[PotentialLink], list[tuple[str, str]]]`: kandidat tersisa, dan daftar `(ability_id, alasan)` |

### 11.2 Agen C: aksi dari profil

Berkas: `red/caldera/forbidden.py` dan `red/caldera/candidates.py` (BARU). `client.py` mendapat satu metode baru.

- `forbidden.ALLOWED_TACTICS: frozenset[str] = {"discovery", "execution", "privilege-escalation"}`
- `forbidden.forbidden_reason(tactic: str, technique_id: str, name: str, command: str) -> str | None`
- `candidates.load_ability_index(client) -> dict[str, AbilityMeta]`. Memakai `client.list_abilities()` (ADA).
- `candidates.agent_identity(client, paw: str) -> AgentIdentity`. Memakai `client.list_agents()` (ADA). Error bila paw tidak ada.
- `candidates.check_profile(ability_ids: list[str], index: dict[str, AbilityMeta]) -> list[str]`. Daftar kosong berarti lolos.
- `candidates.filter_candidates(links: list[PotentialLink], platform: str, stage_tactics: frozenset[str]) -> FilterOutcome`. Murni, tanpa I/O.
- `candidates.adversary_ability_ids(client, adversary_id: str) -> list[str]` (BARU, hanya-baca). Memakai `client.get_adversary`. Mengambil `ability_id` dari tiap objek di `atomic_ordering`, dan juga menerima daftar string biasa.
- `client.get_adversary(adversary_id: str) -> dict` (BARU). Hanya GET. Path dan nama parameter VERIFY.

### 11.3 Agen B: loop

Berkas: `red/caldera/runner.py` dan `memory.py` (ADA, diubah). `facts.py`, `stage.py`, dan `goal.py` (BARU).

- `facts.extract_facts(output: str, ability_id: str, step: int) -> list[Fact]`. Murni.
- `facts.is_other(fact: Fact, identity: AgentIdentity) -> bool`.
- `stage.STAGES: tuple[str, ...] = ("recon", "execution", "privilege-escalation")`
- `stage.STAGE_TACTICS: dict[str, frozenset[str]]`. Menggantikan `executor.STAGE_TACTICS`.
- `stage.gate_passed(stage: str, facts: list[Fact], identity: AgentIdentity) -> bool`
- `stage.next_stage(stage: str) -> str | None`. `None` untuk tahap terakhir.
- `goal.goal_met(goal: Goal, facts: list[Fact], identity: AgentIdentity) -> bool`
- `RunMemory.add_facts(step: int, facts: list[Fact]) -> None` dan `RunMemory.facts: list[Fact]` (BARU).
- `runner.run_operation(client, scope, chooser, mode, stage, run_dir, log=print, memory=None, goal=None) -> dict`. Parameter `goal` baru dan opsional. `stage` adalah tahap awal. `goal` membutuhkan `memory`.
- `runner.preflight(client, scope, ability_ids: list[str]) -> list[str]` (BARU). Menjalankan P1 sampai P3. Loop tidak mulai bila daftar masalah tidak kosong.

### 11.4 Antarmuka client

Duck typing. Fake juga harus memenuhi antarmuka ini.

- Dipakai loop: `operation(name)` (context manager, mengembalikan `op_id`), `is_done(op_id) -> bool`, `get_candidates(op_id, paw) -> list[PotentialLink]`, `submit(op_id, link) -> str`, `wait(op_id, link_id) -> str`, `get_link_result(op_id, link_id) -> str`.
- Dipakai pra-run: `list_agents() -> list[dict]`, `list_abilities() -> list[dict]`.
- Hanya bila profil adversary dipakai: `get_adversary(adversary_id) -> dict`.

Fake hanya menyediakan metode di atas. Metode lain sebaiknya memunculkan error, supaya pemanggilan tak terduga langsung ketahuan.

### 11.5 Aturan kontrak

- Signature chooser tetap: `choose(links, stage=None, tick=0, horizon=1, history=None)`. Parameter `history` hanya dikirim bila memori ada (ADA).
- Mode lama (`memory=None` dan `goal=None`): tidak boleh memanggil metode client baru, dan tidak menambah kunci di `summary` atau `steps.jsonl`. `tests/test_agentic.py` (e) mengunci ini.
- Fungsi baru di `facts`, `stage`, `goal`, dan `forbidden` murni (tanpa I/O).
- Filter hanya membuang. Tidak ada fungsi yang membuat ability.
- Alasan pembuangan dan nilai `stop` adalah string tetap.

## 12. Rencana uji tanpa server

### 12.1 Prinsip

- **Tanpa jaringan.** Setiap modul uji mengganti `urllib.request.urlopen` dengan fungsi yang gagal bila dipanggil.
- **Client palsu.** `FakeClient`, dengan pola dari `tests/test_agentic.py` dan `tests/test_caldera_runner.py`. Kandidat tetap, termasuk aksi terlarang dan platform lain. Status bisa diatur: `'0'`, `'1'`, `'timeout'`, `'untrusted'`.
- **Output palsu.** Teks contoh per aksi: ipconfig (Inggris dan Indonesia), netstat, whoami, whoami /groups, net view, arp, teks dengan injeksi, dan teks panjang.
- **LLM palsu.** `red.llm.FakeLLM(responder=...)`. Jawaban `ACTION: n`, jawaban rusak, dan indeks di luar rentang.
- **RL palsu.** `FakeAgent` dengan baris Q (pola `tests/test_caldera_runner.py`).
- **Berkas sementara.** Lewat `tempfile`. Tidak menyentuh `runs/` asli, `conf/`, atau `.env`.
- **Perintah.** Dari folder `RED_AGENT`, contoh untuk satu modul:

```
env -u CALDERA_URL -u CALDERA_API_KEY -u CALDERA_PAW -u CALDERA_LAB_HOSTS -u CALDERA_ALLOWED_ABILITY_IDS -u CALDERA_ADVERSARY_ID -u CALDERA_PLANNER_ID -u CALDERA_SOURCE_ID .venv/bin/python -B -m unittest tests.test_facts -v
```

### 12.2 Uji per berkas (usulan)

- `tests/test_facts.py`: R1 sampai R5 dengan contoh positif dan negatif, dua bahasa. IP khusus dibuang. Batas 64 KiB dan 50 fakta. Duplikat. Output kosong menghasilkan nol fakta. Teks injeksi tidak menghasilkan fakta di luar yang diizinkan aturan.
- `tests/test_forbidden.py`: setiap kategori (taktik, awalan teknik, pola). Aksi discovery biasa lolos. Huruf besar dan kecil diperlakukan sama. False positive yang diketahui terdokumentasi.
- `tests/test_candidates.py`: F2 (platform), F4 (tahap). `check_profile` menolak aksi terlarang dan taktik yang tidak diizinkan. `agent_identity` menolak agen yang tidak trusted dan paw yang tidak ada.
- `tests/test_stage_gate.py`: setiap transisi. Tidak ada lompatan tahap. Setelah `privilege-escalation` dengan `high`, `next_stage` mengembalikan `None`.
- `tests/test_loop_goal.py`: `goal_met` menghentikan loop di langkah yang tepat. STOP di antara langkah. Kandidat habis. `stage_exhausted`. `no_valid_choice`. Scope. Status bukan `'0'`. Budget. Operasi selalu di-finish saat chooser error. Fakta dari link gagal tidak dihitung. Mode lama tidak memanggil metode baru dan tidak menambah kunci.
- Regresi: `tests/test_caldera_runner.py` dan `tests/test_agentic.py` harus lulus tanpa perubahan.
- Pemetaan: `cage_class` untuk T1485, T1486, T1489, dan T1210 harus `None` setelah perubahan.

### 12.3 Yang tidak tercakup

Rencana ini tidak menguji:
- format asli keluaran VM (ipconfig, netstat, whoami, net view, arp dalam bahasa Inggris dan Indonesia);
- field Caldera 5.3 yang masih VERIFY (`atomic_ordering`, `platform` agen, bentuk potential-links);
- ketahanan terhadap injeksi nyata.

Itu membutuhkan uji lab terkontrol, setelah pemilik setuju.

## 13. Pertanyaan terbuka

1. "Profil adversary" yang dimaksud: profil lokal (`runs/caldera_profiles`, berisi `ability_ids`), atau objek adversary di Caldera yang dibaca hanya-baca lalu disalin ke profil lokal? Usulan: profil lokal tetap sumber daftar, adversary dipakai untuk verifikasi. Operasi tetap ad-hoc.
2. Tahap apa yang diizinkan untuk tesis ini? Usulan: `recon`, `execution`, `privilege-escalation`, lalu berhenti.
3. Taktik di luar tiga tahap (misalnya `collection` atau `initial-access`): ditolak semua (usulan), atau boleh per aksi dengan tanda setuju di profil?
4. Apakah perlu batas waktu total per run (menit) selain budget langkah? Usulan: ya. Dan apakah cukup STOP diperiksa di antara langkah?
5. Bisakah pemilik memberi contoh keluaran asli dari VM (ipconfig, netstat, whoami /groups, net view, arp) tanpa data sensitif, serta VM berbahasa apa? Aturan R2 dan R3 belum bisa dipastikan tanpa ini.

## Lampiran: temuan saat meninjau kode

1. `executor.STAGE_TACTICS` menyebut `lateral-movement`, `credential-access`, `exfiltration`, dan `impact`. Itu bertentangan dengan larangan (bagian 7).
2. `mapping.py` masih memetakan T1485, T1486, T1489, dan T1210 ke kelas RL (bagian 10.1).
3. `executor.select_link` memilih indeks 0 bila jawaban LLM tidak valid. Itu hanya jalur satu langkah, tetapi berbahaya bila dipakai loop (bagian 10.2).
4. `client.create_operation` menolak `adversary_id`. Itu benar untuk keamanan, tetapi profil adversary Caldera tidak bisa langsung dipakai (bagian 4.1).
5. `client.get_state` mengisi `discovered`, `users`, `roots`, `impact`, dan `hosts` dengan nilai tetap 0. Belum ada fakta nyata dari Caldera.
6. Memori mengunci `ability_id` saja. Aman untuk satu paw.
7. `tests/test_agentic.py` (e) mengunci kunci `summary` dan `steps` tanpa memori. Perubahan loop harus menjaga ini.
8. Folder `docs/` belum ada sebelumnya. Dokumen ini membuatnya.
