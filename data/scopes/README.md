# Cakupan aksi Caldera (action scope)

Dibuat oleh `red/caldera/action_scope.py` dari file lokal di `caldera/plugins`. Tidak ada koneksi ke server Caldera. Karena itu tabel ini hanya menunjukkan isi file lokal, bukan apa yang sebenarnya di-load server.

## Cara membaca tabel

- Setiap ID ability dihitung sekali per profil (kolom "unik").
- Urutan klasifikasi: (1) tidak ada di indeks lokal, (2) terlarang, (3) bukan platform Windows, (4) boleh. Kolom Terlarang berlaku untuk semua platform. Kolom Bukan Windows hanya menghitung ability yang tidak terlarang.
- Kolom Boleh memakai platform `windows` dan tidak menambah filter taktik. Pemanggil yang lebih ketat sebaiknya memberi `allowed_tactics` sendiri.
- Jumlah antarprofil tidak bisa dijumlahkan menjadi jumlah unik, karena satu ability bisa ada di banyak profil. Jumlah per profil: 181 entri unik, 87 boleh, 72 terlarang, 15 bukan Windows, 7 tidak ada di indeks.

## Tabel per profil

| Profil | File | Jumlah ability (unik) | Boleh | Terlarang | Bukan Windows | Tidak ada di indeks | Alasan terlarang utama |
|---|---|---:|---:|---:|---:|---:|---|
| Advanced Thief via DropBox | 01c96671-afd3-47d4-8d31-8c116cc0221a.yml | 3 | 2 | 1 | 0 | 0 | tactic exfiltration (1) |
| Check | 01d77744-2515-401a-a497-d9f7241aac3c.yml | 8 | 5 | 0 | 2 | 1 | - |
| Advanced Thief via GitHub Repo | 09ad625e-6cba-490f-afe3-5417e7edb9c6.yml | 3 | 2 | 1 | 0 | 0 | tactic exfiltration (1) |
| Nosy Neighbor | 0b73bf34-fc5b-48f7-9194-dce993b915b1.yml | 7 | 4 | 2 | 0 | 1 | tactic defense-evasion (1), tactic impact (1) |
| Lateral Movement - Esentutl | 1bac97ca-77fc-4c9a-835e-4de1b1b7f639.yml | 3 | 2 | 1 | 0 | 0 | tactic lateral-movement (1) |
| Alice 2.0 | 50855e29-3b4e-4562-aa55-b3d7f93c26b8.yml | 9 | 6 | 3 | 0 | 0 | tactic lateral-movement (2), tactic credential-access (1) |
| Super Spy | 564ae20d-778d-4965-93dc-b523be2e2ab4.yml | 14 (+1 duplikat) | 9 | 3 | 2 | 0 | tactic impact (1), tactic exfiltration (1), tactic credential-access (1) |
| Worm | 78e7504d-968f-477d-8806-4d6c04b94431.yml | 13 | 5 | 7 | 1 | 0 | tactic lateral-movement (5), tactic credential-access (2) |
| Signed Binary Proxy Execution | bcdbf6b9-14c5-495c-be84-37bce32c312b.yml | 3 | 0 | 3 | 0 | 0 | tactic defense-evasion (2), tactic credential-access (1) |
| Lateral Movement - Certutil | c220a8e6-609c-4d5b-9e1c-068ca01c2eec.yml | 3 | 2 | 1 | 0 | 0 | tactic lateral-movement (1) |
| You Shall (Not) Bypass | c724545d-a4cc-492e-8075-2ab9a699c847.yml | 4 | 1 | 3 | 0 | 0 | name contains "Bypass" (3) |
| Enumerator | d6ea4c1e-7959-4eb1-a292-b6fd2b06c73e.yml | 5 | 5 | 0 | 0 | 0 | - |
| Service Creation Lateral Movement | dbd49a4a-ba2d-40d0-9348-2db24fc4b0b6.yml | 3 | 2 | 1 | 0 | 0 | tactic lateral-movement (1) |
| Ransack | de07f52d-9928-4071-9142-cb1d3bd851e8.yml | 17 (+1 duplikat) | 12 | 2 | 3 | 0 | name contains "Firewall" (1), tactic exfiltration (1) |
| Printer Queue | e4324b88-8836-4803-b6b7-09b3c6cd4e94.yml | 2 | 0 | 0 | 2 | 0 | - |
| Advanced Thief via GitHub Gist | e89a10d3-004f-4c15-b0eb-d1ba76a4b67f.yml | 3 | 2 | 1 | 0 | 0 | tactic exfiltration (1) |
| Defense Evasion | ef4d997c-a0d1-4067-9efa-87c58682db71.yml | 36 | 0 | 31 | 0 | 5 | tactic stealth (16), tactic defense-impairment (10), tactic defense-evasion (4) |
| Advanced Thief via FTP | fbc41624-1052-490c-b5ec-4fd718e2501d.yml | 3 | 2 | 1 | 0 | 0 | tactic exfiltration (1) |
| Windows Worm #1 | packs/0b5636cf-f019-4ec9-aa7c-6e4f55505374.yml | 5 | 4 | 1 | 0 | 0 | tactic lateral-movement (1) |
| Discovery | packs/0f4c3c67-845e-49a0-927e-90ed33c044e0.yml | 12 | 8 | 1 | 3 | 0 | name contains "Firewall" (1) |
| Thief | packs/1a98b8e6-18ce-4617-8cc5-e65a1a9d490e.yml | 5 | 4 | 1 | 0 | 0 | tactic exfiltration (1) |
| Stowaway | packs/4c28c132-d7d7-4a04-8908-d643b7cb1d58.yml | 2 | 1 | 1 | 0 | 0 | tactic defense-evasion (1) |
| Collection | packs/5d3e170e-f1b8-49f9-9ee1-c51605552a08.yml | 4 | 2 | 0 | 2 | 0 | - |
| Windows Worm #2 | packs/725226e0-45b8-4432-84ee-144d3f37ff8d.yml | 4 | 2 | 2 | 0 | 0 | tactic lateral-movement (2) |
| Windows Worm #3 | packs/ddbd1850-5fd7-41d5-a7a1-1b15dac49090.yml | 5 | 3 | 2 | 0 | 0 | tactic lateral-movement (2) |
| Advanced Thief | packs/eddc8f03-f930-41e7-95ba-33fb87bfed74.yml | 3 | 2 | 1 | 0 | 0 | tactic exfiltration (1) |
| Undercover | packs/f98193a0-8b5b-4b5e-a5aa-e8c3adfcd4e6.yml | 2 | 0 | 2 | 0 | 0 | tactic command-and-control (1), tactic impact (1) |

Semua file berada di `caldera/plugins/stockpile/data/adversaries/`. Baris "packs/..." adalah file di subfolder `packs/`.

## Aturan terlarang yang dipakai

Taktik dari daftar Anda: persistence, lateral-movement, credential-access, exfiltration, command-and-control, impact, defense-evasion.

Taktik tambahan, dengan alasannya:

- `defense-impairment` (208 ability di indeks). Tujuannya sama dengan defense-evasion: mematikan log dan pertahanan, misalnya "Impair Windows Audit Log Policy".
- `stealth` (250 ability). Campuran teknik penghindaran dan penghapusan jejak. Dua contoh yang lolos sebelum aturan ini: "Prevent Powershell History Logging" dan "Indicator Removal using FSUtil".
- `multiple` (416 ability). Taktik campuran yang memuat LSASS dan persistence. Tidak bisa dinilai dari taktiknya.

Kata dalam nama (substring, tidak peka huruf besar): Defender, Clear, Sysmon, Ransom, Masquerad, LSASS, Firewall, Hidden, Bypass, Grant, Disable, Recycle, Ryuk.

Karena pencocokan berupa substring, "Disablement" dan "Invoke-AppPathBypass" juga tertolak. Ini dibiarkan karena lebih aman.

Di indeks lokal (2119 ID unik), 1471 ability terlarang di semua platform. Ability Windows yang lolos aturan tanpa filter taktik ada 437.

## Ability yang tidak ada di indeks lokal (7)

Tidak ditemukan di file ability mana pun di `caldera/plugins`. Ditolak karena platform dan taktiknya tidak bisa diperiksa.

- Check: 335cea7b-bec0-48c6-adfb-6066070f5f68
- Nosy Neighbor: 5a39d7ed-45c9-4a79-b581-e5fb99e24f65
- Defense Evasion: 53ea111a48f59a3bf7815f1e4a978fa5, d9c1b1283c1ad6fdda27be021c4737d3, a9c0234156994cab384418b43da52da4, 854e480af3b5e2946bb3ae44916e951a, 23dafb943f2f1a3e21e8204826c7b271

## Data yang berbeda dari perkiraan awal

- Profil adversary ada 27 file (18 di folder utama, 9 di `packs/`), bukan sekitar 42.
- Ability memakai dua bentuk: 2096 dengan `technique.attack_id` dan `platforms`, 24 dengan `technique_id` dan `executors`. Keduanya dibaca.
- Platform kadang tertulis gabungan, misalnya `darwin,linux`. Nilainya dipecah per koma.
- ID `f489321f31b6ef36304294562d3d4645` ada di dua file (plugin stockpile dan atomic). Yang dipakai adalah file yang lebih dulu dalam urutan path, yaitu atomic.
- Taktik `multiple`, `stealth`, dan `defense-impairment` berasal dari plugin atomic dan tidak ada di daftar taktik ATT&CK standar.

## Membuat ulang

Tes: `env -u CALDERA_URL -u CALDERA_API_KEY ... .venv/bin/python -B -m unittest tests.test_action_scope -v`

Tabel dihitung dengan `load_ability_index(caldera/plugins)` lalu `allowed_actions(profil, "windows", <semua taktik>, index)`. Angka di atas tidak dibuat ulang otomatis.
