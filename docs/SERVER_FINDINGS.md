# Temuan server Caldera 5.3: POST potential-links

Tanggal riset: 2026-11-19.
Ruang lingkup: baca kode server di `~/RED_AGENT/caldera/app`, log `~/caldera_server_log.txt`, klien `~/RED_AGENT/red/caldera/client.py`, dan dokumentasi publik.
Tidak ada kontak ke server atau VM, tidak ada perubahan kode, tidak ada perintah git, dan `conf/`, `.env`, `caldera-venv/` tidak dibuka.

## Ringkasan

- Error 500 pertama terjadi saat validasi body request, sebelum handler `create_potential_link` berjalan. Pengiriman `executor.platform` oleh klien memang memperbaikinya (log baris 218-238).
- `ValueError` adalah bug server: `JsonHttpErrorSchema.details` bertipe `Dict`, tetapi middleware meneruskan string. Akibatnya setiap `AttributeError` atau `TypeError` di server menjadi HTTP 500, bukan 400.
- Dugaan kuat untuk timeout dan untuk "agen tidak menjalankan link": operasi yang dibuat klien kemungkinan ditutup otomatis (`state = finished`) sesaat setelah dibuat. Jika benar, `operation.apply()` menunggu selamanya, dan beacon agen tidak mengambil link dari operasi yang sudah selesai. Ini cocok dengan gejala, tetapi belum diuji di server.
- Klaim "link tampak di GUI" belum sepenuhnya cocok dengan dugaan itu. Perlu dicek langsung di GUI (status operasi dan waktu link).

## Legenda

- `[FAKTA dari kode: file:baris]` berarti dibaca langsung dari kode. Isi log dan dokumentasi publik juga diberi tag ini dengan sumber yang disebut.
- `[BELUM TERVERIFIKASI]` berarti kesimpulan dari membaca kode atau dugaan, belum diuji di server nyata.
- Path file kode berawal dari `app/` (relatif ke `~/RED_AGENT/caldera/`). Nomor baris merujuk ke isi file saat ini.

---

## 1. Alur create_potential_link dan titik exception

Jawaban singkat: urutan di `app/api/v2/managers/operation_api_manager.py:95-113` adalah validate_link_data, get_operation_object, get_agent, cek executor, encode dan replace perintah, build_executor, build_ability, hook plugin, Link.load, apply_id, lalu `await operation.apply`. Hanya `await operation.apply` yang bisa menggantung tanpa batas. Sebelum itu ada satu tahap lagi di luar manager, yaitu validasi body oleh `request_schema(LinkSchema)`.

| No | Langkah | Lokasi | Bisa melempar | Bisa menggantung |
|---|---|---|---|---|
| 0 | Validasi body oleh `request_schema(LinkSchema)` (aiohttp_apispec, sebelum handler) | `app/api/v2/handlers/operation_api.py:305-307`; log baris 50-237 | AttributeError dari `Executor(platform=None)` (kasus klien asli); ValidationError (422); TypeError (400) | Tidak |
| 1 | `validate_link_data` | `operation_api_manager.py:200-208` | JsonHttpBadRequest 400 | Tidak |
| 2 | `get_operation_object` | `operation_api_manager.py:131-138` | 404 atau 403 | Tidak (hanya `locate`) |
| 3 | `get_agent` | `operation_api_manager.py:210-216` | 404 | Tidak |
| 4 | Cek `executor.name in agent.executors` | `operation_api_manager.py:99-100` | 400 | Tidak |
| 5 | `_encode_string` dan `agent.replace` | `operation_api_manager.py:101-102` | Exception dari decode atau payload [BELUM TERVERIFIKASI] | Tidak |
| 6 | `build_executor` | `operation_api_manager.py:283-288` | ValidationError (kunci tidak dikenal) | Tidak |
| 7 | `build_ability` | `operation_api_manager.py:290-304` | ValidationError | Tidak |
| 8 | `_call_ability_plugin_hooks` | `operation_api_manager.py:175-180` | Exception dari hook | Ya, jika hook menunggu. Di jalur klien tidak terpicu: klien tidak mengirim `language`, dan log menunjukkan plugin builder tidak aktif (log baris 4-7) |
| 9 | `Link.load` | `operation_api_manager.py:106-110` | ValidationError, TypeError | Tidak |
| 10 | `link.apply_id` | `operation_api_manager.py:111`; `c_link.py:216-219` | Tidak | Tidak |
| 11 | `await operation.apply(link)` | `operation_api_manager.py:112`; `c_operation.py:216-225` | Tidak | YA: loop `sleep(15)` tanpa batas bila state bukan `running` atau `run_one_link` |

Catatan: setiap AttributeError atau TypeError di langkah 1-9 menjadi 400 lalu gagal serialisasi dan berubah menjadi 500 (lihat bagian 3). Tidak ada logging di dalam loop pada langkah 11.

Tag: [FAKTA dari kode: operation_api_manager.py:95-113, c_operation.py:216-225] dan [FAKTA dari kode: ~/caldera_server_log.txt:218-238].

## 2. Apakah operation.apply menunggu eksekusi link

Jawaban singkat: tidak menunggu eksekusi. Hanya menambahkan link ke chain. Namun ia bisa menunggu agar state operasi berubah.

- Jika state `running`: tidak ada await. Link langsung di-`add_link` (`c_operation.py:224`) lalu fungsi mengembalikan id (`c_operation.py:225`).
- Jika state `run_one_link`: link di-`add_link`, state diubah menjadi `paused`, lalu fungsi kembali (`c_operation.py:218-221`).
- Jika state lain (`paused`, `finished`, `out_of_time`, `cleanup`): loop `sleep(15)` berulang (`c_operation.py:222-223`) sampai state menjadi `running` atau `run_one_link`. Link belum masuk chain selama menunggu. Tidak ada batas waktu. Jika state berubah ke `running`, respons tertunda hingga 15 detik.

Tag: [FAKTA dari kode: c_operation.py:216-225].

### Temuan kunci: operasi dari klien kemungkinan ditutup otomatis

Rangkaian kode yang mendukung dugaan ini:

1. Klien membuat operasi dengan `adversary`, `planner`, dan `source` kosong (`red/caldera/client.py:155-159`).
2. Adversary kosong menjadi ad-hoc dengan `atomic_ordering = []` (`operation_api_manager.py:160-164`). Planner kosong jatuh ke `atomic` (`operation_api_manager.py:154-158`). Source kosong jatuh ke `basic` (`operation_api_manager.py:169-173`).
3. Klien tidak mengirim `auto_close` (`client.py:155-162`). Field `OperationSchema.auto_close` tidak punya `load_default` (`c_operation.py:53`), sehingga konstruktor memakai default `auto_close=True` (`c_operation.py:135`, `154`).
4. `run()` memanggil `cede_control_to_planner` (`c_operation.py:361-369` dan `354-359`).
5. `LogicalPlanner.atomic()` tidak menemukan link karena `atomic_ordering` kosong (`app/planners/atomic.py:35-42`). Akibatnya `next_bucket = None` (`atomic.py:27-29`), dan `execute_planner` berhenti (`app/service/planning_svc.py:131-135`).
6. `is_closeable()` mengembalikan True karena `auto_close` True (`c_operation.py:267-268`). Lalu `close()` mengubah state menjadi `finished` dan mengisi `finish` (`c_operation.py:227-238`).
7. `close()` juga menyimpan source baru untuk operasi itu (`c_operation.py:462-476`). Ini efek samping di server.

Akibat yang diprediksi jika benar:

- POST potential-links setelah operasi selesai masuk loop di `apply()` (`c_operation.py:222-223`). Tidak ada respons, tidak ada log. Ini cocok dengan timeout di (b).
- Beacon hanya mengambil link dari operasi dengan `finish = None` (`app/service/contact_svc.py:175-183`, khususnya baris 176). Link di operasi yang sudah selesai tidak pernah dikirim ke agen. Ini cocok dengan "agen tidak menjalankannya".
- `GET /operations/{id}` tidak menampilkan `finish` (lihat bagian 4). Tanda yang bisa dibaca hanya `state = finished`.

Yang belum cocok: link hanya masuk chain jika `apply()` lolos, yaitu saat state `running` atau `run_one_link`. Pada kedua jalur itu respons langsung dikirim, sehingga tidak ada timeout. Kemungkinan penjelasan: (a) POST pertama masuk saat operasi masih berjalan sebelum ditutup (jendela milidetik), lalu timeout berasal dari panggilan lain; (b) GUI menampilkan sesuatu selain chain. Ini perlu dicek di GUI.

Tag: [BELUM TERVERIFIKASI] untuk waktu pasti penutupan. Rangkaian kode di atas [FAKTA dari kode].

Konflik dokumentasi klien: komentar di `client.py:153-154` menyatakan bahwa adversary, planner, dan source kosong membuat planner "tidak menambah aksi". Komentar itu tidak memperhitungkan `auto_close`.

Inkonsistensi default: jalur REST lama (`app/service/rest_svc.py:353`) memakai `auto_close` default 0 (False), sedangkan jalur v2 memakai default True. Inilah yang membuat perilaku jalur v2 berbeda.

## 3. Penyebab ValueError di JsonHttpErrorSchema.serialize

Jawaban singkat: `details` didefinisikan sebagai `fields.Dict()` (`app/api/v2/schemas/error_schemas.py:7`). Middleware mengirim `details=str(ex)`, yaitu string (`app/api/v2/responses.py:52-55`; juga `responses.py:45-48` dan `63-66`). `make_dict` memasukkan `details` apa adanya (`error_schemas.py:13-14`). Saat dump, marshmallow menjalankan `mapping_type(value)` pada string, yaitu `dict("...")`. `dict()` membaca string per karakter, sehingga elemen #0 punya panjang 1 dan terjadi `ValueError: dictionary update sequence element #0 has length 1; 2 is required`.

Akibatnya: exception dilempar dari konstruktor `JsonHttpBadRequest` (`responses.py:18`), respons 400 tidak pernah dibuat, aiohttp mencatat "Error handling request" dan mengirim 500 (log baris 38). Pesan asli AttributeError hanya tampak di blok "During handling of the above exception" (log baris 238-240).

Tag: [FAKTA dari kode: error_schemas.py:7-21, responses.py:18, 45-55]; [FAKTA dari kode: ~/caldera_server_log.txt:38, 238, 362]. Baris `fields.py:1648` (`mapping_type`) tercatat di traceback log, tetapi file library di `caldera-venv` tidak dibuka sesuai aturan. Versi marshmallow tidak diverifikasi.

Ini bug server. Perbaikan yang masuk akal (tidak diterapkan): `details` harus dict, misalnya `{"detail": str(ex)}`, atau field diganti `fields.Raw` atau `fields.String`.

### Yang bisa dilakukan klien agar bug tidak terpicu

Bug tetap ada, tetapi tidak terpicu bila body lolos validasi dan tidak memicu AttributeError atau TypeError di server. Syarat body:

- `executor.platform` berupa string non-null. Ini penyebab asli (`c_executor.py:52`, log baris 233). Server menimpanya dengan `agent.platform` (`operation_api_manager.py:286`), jadi nilai klien hanya dipakai untuk validasi. Gunakan platform agen dari `GET /agents`.
- `executor.name` dan `executor.command` berupa string non-kosong (`operation_api_manager.py:203-206`). `command` dikirim sebagai teks biasa, karena server meng-encode sendiri (`operation_api_manager.py:101`). Jangan kirim base64.
- Hanya kirim kunci yang ada di `ExecutorSchema` (`c_executor.py:11-22`). Kunci lain kemungkinan menghasilkan ValidationError [BELUM TERVERIFIKASI: `ExecutorSchema` tidak punya `Meta`, jadi berlaku default marshmallow].
- `paw` wajib (`operation_api_manager.py:207-208`). `ability` cukup berisi `ability_id` karena `AbilitySchema` memakai `EXCLUDE` (`c_ability.py:16-17`).
- Tipe sesuai skema: `score`, `jitter`, `cleanup`, `pin` berupa Integer, `deadman` berupa Boolean (`c_link.py:26-50`).

Klien `red/caldera/client.py:195-198` sudah memeriksa `platform` sebelum POST. Ini sudah benar.

## 4. Membaca hasil dan status link tanpa membuat link baru

Semua endpoint berikut adalah GET dan tidak mengubah state:

| Endpoint | Isi | Lokasi kode |
|---|---|---|
| `GET /api/v2/operations/{id}` | Dump `OperationSchema`: `id`, `name`, `state`, `start`, `autonomous`, `auto_close`, `chain` (daftar link), `source`, dan lainnya. Tidak ada `finish`. | `c_operation.py:37-58`; dipakai klien di `client.py:88-99` |
| `GET /api/v2/operations/{id}/links` | Daftar `link.display` dari chain | `operation_api_manager.py:55-58`; `operation_api.py:197-201` |
| `GET /api/v2/operations/{id}/links/{link_id}` | Satu `link.display`. 404 jika link tidak ada di chain. | `operation_api_manager.py:60-63`, `194-198`; dipakai `wait()` di `client.py:213` |
| `GET /api/v2/operations/{id}/links/{link_id}/result` | `{link: display, result: text}`. `result` berisi `''` bila file hasil belum ada. | `operation_api_manager.py:65-72` |
| `GET /api/v2/agents` | `platform`, `trusted`, `last_seen`, `status` (`alive`, `dead`, `pending kill`) | `c_agent.py:24-51` dan `92-103` |

Bentuk `link.display` (`c_link.py:135-139`, skema `c_link.py:23-51`):

- `id`, `paw`, `host`, `command` (sudah didecode menjadi teks), `plaintext_command`
- `status` (integer): -5 HIGH_VIZ, -4 UNTRUSTED, -3 EXECUTE, -2 DISCARD, -1 PAUSE, 0 SUCCESS, 1 ERROR, 124 TIMEOUT (`c_link.py:120-128`)
- `decide`: waktu link dibuat (`c_link.py:177`)
- `collect`: waktu agen mengambil instruksi, kosong bila belum (`c_link.py:179`; `contact_svc.py:187`)
- `finish`: waktu hasil diterima (`c_link.py:180`; `contact_svc.py:120`)
- `ability`, `executor` (`name`, `platform`, `command`, `timeout`, ...), `score`, `pin`, `deadman`, `cleanup`, `output`, `agent_reported_time` bila ada

Cara membaca diagnosis dari link:

- `status` -3, `collect` kosong, `finish` kosong: agen tidak pernah mengambil link. Periksa juga state operasi.
- `collect` terisi, `finish` kosong: agen sudah mengambil dan belum melapor hasil.
- `finish` terisi, `status` 0 atau 1: selesai.
- `status` -1: operasi bukan autonomous (`c_operation.py:276-277`).

Tag: [FAKTA dari kode] untuk semua baris di atas. Isi `result` mengikuti format di `client.py:126-132` [BELUM TERVERIFIKASI pada server berjalan].

## 5. Tiga penyebab timeout dan cara membedakannya

Timeout diartikan sebagai respons yang tidak datang dalam batas waktu klien. 500 cepat tidak menyebabkan timeout, karena aiohttp tetap mengirim respons 500 (log baris 38). Jadi bila terjadi timeout, kemungkinan besar bukan jalur error serialisasi.

| No | Penyebab | Dasar kode | Cara membedakan |
|---|---|---|---|
| 1 | `apply()` menunggu karena state operasi bukan `running` atau `run_one_link`. Paling mungkin: operasi sudah `finished` (dugaan bagian 2). | `c_operation.py:216-225`; `c_operation.py:227-238` | Baca `state` operasi lewat GET. Jika `finished`, dan `GET /links/{link_id}` mengembalikan 404, link tidak pernah masuk chain. Tidak ada entri log. Timeout tidak berakhir sampai state berubah. |
| 2 | Event loop asyncio tersendat, sehingga semua request lambat. Belum ditemukan panggilan sinkron berat di jalur create [BELUM TERVERIFIKASI]. | Tidak ada bukti langsung dari kode | Ukur waktu `GET /api/v2/health` atau `GET /agents` saat POST macet. Jika ikut lambat, masalahnya loop-wide. Jika hanya POST yang lambat, masalahnya ada di jalur handler. |
| 3 | Timeout pada panggilan lain atau batas waktu klien terlalu pendek. `GET /potential-links` (`get_candidates`, `client.py:101-124`) membangun semua kandidat dan bisa lambat. `wait()` juga polling GET link. | `client.py:59` menyertakan method dan path di pesan error | Lihat method dan path di pesan `CalderaError` klien. Bandingkan dengan waktu respons endpoint lain. Nilai timeout klien tidak diperiksa di sini. |

Sinyal pembeda dari log: log server hanya berisi satu traceback (03:52:25). Tidak ada entri setelah itu. Artinya hang pada `apply()` memang tidak meninggalkan jejak. Ini konsisten dengan penyebab 1, tetapi tidak membuktikannya.

## 6. Dokumentasi publik Caldera

Pertanyaan: apakah planner atomic menjalankan adversary otomatis, dan bagaimana menghentikannya?

- Atomic planner menjalankan ability dari adversary sesuai atomic ordering. Sumber: https://caldera.readthedocs.io/en/latest/Learning-the-terminology.html. Kutipan: "Run abilities in the adversary profile according to the adversary's atomic ordering". [FAKTA dari dokumentasi publik]
- Dari kode: jika atomic ordering kosong, tidak ada link yang dibuat oleh planner (`app/planners/atomic.py:35-42`). Ini cocok dengan bagian 2.
- Halaman yang sama tidak menyebut `auto_close` dan tidak menyebut cara menghentikan operasi.
- Versi lama 2.6.63 menyebut: "Automatically close the operation when there is nothing left to do." dan "Alternatively, keep the operation forever." Sumber: https://caldera.readthedocs.io/en/2.6.63/Learning-the-terminology.html. Ini versi lama, bukan 5.3. [FAKTA dari dokumentasi publik, versi 2.6.63]
- Halaman 5.0.0 menyebut planner berhenti bila semua bucket selesai, kondisi stopping terpenuhi, atau operasi dihentikan ("or the operation is halted"). Halaman tidak menjelaskan cara menghentikan lewat API. Sumber: https://caldera.readthedocs.io/en/5.0.0/How-to-Build-Planners.html. [FAKTA dari dokumentasi publik]
- README github.com/mitre/caldera tidak membahas planner, auto-close, atau penghentian operasi. Sumber: https://github.com/mitre/caldera. [FAKTA dari dokumentasi publik]
- Cara menghentikan dari kode: ubah `state` lewat PATCH `/api/v2/operations/{id}` (klien memakai `{"state": "finished"}` di `client.py:170-171`). Jalur REST lama ada di `app/service/rest_svc.py:276-300`. [FAKTA dari kode]

Kesimpulan: dokumentasi publik tidak cukup menjawab soal auto-close pada versi 5.3. Sumber paling dapat dipercaya adalah kode 5.3 di folder ini. Hasil pencarian pihak ketiga (DeepWiki) tidak dipakai karena bukan sumber resmi.

## Hal yang belum terverifikasi atau bertentangan

- Dugaan penutupan otomatis pada detik pertama (bagian 2): kuat dari kode, belum diuji di server.
- Klaim "link tampak di GUI": tidak cocok dengan dugaan penutupan. Perlu dicek di GUI.
- Lama tunggu `sleep(15)` pada `apply()` dan penundaan 15 detik saat state berubah: dari kode, belum diukur.
- Default marshmallow `RAISE` untuk kunci tak dikenal, dan versi marshmallow: tidak dibuka, karena berada di `caldera-venv`.
- Perubahan kode tidak ada. Klien masih sama dengan kondisi awal sesi.

## Langkah aman untuk diuji pagi hari (hanya baca, tanpa perintah)

Semua langkah di bagian ini hanya memakai GET dan membaca log. Tidak ada POST atau PATCH.

1. Cek server hidup dan catat waktu respons: `GET /api/v2/health`.
2. Daftar operasi: `GET /api/v2/operations`. Cari operasi dengan `state = finished` dan `chain` kosong. Banyak operasi seperti itu, dengan `autonomous = 1`, mendukung dugaan penutupan otomatis.
3. Untuk operasi lama yang punya link: `GET /api/v2/operations/{id}/links`. Lihat `collect`, `finish`, dan `status`. Link dengan `collect` kosong di operasi `finished` berarti link tidak pernah dikirim ke agen.
4. Cek agen: `GET /api/v2/agents`. Pastikan `platform` tidak null, `trusted` true, dan `status` alive.
5. Baca log lagi, hanya `~/caldera_server_log.txt`. Cari entri baru "Error handling request". Tidak ada entri berarti hang tanpa jejak atau sukses tanpa log.
6. Cek di GUI: apakah link yang dibuat klien ada di chain, dan apa status operasinya.

Perlu persetujuan dulu, karena mengubah state server (tidak mengirim perintah ke VM):

- Membuat operasi uji dengan `auto_close = false` dan `autonomous = 1`, lalu memantau apakah `state` tetap `running` selama sekitar 60 detik. Tidak ada link yang dikirim.

## Hanya bisa diuji dengan server nyata

- Berapa milidetik operasi baru berpindah ke `finished` setelah dibuat.
- Apakah POST pada operasi `finished` benar-benar tidak pernah selesai, dan apakah selesai bila state diubah.
- Apakah link pada operasi dengan `auto_close = false` sampai ke agen (`collect` terisi) dan dijalankan.
- Apakah nilai `executor.platform` dari klien berpengaruh. Dugaan: tidak, karena server memakai `agent.platform`.
- Apakah GUI menampilkan link di chain atau di tempat lain.
- Apakah ada penyebab hang lain, misalnya event loop tersendat.
- Perilaku planner saat `auto_close = false`, termasuk loop `sleep(10)` di `cede_control_to_planner` (`c_operation.py:357-358`).

## Saran perbaikan (tidak diterapkan, butuh persetujuan)

- Klien: kirim `"auto_close": false` saat membuat operasi (`red/caldera/client.py:155-162`). Ini perlu diuji dulu. Sebelum POST, cek state operasi lewat GET dan tolak bila bukan `running`. Ambil `platform` dari agen.
- Server (untuk dilaporkan ke pemilik kode): `details` pada `JsonHttpErrorSchema` harus diterima sebagai string, dan `create_potential_link` sebaiknya menolak operasi yang tidak `running`, bukan menunggu selamanya (`operation_api_manager.py:112` dan `c_operation.py:216-225`).
