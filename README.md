# O'zbek tilidagi PDF hujjatlar bo'yicha semantik qidiruv tizimi

Ushbu veb-ilova o'zbek tilidagi (lotin yozuvidagi) PDF hujjatlar ichidan **ma'no (semantika)** bo'yicha qidirish imkonini beradi. Foydalanuvchi PDF fayllarni yuklaydi, so'z, ibora yoki to'liq savol kiritadi (masalan: *"ish haqi qanday hisoblanadi"*) va hatto hujjatda aynan shu so'zlar ishlatilmagan bo'lsa ham, barcha tayyor hujjatlar bo'ylab ma'nosi eng yaqin **Top-10** matn parchasini oladi.

---

## 1. Ishga tushirish yo'riqnomasi

Tizimni toza Linux serverda ishga tushirish uchun **faqat Docker** (`docker` va `docker compose`) o'rnatilgan bo'lishi kifoya. Python, PostgreSQL yoki modellarni qo'lda o'rnatish talab qilinmaydi.

### 1-qadam: Konteynerlarni yig'ish va ishga tushirish

```bash
docker compose up --build
```

> **Eslatma (to'liq oflayn ishlash):** `docker compose up --build` birinchi marta ishga tushganda `Dockerfile` ichida `intfloat/multilingual-e5-base` embedding modeli **build vaqtida** `/opt/hf_cache` katalogiga yuklab olinadi va `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` yoqiladi. Shundan so'ng ilova internetdan butunlay uzilgan muhitda ham 100% oflayn ishlaydi.

*(Ixtiyoriy)* Agar port, fayl hajmi limiti yoki embedding modelini o'zgartirmoqchi bo'lsangiz, `.env.example` faylidan `.env` nusxa olib tahrirlashingiz mumkin:

```bash
cp .env.example .env
```

### 2-qadam: Brauzerda ochish

Konteynerlar tayyor bo'lgach:
- **Qidiruv sahifasi:** http://localhost:8000/
- **Hujjatlar yuklash va boshqarish sahifasi:** http://localhost:8000/documents/

### Testlarni va qayta indekslashni (reindex) ishga tushirish

Ishlab turgan konteyner ichida barcha testlarni tekshirish yoki bo'laklash/model sozlamalari o'zgarganda hujjatlarni qayta indekslash:

```bash
docker compose exec web python manage.py reindex
docker compose exec web pytest -v
```

---

## 2. Qanday yondashuv tanlandi va nima uchun?

### Nima uchun oddiy kalit so'z (keyword / `ILIKE`) qidiruvi emas?
1. **Sinonimiya va parafraza:** Foydalanuvchi *"ish haqi qanday hisoblanadi"* deb qidirganda, hujjatda *"mehnatga haq to'lash miqdori va tartibi"* yoki *"oylik maoshni belgilash"* deb yozilgan bo'lishi mumkin. Oddiy kalit so'z qidiruvi aniq so'z topilmasa `0` natija qaytaradi; vektorli semantik qidiruv esa jumlalarning ma'nosini 768 o'lchamli vektor fazoda solishtiradi.
2. **O'zbek tilining agglyutinativ tabiati:** O'zbek tilida so'z o'zagiga ko'plab qo'shimchalar ulanadi (*nizo → nizosini, nizolarini; daftarcha → daftarchasi, daftarchalari*). Ko'p tilli transformer modeli va o'zak ajratuvchi gibrid qatlam bir o'zakli hamda yaqin ma'noli shakllarni birlashtiradi.

### Asosiy texnik qarorlar
- **Embedding modeli va Startup Warmup — `intfloat/multilingual-e5-base`:**
  - 100 ta tilda (jumladan o'zbek tilida) contrastive learning asosida o'qitilgan ochiq manbali model (768 o'lcham, Docker obraz hajmi ~4.0 GB, RAM ~850 MiB). `BAAI/bge-m3` bilan bir xil baholash to'plamida solishtirilganda aniqlik teng (`7/7` Hit@1) bo'lib, `e5-base` CPU da ~5.7 barobar tezroq (`~70 ms` vs `~425 ms`) va ~1.15 GB yengilroq bo'lgani uchun asosiy model sifatida tanlandi.
  - E5 arxitekturasi talabiga muvofiq, hujjat bo'laklariga `"passage: "` va foydalanuvchi so'roviga `"query: "` prefiksi avtomatik qo'shiladi. Model nomi `EMBEDDING_MODEL` muhit o'zgaruvchisi orqali sozlanadi.
  - Birinchi qidiruv so'rovida kechikish (cold-start) bo'lmasligi uchun model `web` (WSGI/ASGI) va `worker` jarayonlari **ishga tushgan zahoti** Singleton sifatida xotiraga yuklanib qizdiriladi (`warmup_embedding_service()`).
- **Ma'lumotlar bazasi va Vektor indeksi — `PostgreSQL + pgvector` (HNSW):**
  - Alohida tashqi vektor baza qo'shmasdan, metama'lumotlar va vektorlar yagona `pgvector/pgvector:pg16` bazada saqlanadi (`ON DELETE CASCADE` yaxlitligi bilan).
  - Indeks sifatida IVFFlat o'rniga **HNSW** (`vector_cosine_ops`, `m=16`, `ef_construction=64`) tanlandi: IVFFlat bo'sh jadvalda klaster o'qita olmaydi, HNSW esa bo'sh bazada ham darhol ishlaydi va yangi PDF lar yuklanganda yuqori aniqlikni saqlaydi.
- **Matn ajratish va O'zbek matnini normallashtirish (`PyMuPDF` + `normalization.py`):**
  - `PyMuPDF` (`fitz`) har bir PDF faylni **sahifama-sahifa** o'qiydi, natijada har bir bo'lakning aniq bet raqami saqlanadi. Skaner qilingan matnsiz PDF lar `"Xato"` statusiga o'tkazilib, *"PDF ichida matn topilmadi (skaner qilingan bo'lishi mumkin)"* sababi ko'rsatiladi.
  - `normalize_uzbek_text()` barcha 12 xil apostrof ko'rinishlarini (`‘`, `’`, `ʻ`, `ʼ`, `` ` ``, `´`, `ʹ`, `′`) yagona `'` belgisiga keltiradi, lotin so'zlari ichiga adashib terilgan kirill harf-egizaklarini (`yоzmа` → `yozma`, `О'zbekistоn` → `O'zbekiston`) tuzatadi, satr ko'chirishdagi bo'g'in tirelarini (`hisob-\nlanadi` → `hisoblanadi`) tiklaydi va sonli tartib tirelarini (`154-modda`) saqlab qoladi.
- **Gaplarga asoslangan sahifa-ichki Chunking (`services/chunking.py`):**
  - Katta (200+ so'zli) bo'laklarda bitta paragraf ichiga 3–4 xil mavzu aralashib ketib, qisqa aniq qoidaning vektor markazi suyulib qoladi (topical dilution). Shu sababli har bir sahifa matni gaplarga ajratilib, **`~60–100` so'zli** (`CHUNK_WORDS_MIN=60`, `CHUNK_WORDS_MAX=100`) bo'laklarga **`~1` gap overlap** bilan guruhlanadi va **hech qachon sahifa chegarasidan o'tmaydi**.
  - Natijalar sahifasida kontekst to'liq o'qilishi uchun topilgan eng yaxshi bo'lakka o'sha sahifadagi **qo'shni gap** ham qo'shib kengroq parcha ko'rsatiladi.
- **Fon rejimidagi qayta ishlash (`worker`) va DF/IDF asosidagi Gibrid qidiruv:**
  - `web` yuklangan PDF larni `pending` holatda saqlab darhol javob qaytaradi; alohida `worker` (`python manage.py process_documents`) PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` yordamida fonda vektorlaydi.
  - Gibrid qidiruvda o'zbek tilidagi yordamchi/so'roq stop-so'zlar (`qanday`, `bor`, `qancha`, `necha`, `nima`, `va`, `uchun`, `bilan` va b.) hamda korpusda juda ko'p uchraydigan umumiy so'zlar (`df / N > KEYWORD_MAX_DF_RATIO`, default `0.18`, masalan barcha bo'laklarda takrorlanuvchi *"mehnat"*, *"xodim"*) e'tibordan chiqariladi — **faqat noyob (past DF li) mos so'z o'zaklariga** IDF vaznli ustama beriladi va parchada faqat stop-so'z bo'lmagan mosliklar `<mark>` bilan yoritiladi.
- **Qo'shimcha imkoniyat — Oflayn Extractive QA ("✨ Aniq javob", `services/qa.py`):**
  - Foydalanuvchi savol shaklida qidiruv berganda (masalan, *"nutqning eng kichik birligi nima"*, *"kim yozgan"*, *"nechta yo'nalish"*), ochiq manbali ko'p tilli `timpal0l/mdeberta-v3-base-squad2` modeli (Docker build vaqtida oflayn keshga yuklab olingan) topilgan eng mos bo'laklar ichidan aynan javob bo'lgan so'z yoki iborani ajratib oladi va Top-10 ro'yxat tepasida manba sahifasi bilan birga ko'rsatadi (javobsiz test savollari va mundarija betlari avtomatik filtrlanadi).

---

## 3. O'xshashlik foizi qanday hisoblanadi?

1. **Xom cosine o'xshashlik ($s_{\text{cos}}$):**
   Barcha embedding vektorlar birlik uzunlikka ($L_2 = 1$) normallashtirilgan. `pgvector` ning `CosineDistance` operatori $d = 1 - \cos(\theta) \in [0, 2]$ masofani qaytaradi:

   $$s_{\text{cos}} = 1 - d$$

2. **Noyob kalit so'zlar IDF ustamasi ($s_{\text{eff}}$):**
   So'rovdagi stop-so'zlar va korpusning `18%` dan ko'p bo'lagida uchraydigan umumiy so'zlar olib tashlangach, qolgan noyob so'z o'zaklari uchun $\text{IDF}(t) = \ln\left(1 + \frac{N}{\text{df}(t)}\right)$ hisoblanadi. Bo'lakdagi mos tushgan noyob o'zaklar yig'indisidan $s_{\text{kw}} = \min\left(1,\; \frac{\sum_{t \in \text{mos}} \text{IDF}(t)}{\max(3.1,\; \sum_{t \in \text{noyob}} \text{IDF}(t))}\right) \in [0, 1]$ olinadi va xom cosine qiymatiga qo'shiladi (`HYBRID_KEYWORD_WEIGHT` = $\beta$, standart `0.055`):

   $$s_{\text{eff}} = \min\left(1.0,\; s_{\text{cos}} + \beta \cdot s_{\text{kw}}\right)$$

   *(Mavzuga aloqasiz yoki umumiy so'zlardan iborat so'rovda $s_{\text{kw}} = 0$ bo'ladi va $s_{\text{eff}} = s_{\text{cos}}$ qoladi.)*

3. **Empirik Min-Max kalibrlash formulasi (`0–100%`):**
   `intfloat/multilingual-e5-base` modelida hatto mavzuga butunlay yot o'zbekcha so'rovlar ham (masalan, mehnat qonunchiligi hujjatida *"pishiriq retsepti"*) `~0.785–0.795` atrofida cosine qiymat qaytaradi, haqiqiy mos bo'laklarning gibrid balli esa `~0.850 – 0.900` oralig'iga tushadi. Shu real taqsimot asosida kalibrlash chegaralari o'rnatilgan:

   $$\text{Foiz (\%)} = \text{clip}\left(\frac{s_{\text{eff}} - s_{\min}}{s_{\max} - s_{\min}} \times 100,\; 0,\; 100\right)$$

   Standart chegaralar (`.env` orqali sozlanadi):
   - $s_{\min} = 0.775$ (`SIMILARITY_MIN_SCORE` — shovqin ostonasi);
   - $s_{\max} = 0.905$ (`SIMILARITY_MAX_SCORE` — yuqori moslik ostonasi).

   Misol uchun:
   - $s_{\text{eff}} = 0.795$ (aloqasiz so'rov) $\implies 15.4\%$ (`< 30%`)
   - $s_{\text{eff}} = 0.852$ (aniq mavzuviy moslik) $\implies 59.2\%$
   - $s_{\text{eff}} = 0.869$ (kuchli moslik) $\implies 72.2\%$
   - $s_{\text{eff}} = 0.896$ (juda yuqori moslik) $\implies 93.1\%$

   Xom cosine qiymati (`raw_similarity`, $s_{\text{cos}}$) `SearchResult` obyektida va UI tooltip'ida to'liq saqlanadi.

---

## 4. Test so'rovlari va natijalar

Quyida 269 sahifali o'zbek tilidagi o'quv qo'llanma (`4R83AzTj8NdPaQP.pdf`, 1 220 ta matn bo'lagi) ustida bajarilgan 5 ta real qidiruv so'rovi va tizim qaytargan natijalar keltirilgan.

---

### 1-so'rov: `"lug'at ustida ishlash metodikasi nechta yo'nalishni ko'zda tutadi"`
- **✨ Aniq javob:** **`to'rt`** (`4R83AzTj8NdPaQP.pdf` · `7-bet`)
- **Top-1 natija:** `4R83AzTj8NdPaQP.pdf` — `7-bet` — **`76.3%` o'xshash**
- **Topilgan matn parchasi:** *"Maktabda lug'at ustida ishlash metodikasi **to'rt** asosiy yo'nalishni ko'zda tutadi: 1. O'quvchilar lug'atini boyitish, ya'ni yangi so'zlarni, shuningdek, bolalar lug'atida bo'lgan ayrim so'zlarning yangi ma'nolarini o'zlashtirish..."*

![1-so'rov natijasi](docs/screenshots/01_query_lugat_metodikasi.jpg)

---

### 2-so'rov: `"nutqning eng kichik birligi nima"`
- **✨ Aniq javob:** **`tovush`** (`4R83AzTj8NdPaQP.pdf` · `16-bet`)
- **Top-1 natija:** `4R83AzTj8NdPaQP.pdf` — `16-bet` — **`94.2%` o'xshash**
- **Topilgan matn parchasi:** *"Nutqning eng kichik bo'lagi tovush sanaladi. Tovush tilning eng kichik (minimal) birligi fonema, nutqning eng kichik (minimal) birligi **tovush** hisoblanadi."*

![2-so'rov natijasi](docs/screenshots/02_query_nutq_birligi.png)

---

### 3-so'rov: `"muammoli o'qitish metodiga kim asos solgan"`
- **✨ Aniq javob:** **`Dyun`** (`4R83AzTj8NdPaQP.pdf` · `43-bet`)
- **Top-1 natija:** `4R83AzTj8NdPaQP.pdf` — `43-bet` — **`99.6%` o'xshash**
- **Topilgan matn parchasi:** *"Muammoli o'qitish metodiga amerikalik pedagog va psixolog **Dyun** 1894-yilda asos solgan. Bu metodning maqsadi ilmiy tushunchalarni o'zlashtirishga yordam berishgina emas, balki o'quvchilarning bilish qobiliyatini ham rivojlantirish..."*

![3-so'rov natijasi](docs/screenshots/03_query_muammoli_oqitish.jpg)

---

### 4-so'rov: `"Devonu lug'atit-turk kim yozgan"`
- **✨ Aniq javob:** **`Mahmud Qoshg'ariyning`** (`4R83AzTj8NdPaQP.pdf` · `5-bet`)
- **Top-1 natija:** `4R83AzTj8NdPaQP.pdf` — `5-bet` — **`79.1%` o'xshash**
- **Topilgan matn parchasi:** *"**Mahmud Qoshg'ariyning** XI asrda yozgan “Devonu lug'atit-turk”, shuningdek, XVI asrda Usmonli turk tilida yaratilgan “Abushqa” lug'ati misol bo'la oladi."*

![4-so'rov natijasi](docs/screenshots/04_query_devonu_lugat.jpg)

---

### 5-so'rov: `"intonatsiya nima"`
- **✨ Aniq javob:** **`nutqning ritmik va ohangdor tarkibiy qismlarining majmui`** (`4R83AzTj8NdPaQP.pdf` · `81-bet`)
- **Top-1 natija:** `4R83AzTj8NdPaQP.pdf` — `81-bet` — **`100.0%` o'xshash**
- **Topilgan matn parchasi:** *"Intonatsiya lotincha “intonatio” so'zidan kelib chiqqan bo'lib, bu “baland ovoz bilan talaffuz qilish” degan ma'noni anglatadi. Intonatsiya – bu **nutqning ritmik va ohangdor tarkibiy qismlarining majmui**."*

![5-so'rov natijasi](docs/screenshots/05_query_intonatsiya.jpg)

---

## 5. Zaif tomonlar va kelgusida yaxshilash yo'llari

1. **Skaner qilingan (rasmli) PDF hujjatlar (OCR yo'qligi):**
   - *Hozirgi holat:* Matn qatlami bo'lmagan skaner PDF lar aniqlanadi va tushunarli xato xabari bilan `"Xato"` holatiga o'tkaziladi.
   - *Yaxshilash:* `worker` jarayoniga `Tesseract OCR` (`uzb` va `uzb_cyrl` til paketlari) yoki `PaddleOCR` qo'shib, bo'sh sahifalarni avtomatik rasmga aylantirib matnni tanib olish.
2. **Kirill va Lotin yozuvi aralash hujjatlar:**
   - *Hozirgi holat:* Tizim o'zbek lotin alifbosiga optimallashtirilgan. `multilingual-e5-base` kirill yozuvini ma'lum darajada tushunsa-da, lotincha so'rov va kirillcha PDF orasidagi cosine yaqinlik bir xil alifbodagidan biroz pastroq bo'ladi hamda kalit so'z yoritish (`<mark>`) alifbolar farq qilganda ishlamaydi.
   - *Yaxshilash:* Indekslash va qidirish oldidan kirillcha o'zbek matnini (`Ўзбекистон`, `қўшимча`) avtomatik lotin alifbosiga transliteratsiya qiluvchi qatlam qo'shish.
3. **Katta va murakkab jadvallar:**
   - *Hozirgi holat:* `PyMuPDF` matnni oddiy ketma-ketlikda ajratadi; murakkab ko'p ustunli moliyaviy jadvallarda ustun sarlavhasi bilan katak qiymati orasidagi bog'liqlik susayishi mumkin.
   - *Yaxshilash:* `PyMuPDF` (`page.find_tables()`) yoki `pdfplumber` yordamida jadvallarni Markdown jadvali ko'rinishida ajratib, har bir jadval bo'lagiga sarlavha satrini qo'shib saqlash.
4. **Sahifa chegarasida uzilib qolgan jumlalar:**
   - *Hozirgi holat:* Sahifa raqamini 100% aniq ko'rsatish talabi sababli chunklar sahifa chegarasidan o'tmaydi; agar muhim jumla bir sahifa oxirida boshlanib keyingi sahifa boshida tugasa, uning ma'nosi ikkiga bo'linadi.
   - *Yaxshilash:* Sahifalar orasida ham 20–30 so'zli overlap ruxsat berib, modelda `page_start` va `page_end` (`14–15-bet`) ko'rinishida saqlash.
5. **Cross-Encoder Reranker qo'shish:**
   - *Hozirgi holat:* Qidiruv bi-encoder (`e5-base`) va DF/IDF noyob o'zak ustamasi asosida Top-10 natijani tartiblaydi.
   - *Yaxshilash:* Birinchi bosqichda Top-30 nomzodni tez ajratib olib, ikkinchi bosqichda `BAAI/bge-reranker-v2-m3` cross-encoder modeli orqali so'rov va matnni birgalikda chuqur solishtirib Top-10 ni qayta tartiblash.
6. **O'zbek tili morfologiyasi va takrorlanuvchi sahifa kolontitullari (headers/footers):**
   - *Hozirgi holat:* Qo'shimchalarni qirqishda qoidaga asoslangan suffiks ro'yxati ishlatiladi, shuningdek ilmiy jurnallardagi har betda takrorlanadigan `ISSN / Jurnal nomi` sarlavhalari birinchi bo'lak ichiga kirib qoladi.
   - *Yaxshilash:* Takrorlanuvchi kolontitullarni sahifalararo avtomatik tozalash va to'liq o'zbek morfologik lemmatizerini qo'shish.
