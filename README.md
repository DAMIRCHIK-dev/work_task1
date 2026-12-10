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

### Testlarni ishga tushirish

Ishlab turgan konteyner ichida barcha testlarni tekshirish:

```bash
docker compose exec web pytest -v
```

---

## 2. Qanday yondashuv tanlandi va nima uchun?

### Nima uchun oddiy kalit so'z (keyword / `ILIKE`) qidiruvi emas?
1. **Sinonimiya va parafraza:** Foydalanuvchi *"ish haqi qanday hisoblanadi"* deb qidirganda, hujjatda *"mehnatga haq to'lash miqdori va tartibi"* yoki *"oylik maoshni belgilash"* deb yozilgan bo'lishi mumkin. Oddiy kalit so'z qidiruvi aniq so'z topilmasa `0` natija qaytaradi; vektorli semantik qidiruv esa jumlalarning ma'nosini 768 o'lchamli vektor fazoda solishtiradi.
2. **O'zbek tilining agglyutinativ tabiati:** O'zbek tilida so'z o'zagiga ko'plab qo'shimchalar ulanadi (*hisob → hisoblanadi, hisoblash, hisob-kitobidan*). Ko'p tilli transformer modeli bir o'zakli va yaqin ma'noli shakllarni bitta semantik sohaga joylashtiradi.

### Asosiy texnik qarorlar
- **Embedding modeli — `intfloat/multilingual-e5-base`:**
  - 100 ta tilda (jumladan o'zbek tilida) contrastive learning asosida o'qitilgan ochiq manbali model (768 o'lcham). CPU serverda ham tez ishlaydi va bepul (API kalit talab qilmaydi).
  - E5 arxitekturasi talabiga muvofiq, hujjat bo'laklariga `"passage: "` va foydalanuvchi so'roviga `"query: "` prefiksi avtomatik qo'shiladi.
  - Model nomi `EMBEDDING_MODEL` muhit o'zgaruvchisi orqali sozlanadi (masalan, `BAAI/bge-m3` modeliga o'tish uchun `.env` da `EMBEDDING_MODEL=BAAI/bge-m3` va `EMBEDDING_DIM=1024` berib qayta build qilish kifoya — prefikslar model oilasiga qarab avtomatik moslashadi).
  - Model har bir HTTP so'rovda qayta yuklanmasligi uchun jarayon darajasida thread-safe **Singleton** (`services/embedding.py`) orqali faqat bir marta xotiraga yuklanadi.
- **Ma'lumotlar bazasi va Vektor indeksi — `PostgreSQL + pgvector` (HNSW):**
  - Alohida tashqi vektor baza (Milvus/Qdrant) qo'shib tizimni murakkablashtirmasdan, hujjatlar metama'lumoti va vektorlar yagona `pgvector/pgvector:pg16` bazada saqlanadi. Hujjat o'chirilganda `ON DELETE CASCADE` uning barcha bo'laklari va vektorlarini bitta tranzaksiyada toza o'chiradi.
  - Indeks sifatida IVFFlat o'rniga **HNSW** (`vector_cosine_ops`, `m=16`, `ef_construction=64`) tanlandi. Sababi: IVFFlat indeks yaratilayotganda jadvalda oldindan minglab vektorlar bo'lishini (klaster markazlarini o'qitishni) talab qiladi; bo'sh bazada `migrate` bajarilganda HNSW darhol to'g'ri ishlaydi va yangi PDF lar dinamik yuklanganda ham yuqori aniqlikni (recall) saqlaydi.
- **Matn ajratish va O'zbek matnini normallashtirish (`PyMuPDF` + `normalization.py`):**
  - `PyMuPDF` (`fitz`) har bir PDF faylni **sahifama-sahifa** o'qiydi, natijada har bir bo'lakning aniq bet raqami saqlanib qoladi. Agar PDF skaner qilingan rasm bo'lib, unda matn ajralmasa, hujjat `"Xato"` statusiga o'tkaziladi va *"PDF ichida matn topilmadi (skaner qilingan bo'lishi mumkin)"* sababi ko'rsatiladi.
  - O'zbek lotin PDF larida `o'`, `g'` va tutuq belgisi (`'`) turli shriftlarda 10 dan ortiq har xil Unicode belgilari (`‘`, `’`, `ʻ`, `ʼ`, `` ` ``, `´`, `ʹ`, `′`) bilan yoziladi. `normalize_uzbek_text()` barcha variantlarni yagona `'` belgisiga keltiradi, satr ko'chirishdagi bo'g'in tirelarini (`hisob-\nlanadi` → `hisoblanadi`) tiklaydi (sonli tartib tirelarini, masalan `154-modda`, saqlagan holda) va ortiqcha bo'shliqlarni tozalaydi. Bu amal ham hujjat matniga, ham qidiruv so'roviga bir xil qo'llanadi.
- **Sahifa chegarasini buzmaydigan Chunking (`services/chunking.py`):**
  - Har bir sahifa matni alohida **~150–250 so'zli** bo'laklarga **~30 so'zli overlap** bilan ajratiladi (`[150..250]` oralig'ida imkon qadar gap tugash nuqtasiga moslab kesiladi).
  - Bo'laklar **hech qachon sahifa chegarasidan o'tmaydi**, shuning uchun natijada ko'rsatilgan sahifa raqami har doim 100% aniq bo'ladi; 30 so'zli overlap esa bo'lak chegarasiga tushib qolgan fikr uzilib qolmasligini ta'minlaydi.
- **Fon rejimidagi qayta ishlash (`worker`) va Gibrid qidiruv (Bonus):**
  - Foydalanuvchi 6–7 ta yirik PDF yuklaganda veb-so'rov qotib qolmasligi uchun `web` konteyneri fayllarni tekshirib `pending` holatda bazaga yozadi va darhol javob qaytaradi. Alohida `worker` konteyneri (`python manage.py process_documents`) Celery yoki Redis talab qilmasdan PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` mexanizmi bilan fayllarni fonda qayta ishlaydi.
  - Vektorli qidiruvga qo'shimcha ravishda PostgreSQL GIN Full-Text Search (`simple` + o'zbek o'zak prefikslari) yordamida **gibrid baholash** va topilgan so'zlarni matn parchasida `<mark>` tegi bilan ajratib ko'rsatish qo'shilgan.

---

## 3. O'xshashlik foizi qanday hisoblanadi?

1. **Xom cosine o'xshashlik ($s_{\text{cos}}$):**
   Barcha embedding vektorlar birlik uzunlikka ($L_2 = 1$) normallashtirilgan. `pgvector` ning `CosineDistance` operatori $d = 1 - \cos(\theta) \in [0, 2]$ masofani qaytaradi, bundan xom cosine o'xshashlik olinadi:

   $$s_{\text{cos}} = 1 - d$$

2. **Gibrid kalit so'z ustamasi ($s_{\text{eff}}$):**
   Agar gibrid qidiruv yoqilgan bo'lsa (`HYBRID_KEYWORD_WEIGHT` = $\beta$, standart qiymati `0.03`), PostgreSQL `SearchRank` qiymati $r \ge 0$ dan normallashtirilgan kalit so'z mosligi $s_{\text{kw}} = \min\left(1,\; \frac{r}{r + 0.1}\right) \in [0, 1]$ hisoblanadi va xom cosine qiymatiga kichik qo'shimcha ustama sifatida qo'shiladi:

   $$s_{\text{eff}} = \min\left(1.0,\; s_{\text{cos}} + \beta \cdot s_{\text{kw}}\right)$$

   *(Agar so'rov va matn birorta ham umumiy so'zga ega bo'lmasa, $s_{\text{kw}} = 0$ bo'ladi va $s_{\text{eff}} = s_{\text{cos}}$ — sof semantik natijaga hech qanday jarima qo'llanmaydi. $\beta = 0$ qilinsa, sof vektor qidiruv ishlaydi.)*

3. **Min-Max kalibrlash formulasi (`0–100%`):**
   `intfloat/multilingual-e5-base` modelining contrastive o'qitish geometriyasi tufayli cosine qiymatlar `[0, 1]` bo'ylab tekis tarqalmasdan, tor **`~0.68 – 0.92`** oralig'ida siqilgan bo'ladi (hatto o'zaro aloqasiz ikkita o'zbekcha gap ham `~0.68–0.72` cosine chiqaradi). Shu bois inson uchun tushunarli foiz olish maqsadida chiziqli **Min-Max kalibrlash** qo'llanadi:

   $$\text{Foiz (\%)} = \text{clip}\left(\frac{s_{\text{eff}} - s_{\min}}{s_{\max} - s_{\min}} \times 100,\; 0,\; 100\right)$$

   Bu yerda standart chegaralar:
   - $s_{\min} = 0.68$ (`SIMILARITY_MIN_SCORE` — shovqin ostonasi, `0%` va undan past qiymatlar `0.0%` ga tenglanadi);
   - $s_{\max} = 0.92$ (`SIMILARITY_MAX_SCORE` — juda kuchli / aynan mos kelish ostonasi, `100.0%` ga tenglanadi).

   Misol uchun:
   - $s_{\text{eff}} = 0.68 \implies 0.0\%$
   - $s_{\text{eff}} = 0.80 \implies 50.0\%$
   - $s_{\text{eff}} = 0.86 \implies 75.0\%$
   - $s_{\text{eff}} = 0.90 \implies 91.7\%$

   Xom cosine qiymati (`raw_similarity`, $s_{\text{cos}}$) yo'qotilmaydi: u `SearchResult` obyektida alohida maydon sifatida saqlanadi va veb-interfeysda foiz nishoni ustiga sichqoncha olib borilganda (tooltip) ko'rinadi.

---

## 4. Test so'rovlari va natijalar

> **Izoh:** Quyida tizimni haqiqiy o'zbek tilidagi PDF hujjatlarda sinash uchun 5 ta test so'rovi va `docs/screenshots/` katalogidagi skrinshot joylari tayyorlab qo'yilgan. Hujjatlarni yuklagach, haqiqiy skrinshotlarni `docs/screenshots/` ichiga joylashtiring va jadvaldagi placeholder kataklarini haqiqiy chiqqan natijalar bilan to'ldiring.

### Yuklangan hujjatlar ro'yxati sahifasi
![Yuklangan hujjatlar sahifasi](docs/screenshots/00_documents.png)

---

### 1-so'rov (Sinonim / parafraza qidiruvi): `"ish haqi qanday hisoblanadi"`
- **Tekshirilayotgan holat:** So'rovda *"ish haqi"* deyilgan bo'lsa-da, *"mehnatga haq to'lash"*, *"oylik maosh"* yoki *"tarif stavkasi"* haqidagi bo'laklarni topish.
- **Eng yuqori natija:** `[FAYL_NOMI.pdf]` — `[BET]`-bet — **`[XX.X]%`** (`cos: [0.XXXX]`)
- **Topilgan matn parchasi:** `[HAQIQIY NATIJA MATN PARCHASINI SHU YERGA QO'YING]`

![1-so'rov natijasi](docs/screenshots/01_query_1.png)

---

### 2-so'rov (Tushuncha va muddat qidiruvi): `"xodim har yilgi mehnat ta'tiliga qachon chiqishi mumkin"`
- **Tekshirilayotgan holat:** Savol shaklidagi tabiiy jumladan ta'til berish muddati va tartibi yozilgan moddani topish.
- **Eng yuqori natija:** `[FAYL_NOMI.pdf]` — `[BET]`-bet — **`[XX.X]%`** (`cos: [0.XXXX]`)
- **Topilgan matn parchasi:** `[HAQIQIY NATIJA MATN PARCHASINI SHU YERGA QO'YING]`

![2-so'rov natijasi](docs/screenshots/02_query_2.png)

---

### 3-so'rov (Apostrof farqlari tekshiruvi): `"o‘qituvchilar va ta’lim muassasalari huquqlari"`
- **Tekshirilayotgan holat:** So'rovda egri apostroflar (`o‘`, `ta’`) kiritilganda ham normallashtirish orqali har qanday shriftdagi PDF matni bilan to'g'ri moslashish.
- **Eng yuqori natija:** `[FAYL_NOMI.pdf]` — `[BET]`-bet — **`[XX.X]%`** (`cos: [0.XXXX]`)
- **Topilgan matn parchasi:** `[HAQIQIY NATIJA MATN PARCHASINI SHU YERGA QO'YING]`

![3-so'rov natijasi](docs/screenshots/03_query_3.png)

---

### 4-so'rov (Jarayon / sabab qidiruvi): `"shartnomani muddatidan oldin bekor qilish shartlari"`
- **Tekshirilayotgan holat:** Umumiy ma'nodagi ibora orqali shartnomani tugatish yoki bekor qilish bandlarini topish.
- **Eng yuqori natija:** `[FAYL_NOMI.pdf]` — `[BET]`-bet — **`[XX.X]%`** (`cos: [0.XXXX]`)
- **Topilgan matn parchasi:** `[HAQIQIY NATIJA MATN PARCHASINI SHU YERGA QO'YING]`

![4-so'rov natijasi](docs/screenshots/04_query_4.png)

---

### 5-so'rov (Aniq atama / gibrid qidiruv): `"soliq stavkasi va imtiyozlar"`
- **Tekshirilayotgan holat:** Vektorli ma'no + PostgreSQL Full-Text gibrid ustamasi va `<mark>` so'z yoritilishi ishlashini tekshirish.
- **Eng yuqori natija:** `[FAYL_NOMI.pdf]` — `[BET]`-bet — **`[XX.X]%`** (`cos: [0.XXXX]`)
- **Topilgan matn parchasi:** `[HAQIQIY NATIJA MATN PARCHASINI SHU YERGA QO'YING]`

![5-so'rov natijasi](docs/screenshots/05_query_5.png)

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
   - *Hozirgi holat:* Qidiruv bi-encoder (`e5-base`) va PostgreSQL FTS ballari asosida Top-10 natijani tartiblaydi.
   - *Yaxshilash:* Birinchi bosqichda Top-30 nomzodni tez ajratib olib, ikkinchi bosqichda `BAAI/bge-reranker-v2-m3` cross-encoder modeli orqali so'rov va matnni birgalikda chuqur solishtirib Top-10 ni qayta tartiblash (aniqlikni sezilarli oshiradi).
6. **O'zbek tili uchun maxsus morfologik stemmer:**
   - *Hozirgi holat:* PostgreSQL tarkibida tayyor o'zbek til lug'ati yo'qligi sababli gibrid qidiruvda `simple` konfiguratsiya va prefiks qidiruvi ishlatilgan.
   - *Yaxshilash:* O'zbek tilidagi qo'shimchalarni aniq qirquvchi lemmatizer/stemmer integratsiya qilish.
