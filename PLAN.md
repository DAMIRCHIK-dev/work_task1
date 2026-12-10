# PLAN.md — O'zbek tilidagi PDF hujjatlar bo'yicha semantik qidiruv tizimi

## 1. Maqsad va Arxitektura
Foydalanuvchilar o'zbek tilidagi (lotin alifbosidagi) PDF hujjatlarni yuklaydi va tabiiy tilda so'z, ibora yoki jumla kiritib, barcha tayyor hujjatlar ichidan ma'nosi eng yaqin bo'lgan **Top-10** matn parchalarini oladi.

Tizim 3 ta Docker konteynerdan iborat (`docker compose up --build` orqali bitta buyruq bilan ishga tushadi):
- **`db`** (`pgvector/pgvector:pg16`): PostgreSQL ma'lumotlar bazasi va `vector` kengaytmasi (cosine masofa + HNSW indeksi).
- **`web`** (Django 5 + Gunicorn + WhiteNoise): Hujjatlarni yuklash/o'chirish va semantik qidiruv veb-interfeysi.
- **`worker`** (`python manage.py process_documents`): Yuklangan (`pending`) PDF hujjatlarni fonda o'qiydigan, bo'laklaydigan va vektorlashtiradigan alohida jarayon (yuklash so'rovini bloklamaslik uchun).

Embedding modeli (`intfloat/multilingual-e5-base`) **Docker build** vaqtida `/opt/hf_cache` ichiga yuklab olinadi va ish vaqtida `HF_HUB_OFFLINE=1` bilan to'liq oflayn ishlaydi.

---

## 2. Ma'lumotlar Modeli (`documents/models.py`)
1. **`Document`**:
   - `file` (`FileField`), `original_filename` (`CharField`), `file_size` (`PositiveBigIntegerField`)
   - `status`: `pending` / `processing` (UI da: **"Tayyorlanmoqda"**), `ready` (**"Tayyor"**), `failed` (**"Xato"**)
   - `error_message` (`TextField`), `page_count` (`PositiveIntegerField`), `created_at`, `updated_at`
2. **`DocumentChunk`**:
   - `document` (`ForeignKey` -> `Document`, `on_delete=CASCADE`)
   - `page_number` (`PositiveIntegerField`, 1-dan boshlanadi)
   - `chunk_index` (`PositiveIntegerField`)
   - `text` (`TextField`, normallashtirilgan matn parchasi)
   - `embedding` (`VectorField`, default `768` o'lcham; `EMBEDDING_DIM` orqali sozlanadi)
   - Indekslar: `HnswIndex` (`vector_cosine_ops`) — bo'sh jadvalda ham darhol ishlaydi (IVFFlat kabi oldindan ma'lumot talab qilmaydi), hamda `(document, page_number, chunk_index)` B-tree indeksi.

---

## 3. Biznes Mantiq (`services/`)
- **`services/normalization.py`**: O'zbek lotin matnini normallashtirish — barcha apostrof turlarini (`o‘`, `oʻ`, `o’`, ``o` ``, `g‘`, `ta’lim`) yagona standart `'` belgisiga keltirish, satr ko'chirishdagi tirelarni (`hisob-\nlanadi` -> `hisoblanadi`) tiklash va ortiqcha bo'shliqlarni tozalash. Ham hujjatlarga, ham qidiruv so'roviga bir xil qo'llanadi.
- **`services/pdf_extraction.py`**: PyMuPDF (`fitz`) yordamida PDF faylni sahifama-sahifa o'qish va sahifa raqamini saqlab qolish. Agar barcha sahifalarda matn bo'sh bo'lsa (skaner qilingan PDF), `"PDF ichida matn topilmadi (skaner qilingan bo'lishi mumkin)"` xatosi qaytariladi.
- **`services/chunking.py`**: Har bir sahifa matnini **~150–250 so'zli** bo'laklarga **~30 so'zli overlap** bilan ajratish (gap chegaralarini imkon qadar saqlagan holda va **hech qachon sahifa chegarasidan o'tmasdan**).
- **`services/embedding.py`**: Jarayon davomida modelni faqat bir marta yuklaydigan **Singleton** (`SentenceTransformer`). Model nomi `EMBEDDING_MODEL` env o'zgaruvchisi orqali boshqariladi (`intfloat/multilingual-e5-base` -> `BAAI/bge-m3`). E5 modellari uchun avtomatik `"passage: "` va `"query: "` prefikslarini qo'shadi va birlik uzunlikka normallashtiradi (`normalize_embeddings=True`).
- **`services/search.py`**:
  - Barcha `ready` hujjat bo'laklari bo'yicha `pgvector` cosine masofasi + PostgreSQL full-text (`simple` + prefiks) gibrid kalit so'z ustamasi asosida Top-10 qidiruv.
  - E5 modelining siqilgan cosine diapazoni (`[0.68, 0.92]`) min-max kalibrlash formulasi orqali tushunarli `0–100%` shkalaga o'tkaziladi (xom cosine qiymati ham saqlanadi).
  - Topilgan matn parchasida so'rovdagi mos so'zlar xavfsiz `<mark>` tegi bilan ajratib ko'rsatiladi.

---

## 4. Qadam-baqadam Ish Rejasi (Git Commitlar)
1. **Step 1**: `PLAN.md`, Django loyiha skeleti, `Dockerfile` (oflayn model bilan) va `docker-compose.yml` (`db`, `web`, `worker`).
2. **Step 2**: `Document` va `DocumentChunk` modellari (`pgvector` + HNSW), PDF yuklash (validatsiya bilan), hujjatlar ro'yxati va fayllarni bo'laklari bilan birga o'chirish.
3. **Step 3**: PyMuPDF orqali sahifama-sahifa matn ajratish, o'zbek matnini normallashtirish va sahifa chegarasini buzmaydigan chunking xizmatlari.
4. **Step 4**: Singleton embedding xizmati, `process_documents` fon worker buyrug'i va hujjat statuslarini yangilash (`Tayyorlanmoqda` -> `Tayyor` / `Xato`).
5. **Step 5**: Semantik + gibrid qidiruv xizmati, o'xshashlik foizi kalibrlashi, so'zlarni ajratib ko'rsatish va o'zbek tilidagi qidiruv/natijalar sahifasi.
6. **Step 6**: Avtomatlashtirilgan testlar (`pytest`): normallashtirish, chunking (sahifa chegaralari), qidiruv tartibi va o'xshashlik foizi hisob-kitobi.
7. **Step 7**: O'zbek tilidagi to'liq `README.md`, skrinshot placeholderlari (`docs/screenshots/`) va yakuniy tozalash.
