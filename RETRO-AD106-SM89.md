# Ретроспектива оптимизации Tundra под Ada (`sm_89`) / RTX 4060 Ti 16 ГБ (AD106)

**Дата:** 2026-12-27 — 2026-12-28  
**Стенд (`srv-test`):** Windows 11 Pro, Intel Core i5-12500 (Alder Lake 6P/12T, AVX2 + AVX-VNNI, без AVX-512), 64 ГБ RAM, NVIDIA RTX 4060 Ti 16 ГБ (AD106, `sm_89`, 34 SM, шина 128-bit / 288 ГБ/с, 32 МиБ L2, PCIe 4.0 x8 ~13 ГБ/с), драйвер 610.88, CUDA 12.8.93.  
**Модель:** `Swift-Qwen4-35B-A3B` (`GSQ-RCO IQ3_XXS`, `prepared079`, 10 240 экспертов), INT8 KV, `temperature=0`, MTP4 (Dec-7) и DFlash2 (`Q4_0-sel4`).  
**Форк:** `Realmagnum/Tundra`, ветка `ad106-sm89-opt` (база `ea68b7c7`, финал `6224ff3fd`).  
**Собранный рантайм:** `D:\AI\runtimes\tundra-sm89-opt\tundra.exe` (SHA-256 `65FBA95097EDA8ADAC3DDF7346F842EF40255E702334B3913D5A30D80E490292`).  
**Сырые логи и прогоны:** `D:\AI\evidence\benchmark-models\SWIFTQWEN4\20261227-tundra-sm89\`.

---

## 1. Итоговые цифры по итерациям

| Сценарий (`SWIFTQWEN4`) | Strata (база) | Tundra v0.1.0 (`sm_86`) | Iter 0 (env + профили на v0.1.0) | Iter 1 (`sm_89` + `WMT=16`) | Iter 2 (`RTX30_Q4` fast + AD106) | **Iter 3 / Финал (`tundra-sm89-opt`)** |
|---|---:|---:|---:|---:|---:|---:|
| **247K MTP4** (`steps-full.json`) | 93,75 с (99,8 t/s, 1 прох.) | 167,97 с (106,7 t/s, **2 прох.**) | **92,03 с** (108,7 t/s, 1 прох.) | **91,81 с** (109,9 t/s, 1 прох.) | 179,02 с (**2 прох., откат**) | **92,91 с (110,6 t/s, 1 прох.)** |
| **52K MTP4** (`steps-64k.json`) | 20,16 с (100,7 t/s) | 17,09 с (110,2 t/s, 300 ток.) | — | — | — | **19,32 с (113,7 t/s, 462 ток.)** |
| **DFlash2 `code-edit`** (4 739 ток.) | 21,14 с (301,7 t/s) | 21,39 с (299,7 t/s) | **15,53 с** (340,8 t/s) | **15,34 с** (344,8 t/s) | **15,29 с** (345,7 t/s) | **15,67 с (340,8 t/s)** |
| **DFlash2 `json-write`** | 31,99 с (216,4 t/s, 6 502 ток.) | 17,97 с (319,0 t/s, 5 140 ток.) | 24,92 с (269,0 t/s, 6 295 ток.) | 24,94 с (269,0 t/s, 6 283 ток.) | 24,75 с (271,7 t/s, 6 295 ток.) | **16,44 с (346,4 t/s, 5 140 ток., JSON OK)** |
| **DFlash2 `diff-edit`** (263 ток.) | 3,64 с (151,5 t/s) | 3,32 с (178,3 t/s) | **2,78 с** (208,2 t/s) | 2,91 с (198,1 t/s) | 2,88 с (202,6 t/s) | **2,99 с (190,3 t/s)** |
| **DFlash2 Agent сумма** | 56,77 с | 42,69 с | 43,23 с | 43,18 с | 42,92 с | **35,09 с (−17,8% к v0.1.0 / −38,2% к Strata)** |
| **MTP4 `code-edit`** (4 739 ток.) | 20,93 с (249,2 t/s) | 19,19 с (274,4 t/s) | **18,69 с** (279,3 t/s) | — | — | **16,77 с (316,8 t/s)** |
| **MTP4 `json-write`** (6 295 ток.) | 36,77 с (180,0 t/s) | 27,53 с (243,7 t/s) | **20,39 с** (275,0 t/s, 5 140 ток.) | — | — | **25,23 с (268,5 t/s, JSON OK)** |
| **MTP4 `diff-edit`** | 3,14 с (147,8 t/s) | 2,79 с (170,1 t/s) | 3,05 с (174,8 t/s) | — | — | **3,21 с (189,8 t/s, 276 ток.)** |
| **MTP4 Agent сумма** | 60,84 с | 49,52 с | **42,13 с** | — | — | **45,21 с (−8,7% к v0.1.0 / −25,7% к Strata)** |
| **Качество (`steps-quality.json`, `score.py`)** | **5/6 PASS (12,3 с)** (`r6`: 36 vs 35) | **5/6 PASS (12,6 с)** (`r6`: 36 vs 35) | — | — | — | **5/6 PASS (9,7 с, −23,0% к v0.1.0)** |

> **Оговорки по wall-time в таблице выше:**
> - **247K (`167,97 → 92,91 с`):** основной выигрыш к v0.1.0 (`−44,7%`) — устранение регрессии 2-го прохода; относительно Strata (`93,75 с`, 1 проход) выигрыш по времени составил `−0,9%` при росте скорости decode на `+10,8%` (`99,8 → 110,6 t/s`).
> - **52K (`17,09 → 19,32 с`, `+13,0%` wall-time к v0.1.0):** время выросло из-за длины ответа (`300 → 462` токенов после отключения `W8A8`); при сопоставимой длине со Strata (`454` ток., `20,16 с`) форк быстрее на `−4,2%`.
> - **MTP4 `diff-edit` (`2,79 → 3,21 с`, `+15,1%` wall-time к v0.1.0):** скорость decode выросла (`170,1 → 189,8 t/s`), но итоговое время ответа увеличилось на `+0,42 с` (`276` токенов и накладные расходы короткого ответа).

---

## 2. Матрица гипотез: что сработало (Позитив) и что не сработало / сломалось (Негатив)

### Подтверждённые позитивные гипотезы (оставлены в финале)

| # | Гипотеза / изменение | Механизм | Фактический результат на `srv-test` | Применимость по VRAM (8–32 ГБ) |
|---|---|---|---|---|
| **P1** | Отключить `STRATA_PF_GEMM_W8A8=1` в дефолтах `Ada` (`nv_defaults.cpp`) | Per-row INT8 prefill GEMM сдвигает логиты на длинном контексте (уже было отключено на `sm_86` по `#10804`), пробивая лимит 512 токенов рассуждений и вызывая 2-й проход | **247K: 167,97 с (2 прохода) → 92,03 / 92,91 с (1 проход, `rsn=437..444`)**. Потеря скорости prefill составила всего ~5% (`3 105 → 2 930 tok/s`), выигрыш по времени ответа **−44,7%** | **Все (8–32 ГБ)** |
| **P2** | `CUDA_MODULE_LOADING=LAZY` + снятие ручного `--expert-cache 7000 --expert-cache-per-layer` + `qwen4_strp_ranks.bin` + `--ple-io ram` + `--resident-budget-gib 12` | EAGER-загрузка CUDA-модулей съедает ~250–300 МиБ VRAM до расчёта кэша экспертов; старый `expert-profile-balanced-40x256.bin` (`2d2b771d…`) оказался **некалиброванным равномерным профилем** | Резидентные эксперты выросли **8 789 → 9 110** (247K, hit rate **99,4%**) и **8 000 → 9 440** (DFlash2, hit rate **99,8–99,9%**). DFlash2 `code-edit`: **21,39 → 15,53 с** (+13,7% decode) | **Критично для 8, 12, 16 ГБ**; на 20–32 ГБ освобождает VRAM под длинный KV (256K–1M) |
| **P3** | Включить `STRATA_CPU_IQ_ALL_EXACT1=1` в дефолтах `Ada` | На `sm_86` флаг был включён, на `sm_89` забыт. Направляет одиночные CPU-промахи `IQ3_XXS` в `vnni::gu_ggml_one<18>` (аппаратный AVX-VNNI на Alder Lake) | Побитово-точно ускоряет CPU-промахи на 6-ядерном i5-12500; без регрессий точности | **Полезно для 8, 12, 16 ГБ** (спилл); no-op для 20–32 ГБ |
| **P4** | Разблокировать `STRATA_RTX30_Q4_EXACT=1` для дискретных `sm_89` (`rtx30_q4.hpp`, `rtx30_firstuse.hpp`) | Включает авто-`CUDA_MODULE_LOADING=LAZY`, синхронный прогрев cuBLAS до `cudaHostRegister`, `GRAPH_PRIO`, `DF_PLE`, `Rtx30SpecSelector` без lossy-путей | Прогрев cuBLAS **1 002 мс → 111–141 мс** (~8× быстрее старт); 247K decode вырос **108,7 → 111,1 tok/s** (1 проход); DFlash2 `json-write` достиг **346,4 tok/s** (16,44 с, валидный JSON) | **Все (8–32 ГБ)**: на 8–16 ГБ экономит VRAM и учитывает spill, на 20–32 ГБ ускоряет старт и decode |
| **P5** | Сборка с `STRATA_WINDOW_MAX_T=16` + **фикс `lookup_default.hpp`** | В `lookup_default.hpp` дефолтный `--lookup-max-t 12` был привязан к `narrow_window` (`WMT=8`). Разрешение `12` для широких CUDA-сборок (при сохранении `0` для HIP/Metal) | MTP4 `code-edit`: **243,4 → 316,8 tok/s** (21,27 → 16,77 с, **+30,2%**) и восстановление валидного JSON на `json-write` (`268,5 tok/s`, 6 295 ток.) | **Все CUDA (8–32 ГБ)** при `STRATA_WINDOW_MAX_T >= 12` |
| **P6** | Снятие `AD102`-ограничения (`114 SM / 72 MiB L2`) в `ad102_b6_on()` → `l2CacheSize >= 30 MiB` + калибровка `MMVQ_IL` (`kIlRows_89` / `kIlRows58_89`) на AD106 | Ядро `ad102_b6_kernel` запускается по `n_out/2` (не зависит от 114 SM) и использует 32 МиБ L2 на 4060 Ti; калибровка `mmvq_il_parity` нашла оптимальные `rows/warp` для `Q4_K`/`Q5_K`/`Q6_K`/`Q3_K` | Дало чистый прирост на `iter1 → iter2 → final` без сдвига 247K и без деградации качества | `ad102_b6`: **8–32 ГБ** с L2 ≥ 32 МиБ (4060 Ti и выше); `MMVQ_IL` AD106 в апстрим-PR выделять под отдельный ключ `sms <= 36`, чтобы не трогать 4070/4080/4090 |
| **P7** | Расширить `adapt_fetch_default_card` для `sm_89` с 13 до 16 GiB | Выравнивает `sm_89` с `sm_120` (5060 Ti 16 ГБ): спиллящие 8/12/16 ГБ карты получают `STRATA_ADAPT_FETCH=2`, 20/24/32 ГБ сохраняют `STRATA_VERIFY_DEVICE_HITS=1` | При `--resident-budget-gib 12` движок корректно отключает `ADAPT_FETCH` сам; полезно для режимов `--mmap-experts` / малого RAM-бюджета | **8, 12, 16 ГБ** (20–32 ГБ не затронуты) |

### Негативные результаты, регрессии и ловушки (откачены или исправлены)

| # | Гипотеза / проблема | Что пошло не так | Вывод и действие |
|---|---|---|---|
| **N1** | **Чистая пересборка `86-real → 89-real` сама по себе** | На одинаковых флагах (`iter0 → iter1`) дала всего **~0,5–1,5%** (`code-edit` 15,53 → 15,34 с, `247K` 92,03 → 91,81 с) | Пересборка под `sm_89` нужна в основном ради `STRATA_WINDOW_MAX_T=16`, `STRATA_PORTABLE=OFF` и локальных патчей — сама смена SASS `86→89` чудес не творит |
| **N2** | **Включение `STRATA_RTX30_Q4=1` (FAST lossy mode) в дефолтах `Ada` (Iter 2)** | В `iter2-247k` вернулась регрессия 247K: **2 прохода, `finish_reason=length`, 179,02 с** (`rsn=529`) | В дефолтах `Ada` использовать **только `STRATA_RTX30_Q4_EXACT=1`**; FAST-режим оставить строго opt-in |
| **N3** | **Пачка флагов `AD102_B6_EXTRA=1`, `AD102_GDN_COMMIT=1`, `MMVQ_IL_86Q=1`, `ATTN_PF=1`, `UC_SWZ=1`, `Q8_V70=1` (Iter 3)** | Бисекция на 247K (`exactonly` **91,88 с / 1 проход** vs `groupA` **178,36 с / 2 прохода**) доказала, что сдвиг даёт именно группа `AD102_B6_EXTRA` / `AD102_GDN_COMMIT` / `MMVQ_IL_86Q` | Все 6 флагов удалены из дефолтов `Ada` (оставлены opt-in) |
| **N4** | **`STRATA_WINDOW_MAX_T=16` без правки `lookup_default.hpp`** | На `final-agent-mtp4` пропало 12-токенное lookup-окно (`narrow_window == false` → `default_lookup_max_t() == 0`), скорость MTP4 упала с 279 до 243 tok/s, а в `json-write` пропал ключ `"content":` | Исправлено в `lookup_default.hpp` (`fef1f4c11`); MTP4 сразу вырос до **316,8 tok/s**, JSON стал валидным |
| **N5** | **`mmvq_il_parity` на `IQ4_XS`** | `mmvq_il_parity --bench --emit-table` выдал `FAIL` на `IQ4_XS` (отличия битов даже при `rows=0`), при этом `Q4_K`/`Q5_K`/`Q6_K`/`Q3_K` прошли чисто | Ячейки `IQ4_XS` в `kIlRows_89` и `kIlRows58_89` намеренно оставлены без изменений |
| **N6** | **Инфраструктурные грабли Windows/PowerShell на `srv-test`** | 1) `serve_bench.py` шлёт `CTRL_BREAK_EVENT` группе процессов при остановке сервера → обёртка PowerShell (`run_series.ps1`) провалилась в интерактивный отладчик `[DBG]:`. 2) На диске `C:\` всего 4 ГБ свободно — сборку и `TEMP`/`TMP` обязательно выносить на `F:\` | Запускать `serve_bench.py` отдельными вызовами; сборку держать в `F:\_AI\build\tundra-sm89` с `TEMP=F:\_AI\tmp` |

---

## 3. План апстрим-PR в `alesha-pro/Tundra` (универсальных для 8–32 ГБ VRAM)

На базе актуального `upstream/main` (`e7695b1cb`, где автор уже починил переиспользование KV между проходами `reasoning_budget` и авто-миграцию некалиброванного профиля):

1. **PR #5 (`pr/lookup-default-cuda-wide`)** — https://github.com/alesha-pro/Tundra/pull/5 — `[Engine] Preserve default --lookup-max-t 12 on wide CUDA builds (STRATA_WINDOW_MAX_T >= 12)` (`lookup_default.hpp`, `generate.cpp`, `lookup_default_test.cpp`).
2. **PR #6 (`pr/ada-sm89-defaults`)** — https://github.com/alesha-pro/Tundra/pull/6 — `[Engine] Fix Ada (sm_89) defaults for 8-32 GiB GPUs (disable W8A8, enable CPU_IQ_ALL_EXACT1, 16 GiB ADAPT_FETCH)` (`nv_defaults.cpp`, `nv_defaults_test.cpp`, `adapt_fetch_default_test.cpp`).
3. **PR #7 (`pr/ada-sm89-rtx30-exact`)** — https://github.com/alesha-pro/Tundra/pull/7 — `[Engine] Enable bit-exact STRATA_RTX30_Q4_EXACT on discrete Ada (sm_89) GPUs` (`rtx30_q4.hpp`, `rtx30_firstuse.hpp`, `rtx30_switch_test.cpp`, `nv_defaults.cpp`, `nv_defaults_test.cpp`).
4. **PR #8 Draft (`pr/ada-sm89-preset-and-mmvq`)** — https://github.com/alesha-pro/Tundra/pull/8 — `[Engine] Add native ada-89 CMake preset and Ada L2 / AD106 MMVQ_IL tuning` (`CMakePresets.json`, `native_mmvq.cu` с отдельным ключом `890` для `sms <= 36`).
