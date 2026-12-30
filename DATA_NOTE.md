# Day 3 Data Note — Spend It Right (EnCode · Live2.ai 2027)

> **Status:** Locked (`seed 42`, split dates, and 50 unseen creators frozen; post-freeze integrity fix disclosed in `EVALUATION_REPORT.md`). Do **not** alter split dates, random seed, or unseen creator list without mentor approval.

## 1. Source & Licence
- **Dataset:** YouNiverse — Large-Scale Channel and Video Metadata from English-Speaking YouTube (Ribeiro & West, ICWSM 2021)
- **Primary / Archive URL:** https://zenodo.org/records/4650046 (DOI: `10.5281/zenodo.4650046`)
- **Download Mirror Used:** https://huggingface.co/datasets/matcav/youniverse (`df_channels_en` + first `10` shards of `yt_metadata_en`)
- **Licence:** `CC-BY-4.0` (Creative Commons Attribution 4.0 International)
- **Compliance:** Public academic dataset; no unauthorized scraping; creator data used solely for this challenge.

## 2. Dataset Size & Challenge Minimum Check
| Requirement | Challenge Minimum | Our Dataset | Status |
| :--- | :--- | :--- | :--- |
| Creators | ≥ 300 | **500** | PASS |
| Posts per creator | ≥ 40 | **≥ 40** (capped at 300 most recent per creator in window) | PASS |
| History span | ≥ 12 months | **`2017-01-01` → `2019-10-17`** | PASS |
| Date, caption/title, result | Required | `upload_date`, `title`, **`views`** (`view_count`) | PASS |
| Follower count | 1 snapshot enough | `subscribers_cc` (snapshot at crawl date `2019-11-23`) | PASS |
| Price bands covered | ≥ 3 of 5 | **4 of 5** | PASS |
| Tracked topics (tags ≥ 20 posts) | ≥ 50 | **6606** | PASS |

### Price Band Distribution
| Band | Rate Card Tier | Creators |
| :--- | :--- | ---: |
| Band 1 | 10,000–49,999 (₹12,000/post) | 157 |
| Band 2 | 50,000–249,999 (₹40,000/post) | 139 |
| Band 3 | 250,000–999,999 (₹1,20,000/post) | 125 |
| Band 4 | 1,000,000+ (₹3,00,000/post) | 79 |

### Top Categories
- **entertainment**: 95 creators
- **gaming**: 91 creators
- **music**: 72 creators
- **people & blogs**: 52 creators
- **howto & style**: 43 creators
- **education**: 34 creators
- **science & technology**: 21 creators
- **news & politics**: 21 creators
- **sports**: 19 creators
- **comedy**: 17 creators
- **film and animation**: 12 creators
- **nonprofits & activism**: 9 creators

## 3. Single-Metric, Split Dates & Random Seed
- **Chosen Result Metric:** `views` (`view_count`), used consistently across all agents and evaluations.
- **Random Seed:** `42`
- **Crawl Date:** `2019-11-23` (single-date snapshot)
- **Anchor Date (30 days before crawl per Appendix p. 12):** `2019-10-24`
- **Snapshot Exception Statement (Appendix p. 12):** Because all results were collected on a single crawl date (`2019-11-23`), (1) a creator's follower count (`subscribers_cc`) is used **only** for the rate card and most-followed baseline—never as a model input—and (2) earlier posts published at least 7 days before the prediction date use their crawled final view counts.

| Split | Date Range | Posts |
| :--- | :--- | ---: |
| **Training** | `2017-01-01` → `2019-07-03` | 88,370 |
| **Tuning (8 weeks)** | `2019-07-04` → `2019-08-28` | 17,473 |
| **Final Test (last 8 weeks)** | `2019-08-29` → `2019-10-24` | 14,659 |
| **Total** | `2017-01-01` → `2019-10-17` | **120,502** |

## 4. Known Gaps & Limitations
1. **Historical snapshot (2017–2019) & `2019-10-03` data cliff:** YouNiverse ends densely on `2019-10-03` (only 1 post exists between `2019-10-04` and `2019-10-17`). Locked split dates (`2019-08-29` → `2019-10-24`) remain unchanged per challenge rules; future 4-week horizons on late September plan dates are truncated accordingly. Trends reflect 2017–2019 rather than 2026 platform dynamics.
2. **Single-crawl metrics:** `view_count`, `like_count`, and `subscribers_cc` were crawled once (~`2019-11-23`), not tracked at exact post+7d age. This introduces cumulative-age bias for older posts vs. newer posts.
3. **Missing Band 0 (Under 10k):** YouNiverse filtered channels to >10,000 subscribers, so Band 0 is absent (Bands 1–4 are well represented).
4. **No comments/shares counts in `yt_metadata_en`:** Comment counts live in a separate 1 GB+ table; shares and saves are not published by YouTube. Engagement rate is approximated as `likes / views`.
5. **English-only subset:** Non-English channels are excluded from `yt_metadata_en`.
6. **Past posts ≠ causal proof:** Historical performance suggests what may work; it does not prove future campaign outcomes.

## 5. Unseen Creators List (10% Random Holdout, Seed `42`)
Total held-out unseen creators: **50** (excluded from training and tuning).

| Channel ID | Name | Subscribers | Price Band | Category |
| :--- | :--- | ---: | :--- | :--- |
| `UCrVBB-ecSJdwHGYH264c6mA` | Miss Bizz | 19,345 | Band 1 | Gaming |
| `UCrWDVmLDmVCOxAs_KcslJiA` | Kids Games Video | 320,000 | Band 3 | Gaming |
| `UCrWFMDtnK6EYzxOpsedYmoQ` | ROCCOTHEGREAT | 23,100 | Band 1 | Howto & Style |
| `UCrWMk23uepWVEg3xs02dz7A` | Foods and Flavors | 669,000 | Band 3 | Howto & Style |
| `UCrWSKaQ0YVig9wMpORO3nSQ` | Meet The Greers | 249,000 | Band 2 | People & Blogs |
| `UCrZsKQXXq652czHn8XmOIEw` | Chill City | 347,566 | Band 3 | Music |
| `UCr_5BJXuTRs3IPUlpX-w5sA` | Crunchy Network | 63,600 | Band 2 | Music |
| `UCr_RedQch0OK-fSKy80C3iQ` | Oh Yum with Anna Ols... | 489,000 | Band 3 | Howto & Style |
| `UCr_vJZrBlFC2sv93QtayZAQ` | Animals DSP | 13,100 | Band 1 | People & Blogs |
| `UCraPqmcydVU-tWsAM_vpUvg` | April LaJune, copyri... | 80,000 | Band 2 | News & Politics |
| `UCrbadOtGETTy2SjVRGt6geQ` | Life Of Moco | 645,000 | Band 3 | People & Blogs |
| `UCrcf1QcPX_mHL6j0jB5ifMA` | 4TheLoveOfJoose | 174,000 | Band 2 | People & Blogs |
| `UCrcrDXK620kopfSffPxrdTA` | SermonIndex.net | 173,000 | Band 2 | Nonprofits & Activism |
| `UCrfnNPLMIHZI-wDupFVPcBA` | Mkohl40 | 75,300 | Band 2 | Gaming |
| `UCrgjVNwO0lxe3DvSoOxUNMA` | Back to the game | 36,800 | Band 1 | Gaming |
| `UCrgoTjEg8Ig9uqzZBXkUcpw` | Watersafe SwimSchool... | 174,738 | Band 2 | Film and Animation |
| `UCrhP0cueRMTjidztZj-9ZbQ` | Smurfstools Music Ti... | 20,600 | Band 1 | Entertainment |
| `UCrhb3SP2lZBgguLHIWWuHOQ` | BrickVault | 515,000 | Band 3 | Entertainment |
| `UCri8QVhjnkitqTZHoqvnr1Q` | Best Fiends | 776,000 | Band 3 | Entertainment |
| `UCrik4MK7fHh2gRNgyZOmKIg` | Texas Toast Guitars | 10,200 | Band 1 | Music |
| `UCrkQ4OlgtOQICQ4NFTExttw` | BBS TEREFAYINA | 52,400 | Band 2 | News & Politics |
| `UCrk_f67JWTLAFUZvON3PuJQ` | Spid | 27,700 | Band 1 | Gaming |
| `UCrnX-RrSu3jK-auhcDGpvAw` | R3 Music Box | 148,000 | Band 2 | Music |
| `UCrn_dH5CiLC13GNimQvlVlg` | TheVMPshow | 18,900 | Band 1 | Gaming |
| `UCrojXw0U5-rrBg8nqiltUvQ` | Rekhta | 155,000 | Band 2 | Entertainment |
| `UCrp_UI8XtuYfpiqluWLD7Lw` | CNBC Television | 265,000 | Band 3 | News & Politics |
| `UCrrT5jhlgUHvkWt8YHDSuZw` | Airlim | 14,307 | Band 1 | Entertainment |
| `UCrrgwgOKqOWlvQaxC58fAbg` | BdotAdot5 | 1,060,000 | Band 4 | Sports |
| `UCrt9lFSd7y1nPQ-L76qE8MQ` | Keep It Underground | 254,000 | Band 3 | Entertainment |
| `UCz851jMVIVueyYgaFoTY70Q` | Katya Elise Henry | 270,000 | Band 3 | Entertainment |
| `UCzA0exg2Y2aeRGT7xBYcp5g` | Coloring Kids TV - C... | 135,000 | Band 2 | Entertainment |
| `UCzBCT9R9JPiv0CXhAV02zsw` | 97.1 The Ticket | 17,300 | Band 1 | Sports |
| `UCzCAu2GrJL4O9xrxLopYNmw` | One Eleven | 45,000 | Band 1 | Entertainment |
| `UCzCWehBejA23yEz3zp7jlcg` | Black Metal Promotio... | 133,000 | Band 2 | Music |
| `UCzDBbkHGIyn3He74px7Uwig` | ELLA RECORDS | 273,000 | Band 3 | Entertainment |
| `UCzF9i5KZdzZytqKoIg6KH1Q` | 123 MOVIES NIGERIA M... | 440,636 | Band 3 | Film and Animation |
| `UCzFUs-fmDxTSIoaWYeFFyOA` | Camila Cuevas | 987,337 | Band 3 | Film and Animation |
| `UCzH1ebQRhLJe0Yx4xayGUlA` | Best Baby Lullabies | 1,310,000 | Band 4 | Music |
| `UCzI7wZyqk7jpXWT_MILjepw` | Paulo Londra | 13,900,000 | Band 4 | Music |
| `UCzIVHVDqZmvqFiTud7cILnw` | Superjombombo | 474,000 | Band 3 | Gaming |
| `UCzIrZRlCcEoYX1oeSSRLtWg` | Biggs87x | 432,000 | Band 3 | Gaming |
| `UCzKNn1SxrLobzWemQ9HItNA` | earMUSIC | 326,000 | Band 3 | Music |
| `UCzKWILdrVl8ZEcDzaH4kl_A` | infobells - Kannada | 2,170,000 | Band 4 | Education |
| `UCzLQ_5hu5fuVSEHkMGEq7Vg` | Alyse Parker | 736,000 | Band 3 | Entertainment |
| `UCzLbdV1VO5X62AmQqnIthAQ` | Amazing Facts | 48,200 | Band 1 | Entertainment |
| `UCzNmK5KgzTTq3fz9XxXIxWw` | Ashley Elizabeth | 317,000 | Band 3 | Howto & Style |
| `UCzNtNcKsSe-IKyOtjUeoRNA` | Metal Injection | 197,000 | Band 2 | Music |
| `UCzR-rom72PHN9Zg7RML9EbA` | PBS Eons | 957,000 | Band 3 | Science & Technology |
| `UCzRv3TVZZwFgdrhvGfieiFg` | Mr Blackhead | 105,000 | Band 2 | Science & Technology |
| `UCzV_hd9M_7UBEVrGLUJu-2Q` | Dexter's World | 416,000 | Band 3 | Pets & Animals |
