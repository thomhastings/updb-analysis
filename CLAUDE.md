# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A UFO sighting reports analysis workspace. The core asset is `phenomenon.sql.gz` — a compressed PostgreSQL dump of a meta-database aggregating 336,665 UFO reports from 12 sources (NUFORC, MUFON, NICAP, UFODNA, BLUEBOOK, UKTNA, CANADAGOV, NIDS, BRAZILGOV, SKINWALKER, PILOTS, BAASS). The primary analysis script is `ufo_analysis.py`.

## Database Setup

PostgreSQL is served by **Postgres.app** on macOS. Start it if not running before executing the script:

```bash
open -a "Postgres"
/Applications/Postgres.app/Contents/Versions/latest/bin/pg_isready
```

The script handles the rest automatically on first run: it downloads `phenomenon.sql.gz` from the Wayback Machine (~120 MB), creates the `phenomenon` database, enables PostGIS, and loads the dump. The dump is cached locally after the first download. `web_anon` role errors during load are harmless.

Connect for ad-hoc queries:

```bash
psql -U $(whoami) -d phenomenon
```

## Running the Analysis

```bash
python3 -u ufo_analysis.py > analysis_log.txt 2>&1
```

The script produces 7 PNG figures (`fig01_overview.png` … `fig07_additional.png`) and a pickle checkpoint. **On first run, VADER + NRC processing of 331k texts takes ~15–20 minutes.** Subsequent runs load `df_reports_nlp.pkl` instantly and skip reprocessing.

To force reprocessing, delete the checkpoint:

```bash
rm df_reports_nlp.pkl
```

## Python Dependencies

```bash
pip install psycopg2-binary pandas numpy matplotlib seaborn vaderSentiment nrclex nltk wordcloud
python3 -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
```

## Database Schema

All tables live in the `api` schema. The DB connection uses a Unix socket (`host="/tmp"`, port 5432).

```
api.report       — core table: id, date, description, word_count, source (FK), location (FK)
api.location     — city, district, country (2-letter), latitude, longitude, geoname_id
api.source       — 12 rows mapping source id → name
api.attachment   — URLs of photos/videos linked to reports
api.reference    — URLs of web references (NICAP, UFODNA archive links, etc.)
api.report_reference — many-to-many join between report and reference
```

`api.report.ts` is a generated `tsvector` column (full-text search). `api.report.word_count` is also generated. The `api.en` text search config uses `unaccent` + `english_stem`.

## Analysis Script Architecture

`ufo_analysis.py` is a single linear script. Key design points:

- **`CHECKPOINT`** constant at the top is the absolute path to `df_reports_nlp.pkl`. The NLP block (`if os.path.exists(CHECKPOINT): load else: compute + save`) guards the slow VADER/NRC processing.
- **`OUTPUT_DIR`** constant controls where all PNGs are written (same directory as the script).
- **`df_reports`** is the central DataFrame (331k rows) carrying all report fields plus VADER scores (`vader_neg`, `vader_neu`, `vader_pos`, `vader_compound`) and NRC emotion columns (`fear`, `trust`, `anticipation`, `surprise`, `joy`, `sadness`, `anger`, `disgust`, `positive`, `negative`).
- **`df_modern`** is `df_reports` filtered to 1947–2023, created *before* NLP. It does **not** have NRC/VADER columns. For temporal NLP analysis, use `df_reports[df_reports['year'].between(1947, 2023)]` instead.
- **`df_entity`** (42,499 rows) is filtered from `df_reports` after NLP processing using a multi-pattern entity regex.
- All figures use a dark theme (`#0D1117` background, `#161B22` axes).
- `matplotlib.use('Agg')` is set at import time — no display required.

## Entity Detection Pattern

The entity regex (`entity_pattern`) matches: alien(s), being(s), creature(s), humanoid(s), entity/entities, occupant(s), ufonaut(s), spaceman/spacemen, little green men, grey/gray beings, non-human, large eyes/head, three/four-fingered.

## Outputs

| File | Contents |
|---|---|
| `fig01_overview.png` | Source breakdown, annual reports timeline, source-by-decade heatmap, top countries |
| `fig02_geography.png` | Global hex density map, US hex map, state bar chart, latitude histogram |
| `fig03_temporal.png` | Month/hour/DOW distributions, stacked source area chart, word count histogram |
| `fig04_sentiment_emotion.png` | VADER distribution, NRC radar + bar, sentiment by source/year/decade, emotion heatmap by source |
| `fig05_entity_reports.png` | Entity word cloud, entity timeline, entity vs all emotion radar + sentiment overlay |
| `fig06_wordclouds_nlp.png` | Full corpus + fear + joy word clouds, emotion correlation matrix, emotion by word-count quartile |
| `fig07_additional.png` | Emotion trends by decade, sentiment by country, fear scatter, entity bigrams, attachment timeline, pos/neg ratio |
| `ufo_analysis_report.md` | Full written report with embedded figure references |
| `df_reports_nlp.pkl` | Checkpoint: 331k-row DataFrame with all NLP scores (~376 MB) |
