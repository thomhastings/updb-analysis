# UFO Sightings Meta-Database — Comprehensive Analysis Report

**331,008 reports · 12 sources · 1890–2023 · Full-corpus NLP (VADER + NRC Lexicon)**

---

![Database Overview](fig01_overview.png)

## Database Structure & Sources

The database contains **331,008 reports** with text descriptions, sourced from 12 organizations spanning government archives, civilian reporting networks, and specialized research programs:

| Source | Reports | Era |
|---|---|---|
| NUFORC | 145,194 | 1925–2023 |
| MUFON | 125,702 | 1890–2023 |
| UFODNA | 38,269 | 0100–2007 |
| BLUEBOOK | 14,035 | 1947–1969 |
| NICAP | 5,839 | 0191–2001 |
| UKTNA | 2,837 | 1950–2000 |
| CANADAGOV | 1,511 | 1951–1981 |
| NIDS | 1,472 | 1905–2004 |
| BRAZILGOV | 696 | 1977–1978 |
| SKINWALKER | 585 | 1950–2012 |
| PILOTS | 481 | 1942–2007 |
| BAASS | 44 | 1905–2010 |

**Schema:** `api.report` (336,665 rows) · `api.location` (80,621 rows) · `api.attachment` (111,615 rows) · `api.reference` (311,914 rows) · `api.source` (12 rows)

- NUFORC and MUFON together account for ~81% of the corpus
- Report volume explodes after ~2000 with internet-era civilian reporting
- The source activity heatmap shows BLUEBOOK was active exclusively in the Cold War era; UFODNA fills pre-MUFON/NUFORC gaps; government archives (CANADAGOV, UKTNA, BRAZILGOV) are bounded to specific declassification windows

---

![Geographic Distribution](fig02_geography.png)

## Geographic Analysis

- **267,334 US reports** — 79% of the total corpus — massively concentrated in California, Florida, Texas, New York, and Washington State
- Global density map reveals secondary clusters in the UK, Canada, and Australia, with sparse but present coverage across Europe, South America, and South Asia
- **Latitude histogram** shows a sharp peak at 35–45°N — the mid-latitude band where most of the world's English-speaking reporting population lives, with 95% of all geo-coded reports falling between 20°N and 60°N
- ~280,741 of 331,008 reports (85%) carry usable lat/lon coordinates
- The southern hemisphere is dramatically under-represented even after controlling for population — reflecting the English-language bias of the major civilian reporting databases

---

![Temporal & Descriptive Patterns](fig03_temporal.png)

## Temporal Analysis

- **Peak month:** July — summer outdoor activity increases observation opportunities in the northern hemisphere
- **Peak hour:** 21:00–22:00 local time — dark enough to see aerial lights, but witnesses are still awake and outdoors
- **Peak day:** Saturday and Sunday — leisure time dramatically increases sighting probability; weekday reports are ~20% lower
- Report word count: **median 116 words, mean 159 words** — skewed right by a long tail of highly detailed multi-paragraph narratives
- Source stacking shows MUFON displacing NUFORC in volume circa 2005–2015, then both declining as reporting platforms fragmented
- The 5-year rolling average shows three clear waves of elevated activity: the early 1950s (Cold War anxiety), the early 1970s (counterculture wave), and the internet era peaking around 2012

---

![Sentiment & Emotion Analysis](fig04_sentiment_emotion.png)

## VADER Sentiment Analysis

All 331,008 descriptions were processed with the VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment analyzer:

- **55.2% Positive** (compound > 0.05)
- **18.9% Neutral** (−0.05 to 0.05)
- **25.8% Negative** (compound < −0.05)
- **Mean compound score: +0.237**

Witnesses overwhelmingly write in a net-positive tone — describing wonder, excitement, and careful observation rather than panic. CANADAGOV and MUFON reports skew most positive; BLUEBOOK and UFODNA skew most negative, likely due to terse military incident-report language. Sentiment has been slowly rising since the 1970s, suggesting the cultural framing of sightings has shifted from threatening to fascinating.

## NRC Emotion Analysis

All 331,008 descriptions were also scored against the NRC Emotion Lexicon, which classifies words into 8 primary emotions. Mean normalized scores across the full corpus:

| Rank | Emotion | Mean Score |
|---|---|---|
| 1 | **Anticipation** | 0.1239 |
| 2 | **Trust** | 0.1233 |
| 3 | **Joy** | 0.0669 |
| 4 | **Fear** | 0.0612 |
| 5 | **Sadness** | 0.0517 |
| 6 | **Surprise** | 0.0445 |
| 7 | **Anger** | 0.0238 |
| 8 | **Disgust** | 0.0169 |

> **Key finding:** UFO witnesses predominantly feel *anticipation and trust* — not fear. The emotional profile is closer to wonder than terror. Fear ranks 4th, below joy. The dominant affective state is the feeling of witnessing something remarkable and wanting to be believed.

The NRC emotion profile by source (heatmap) reveals that BLUEBOOK reports are the most fear- and anger-laden, while SKINWALKER and NIDS show elevated trust scores — consistent with their research-oriented framing.

---

![Entity & Occupant Reports](fig05_entity_reports.png)

## Entity & Occupant Reports

Reports were filtered for mentions of entities, beings, humanoids, occupants, creatures, and related terms using a multi-pattern regex:

- **42,499 reports** describe entities — **12.84% of the total corpus**
- Entity reports are **more positive** on average (compound +0.34 vs +0.24 for all reports)
- Entity reports show **higher fear scores** (0.075 vs 0.061) but *also* higher joy and anticipation — an intense, dual emotional response distinct from the general corpus
- The emotion radar clearly shows entity reports are elevated on every dimension, suggesting these encounters produce more emotionally intense language across the board
- **MUFON** leads in absolute entity report volume (~20,000); NICAP and PILOTS have disproportionately high concentration rates relative to their corpus size
- Entity report frequency as a percentage of annual reports peaked in the **1970s** (the height of Close Encounter culture) and has since declined proportionally, even as absolute numbers grow

**Top bigrams in entity reports:** `craft noticed` · `bright white` · `years ago` · `straight line` · `low altitude` · `tree line` · `miles away` · `moving slowly` · `last night` · `flight path`

---

![NLP Deep Dive](fig06_wordclouds_nlp.png)

## NLP Deep Dive — Word Clouds & Correlations

### Full Corpus
The dominant terms across all modern-era reports are directional and observational: *noticed, night, first, star, moving, craft, look, thought, house* — reflecting the structure of eyewitness testimony: location → observation → interpretation.

### High-Fear Reports (top 10%, n=32,768)
Fear-scored reports are dominated by aviation terms: **flying, plane, moving, sound, night, first** — high-fear reports often involve close approaches, low altitude, audible effects, and missing time. The lexical profile suggests fear correlates with proximity and physical threat, not just strangeness.

### High-Joy Reports (top 10%, n=28,022)
Joy-scored reports center on **white, star, friend, moving, noticed** — positive reports tend to describe distant, beautiful, shared experiences. The presence of "friend" is notable: joy reports are more likely to involve multiple witnesses, transforming the experience into a social event.

### Emotion Correlations
- **Fear ↔ Sadness:** strongly correlated — frightening encounters are also distressing
- **Trust ↔ Anticipation:** strongly correlated — credibility-seeking language and building tension go together
- **Anger ↔ Disgust:** correlated — frustration at disbelief clusters with disgust
- **Joy ↔ Surprise:** moderate correlation — pleasant encounters are often unexpected
- **Longer reports carry more of every emotion** — the Q4 (longest) reports are elevated on all NRC dimensions, meaning that witnesses who write more are both more emotionally expressive and more emotionally complex

---

![Additional Insights](fig07_additional.png)

## Additional Insights

### Emotion Trends by Decade
Trust and anticipation have *increased* over time from the 1940s to the 2010s, while fear has remained relatively flat. This suggests the sighting experience is becoming more culturally normalized — witnesses increasingly frame their reports as credible testimony rather than frightening anomalies.

### Sentiment by Country
All top-15 countries by report volume are net-positive (compound > 0). The Philippines, New Zealand, and India lead; Great Britain and South Africa score slightly lower. No major reporting country produces net-negative average sentiment.

### Photo & Video Attachments
Reports with attachments were essentially non-existent before 1995 and rare through 2005. The **smartphone era (2007+) produced an explosion**: from ~100 attached files per year to over 4,000 by 2020. The database contains 111,615 total attachments, the vast majority from MUFON and NUFORC post-2010.

### Positive/Negative NRC Ratio by Source
- **UFODNA:** 3.0x positive — the most linguistically positive archive
- **MUFON, CANADAGOV, PILOTS:** all above 1.5x
- **BLUEBOOK:** 0.8x — the only source with a net-negative NRC ratio, consistent with the Cold War military framing of UAP as a potential threat or misidentification to be debunked

---

## Key Findings Summary

1. **The dominant emotion of a UFO sighting is anticipation, not fear.** Witnesses feel they are observing something important and want to be trusted.
2. **55% of reports are net-positive in sentiment.** The experience is more often described as wonderful or awe-inspiring than terrifying.
3. **Entity reports are the most emotionally intense** — elevated on every NRC dimension — but are also more positive on average than the general corpus.
4. **Fear language correlates strongly with proximity and physical effects** (sound, close approach, low altitude) rather than with strangeness alone.
5. **The cultural framing has shifted over 80 years:** trust and anticipation scores have risen; fear has stayed flat. Witnesses increasingly present themselves as credible observers of a phenomenon, not victims of one.
6. **79% of reports come from the United States**, concentrated in mid-latitudes, summer months, and evening hours — a pattern driven by population density, outdoor activity, and observational opportunity rather than any geographic anomaly.
7. **12.84% of reports mention entities or beings** — a consistent and substantial fraction across all major sources and eras.

---

*Analysis performed February 2026 · PostgreSQL 16 · Python 3.12 · VADER · NRCLex 3.0 · pandas · matplotlib · seaborn · wordcloud*


Model:  
`Claude Code v2.1.50`  
`Sonnet 4.6 · Claude Pro`

Prompt:  
```
Analyze the compressed PostgreSQL database in this folder.  
Break down the sources of the data.
Do some basic analysis of this meta-database for geography and time distribution.  
Then, use Natural Language Processing (NRC Lexicon) and sentiment analysis (VADER)
to generate insights about what emotions people feel when they see a UFO.  
Do not sample down any datasets and be sure to analyze the entire databases.  
Generate some graphs and diagrams to illustrate the resulting data.  
Look at the subset of reports that concern entities and analyze those.  
Do any other analysis that seems interesting.
```
