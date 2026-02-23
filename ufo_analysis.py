#!/usr/bin/env python3
"""
Comprehensive UFO Report Database Analysis
Sources: NUFORC, MUFON, NICAP, UFODNA, BLUEBOOK, UKTNA, CANADAGOV, NIDS, BRAZILGOV, SKINWALKER, PILOTS, BAASS
"""

import psycopg2
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from collections import Counter
import re
import os
import pickle
import subprocess
import urllib.request
import warnings
warnings.filterwarnings('ignore')

CHECKPOINT = "/Users/thomhastings/Documents/UFO_Files/UFOSINT/data/master_dbs/claude4/df_reports_nlp.pkl"
DUMP_URL   = "https://web.archive.org/web/20230824194810/https://updb.app/phenomenon.sql.gz"
DUMP_PATH  = "/Users/thomhastings/Documents/UFO_Files/UFOSINT/data/master_dbs/claude4/phenomenon.sql.gz"
PG_USER    = os.environ.get("PGUSER", os.environ.get("USER", "postgres"))
PG_HOST    = "/tmp"
PG_PORT    = "5432"
DB_NAME    = "phenomenon"

# ── Ensure the database is loaded ─────────────────────────────────────────────
def db_is_ready():
    """Return True if the phenomenon DB exists and has report rows."""
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=PG_USER, host=PG_HOST, port=PG_PORT)
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM api.report LIMIT 1")
        cur.fetchone()
        conn.close()
        return True
    except Exception:
        return False

def setup_database():
    if db_is_ready():
        print("  Database already loaded — skipping setup.")
        return

    # Download dump if not cached locally
    if not os.path.exists(DUMP_PATH):
        print(f"  Downloading dump from Wayback Machine (~120 MB)...")
        def reporthook(count, block_size, total_size):
            if total_size > 0 and count % 200 == 0:
                pct = min(100, count * block_size * 100 // total_size)
                print(f"    {pct}%", end='\r', flush=True)
        urllib.request.urlretrieve(DUMP_URL, DUMP_PATH, reporthook)
        print(f"  Downloaded → {DUMP_PATH}")
    else:
        print(f"  Using cached dump: {DUMP_PATH}")

    pg = f"/Applications/Postgres.app/Contents/Versions/latest/bin"
    psql = os.path.join(pg, "psql") if os.path.exists(pg) else "psql"

    print("  Creating database...")
    subprocess.run([psql, "-U", PG_USER, "-h", PG_HOST, "-p", PG_PORT,
                    "-d", "postgres", "-c", f"DROP DATABASE IF EXISTS {DB_NAME};"], check=True)
    subprocess.run([psql, "-U", PG_USER, "-h", PG_HOST, "-p", PG_PORT,
                    "-d", "postgres", "-c", f"CREATE DATABASE {DB_NAME};"], check=True)
    subprocess.run([psql, "-U", PG_USER, "-h", PG_HOST, "-p", PG_PORT,
                    "-d", DB_NAME, "-c", "CREATE EXTENSION IF NOT EXISTS postgis;"], check=True)

    print("  Loading dump (this takes 2–3 minutes)...")
    with open(DUMP_PATH, "rb") as f:
        import gzip
        sql_data = gzip.decompress(f.read())
    proc = subprocess.run(
        [psql, "-U", PG_USER, "-h", PG_HOST, "-p", PG_PORT, "-d", DB_NAME],
        input=sql_data, capture_output=True
    )
    if proc.returncode != 0:
        # web_anon role errors are harmless; any other failure is real
        stderr = proc.stderr.decode()
        real_errors = [l for l in stderr.splitlines()
                       if "ERROR" in l and "web_anon" not in l]
        if real_errors:
            raise RuntimeError(f"psql load errors:\n" + "\n".join(real_errors))
    print("  Database ready.")

print("=" * 70)
print("  UFO SIGHTINGS META-DATABASE — COMPREHENSIVE ANALYSIS")
print("=" * 70)
print("\n[0/9] Checking database...")
setup_database()

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nrclex import NRCLex
from nltk.corpus import stopwords
from wordcloud import WordCloud
import nltk

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = "/Users/thomhastings/Documents/UFO_Files/UFOSINT/data/master_dbs/claude4"

# ── Color palettes ────────────────────────────────────────────────────────────
PALETTE_SOURCE = sns.color_palette("tab10", 12)
PALETTE_EMOTION = {
    'fear':        '#8B0000',
    'trust':       '#2196F3',
    'anticipation':'#FF9800',
    'surprise':    '#9C27B0',
    'joy':         '#4CAF50',
    'sadness':     '#607D8B',
    'anger':       '#F44336',
    'disgust':     '#795548',
    'positive':    '#00BCD4',
    'negative':    '#FF5722',
}

# ── DB connection ─────────────────────────────────────────────────────────────
def get_conn():
    return psycopg2.connect(
        dbname=DB_NAME, user=PG_USER, host=PG_HOST, port=PG_PORT
    )

def read_sql(query, conn):
    return pd.read_sql_query(query, conn)

print("=" * 70)
print("  UFO SIGHTINGS META-DATABASE — COMPREHENSIVE ANALYSIS")
print("=" * 70)

conn = get_conn()

# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATABASE OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[1/9] Loading database overview...")

df_sources = read_sql("""
    SELECT s.name, COUNT(r.id) AS count,
           MIN(r.date)::date AS earliest,
           MAX(r.date)::date AS latest
    FROM api.report r
    JOIN api.source s ON r.source = s.id
    GROUP BY s.name ORDER BY count DESC
""", conn)

print(df_sources.to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════════
# 2. LOAD ALL REPORTS (full dataset)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[2/9] Loading all report data...")

df_reports = read_sql("""
    SELECT r.id, r.date, r.description, r.word_count,
           s.name AS source,
           l.city, l.district, l.country,
           l.latitude, l.longitude
    FROM api.report r
    JOIN api.source s ON r.source = s.id
    LEFT JOIN api.location l ON r.location = l.id
    WHERE r.description IS NOT NULL AND r.description != ''
    ORDER BY r.date
""", conn)

print(f"  Total reports with descriptions: {len(df_reports):,}")

df_reports['date'] = pd.to_datetime(df_reports['date'], errors='coerce')
df_reports['year'] = df_reports['date'].dt.year
df_reports['month'] = df_reports['date'].dt.month
df_reports['hour'] = df_reports['date'].dt.hour
df_reports['decade'] = (df_reports['year'] // 10) * 10

# Filter to reasonable date range for most charts
df_modern = df_reports[df_reports['year'].between(1947, 2023)].copy()
print(f"  Reports 1947–2023: {len(df_modern):,}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — DATABASE OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3/9] Generating Fig 1 — Database Overview...")

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0D1117')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

def dark_ax(ax, title):
    ax.set_facecolor('#161B22')
    ax.tick_params(colors='#C9D1D9', labelsize=9)
    ax.spines['bottom'].set_color('#30363D')
    ax.spines['left'].set_color('#30363D')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(title, color='#E6EDF3', fontsize=11, fontweight='bold', pad=8)
    ax.xaxis.label.set_color('#8B949E')
    ax.yaxis.label.set_color('#8B949E')

# 1a. Reports by source (pie)
ax1 = fig.add_subplot(gs[0, 0])
dark_ax(ax1, 'Reports by Source')
colors_src = [
    '#1565C0',  # NUFORC  — dark blue
    '#B71C1C',  # MUFON   — dark red
    '#2E7D32',  # UFODNA  — dark green
    '#6A1B9A',  # BLUEBOOK — dark purple
    '#E65100',  # NICAP   — dark orange
    '#00695C',  # UKTNA   — dark teal
    '#880E4F',  # CANADAGOV — dark pink
    '#283593',  # NIDS    — dark indigo
    '#558B2F',  # BRAZILGOV — dark olive
    '#00838F',  # SKINWALKER — dark cyan
    '#4E342E',  # PILOTS  — dark brown
    '#F57F17',  # BAASS   — dark amber
][:len(df_sources)]
wedges, texts, autotexts = ax1.pie(
    df_sources['count'], labels=df_sources['name'],
    autopct='%1.1f%%', colors=colors_src,
    textprops={'color': '#C9D1D9', 'fontsize': 7.5},
    wedgeprops={'linewidth': 0.5, 'edgecolor': '#0D1117'}
)
for at in autotexts:
    at.set_fontsize(6.5)
    at.set_color('#E6EDF3')

# 1b. Reports per year (1947–2023)
ax2 = fig.add_subplot(gs[0, 1:])
dark_ax(ax2, 'UFO Reports per Year (All Sources, 1947–2023)')
yearly = df_modern.groupby(['year', 'source']).size().unstack(fill_value=0)
yearly_total = df_modern.groupby('year').size()
ax2.fill_between(yearly_total.index, yearly_total.values, alpha=0.15, color='#58A6FF')
ax2.plot(yearly_total.index, yearly_total.values, color='#58A6FF', linewidth=2)
ax2.set_xlabel('Year')
ax2.set_ylabel('Number of Reports')
# Annotate key events
events = {1947: 'Roswell', 1952: 'Wave', 1966: 'Swamp Gas', 1973: 'Wave', 1989: 'Belgium', 2004: 'USS Nimitz'}
for yr, label in events.items():
    if yr in yearly_total.index:
        ax2.axvline(yr, color='#F85149', linestyle='--', alpha=0.4, linewidth=0.8)
        ax2.text(yr, yearly_total.max() * 0.95, label, rotation=90, fontsize=6,
                 color='#F85149', va='top', ha='right')
ax2.set_xlim(1947, 2023)

# 1c. Source timeline heatmap
ax3 = fig.add_subplot(gs[1, :2])
dark_ax(ax3, 'Source Activity by Decade')
decade_source = df_modern.groupby(['decade', 'source']).size().unstack(fill_value=0)
# normalize per source
decade_source_norm = decade_source.div(decade_source.max(axis=0), axis=1).fillna(0)
cmap = LinearSegmentedColormap.from_list('ufo', ['#0D1117', '#1F6FEB', '#F0883E'])
im = ax3.imshow(decade_source_norm.T, aspect='auto', cmap=cmap, interpolation='nearest')
ax3.set_xticks(range(len(decade_source_norm.index)))
ax3.set_xticklabels([f"{d}s" for d in decade_source_norm.index], fontsize=8, color='#C9D1D9')
ax3.set_yticks(range(len(decade_source_norm.columns)))
ax3.set_yticklabels(decade_source_norm.columns, fontsize=8, color='#C9D1D9')
plt.colorbar(im, ax=ax3, label='Relative Activity').ax.yaxis.label.set_color('#8B949E')
ax3.spines['bottom'].set_visible(False)
ax3.spines['left'].set_visible(False)

# 1d. Top countries bar
ax4 = fig.add_subplot(gs[1, 2])
dark_ax(ax4, 'Top 15 Countries')
country_counts = df_reports[df_reports['country'].notna() & (df_reports['country'] != '')].groupby('country').size().nlargest(15)
bars = ax4.barh(range(len(country_counts)), country_counts.values, color='#1F6FEB', alpha=0.8)
ax4.set_yticks(range(len(country_counts)))
ax4.set_yticklabels(country_counts.index, fontsize=8, color='#C9D1D9')
ax4.invert_yaxis()
ax4.set_xlabel('Reports')
for bar, val in zip(bars, country_counts.values):
    ax4.text(val + 200, bar.get_y() + bar.get_height()/2,
             f'{val:,}', va='center', fontsize=6.5, color='#8B949E')

fig.suptitle('UFO Sightings Meta-Database — Overview', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=0.98)
plt.savefig(f'{OUTPUT_DIR}/fig01_overview.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig01_overview.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — GEOGRAPHIC ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4/9] Generating Fig 2 — Geography...")

df_geo = df_reports[df_reports['latitude'].notna() & df_reports['longitude'].notna()].copy()
df_geo['lat'] = df_geo['latitude'].astype(float)
df_geo['lon'] = df_geo['longitude'].astype(float)
df_geo = df_geo[(df_geo['lat'].between(-90, 90)) & (df_geo['lon'].between(-180, 180))]
print(f"  Geo-coded reports: {len(df_geo):,}")

# US state breakdown
df_us = df_reports[(df_reports['country'] == 'US') & df_reports['district'].notna() & (df_reports['district'] != '')]
us_state = df_us.groupby('district').size().nlargest(30)

fig, axes = plt.subplots(2, 2, figsize=(20, 14))
fig.patch.set_facecolor('#0D1117')

# 2a. Global scatter map
ax = axes[0, 0]
ax.set_facecolor('#0A192F')
ax.set_title('Global UFO Report Distribution', color='#E6EDF3', fontsize=12, fontweight='bold')
# Hex density
hb = ax.hexbin(df_geo['lon'], df_geo['lat'], gridsize=80, cmap='YlOrRd',
               mincnt=1, linewidths=0.1, alpha=0.9)
ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_xlabel('Longitude', color='#8B949E')
ax.set_ylabel('Latitude', color='#8B949E')
ax.tick_params(colors='#C9D1D9', labelsize=8)
for sp in ax.spines.values(): sp.set_color('#30363D')
cb = plt.colorbar(hb, ax=ax)
cb.set_label('Reports per Hex', color='#8B949E', fontsize=8)
cb.ax.tick_params(colors='#8B949E', labelsize=7)
ax.axhline(0, color='#30363D', linewidth=0.5, linestyle='--')
ax.axvline(0, color='#30363D', linewidth=0.5, linestyle='--')

# 2b. US map (scatter)
ax = axes[0, 1]
ax.set_facecolor('#0A192F')
ax.set_title('UFO Reports — Continental USA', color='#E6EDF3', fontsize=12, fontweight='bold')
df_us_geo = df_geo[(df_geo['lat'].between(24, 50)) & (df_geo['lon'].between(-125, -66))]
hb2 = ax.hexbin(df_us_geo['lon'], df_us_geo['lat'], gridsize=60, cmap='plasma',
                mincnt=1, linewidths=0.1, alpha=0.9)
ax.set_xlim(-125, -66)
ax.set_ylim(24, 50)
ax.set_xlabel('Longitude', color='#8B949E')
ax.set_ylabel('Latitude', color='#8B949E')
ax.tick_params(colors='#C9D1D9', labelsize=8)
for sp in ax.spines.values(): sp.set_color('#30363D')
plt.colorbar(hb2, ax=ax).ax.tick_params(colors='#8B949E', labelsize=7)

# 2c. US state bar chart
ax = axes[1, 0]
ax.set_facecolor('#161B22')
ax.set_title('Top 30 US States by Report Count', color='#E6EDF3', fontsize=12, fontweight='bold')
colors_bar = plt.cm.plasma(np.linspace(0.3, 0.9, len(us_state)))
bars = ax.barh(range(len(us_state)), us_state.values, color=colors_bar)
ax.set_yticks(range(len(us_state)))
ax.set_yticklabels(us_state.index, fontsize=8, color='#C9D1D9')
ax.invert_yaxis()
ax.set_xlabel('Reports', color='#8B949E')
ax.tick_params(colors='#C9D1D9', labelsize=8)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
for sp in ['bottom', 'left']: ax.spines[sp].set_color('#30363D')

# 2d. Latitude distribution histogram
ax = axes[1, 1]
ax.set_facecolor('#161B22')
ax.set_title('Latitude Distribution of Reports', color='#E6EDF3', fontsize=12, fontweight='bold')
bins = np.arange(-90, 91, 5)
ax.hist(df_geo['lat'], bins=bins, color='#58A6FF', alpha=0.8, edgecolor='#0D1117', linewidth=0.3)
ax.set_xlabel('Latitude (°)', color='#8B949E')
ax.set_ylabel('Reports', color='#8B949E')
ax.tick_params(colors='#C9D1D9', labelsize=8)
ax.axvline(0, color='#F0883E', linestyle='--', linewidth=1, label='Equator')
ax.axvline(40, color='#3FB950', linestyle=':', linewidth=1, label='40°N (US/Europe core)')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
for sp in ['bottom', 'left']: ax.spines[sp].set_color('#30363D')

fig.suptitle('UFO Sightings — Geographic Distribution', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig02_geography.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig02_geography.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — TEMPORAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[5/9] Generating Fig 3 — Temporal Patterns...")

fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.patch.set_facecolor('#0D1117')

# 3a. Monthly distribution
ax = axes[0, 0]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Sightings by Month')
month_counts = df_modern.groupby('month').size()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
bars = ax.bar(range(1,13), [month_counts.get(m,0) for m in range(1,13)],
              color=plt.cm.cool(np.linspace(0.2, 0.9, 12)), edgecolor='#0D1117', linewidth=0.5)
ax.set_xticks(range(1,13))
ax.set_xticklabels(month_names, fontsize=8)
ax.set_ylabel('Reports')

# 3b. Hour of day
ax = axes[0, 1]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Sightings by Hour of Day')
hour_counts = df_modern[df_modern['hour'] > 0].groupby('hour').size()
hours = list(range(0, 24))
vals = [hour_counts.get(h, 0) for h in hours]
ax.bar(hours, vals, color=plt.cm.twilight(np.linspace(0, 1, 24)), edgecolor='#0D1117', linewidth=0.3)
ax.set_xlabel('Hour (local, 24h)')
ax.set_ylabel('Reports')
ax.axvspan(22, 24, alpha=0.08, color='navy', label='Night')
ax.axvspan(0, 5, alpha=0.08, color='navy')
ax.legend(fontsize=7, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')

# 3c. Reports per year with 5-yr rolling avg
ax = axes[0, 2]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Annual Reports + 5-Year Rolling Avg (1947–2023)')
yearly_total = df_modern.groupby('year').size()
rolling = yearly_total.rolling(5, center=True).mean()
ax.bar(yearly_total.index, yearly_total.values, color='#1F6FEB', alpha=0.5, label='Annual')
ax.plot(rolling.index, rolling.values, color='#F0883E', linewidth=2.5, label='5-yr avg')
ax.set_xlabel('Year')
ax.set_ylabel('Reports')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')
ax.set_xlim(1947, 2023)

# 3d. By-source year stacked area
ax = axes[1, 0]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Reports by Source Over Time (Stacked)')
src_year = df_modern.groupby(['year', 'source']).size().unstack(fill_value=0)
src_year_s = src_year[[c for c in ['MUFON','NUFORC','NICAP','UFODNA','BLUEBOOK','UKTNA','NIDS','CANADAGOV'] if c in src_year.columns]]
ax.stackplot(src_year_s.index, src_year_s.values.T,
             labels=src_year_s.columns, alpha=0.8,
             colors=plt.cm.tab10(np.linspace(0, 1, len(src_year_s.columns))))
ax.legend(loc='upper left', fontsize=7, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')
ax.set_xlabel('Year')
ax.set_ylabel('Reports')
ax.set_xlim(1947, 2023)

# 3e. Day of week
ax = axes[1, 1]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Sightings by Day of Week')
df_modern['dow'] = df_modern['date'].dt.dayofweek
dow_counts = df_modern.groupby('dow').size()
day_names = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
colors_dow = ['#1F6FEB']*5 + ['#F0883E', '#F0883E']
ax.bar(range(7), [dow_counts.get(d,0) for d in range(7)],
       color=colors_dow, edgecolor='#0D1117', linewidth=0.5)
ax.set_xticks(range(7))
ax.set_xticklabels(day_names, fontsize=9)
ax.set_ylabel('Reports')

# 3f. Word count distribution
ax = axes[1, 2]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Report Length Distribution (Word Count)')
wc = df_reports['word_count'].dropna()
wc = wc[wc.between(1, 1000)]
ax.hist(wc, bins=80, color='#58A6FF', alpha=0.8, edgecolor='#0D1117', linewidth=0.2)
ax.axvline(wc.median(), color='#F0883E', linewidth=2, label=f'Median: {wc.median():.0f}')
ax.axvline(wc.mean(), color='#3FB950', linewidth=2, linestyle='--', label=f'Mean: {wc.mean():.0f}')
ax.set_xlabel('Word Count')
ax.set_ylabel('Reports')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')

fig.suptitle('UFO Sightings — Temporal & Descriptive Patterns', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig03_temporal.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig03_temporal.png")

# ═══════════════════════════════════════════════════════════════════════════════
# NLP — VADER + NRC (with checkpoint to avoid reprocessing)
# ═══════════════════════════════════════════════════════════════════════════════
if os.path.exists(CHECKPOINT):
    print("\n[6/9] Loading NLP checkpoint...")
    df_reports = pd.read_pickle(CHECKPOINT)
    EMOTIONS = ['fear', 'trust', 'anticipation', 'surprise', 'joy', 'sadness', 'anger', 'disgust', 'positive', 'negative']
    texts = df_reports['description'].fillna('').tolist()
    print(f"  Loaded {len(df_reports):,} rows from checkpoint")
else:
    print("\n[6/9] Running VADER sentiment analysis on all reports...")

    analyzer = SentimentIntensityAnalyzer()

    def vader_scores(text):
        if not text or not isinstance(text, str):
            return (0, 0, 0, 0)
        s = analyzer.polarity_scores(text)
        return (s['neg'], s['neu'], s['pos'], s['compound'])

    # Process in batches for performance
    texts = df_reports['description'].fillna('').tolist()
    print(f"  Processing {len(texts):,} texts with VADER...")

    neg_list, neu_list, pos_list, compound_list = [], [], [], []
    batch = 5000
    for i in range(0, len(texts), batch):
        chunk = texts[i:i+batch]
        for t in chunk:
            n, nu, p, c = vader_scores(t)
            neg_list.append(n); neu_list.append(nu)
            pos_list.append(p); compound_list.append(c)
        if (i // batch) % 5 == 0:
            print(f"    VADER: {min(i+batch, len(texts)):,}/{len(texts):,}")

    df_reports['vader_neg'] = neg_list
    df_reports['vader_neu'] = neu_list
    df_reports['vader_pos'] = pos_list
    df_reports['vader_compound'] = compound_list
    df_reports['vader_label'] = pd.cut(df_reports['vader_compound'],
        bins=[-1.01, -0.05, 0.05, 1.01],
        labels=['Negative', 'Neutral', 'Positive'])

    print(f"  VADER done. Compound mean: {np.mean(compound_list):.4f}")
    print(df_reports['vader_label'].value_counts())

    # ─────────────────────────────────────────────────────────────────────────
    # NRC EMOTION ANALYSIS
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[7/9] Running NRC emotion analysis on all reports...")

    EMOTIONS = ['fear', 'trust', 'anticipation', 'surprise', 'joy', 'sadness', 'anger', 'disgust', 'positive', 'negative']

    def nrc_scores(text):
        if not text or not isinstance(text, str) or len(text.strip()) == 0:
            return {e: 0.0 for e in EMOTIONS}
        try:
            nrc = NRCLex(text)
            raw = nrc.raw_emotion_scores
            total = sum(raw.values()) or 1
            return {e: raw.get(e, 0) / total for e in EMOTIONS}
        except:
            return {e: 0.0 for e in EMOTIONS}

    nrc_records = []
    print(f"  Processing {len(texts):,} texts with NRC...")
    for i, t in enumerate(texts):
        nrc_records.append(nrc_scores(t))
        if i % 20000 == 0 and i > 0:
            print(f"    NRC: {i:,}/{len(texts):,}")

    df_nrc = pd.DataFrame(nrc_records)
    df_reports = pd.concat([df_reports.reset_index(drop=True), df_nrc.reset_index(drop=True)], axis=1)
    print("  NRC done.")
    print("  Mean emotion scores:")
    for e in EMOTIONS:
        print(f"    {e:15s}: {df_reports[e].mean():.4f}")

    print("  Saving checkpoint...")
    df_reports.to_pickle(CHECKPOINT)
    print("  Checkpoint saved.")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — SENTIMENT & EMOTION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("\nGenerating Fig 4 — Sentiment & Emotions...")

fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor('#0D1117')
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)

# 4a. VADER compound distribution
ax = fig.add_subplot(gs[0, :2])
ax.set_facecolor('#161B22')
dark_ax(ax, 'VADER Compound Sentiment Distribution — All Reports')
compound = df_reports['vader_compound']
bins = np.linspace(-1, 1, 80)
neg_mask = compound < -0.05
pos_mask = compound > 0.05
neu_mask = (~neg_mask) & (~pos_mask)
ax.hist(compound[neg_mask], bins=bins, color='#F85149', alpha=0.8, label=f'Negative ({neg_mask.sum():,})')
ax.hist(compound[neu_mask], bins=bins, color='#8B949E', alpha=0.7, label=f'Neutral ({neu_mask.sum():,})')
ax.hist(compound[pos_mask], bins=bins, color='#3FB950', alpha=0.8, label=f'Positive ({pos_mask.sum():,})')
ax.axvline(compound.mean(), color='#F0883E', linewidth=2.5, linestyle='--', label=f'Mean: {compound.mean():.3f}')
ax.set_xlabel('VADER Compound Score')
ax.set_ylabel('Reports')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')

# 4b. Sentiment by source
ax = fig.add_subplot(gs[0, 2])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Avg Sentiment by Source')
src_sent = df_reports.groupby('source')['vader_compound'].mean().sort_values()
colors_ss = ['#F85149' if v < 0 else '#3FB950' for v in src_sent.values]
bars = ax.barh(range(len(src_sent)), src_sent.values, color=colors_ss, alpha=0.85)
ax.set_yticks(range(len(src_sent)))
ax.set_yticklabels(src_sent.index, fontsize=8, color='#C9D1D9')
ax.axvline(0, color='#8B949E', linewidth=1)
ax.set_xlabel('Compound Score')

# 4c. NRC emotion radar — mean across all reports
ax = fig.add_subplot(gs[1, 0], projection='polar')
emotion_means = [df_reports[e].mean() for e in EMOTIONS[:8]]
N = 8
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
emotion_means_plot = emotion_means + [emotion_means[0]]
angles += angles[:1]
ax.set_facecolor('#161B22')
ax.plot(angles, emotion_means_plot, 'o-', linewidth=2, color='#58A6FF')
ax.fill(angles, emotion_means_plot, alpha=0.25, color='#58A6FF')
ax.set_thetagrids(np.degrees(angles[:-1]), [e.capitalize() for e in EMOTIONS[:8]],
                  fontsize=9, color='#C9D1D9')
ax.set_ylim(0, max(emotion_means_plot) * 1.2)
ax.set_title('Avg NRC Emotion\n(All Reports)', color='#E6EDF3', fontsize=10, fontweight='bold', pad=15)
ax.tick_params(colors='#8B949E', labelsize=7)
ax.grid(color='#30363D')
ax.set_facecolor('#0D1117')

# 4d. NRC emotion bar
ax = fig.add_subplot(gs[1, 1])
ax.set_facecolor('#161B22')
dark_ax(ax, 'NRC Emotion Scores (Mean Across All Reports)')
emo_means = {e: df_reports[e].mean() for e in EMOTIONS[:8]}
emo_sorted = sorted(emo_means.items(), key=lambda x: -x[1])
emo_names = [x[0].capitalize() for x in emo_sorted]
emo_vals = [x[1] for x in emo_sorted]
emo_colors = [PALETTE_EMOTION.get(x[0], '#58A6FF') for x in emo_sorted]
bars = ax.barh(range(len(emo_names)), emo_vals, color=emo_colors, alpha=0.85)
ax.set_yticks(range(len(emo_names)))
ax.set_yticklabels(emo_names, fontsize=9, color='#C9D1D9')
ax.invert_yaxis()
ax.set_xlabel('Mean Normalized Score')
for bar, val in zip(bars, emo_vals):
    ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=7, color='#8B949E')

# 4e. Sentiment over time (modern era)
ax = fig.add_subplot(gs[1, 2])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Avg Sentiment by Year (1960–2023)')
df_m2 = df_reports[df_reports['year'].between(1960, 2023)]
sent_yr = df_m2.groupby('year')['vader_compound'].mean()
ax.fill_between(sent_yr.index, sent_yr.values, 0, where=sent_yr.values > 0,
                alpha=0.4, color='#3FB950', interpolate=True)
ax.fill_between(sent_yr.index, sent_yr.values, 0, where=sent_yr.values < 0,
                alpha=0.4, color='#F85149', interpolate=True)
ax.plot(sent_yr.index, sent_yr.values, color='#E6EDF3', linewidth=1.5)
ax.axhline(0, color='#8B949E', linewidth=1)
ax.set_xlabel('Year')
ax.set_ylabel('Compound Score')

# 4f. Emotion by source heatmap
ax = fig.add_subplot(gs[2, :])
ax.set_facecolor('#161B22')
dark_ax(ax, 'NRC Emotion Profile by Source')
src_emo = df_reports.groupby('source')[EMOTIONS[:8]].mean()
src_emo_norm = src_emo.div(src_emo.max(axis=0), axis=1).fillna(0)
cmap2 = LinearSegmentedColormap.from_list('emo', ['#0D1117', '#1F6FEB', '#F0883E', '#F85149'])
im = ax.imshow(src_emo_norm.values, aspect='auto', cmap=cmap2, vmin=0, vmax=1)
ax.set_xticks(range(len(EMOTIONS[:8])))
ax.set_xticklabels([e.capitalize() for e in EMOTIONS[:8]], fontsize=9, color='#C9D1D9')
ax.set_yticks(range(len(src_emo_norm.index)))
ax.set_yticklabels(src_emo_norm.index, fontsize=9, color='#C9D1D9')
plt.colorbar(im, ax=ax, label='Relative Intensity').ax.yaxis.label.set_color('#8B949E')
for i in range(src_emo_norm.shape[0]):
    for j in range(src_emo_norm.shape[1]):
        ax.text(j, i, f'{src_emo.values[i,j]:.3f}', ha='center', va='center',
                fontsize=7, color='white' if src_emo_norm.values[i,j] > 0.5 else '#8B949E')
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)

fig.suptitle('UFO Sightings — Sentiment & Emotion Analysis', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=1.01)
plt.savefig(f'{OUTPUT_DIR}/fig04_sentiment_emotion.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig04_sentiment_emotion.png")

# ═══════════════════════════════════════════════════════════════════════════════
# ENTITY REPORTS ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[8/9] Entity reports analysis...")

ENTITY_PATTERNS = [
    r'\b(alien|aliens)\b',
    r'\b(being|beings|creature|creatures|humanoid|humanoids)\b',
    r'\b(entity|entities)\b',
    r'\b(occupant|occupants|pilot|pilots)\b',
    r'\b(figure|figures)\b.*(?:strange|odd|unusual|alien)',
    r'\b(?:small|grey|gray|green|tall|short)\s+(?:being|man|men|figure|creature|entity)\b',
    r'\bgray\s+(?:alien|being|entity|creature)\b',
    r'\b(?:ufonaut|ufonauts|spaceman|spacemen)\b',
    r'\b(?:little\s+(?:green\s+)?men?)\b',
    r'\b(?:non-?human|non\s+human)\b',
    r'\b(?:three-?fingered|four-?fingered)\b',
    r'\b(?:large\s+(?:eyes|head))\b',
]

entity_pattern = '|'.join(ENTITY_PATTERNS)
df_reports['has_entity'] = df_reports['description'].str.contains(
    entity_pattern, case=False, na=False, regex=True)

df_entity = df_reports[df_reports['has_entity']].copy()
print(f"  Entity reports found: {len(df_entity):,} ({100*len(df_entity)/len(df_reports):.2f}% of total)")

# Entity word cloud
print("  Building entity word cloud...")
entity_text = ' '.join(df_entity['description'].dropna().tolist())

stop_words = set(stopwords.words('english'))
extra_stops = {'object', 'objects', 'light', 'lights', 'sky', 'aircraft', 'ufo', 'ufos',
               'said', 'like', 'one', 'two', 'three', 'four', 'five',
               'time', 'us', 'also', 'seen', 'saw', 'see', 'looked',
               'moved', 'appeared', 'appeared', 'area', 'came', 'went', 'got',
               'would', 'could', 'said', 'approximately', 'around',
               'witness', 'witnesses', 'report', 'reported', 'observed', 'observation',
               'minutes', 'seconds', 'hour', 'hours'}
stop_words.update(extra_stops)

wc_entity = WordCloud(
    width=1600, height=600,
    background_color='#0D1117',
    colormap='plasma',
    stopwords=stop_words,
    max_words=200,
    collocations=True,
    min_font_size=8
).generate(entity_text)

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — ENTITY REPORTS
# ═══════════════════════════════════════════════════════════════════════════════
print("  Generating Fig 5 — Entity Reports...")

fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#0D1117')
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)

# 5a. Word cloud
ax = fig.add_subplot(gs[0, :])
ax.set_facecolor('#0D1117')
ax.imshow(wc_entity, interpolation='bilinear')
ax.axis('off')
ax.set_title(f'Entity Report Word Cloud (n={len(df_entity):,})', color='#E6EDF3',
             fontsize=13, fontweight='bold')

# 5b. Entity reports over time
ax = fig.add_subplot(gs[1, :2])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Entity Reports per Year (1947–2023)')
ent_yr = df_entity[df_entity['year'].between(1947, 2023)].groupby('year').size()
all_yr = df_modern.groupby('year').size()
ent_frac = (ent_yr / all_yr * 100).fillna(0)
ax2_twin = ax.twinx()
ax.bar(ent_yr.index, ent_yr.values, color='#9C27B0', alpha=0.6, label='Entity count')
ax2_twin.plot(ent_frac.index, ent_frac.values, color='#F0883E', linewidth=2, label='% of all reports')
ax.set_xlabel('Year')
ax.set_ylabel('Entity Reports', color='#9C27B0')
ax2_twin.set_ylabel('% of Annual Reports', color='#F0883E')
ax.tick_params(colors='#C9D1D9', labelsize=8)
ax2_twin.tick_params(colors='#F0883E', labelsize=8)
ax2_twin.spines['right'].set_color('#F0883E')
for sp in ['top']: ax.spines[sp].set_visible(False)
for sp in ['bottom', 'left']: ax.spines[sp].set_color('#30363D')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, fontsize=8, facecolor='#161B22',
          edgecolor='#30363D', labelcolor='#C9D1D9')

# 5c. Entity reports by source
ax = fig.add_subplot(gs[1, 2])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Entity Reports by Source')
ent_src = df_entity.groupby('source').size().sort_values(ascending=True)
colors_ent = plt.cm.Purples(np.linspace(0.4, 0.9, len(ent_src)))
ax.barh(range(len(ent_src)), ent_src.values, color=colors_ent)
ax.set_yticks(range(len(ent_src)))
ax.set_yticklabels(ent_src.index, fontsize=8, color='#C9D1D9')
ax.set_xlabel('Reports')

# 5d. Entity NRC emotion radar vs all reports
ax = fig.add_subplot(gs[2, 0], projection='polar')
N = 8
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
ent_emo = [df_entity[e].mean() for e in EMOTIONS[:8]]
all_emo = [df_reports[e].mean() for e in EMOTIONS[:8]]
ent_emo_p = ent_emo + [ent_emo[0]]
all_emo_p = all_emo + [all_emo[0]]
angles_p = angles + angles[:1]
ax.set_facecolor('#0D1117')
ax.plot(angles_p, ent_emo_p, 'o-', linewidth=2, color='#9C27B0', label='Entity reports')
ax.fill(angles_p, ent_emo_p, alpha=0.2, color='#9C27B0')
ax.plot(angles_p, all_emo_p, 's--', linewidth=1.5, color='#58A6FF', label='All reports')
ax.fill(angles_p, all_emo_p, alpha=0.1, color='#58A6FF')
ax.set_thetagrids(np.degrees(angles), [e.capitalize() for e in EMOTIONS[:8]],
                  fontsize=8, color='#C9D1D9')
ax.set_title('Emotion: Entity vs All', color='#E6EDF3', fontsize=10, fontweight='bold', pad=15)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=7,
          facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')
ax.grid(color='#30363D')

# 5e. Entity sentiment vs all
ax = fig.add_subplot(gs[2, 1])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Sentiment: Entity Reports vs All')
data_all = df_reports['vader_compound'].dropna()
data_ent = df_entity['vader_compound'].dropna()
ax.hist(data_all, bins=60, color='#1F6FEB', alpha=0.6, density=True, label='All reports')
ax.hist(data_ent, bins=60, color='#9C27B0', alpha=0.7, density=True, label='Entity reports')
ax.axvline(data_all.mean(), color='#1F6FEB', linewidth=2, linestyle='--')
ax.axvline(data_ent.mean(), color='#9C27B0', linewidth=2, linestyle='--')
ax.set_xlabel('VADER Compound')
ax.set_ylabel('Density')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')

# 5f. Entity reports by country
ax = fig.add_subplot(gs[2, 2])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Entity Reports by Country (Top 15)')
ent_country = df_entity[df_entity['country'].notna() & (df_entity['country'] != '')].groupby('country').size().nlargest(15)
ax.barh(range(len(ent_country)), ent_country.values,
        color=plt.cm.Purples(np.linspace(0.4, 0.9, len(ent_country))), alpha=0.9)
ax.set_yticks(range(len(ent_country)))
ax.set_yticklabels(ent_country.index, fontsize=8, color='#C9D1D9')
ax.invert_yaxis()
ax.set_xlabel('Reports')

fig.suptitle('UFO Sightings — Entity & Occupant Reports', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=1.01)
plt.savefig(f'{OUTPUT_DIR}/fig05_entity_reports.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig05_entity_reports.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — WORD CLOUD & DEEP NLP
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[9/9] Generating Fig 6 — Word Clouds & Deep Insights...")

# Full corpus word cloud
print("  Building full corpus word cloud...")
full_text = ' '.join(df_modern['description'].dropna().sample(min(50000, len(df_modern)), random_state=42).tolist())
wc_full = WordCloud(
    width=1600, height=700,
    background_color='#0D1117',
    colormap='cool',
    stopwords=stop_words,
    max_words=300,
    collocations=True,
    min_font_size=6
).generate(full_text)

# High-fear reports word cloud
df_fear = df_reports[df_reports['fear'] > df_reports['fear'].quantile(0.9)]
fear_text = ' '.join(df_fear['description'].dropna().tolist())
wc_fear = WordCloud(
    width=800, height=400,
    background_color='#1A0000',
    colormap='Reds',
    stopwords=stop_words,
    max_words=150,
    collocations=True
).generate(fear_text if fear_text.strip() else 'fear unknown')

# High-joy reports word cloud
df_joy = df_reports[df_reports['joy'] > df_reports['joy'].quantile(0.9)]
joy_text = ' '.join(df_joy['description'].dropna().tolist())
wc_joy = WordCloud(
    width=800, height=400,
    background_color='#001A00',
    colormap='Greens',
    stopwords=stop_words,
    max_words=150,
    collocations=True
).generate(joy_text if joy_text.strip() else 'joy wonder')

fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#0D1117')
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.3)

# 6a. Full word cloud
ax = fig.add_subplot(gs[0, :])
ax.set_facecolor('#0D1117')
ax.imshow(wc_full, interpolation='bilinear')
ax.axis('off')
ax.set_title('Full Corpus Word Cloud (50k sample from modern era)', color='#E6EDF3',
             fontsize=12, fontweight='bold')

# 6b. Fear word cloud
ax = fig.add_subplot(gs[1, 0])
ax.set_facecolor('#0D1117')
ax.imshow(wc_fear, interpolation='bilinear')
ax.axis('off')
ax.set_title(f'High-Fear Reports (top 10%, n={len(df_fear):,})', color='#F85149', fontsize=11, fontweight='bold')

# 6c. Joy word cloud
ax = fig.add_subplot(gs[1, 1])
ax.set_facecolor('#0D1117')
ax.imshow(wc_joy, interpolation='bilinear')
ax.axis('off')
ax.set_title(f'High-Joy Reports (top 10%, n={len(df_joy):,})', color='#3FB950', fontsize=11, fontweight='bold')

# 6d. Emotion correlations
ax = fig.add_subplot(gs[2, 0])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Emotion–Emotion Correlation Matrix')
emo_corr = df_reports[EMOTIONS[:8]].corr()
cmap_corr = LinearSegmentedColormap.from_list('corr', ['#F85149', '#0D1117', '#3FB950'])
im = ax.imshow(emo_corr.values, cmap=cmap_corr, vmin=-1, vmax=1)
ax.set_xticks(range(8))
ax.set_xticklabels([e.capitalize() for e in EMOTIONS[:8]], rotation=45, ha='right', fontsize=8, color='#C9D1D9')
ax.set_yticks(range(8))
ax.set_yticklabels([e.capitalize() for e in EMOTIONS[:8]], fontsize=8, color='#C9D1D9')
for i in range(8):
    for j in range(8):
        ax.text(j, i, f'{emo_corr.values[i,j]:.2f}', ha='center', va='center',
                fontsize=7, color='white' if abs(emo_corr.values[i,j]) > 0.5 else '#8B949E')
plt.colorbar(im, ax=ax).ax.tick_params(colors='#8B949E', labelsize=7)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)

# 6e. Emotion vs word count
ax = fig.add_subplot(gs[2, 1])
ax.set_facecolor('#161B22')
dark_ax(ax, 'Emotion by Report Length Quartile')
df_reports['wc_quartile'] = pd.qcut(df_reports['word_count'], 4, labels=['Q1\nShort','Q2','Q3','Q4\nLong'])
wc_q_emo = df_reports.groupby('wc_quartile')[EMOTIONS[:8]].mean()
x = np.arange(len(wc_q_emo))
width = 0.1
for i, emo in enumerate(EMOTIONS[:8]):
    color = PALETTE_EMOTION.get(emo, '#58A6FF')
    ax.bar(x + i * width, wc_q_emo[emo].values, width, label=emo.capitalize(), color=color, alpha=0.85)
ax.set_xticks(x + width * 3.5)
ax.set_xticklabels(wc_q_emo.index, fontsize=8, color='#C9D1D9')
ax.set_xlabel('Report Length Quartile')
ax.set_ylabel('Mean NRC Score')
ax.legend(fontsize=6.5, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9',
          ncol=2, loc='upper left')

fig.suptitle('UFO Reports — NLP Deep Dive', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=1.01)
plt.savefig(f'{OUTPUT_DIR}/fig06_wordclouds_nlp.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig06_wordclouds_nlp.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — ADDITIONAL INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
print("\nGenerating Fig 7 — Additional Insights...")

fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.patch.set_facecolor('#0D1117')

# 7a. Emotion change over decades
ax = axes[0, 0]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Emotion Trends by Decade')
df_modern_nlp = df_reports[df_reports['year'].between(1947, 2023)].copy()
dec_emo = df_modern_nlp.groupby('decade')[EMOTIONS[:8]].mean()
dec_emo = dec_emo[(dec_emo.index >= 1940) & (dec_emo.index <= 2020)]
for emo in ['fear', 'trust', 'anticipation', 'surprise']:
    color = PALETTE_EMOTION.get(emo, '#58A6FF')
    ax.plot(dec_emo.index, dec_emo[emo].values, 'o-', label=emo.capitalize(),
            color=color, linewidth=2, markersize=5)
ax.set_xlabel('Decade')
ax.set_ylabel('Mean NRC Score')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')

# 7b. Sentiment by country (top 15)
ax = axes[0, 1]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Avg Sentiment by Country (Top 15 by volume)')
top15 = df_reports[df_reports['country'].notna()].groupby('country').filter(lambda x: len(x) >= 200)
country_sent = top15.groupby('country')['vader_compound'].mean().sort_values()[-15:]
colors_cs = ['#F85149' if v < 0 else '#3FB950' for v in country_sent.values]
ax.barh(range(len(country_sent)), country_sent.values, color=colors_cs, alpha=0.85)
ax.set_yticks(range(len(country_sent)))
ax.set_yticklabels(country_sent.index, fontsize=8, color='#C9D1D9')
ax.axvline(0, color='#8B949E', linewidth=1)
ax.set_xlabel('Compound Score')

# 7c. Fear vs compound scatter (sampled for performance)
ax = axes[0, 2]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Fear vs VADER Compound (10k sample)')
sample = df_reports.sample(min(10000, len(df_reports)), random_state=42)
scatter = ax.scatter(sample['vader_compound'], sample['fear'],
                     c=sample['surprise'], cmap='plasma', s=4, alpha=0.4)
ax.set_xlabel('VADER Compound')
ax.set_ylabel('NRC Fear Score')
plt.colorbar(scatter, ax=ax, label='Surprise').ax.yaxis.label.set_color('#8B949E')

# 7d. Most common bigrams in entity reports
ax = axes[1, 0]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Top 20 Bigrams in Entity Reports')
from nltk import bigrams as nltk_bigrams
from nltk.tokenize import word_tokenize
ent_sample = df_entity['description'].dropna().tolist()
tokens_all = []
for text in ent_sample:
    tokens = [w.lower() for w in word_tokenize(text) if w.isalpha() and w.lower() not in stop_words and len(w) > 2]
    tokens_all.extend(list(nltk_bigrams(tokens)))
bigram_freq = Counter(tokens_all).most_common(20)
bigram_labels = [f"{a} {b}" for (a,b), _ in bigram_freq]
bigram_vals = [v for _, v in bigram_freq]
ax.barh(range(20), bigram_vals, color='#9C27B0', alpha=0.8)
ax.set_yticks(range(20))
ax.set_yticklabels(bigram_labels, fontsize=7.5, color='#C9D1D9')
ax.invert_yaxis()
ax.set_xlabel('Frequency')

# 7e. Reports with attachments over time
ax = axes[1, 1]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Reports with Photo/Video Attachments (by Year)')
df_attach = read_sql("""
    SELECT EXTRACT(YEAR FROM r.date)::int AS year, COUNT(DISTINCT r.id) AS reports_with_attach
    FROM api.report r
    JOIN api.attachment a ON a.report = r.id
    WHERE r.date IS NOT NULL
    GROUP BY year
    ORDER BY year
""", conn)
df_attach = df_attach[df_attach['year'].between(1980, 2023)]
ax.bar(df_attach['year'], df_attach['reports_with_attach'], color='#F0883E', alpha=0.8)
ax.set_xlabel('Year')
ax.set_ylabel('Reports with Attachments')

# 7f. NRC pos/neg ratio by source
ax = axes[1, 2]
ax.set_facecolor('#161B22')
dark_ax(ax, 'Positive vs Negative NRC Ratio by Source')
src_posneg = df_reports.groupby('source')[['positive', 'negative']].mean()
src_posneg['ratio'] = src_posneg['positive'] / (src_posneg['negative'] + 0.001)
src_posneg = src_posneg.sort_values('ratio')
bar_colors = ['#F85149' if r < 1 else '#3FB950' for r in src_posneg['ratio'].values]
ax.barh(range(len(src_posneg)), src_posneg['ratio'].values, color=bar_colors, alpha=0.85)
ax.set_yticks(range(len(src_posneg)))
ax.set_yticklabels(src_posneg.index, fontsize=8, color='#C9D1D9')
ax.axvline(1, color='#8B949E', linewidth=1.5, linestyle='--', label='Neutral (1.0)')
ax.set_xlabel('Positive/Negative Ratio')
ax.legend(fontsize=8, facecolor='#161B22', edgecolor='#30363D', labelcolor='#C9D1D9')

fig.suptitle('UFO Reports — Additional Insights', color='#E6EDF3',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig07_additional.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("  Saved fig07_additional.png")

# ═══════════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY STATS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  ANALYSIS COMPLETE — KEY FINDINGS")
print("=" * 70)

total = len(df_reports)
print(f"\n  Total reports analyzed: {total:,}")
print(f"  Date range: {df_reports['date'].min().year} – {df_reports['date'].max().year}")
print(f"\n  VADER Sentiment:")
print(f"    Positive (>0.05):  {(df_reports['vader_compound']>0.05).sum():,} ({100*(df_reports['vader_compound']>0.05).mean():.1f}%)")
print(f"    Neutral:           {((df_reports['vader_compound']>=-0.05)&(df_reports['vader_compound']<=0.05)).sum():,} ({100*((df_reports['vader_compound']>=-0.05)&(df_reports['vader_compound']<=0.05)).mean():.1f}%)")
print(f"    Negative (<-0.05): {(df_reports['vader_compound']<-0.05).sum():,} ({100*(df_reports['vader_compound']<-0.05).mean():.1f}%)")
print(f"\n  NRC Dominant Emotions (mean score):")
emo_rank = sorted([(e, df_reports[e].mean()) for e in EMOTIONS[:8]], key=lambda x: -x[1])
for rank, (e, score) in enumerate(emo_rank, 1):
    print(f"    #{rank} {e.capitalize():15s}: {score:.5f}")
print(f"\n  Entity Reports:")
print(f"    Total:             {len(df_entity):,} ({100*len(df_entity)/total:.2f}%)")
print(f"    Mean fear score:   {df_entity['fear'].mean():.5f} vs {df_reports['fear'].mean():.5f} (all reports)")
print(f"    Mean compound:     {df_entity['vader_compound'].mean():.4f} vs {df_reports['vader_compound'].mean():.4f} (all reports)")
print(f"\n  Outputs:")
for i in range(1, 8):
    print(f"    fig0{i}_*.png")

conn.close()
print("\n  Done.\n")
