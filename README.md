# ✦ kpop lyrics explorer

how much english is actually in kpop lyrics, and has it changed over time?

i scraped 13,000+ songs from [color coded lyrics](https://colorcodedlyrics.com), tagged every word by language, and built this dashboard to find out.

## live demo

[kpop lyrics explorer](https://kpop-lyrics-explorer.streamlit.app/)

## running locally

```bash
git clone https://github.com/orbitingpluto/kpop-lyrics-explorer
cd kpop-lyrics-explorer
pip install -r requirements.txt
streamlit run app.py
```

## project structure

```
data/processed/   cleaned CSVs + lookup JSONs used by the app
data/raw/         original scraped data
scripts/          one-off pipeline scripts (scraping, cleaning, regression)
src/utils.py      shared helpers and constants
```
## how the data was built
 
**collecting songs.** the scraper walks the site's artist index, collects every song post for each artist, and skips japanese and chinese releases, index/profile posts, and alternate versions (remixes, instrumentals, acoustic, repacks). requests are paced with short random delays.
 
**counting words.** for each song, the scraper reads the original-language (hangul) lyrics column and:
 
1. removes [bracketed] and (parenthetical) text, such as stage directions and ad-libs
2. splits the rest on whitespace
3. classifies each word by script:
   - hangul only → **korean**
   - latin letters only → **english**
   - both → **mixed**
   - neither → **other**
4. counts a list of vocalizations (*oh, yeah, la, …*) separately from english
only counts and percentages are stored. the lyrics text itself is not saved.
 
**percentages.** `pct_english_without_voc` is english ÷ (korean + english). the "with vocalizations" version adds vocalizations to both the english count and the total. mixed and other words are left out of both. songs with no korean or english words get no percentage.
 
**release type.** each song is labeled `jpn`, `ch`, `en` (english-only), `kor` (no english words), or `koreng` (everything else).
 
**cleaning.** rows that failed to scrape are dropped, except japanese and chinese releases and english-only songs, which are kept and labeled. duplicates are removed by URL, and only songs dated 2010–2026 are included.
 
**artist trends.** for each artist with 10+ songs across 3+ years, i fit a linear trend to their yearly average english percentage.
 
## data notes
 
- lyrics counts and dates are from [color coded lyrics](https://colorcodedlyrics.com)
- only artists with 10+ songs are included in the artist comparisons
- english % excludes vocalizations (uh, oh, yeah) by default
- agency/generation tags are from wikipedia and fan wikis, and may be outdated
## limitations
 
- **"english" means written in latin script, not "is an english word."** english loanwords written in hangul (콘서트) count as korean, and spanish would technically count as English, though its presence in kpop is negligible considering the size of the data. 
- **words are whitespace-separated tokens,** so a word with a particle attached counts once.
- **vocalizations followed by punctuation** (e.g. `yeah,`) aren't matched by the vocalization list and are counted as english. i expect this to be rare, since the source lyrics have little punctuation and parenthetical ad-libs are removed first, but i haven't measured it. it only affects the "without vocalizations" percentages.
- **songs whose lyrics page couldn't be parsed are dropped,** which could skew results if parse failures aren't random.
- **the dataset is all songs found on the site,** and it's limited to what the site has covered.
- **dates come from the site's post dates,** which may differ slightly from actual release dates.
- **artist trends are exploratory.** each fit uses yearly averages from as few as three data points, with no weighting by songs per year, so treat slopes and p-values as suggestive.
- **everything depends on one fan-run site's formatting and accuracy.**

## built with

streamlit · plotly · pandas · scipy
