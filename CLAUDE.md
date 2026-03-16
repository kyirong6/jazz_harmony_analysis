# ii-V-I Note Choice Metrics — Jazz Improvisation Research

## Research Question

**Can a small set of interpretable, domain-grounded metrics capture meaningful variation in how jazz improvisers navigate ii-V-I progressions — and do these metrics reveal structure that raw pitch-class distributions miss?**

Target venue: ISMIR. Paper uses LaTeX + BibTeX. Note: use `ii--V--I` in LaTeX (double hyphen for en-dash, Unicode en-dash breaks compilation).

## Working Title

*Inside the ii--V--I: Interpretable Metrics for Analyzing Note Selection in Jazz Improvisation*

## Abstract (Draft — placeholders in brackets)

Computational studies of jazz improvisation have largely relied on global melodic features or raw pitch-class distributions to characterize soloists' styles. While informative, these representations are not grounded in the harmonic context that shapes improvisers' note choices in practice. We propose a small set of interpretable, domain-grounded metrics designed to capture how jazz musicians navigate ii-V-I progressions — the most fundamental harmonic unit in tonal jazz. Drawing on established jazz theory, each metric operationalizes a specific dimension of melodic practice over chord changes. We extract [N] ii-V-I instances from [N] solos in the Weimar Jazz Database, align the corresponding melody notes to each harmonic segment, and compute our proposed metrics alongside baseline pitch-class distributions. We evaluate whether the metrics capture meaningful variation across style periods, performers, and tempo classes, and whether they reveal structure that raw distributional features miss. Our results indicate that [key finding]. We release our extraction pipeline and annotated dataset to support further research.

## Data Source: Weimar Jazz Database (WJD)

- **456 solos**, 78 artists, 1925–2009
- SQLite database: `wjazzd.db`
- Download from: https://jazzomat.hfm-weimar.de
- Required citation: Pfleiderer et al. (2017), *Inside the Jazzomat*

### Key Tables and Schema

**`melody`** — one row per note event:
- `eventid`, `melid`, `onset`, `pitch` (fractional MIDI), `duration`
- `bar`, `beat`, `tatum`, `division`, `beatdur`
- `loud_max`, `f0_mod`

**`beats`** — one row per beat, carries chord annotations:
- `beatid`, `melid`, `onset`, `bar`, `beat`
- `chord` (string, e.g., "D-7", "G7", "Cj7")
- `form`, `bass_pitch`, `chorus_id`

**`solo_info`** — metadata per solo:
- `melid`, `performer`, `title`, `instrument`, `style`
- `avgtempo`, `tempoclass`, `rhythmfeel`, `key`
- Style values: TRADITIONAL, SWING, BEBOP, COOL, HARDBOP, POSTBOP, FREE, FUSION, OTHER, MIX

**`composition_info`** — tune-level metadata:
- `compid`, `title`, `composer`, `form`, `tonalitytype`, `genre`

**`track_info`** — recording metadata:
- `trackid`, `recordingdate`, `lineup`

**`record_info`** — album metadata:
- `recordid`, `artist`, `label`, `releasedate`

**`sections`** — phrase/chord/form/chorus sections:
- `melid`, `type` (PHRASE, CHORD, FORM, CHORUS, KEY), `start`, `end`, `value`

### WJD Chord Symbol Conventions

- `-7` = minor 7th (e.g., `D-7` = Dm7)
- `j7` = major 7th (e.g., `Cj7` = Cmaj7)
- `7` = dominant 7th (e.g., `G7`)
- `-7b5` = half-diminished (e.g., `F#-7b5`)
- `o7` = diminished 7th
- `7alt`, `7#9`, `7b9` = altered dominants
- `NC` = no chord

## Metrics

### Currently Implemented

| Metric | Description | Range |
|--------|-------------|-------|
| `ct_density_{ii,v,i}` | Fraction of notes that are chord tones of the local chord | 0–1 |
| `ct_strong_overall` | Chord-tone density on strong beats (1, 3) | 0–1 |
| `ct_weak_overall` | Chord-tone density on weak beats (2, 4) | 0–1 |
| `ct_sw_ratio_overall` | Ratio of strong-beat to weak-beat CT density | ≥0 |
| `extension_rate` | Fraction of notes classified as chord extensions (9, 11, 13, alterations) | 0–1 |
| `altered_rate` | Fraction of notes that are altered extensions (b9, #9, #11, b13) | 0–1 |
| `chromaticism` | Fraction of non-diatonic notes relative to key center major scale | 0–1 |
| `pc_entropy` | Shannon entropy of scale-degree distribution (bits) | 0–3.58 |
| `vl_smoothness` | Mean absolute interval between consecutive notes (semitones) | ≥0 |
| `resolution_strength` | Whether last V note resolves by step to I chord tone | 0, 0.5, 1.0 |

### Note Classification System

Each note is classified into one of four categories based on local scale degree and chord quality:
- **chord_tone**: R, 3, 5, 7
- **extension**: available tensions (9, 11, 13, b9, #9, #11, b13)
- **avoid**: clashes with chord tone (e.g., natural 4 over maj7/dom7)
- **chromatic**: no diatonic role over this chord quality

### Possible Extensions (Lower Priority)

- Approach-note classification (chromatic approach, diatonic approach, leap)
- Enclosure detection (notes bracketed by upper/lower neighbors before chord tone)
- Guide-tone tracking (how closely 3rd and 7th are targeted at chord changes)

## Experimental Plan

### Experiment 1: Metric vs. Distribution — Style Classification
- Represent each ii-V-I instance two ways: (a) 12-dim pitch-class histogram, (b) metric vector (~5-7 dims)
- Train simple classifiers (logistic regression, random forest) to predict style label
- Compare accuracy, F1, confusion matrices
- **Key claim**: if metric vector matches or beats histogram with fewer dimensions + interpretable features, that's the core result

### Experiment 2: Metric Correlation Structure
- Pairwise correlation matrix between all metrics
- PCA / factor analysis on metric space
- Interpret principal components musically
- **Key claim**: if metrics are not redundant (moderate or low correlation), each captures a genuinely different dimension

### Experiment 3: Metric Profiles as Style Signatures
- Mean metric profile per style period (radar chart / parallel coordinates)
- MANOVA or Kruskal-Wallis on each metric across style groups
- Report effect sizes (eta-squared), not just p-values
- **Key claim**: profiles should be visually distinct and musically interpretable

### Experiment 4: What Distributions Miss
- Find cases where two groups have similar pitch-class histograms (low Jensen-Shannon divergence) but different metric profiles
- The mechanism: metrical position. Same pitches, different beat placement → same histogram, different metrics
- Can also construct synthetic demonstration

### Experiment 5: Beat-Position Interaction (strongest novel angle)
- CT density on strong beats vs. weak beats, compared across styles/artists
- Jazz pedagogy predicts strong-beat chord-tone placement
- Raw histograms cannot capture this by definition
- **This is probably the single best argument for "structure that distributions miss"**

### Critical First Step
**Run the census before anything else.** Count ii-V-I instances per style, per artist, per decade. This determines which experiments are feasible and whether categories need merging.

## Codebase Structure

```
wjd_251_analysis/
├── chord_utils.py          # Chord parsing + ii-V-I detection engine
├── extract_251.py          # Main pipeline: DB → instances + notes CSVs
├── analyze_251.py          # Descriptive analysis + visualization
├── test_chord_utils.py     # Unit tests (11 tests, all passing)
├── references.bib          # ISMIR-format bibliography (23 entries)
└── output/                 # Generated after running pipeline
    ├── 251_instances.csv   # One row per ii-V-I instance with metrics
    ├── 251_notes.csv       # One row per note within a ii-V-I
    ├── census.txt          # Instance counts by style/performer/key/etc.
    └── figures/            # All generated plots
```

### How to Run

```bash
# Run extraction (generates CSVs)
python extract_251.py /path/to/wjazzd.db

# Run analysis (generates figures + census)
python analyze_251.py output/251_instances.csv output/251_notes.csv

# Run tests
python test_chord_utils.py
```

### Implementation Status

- [x] Chord symbol parser (handles all WJD conventions)
- [x] ii-V-I detection (major, minor, optional tritone sub)
- [x] Note alignment to chord segments via bar/beat position
- [x] Global and local scale-degree computation
- [x] Five initial metrics (ct_density, chromaticism, entropy, smoothness, resolution)
- [x] Unit tests (11/11 passing)
- [x] Census generation
- [x] Basic visualization (scale-degree profiles, box plots, era trends)
- [x] BibTeX references file (ISMIR format, 23 entries)
- [x] Beat-weighted chord-tone density (strong vs. weak beats)
- [x] Classification experiment (metric vector vs. histogram)
- [x] Correlation structure analysis (PCA on metric space)
- [x] Style profile statistical tests (Kruskal-Wallis)
- [x] Jensen-Shannon divergence comparison (what distributions miss)
- [ ] Synthetic demonstration of metrical blindspot
- [ ] ISMIR LaTeX paper draft

## Key Design Decisions

- **Use `beats` table for chord detection** (not `sections`): gives beat-level chord labels with bar/beat positions, easier for scanning consecutive changes and aligning melody notes.
- **Two scale-degree systems**: global (relative to key center of the ii-V-I) and local (relative to each chord's root). Global for overall passage analysis, local for per-chord behavior.
- **Key center derived from I chord root**, not from `solo_info.key` field. A tune in C major may have ii-V-Is to other keys.
- **Chord spans collapsed before scanning**: consecutive beats with same chord symbol are merged, so a ii chord lasting 2 bars followed by V lasting 2 bars is detected as one progression.

## Known Limitations of WJD

- Weighted toward male American artists, heavier in bebop–postbop era
- Monophonic melody lines only (single-note improvisation)
- Uneven sampling across artists and eras — some comparative claims need careful sample-size caveats
- Style labels are assigned per solo, not per passage — a "postbop" solo might contain very traditional ii-V-I language in places

## Bibliography (Citation Keys)

Section 1 — Domain Knowledge: `Book94Berliner:01`, `Book09Larson:01`, `Book95Levine:01`, `Book01Russell:01`

Section 2 — Prior Quantitative Work: `PHD23Abrams:01`, `MP95Jarvinen:01`, `MP95Toiviainen:01`, `ISMIR18Weiss:01`

Section 3 — WJD Infrastructure: `MP21Corcoran:01`, `Chapter18Frieler:01`, `JP20Frieler:01`, `ISMIR18Frieler:01`, `MS16Frieler:01`, `TISMIR22Frieler:01`, `Book17Pfleiderer:01`

Section 4 — Cognitive/Pattern Foundations: `JEP21Beaty:01`, `Book90Krumhansl:01`, `MP14Norgaard:01`, `COG23Norgaard:01`, `JERP22Norgaard:01`, `PHD74Owens:01`, `Chapter88Pressing:01`

Section 5 — Interpretable MIR: `ARXIV25Cheston:01`, `RSOS24Riley:01`

Section 6 — Harmonic/Chord Theory: `INFO25Raposo:01`, `Book05Rawlins:01`

## Dependencies

- Python 3.10+
- pandas, numpy, matplotlib, scipy, scikit-learn
- wjazzd.db (SQLite, from Jazzomat project)
