# Inside the ii-V-I: An Ethnomusicology-Oriented Reframing

## Research Question

**How do improvisers' note choices over ii-V-I progressions reflect historically associated practices of tension, resolution, and metric placement, and how do those corpus-level tendencies support or complicate canonical narratives of jazz style?**

This version of the project treats the computational metrics as evidence about improvisational practice, historical discourse, and pedagogy rather than as a style-classification feature set. The goal is not to infer the "true essence" of a style, but to ask which familiar jazz-historical claims leave measurable traces in a large solo corpus and which claims start to blur once performer-level variation is taken seriously.

## Argument

The original project already showed that harmony-aware metrics capture information that pitch-class histograms miss. The ethnomusicological reframing keeps that result, but changes the emphasis:

- ii-V-I passages are treated as a historically meaningful analytic site, not just a convenient machine-learning unit.
- Metrics such as strong-beat chord-tone targeting and altered extension use are read as operationalizations of discourse-laden practices.
- Style labels are treated as historical groupings and database annotations, not stable musical essences.
- Performer-level variation is treated as part of the result rather than as noise around the style means.

## What Holds Up From the Existing Results

Several claims remain strong after reframing:

- Aggregate chord-tone density is not very style-sensitive, but **metrical placement** is. The strongest omnibus contrast in the beat-position family is `ct_strong_overall`, not the chord-tone totals.
- **Altered extension rate** is a robust style-sensitive metric. It is one of the clearest quantitative traces of harmonic-language differences in the current feature set.
- Pitch histograms and contextual metrics are complementary, not interchangeable. Similar pitch inventories can still support different metrical and harmonic practices.
- The metric space is genuinely multidimensional. The results are not reducible to one generic "complexity" axis.

## New Ethnomusicology-Oriented Analysis

The new follow-up script [analyze_ethno.py](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/analyze_ethno.py) adds three things:

- Pairwise style contrasts for the most historically meaningful metrics with Benjamini-Hochberg correction.
- Direct comparison of style effects and performer effects.
- Performer-centered case-study summaries for canonical figures across Swing, Bebop, Cool, Hard Bop, and Postbop.

Outputs are written to [output/ethno/style_pairwise_key_metrics.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/style_pairwise_key_metrics.csv), [output/ethno/performer_vs_style_effects.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/performer_vs_style_effects.csv), [output/ethno/performer_metric_profiles.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/performer_metric_profiles.csv), and [output/ethno/case_study_performers.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/case_study_performers.csv).

## Main Findings in This Reframing

### 1. Some canonical style narratives survive, but only in specific dimensions

- COOL exceeds POSTBOP in strong-beat chord-tone density by about 0.052 (`p_bh = 2.1e-05`), which supports a metrical-placement contrast between cooler and later postbop practice.
- POSTBOP exceeds COOL in altered extension rate by about 0.026 (`p_bh = 1.0e-06`), which supports the historical narrative of expanded altered-dominant language.
- BEBOP exceeds COOL in pitch-class entropy by about 0.182 (`p_bh = 1.85e-08`), suggesting that repertoire of available materials may be broader even when raw pitch inventories overlap.

### 2. Performer effects are often larger than style effects

Across six key metrics, performer-level eta-squared exceeds style-level eta-squared in every case in [output/ethno/performer_vs_style_effects.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/performer_vs_style_effects.csv). The gap is especially large for:

- `chromaticism`: performer eta-squared `0.111` vs style `0.008`
- `pc_entropy`: performer `0.091` vs style `0.017`
- `altered_rate`: performer `0.076` vs style `0.015`

That does not make the style results worthless. It means style is only one layer of organization in the corpus, and performer-specific practice is often more explanatory than the style label alone.

### 3. Canonical performers complicate the style bins

The case-study summaries in [output/ethno/case_study_performers.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/case_study_performers.csv) show that several major players do not simply instantiate their style averages:

- Benny Carter sits above the SWING mean for strong-beat targeting but below it for extension rate and chromaticism.
- Joe Lovano's POSTBOP corpus shows high extension use but notably **below-style** altered-rate and chromaticism values.
- Miles Davis, within the HARDBOP-labeled subset here, sits below the style mean on strong-beat targeting, altered-rate, entropy, and smoothness while sitting above it on extension rate.
- John Coltrane's corpus presence here does not look maximally altered by default, which is a useful reminder that database labels, tune selection, and corpus slice matter.

These are not failures of the project. They are exactly the kinds of findings that make the study more historically and ethnographically usable.

## Strong Claims You Can Make

- The project operationalizes historically meaningful improvisational practices over ii-V-I progressions.
- Context-sensitive metrics recover musically interpretable differences that pitch-class histograms alone miss.
- Altered tension use and metrical placement provide stronger evidence of historically associated style tendencies than gross chord-tone totals do.
- Performer-level variation is substantial and sometimes exceeds style-level differentiation, so style should be treated as a tendency structure rather than an essence.

## Claims To Avoid

- Do not claim that the metrics "solve" jazz style.
- Do not claim that the corpus confirms pedagogical narratives without remainder.
- Do not treat WJD style labels as if they were neutral or passage-specific categories.
- Do not let the classification experiment lead the paper. It is supportive evidence, not the best ethnomusicological contribution.

## Suggested Paper Thesis

**Corpus analysis of ii-V-I note choice is most valuable when it is used to test historically meaningful claims about improvisational practice, not when it is used to reduce jazz style to a classification problem.**

## How To Run

```bash
python3 analyze_ethno.py output/251_instances.csv output/251_notes.csv
```

This script does not alter the original outputs. It writes a parallel comparison package under `output/ethno/`.
