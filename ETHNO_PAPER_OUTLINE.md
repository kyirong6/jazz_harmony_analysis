# Ethnomusicology-Oriented Paper Outline

## Working Thesis

Corpus analysis of ii-V-I note choice is most useful when it tests historically meaningful claims about improvisational practice rather than treating style as a pure classification target.

## 1. Introduction

Open with the problem that large-scale computational studies of jazz often treat style as aggregate note content. State that this loses harmonic function, metrical placement, and practice-level detail. Introduce ii-V-I as a musically and historically privileged site where those issues become legible.

End the introduction with a restrained claim:

Interpretable ii-V-I metrics recover small but robust style tendencies, especially in metrical targeting and altered-tension use, while also showing that performer-level variation often exceeds style-level separation.

## 2. Background

Bring three literatures together.

- Jazz pedagogy and theory: chord-tone targeting, tension use, altered dominants, resolution.
- Jazz studies and ethnomusicology: style as discourse, lineage, canon formation, and the danger of treating style labels as essences.
- MIR / computational musicology: the limitations of pitch-class distributions and global feature spaces.

This is where you explicitly say that the paper is not trying to reduce style to a static signature.

## 3. Corpus and Method

Describe the Weimar Jazz Database and the extraction pipeline. Then define the metrics as operationalizations of discourse-laden practices:

- strong-beat chord-tone density -> metrical placement and target-tone practice
- altered-rate -> altered-dominant vocabulary
- extension-rate -> upper-structure usage more broadly
- entropy -> spread and balance of available pitch materials
- smoothness -> intervallic organization and resolution profile

Add a limitations paragraph right here, not only at the end.

## 4. Results

Put the experiments in this order.

### 4.1 Beat placement over aggregate note totals

Use current Experiment 5 and the strong-beat results from Experiment 3. This should be the lead result.

### 4.2 Altered tensions as historical vocabulary

Use current Experiment 6. Emphasize altered-rate more than extension-rate.

### 4.3 What pitch distributions miss

Use Experiment 4 to show why contextual metrics matter.

### 4.4 Multidimensionality of practice

Use Experiment 2 to show the metrics are not redundant.

### 4.5 Classification as secondary support

Use Experiment 1 briefly. The point is complementarity, not predictive triumph.

### 4.6 Performer effects and case studies

Use the new outputs in `output/ethno/`. This is the part that turns the paper from a style-bin study into a performer-aware account.

## 5. Discussion

Organize the discussion around three claims.

- Which canonical narratives are supported.
- Which are only partially supported.
- Which get complicated once performer-level variation is included.

This is also where you should discuss why the project is ethnomusicologically informed rather than purely music-theoretical:

- style is handled as historical discourse;
- performers remain audible in the analysis;
- corpus trends are interpreted as tendencies, not essences.

## 6. Conclusion

Close with a measured statement:

ii-V-I corpus metrics can connect computational analysis to historically meaningful improvisational practices, but they are most valuable when used to complicate style discourse rather than flatten it.

## Writing Rules

- Lead with practices, not classifiers.
- Use "tendency," "trace," and "historically associated practice" more often than "signature."
- Keep at least one paragraph in every major results section tied to actual musical listening or performer discourse.
- Avoid claiming confirmation when the result is really compatibility or partial support.

## Minimum Additional Work Before Writing

- Add 3 to 6 short musical case studies built from the performers in [output/ethno/case_study_performers.csv](/Users/ckyirong/Desktop/Masters/sem_2/symbolic/project/output/ethno/case_study_performers.csv).
- Pull supporting quotations or paraphrases from jazz scholarship for beat placement and altered tension practice.
- Decide whether you want to keep the paper primarily MIR-facing or move further toward jazz studies. The current material can support either, but the tone and literature review will differ.
