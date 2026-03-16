"""
extract_251.py — Full pipeline for ii-V-I extraction and note-choice analysis.

Usage:
    python extract_251.py /path/to/wjazzd.db

This script:
  1. Connects to the WJD SQLite database
  2. For each solo, extracts beats (with chords) and detects ii-V-I progressions
  3. Aligns melody notes to each ii-V-I segment
  4. Computes scale-degree profiles and initial metrics
  5. Exports a clean dataset for further analysis
"""

import sqlite3
import sys
import json
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict

import pandas as pd
import numpy as np

from chord_utils import (
    parse_chord, detect_251_in_beats, TwoFiveOne,
    interval, PC_TO_NOTE, NOTE_TO_PC
)

# ─── Database queries ─────────────────────────────────────────────────────────

SQL_SOLO_INFO = """
SELECT 
    s.melid, s.performer, s.title, s.instrument, s.style,
    s.avgtempo, s.tempoclass, s.rhythmfeel, s.key,
    c.composer, c.form AS comp_form, c.tonalitytype, c.genre,
    t.recordingdate,
    r.artist AS record_artist, r.label
FROM solo_info s
JOIN composition_info c ON s.compid = c.compid
JOIN track_info t ON s.trackid = t.trackid
JOIN record_info r ON s.recordid = r.recordid
"""

SQL_BEATS = """
SELECT beatid, melid, onset, bar, beat, chord, form, bass_pitch, chorus_id
FROM beats
WHERE melid = ?
ORDER BY onset
"""

SQL_MELODY = """
SELECT eventid, melid, onset, pitch, duration, bar, beat, tatum, 
       division, beatdur, loud_max, f0_mod
FROM melody
WHERE melid = ?
ORDER BY onset
"""


# ─── Note alignment and scale-degree computation ─────────────────────────────

def midi_to_pc(midi_pitch: float) -> int:
    """Convert (fractional) MIDI pitch to pitch class 0-11."""
    return int(round(midi_pitch)) % 12


def pc_to_scale_degree(note_pc: int, key_pc: int) -> int:
    """
    Compute the chromatic scale degree (0-11) of a note relative to a key.
    0 = root, 1 = b9, 2 = 9, 3 = b3/#9, 4 = 3, 5 = 11, 6 = #11/b5,
    7 = 5, 8 = b13/#5, 9 = 13/6, 10 = b7, 11 = 7
    """
    return (note_pc - key_pc) % 12


# Semantic labels for each chromatic scale degree
DEGREE_LABELS = {
    0: '1', 1: 'b9', 2: '9', 3: 'b3', 4: '3', 5: '11',
    6: '#11', 7: '5', 8: 'b13', 9: '13', 10: 'b7', 11: '7'
}

# Chord tones for each chord function within a ii-V-I
# Scale degrees relative to the KEY CENTER (not chord root)
CHORD_TONES_MAJOR = {
    'ii': {2, 5, 9, 0},     # D F A C in key of C -> scale degrees 2,5,9,0
    'V':  {7, 11, 2, 5},    # G B D F in key of C -> scale degrees 7,11,2,5
    'I':  {0, 4, 7, 11},    # C E G B in key of C -> scale degrees 0,4,7,11
}

# Chord tones relative to each chord's OWN root
CHORD_TONES_LOCAL = {
    'min7': {0, 3, 7, 10},      # R b3 5 b7
    'dom7': {0, 4, 7, 10},      # R 3 5 b7
    'maj7': {0, 4, 7, 11},      # R 3 5 7
    'min7b5': {0, 3, 6, 10},    # R b3 b5 b7
}

# ─── Fine-grained note classification (extensions / avoid / chromatic) ───────
#
# Each chord quality maps local scale degrees (0-11) to categories.
# Based on standard jazz theory (Levine 1995, Rawlins & Bahha 2005):
#   chord_tone   — R, 3, 5, 7 (the defining chord tones)
#   extension    — available tensions: 9, 11, 13 and standard alterations
#   avoid        — notes that clash with the chord and are not used as tensions
#   chromatic    — passing tones with no diatonic role over this chord quality
#
# Local scale degree reference (semitones above root):
#   0=R  1=b9  2=9  3=b3/#9  4=3  5=11  6=#11/b5  7=5  8=b13/#5  9=13  10=b7  11=7

NOTE_CATEGORIES = {
    'dom7': {
        # Chord tones: R 3 5 b7
        0: 'chord_tone',    # R
        4: 'chord_tone',    # 3
        7: 'chord_tone',    # 5
        10: 'chord_tone',   # b7
        # Extensions (all available on dom7 — the most flexible chord)
        1: 'extension',     # b9
        2: 'extension',     # 9
        3: 'extension',     # #9
        6: 'extension',     # #11
        8: 'extension',     # b13
        9: 'extension',     # 13
        # Avoid
        5: 'avoid',         # 11 (natural 4) — clashes with 3
        11: 'chromatic',    # maj7 — clashes with b7
    },
    'maj7': {
        # Chord tones: R 3 5 7
        0: 'chord_tone',    # R
        4: 'chord_tone',    # 3
        7: 'chord_tone',    # 5
        11: 'chord_tone',   # 7
        # Extensions
        2: 'extension',     # 9
        6: 'extension',     # #11
        9: 'extension',     # 13
        # Avoid
        5: 'avoid',         # 11 (natural 4) — clashes with 3
        # Chromatic / non-diatonic
        1: 'chromatic',     # b9
        3: 'chromatic',     # #9/b3
        8: 'chromatic',     # b13/#5
        10: 'chromatic',    # b7
    },
    'min7': {
        # Chord tones: R b3 5 b7
        0: 'chord_tone',    # R
        3: 'chord_tone',    # b3
        7: 'chord_tone',    # 5
        10: 'chord_tone',   # b7
        # Extensions
        2: 'extension',     # 9
        5: 'extension',     # 11 (natural 4 — available on minor)
        9: 'extension',     # 13
        # Avoid
        8: 'avoid',         # b13 — clashes with 5 in dorian context
        # Chromatic
        1: 'chromatic',     # b9
        4: 'chromatic',     # 3 (major 3rd over minor chord)
        6: 'chromatic',     # #11/b5
        11: 'chromatic',    # 7 (major 7th)
    },
    'min7b5': {
        # Chord tones: R b3 b5 b7
        0: 'chord_tone',    # R
        3: 'chord_tone',    # b3
        6: 'chord_tone',    # b5
        10: 'chord_tone',   # b7
        # Extensions
        2: 'extension',     # 9 (available in locrian #2)
        5: 'extension',     # 11
        8: 'extension',     # b13
        # Avoid / chromatic
        1: 'avoid',         # b9 — defines locrian, often avoided
        4: 'chromatic',     # 3 (major 3rd)
        7: 'chromatic',     # 5 (natural — contradicts b5)
        9: 'chromatic',     # 13
        11: 'chromatic',    # 7 (major 7th)
    },
}

# Human-readable extension labels keyed by (chord_type, local_degree)
EXTENSION_LABELS = {
    # dom7
    ('dom7', 1): 'b9', ('dom7', 2): '9', ('dom7', 3): '#9',
    ('dom7', 6): '#11', ('dom7', 8): 'b13', ('dom7', 9): '13',
    # maj7
    ('maj7', 2): '9', ('maj7', 6): '#11', ('maj7', 9): '13',
    # min7
    ('min7', 2): '9', ('min7', 5): '11', ('min7', 9): '13',
    # min7b5
    ('min7b5', 2): '9', ('min7b5', 5): '11', ('min7b5', 8): 'b13',
}

# Which extensions count as "altered" (chromatic alterations of standard tensions)
ALTERED_EXTENSIONS = {'b9', '#9', '#11', 'b13'}


def classify_note(local_degree: int, chord_type: str) -> tuple[str, str]:
    """
    Classify a note by its local scale degree and chord context.

    Returns (category, extension_label):
      category: 'chord_tone', 'extension', 'avoid', or 'chromatic'
      extension_label: e.g. '9', 'b9', '#11' if category is 'extension', else ''
    """
    cats = NOTE_CATEGORIES.get(chord_type)
    if cats is None:
        return ('unknown', '')
    category = cats.get(local_degree, 'chromatic')
    ext_label = EXTENSION_LABELS.get((chord_type, local_degree), '')
    return (category, ext_label)


def get_notes_in_bar_beat_range(melody_notes: list[dict],
                                 start_bar: int, start_beat: int,
                                 end_bar: int, end_beat: int) -> list[dict]:
    """
    Extract melody notes falling within a bar/beat range (inclusive on both ends).
    """
    result = []
    for n in melody_notes:
        n_bar = n['bar']
        n_beat = n['beat']
        # Simple comparison: (bar, beat) tuples
        if (n_bar, n_beat) >= (start_bar, start_beat) and \
           (n_bar, n_beat) < (end_bar, end_beat):
            result.append(n)
    return result


def get_notes_for_chord_span(melody_notes: list[dict],
                              beat_rows: list[dict],
                              target_bar: int, target_beat: int,
                              next_bar: int, next_beat: int) -> list[dict]:
    """
    Get melody notes sounding during a specific chord span.
    The span runs from (target_bar, target_beat) up to (but not including)
    (next_bar, next_beat).
    """
    return get_notes_in_bar_beat_range(
        melody_notes, target_bar, target_beat, next_bar, next_beat
    )


# ─── Metrics ──────────────────────────────────────────────────────────────────

def chord_tone_density(notes_pcs: list[int], chord_root_pc: int,
                        chord_type: str) -> float:
    """
    Fraction of notes that are chord tones of the given chord.

    Parameters
    ----------
    notes_pcs : pitch classes of the notes
    chord_root_pc : root pitch class of the chord
    chord_type : one of 'min7', 'dom7', 'maj7', 'min7b5'
    """
    if not notes_pcs:
        return float('nan')

    ct = CHORD_TONES_LOCAL.get(chord_type, set())
    count = sum(1 for pc in notes_pcs if (pc - chord_root_pc) % 12 in ct)
    return count / len(notes_pcs)


def beat_weighted_chord_tone_density(notes: list[dict], chord_root_pc: int,
                                      chord_type: str) -> tuple[float, float, float]:
    """
    Compute chord-tone density separately for strong and weak beats.

    Strong beats = 1, 3 (downbeat, beat three)
    Weak beats   = 2, 4 (backbeats)

    Parameters
    ----------
    notes : list of note dicts with 'pitch' and 'beat' keys
    chord_root_pc : root pitch class of the chord
    chord_type : one of 'min7', 'dom7', 'maj7', 'min7b5'

    Returns
    -------
    (ct_strong, ct_weak, ratio) where ratio = ct_strong / ct_weak (NaN if ct_weak == 0)
    """
    ct = CHORD_TONES_LOCAL.get(chord_type, set())

    strong_pcs = [midi_to_pc(n['pitch']) for n in notes if n['beat'] in (1, 3)]
    weak_pcs = [midi_to_pc(n['pitch']) for n in notes if n['beat'] in (2, 4)]

    def _density(pcs):
        if not pcs:
            return float('nan')
        return sum(1 for pc in pcs if (pc - chord_root_pc) % 12 in ct) / len(pcs)

    ct_strong = _density(strong_pcs)
    ct_weak = _density(weak_pcs)

    if np.isnan(ct_strong) or np.isnan(ct_weak) or ct_weak == 0:
        ratio = float('nan')
    else:
        ratio = ct_strong / ct_weak

    return ct_strong, ct_weak, ratio


def chromaticism_index(notes_pcs: list[int], key_pc: int) -> float:
    """
    Fraction of notes that are non-diatonic relative to the major scale
    of the key center.
    
    Diatonic PCs (relative to key): {0, 2, 4, 5, 7, 9, 11}
    """
    if not notes_pcs:
        return float('nan')
    
    diatonic = {0, 2, 4, 5, 7, 9, 11}
    count = sum(1 for pc in notes_pcs if (pc - key_pc) % 12 not in diatonic)
    return count / len(notes_pcs)


def pitch_class_entropy(notes_pcs: list[int], key_pc: int) -> float:
    """
    Shannon entropy of the scale-degree distribution (in bits).
    Higher entropy = more evenly distributed pitch choices.
    """
    if not notes_pcs:
        return float('nan')
    
    degrees = [(pc - key_pc) % 12 for pc in notes_pcs]
    counts = np.zeros(12)
    for d in degrees:
        counts[d] += 1
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def voice_leading_smoothness(pitches: list[float]) -> float:
    """
    Average absolute interval size in semitones between consecutive notes.
    Lower = smoother voice leading.
    """
    if len(pitches) < 2:
        return float('nan')
    
    intervals = [abs(pitches[i+1] - pitches[i]) for i in range(len(pitches) - 1)]
    return np.mean(intervals)


def resolution_strength(v_notes_pcs: list[int], i_notes_pcs: list[int],
                         key_pc: int) -> float:
    """
    Measures how strongly the melody resolves from V to I.
    Specifically: does the last note over V resolve by step to a chord tone of I?
    
    Returns a score 0-1:
      1.0 if last V note moves by semitone/whole-tone to an I chord tone
      0.5 if last V note moves by step to any diatonic note
      0.0 otherwise
    """
    if not v_notes_pcs or not i_notes_pcs:
        return float('nan')
    
    last_v = v_notes_pcs[-1]
    first_i = i_notes_pcs[0]
    
    i_chord_tones = {(key_pc + d) % 12 for d in [0, 4, 7, 11]}  # Imaj7
    step = abs(interval(last_v, first_i))
    step = min(step, 12 - step)  # shortest distance
    
    if step <= 2 and first_i in i_chord_tones:
        return 1.0
    elif step <= 2:
        return 0.5
    return 0.0


# ─── Main pipeline ────────────────────────────────────────────────────────────

def extract_all_251s(db_path: str,
                      allow_minor: bool = True,
                      allow_tritone_sub: bool = False,
                      verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full extraction pipeline.
    
    Returns
    -------
    instances_df : DataFrame with one row per ii-V-I instance + metrics
    notes_df : DataFrame with one row per note within a ii-V-I + its context
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    
    # Load solo metadata
    solos = pd.read_sql(SQL_SOLO_INFO, conn)
    if verbose:
        print(f"Loaded {len(solos)} solos from WJD")
    
    all_instances = []
    all_notes = []
    instance_id = 0
    
    for _, solo in solos.iterrows():
        melid = solo['melid']
        
        # Get beats (with chords) for this solo
        cursor = conn.execute(SQL_BEATS, (melid,))
        beat_rows = [dict(row) for row in cursor.fetchall()]
        
        if not beat_rows:
            continue
        
        # Detect ii-V-I progressions
        progressions = detect_251_in_beats(beat_rows, melid,
                                            allow_minor=allow_minor,
                                            allow_tritone_sub=allow_tritone_sub)
        
        if not progressions:
            continue
        
        # Load melody notes for this solo
        cursor = conn.execute(SQL_MELODY, (melid,))
        melody_notes = [dict(row) for row in cursor.fetchall()]
        
        if not melody_notes:
            continue
        
        for prog in progressions:
            instance_id += 1
            
            # Determine chord boundaries for note extraction.
            # ii runs from (ii_bar, ii_beat) to (v_bar, v_beat)
            # V  runs from (v_bar, v_beat) to (i_bar, i_beat)
            # I  runs from (i_bar, i_beat) to the next chord change
            #    (approximate: use i_bar + reasonable span)
            
            # Find the chord AFTER I to bound the I section
            i_end_bar = prog.i_bar + 2  # default: 2 bars after I starts
            i_end_beat = prog.i_beat
            
            # Try to find next chord change after I
            found_end = False
            for b in beat_rows:
                if (b['bar'], b['beat']) > (prog.i_bar, prog.i_beat):
                    chord_str = b.get('chord', '')
                    if chord_str:
                        parsed = parse_chord(chord_str)
                        if parsed.is_valid and parsed.raw != prog.i_chord.raw:
                            i_end_bar = b['bar']
                            i_end_beat = b['beat']
                            found_end = True
                            break
            
            # Extract notes for each chord
            ii_notes = get_notes_in_bar_beat_range(
                melody_notes, prog.ii_bar, prog.ii_beat,
                prog.v_bar, prog.v_beat)
            v_notes = get_notes_in_bar_beat_range(
                melody_notes, prog.v_bar, prog.v_beat,
                prog.i_bar, prog.i_beat)
            i_notes = get_notes_in_bar_beat_range(
                melody_notes, prog.i_bar, prog.i_beat,
                i_end_bar, i_end_beat)
            
            # Compute pitch classes
            ii_pcs = [midi_to_pc(n['pitch']) for n in ii_notes]
            v_pcs = [midi_to_pc(n['pitch']) for n in v_notes]
            i_pcs = [midi_to_pc(n['pitch']) for n in i_notes]
            all_pcs = ii_pcs + v_pcs + i_pcs
            
            # Compute MIDI pitches for voice-leading
            all_pitches = ([n['pitch'] for n in ii_notes] +
                           [n['pitch'] for n in v_notes] +
                           [n['pitch'] for n in i_notes])
            
            total_notes = len(all_pcs)
            if total_notes == 0:
                continue  # skip empty segments
            
            # Determine chord types for metric computation
            ii_type = 'min7' if prog.mode == 'major' else 'min7b5'
            v_type = 'dom7'
            i_type = 'maj7' if prog.mode == 'major' else 'min7'  # approximate
            
            # ── Compute metrics ──
            ct_ii = chord_tone_density(ii_pcs, prog.ii_chord.root_pc, ii_type)
            ct_v = chord_tone_density(v_pcs, prog.v_chord.root_pc, v_type)
            ct_i = chord_tone_density(i_pcs, prog.i_chord.root_pc, i_type)
            ct_overall = chord_tone_density(
                all_pcs,
                prog.i_chord.root_pc,
                i_type  # use I chord as reference for overall
            )

            # Beat-weighted chord-tone density (strong vs weak beats)
            bw_ii_strong, bw_ii_weak, bw_ii_ratio = beat_weighted_chord_tone_density(
                ii_notes, prog.ii_chord.root_pc, ii_type)
            bw_v_strong, bw_v_weak, bw_v_ratio = beat_weighted_chord_tone_density(
                v_notes, prog.v_chord.root_pc, v_type)
            bw_i_strong, bw_i_weak, bw_i_ratio = beat_weighted_chord_tone_density(
                i_notes, prog.i_chord.root_pc, i_type)
            # Overall strong/weak across all three chord segments
            all_notes_list = ii_notes + v_notes + i_notes
            # For overall, use each note's local chord context
            all_strong_ct = 0
            all_strong_n = 0
            all_weak_ct = 0
            all_weak_n = 0
            for chord_notes, root_pc, ctype in [
                (ii_notes, prog.ii_chord.root_pc, ii_type),
                (v_notes, prog.v_chord.root_pc, v_type),
                (i_notes, prog.i_chord.root_pc, i_type),
            ]:
                ct_set = CHORD_TONES_LOCAL.get(ctype, set())
                for n in chord_notes:
                    pc = midi_to_pc(n['pitch'])
                    is_ct = 1 if (pc - root_pc) % 12 in ct_set else 0
                    if n['beat'] in (1, 3):
                        all_strong_ct += is_ct
                        all_strong_n += 1
                    elif n['beat'] in (2, 4):
                        all_weak_ct += is_ct
                        all_weak_n += 1
            bw_overall_strong = all_strong_ct / all_strong_n if all_strong_n > 0 else float('nan')
            bw_overall_weak = all_weak_ct / all_weak_n if all_weak_n > 0 else float('nan')
            if all_strong_n > 0 and all_weak_n > 0 and all_weak_ct > 0:
                bw_overall_ratio = bw_overall_strong / bw_overall_weak
            else:
                bw_overall_ratio = float('nan')
            
            chrom = chromaticism_index(all_pcs, prog.key_pc)
            entropy = pitch_class_entropy(all_pcs, prog.key_pc)
            smoothness = voice_leading_smoothness(all_pitches)
            resolution = resolution_strength(v_pcs, i_pcs, prog.key_pc)
            
            # Scale-degree distribution (counts)
            degree_dist = np.zeros(12, dtype=int)
            for pc in all_pcs:
                degree_dist[(pc - prog.key_pc) % 12] += 1

            # Build note-level records + accumulate category counts for instance metrics
            cat_counts = {'chord_tone': 0, 'extension': 0, 'avoid': 0, 'chromatic': 0}
            ext_name_counts = defaultdict(int)
            altered_count = 0

            for chord_label, notes_list in [('ii', ii_notes), ('V', v_notes), ('I', i_notes)]:
                if chord_label == 'ii':
                    root_pc = prog.ii_chord.root_pc
                    ctype = ii_type
                elif chord_label == 'V':
                    root_pc = prog.v_chord.root_pc
                    ctype = v_type
                else:
                    root_pc = prog.i_chord.root_pc
                    ctype = i_type

                for n in notes_list:
                    pc = midi_to_pc(n['pitch'])
                    sd = pc_to_scale_degree(pc, prog.key_pc)
                    local_sd = (pc - root_pc) % 12

                    # Fine-grained note classification
                    note_cat, ext_label = classify_note(local_sd, ctype)
                    is_altered = int(ext_label in ALTERED_EXTENSIONS)

                    cat_counts[note_cat] = cat_counts.get(note_cat, 0) + 1
                    if ext_label:
                        ext_name_counts[ext_label] += 1
                    altered_count += is_altered

                    all_notes.append({
                        'instance_id': instance_id,
                        'melid': melid,
                        'performer': solo['performer'],
                        'style': solo['style'],
                        'chord_function': chord_label,
                        'bar': n['bar'],
                        'beat': n['beat'],
                        'beat_strength': 'strong' if n['beat'] in (1, 3) else 'weak',
                        'tatum': n['tatum'],
                        'midi_pitch': n['pitch'],
                        'pitch_class': pc,
                        'scale_degree_global': sd,
                        'scale_degree_global_label': DEGREE_LABELS[sd],
                        'scale_degree_local': local_sd,
                        'scale_degree_local_label': DEGREE_LABELS[local_sd],
                        'note_category': note_cat,
                        'extension_label': ext_label,
                        'is_altered': is_altered,
                        'is_chord_tone': int(note_cat == 'chord_tone'),
                        'duration': n['duration'],
                        'loud_max': n.get('loud_max'),
                        'key_pc': prog.key_pc,
                        'mode': prog.mode,
                    })

            # Build instance record
            instance = {
                'instance_id': instance_id,
                'melid': melid,
                'performer': solo['performer'],
                'title': solo['title'],
                'instrument': solo['instrument'],
                'style': solo['style'],
                'avgtempo': solo['avgtempo'],
                'tempoclass': solo['tempoclass'],
                'rhythmfeel': solo['rhythmfeel'],
                'solo_key': solo['key'],
                'composer': solo['composer'],
                'tonalitytype': solo['tonalitytype'],
                'genre': solo['genre'],
                'recordingdate': solo['recordingdate'],
                'label': solo['label'],
                # ii-V-I specifics
                'key_center': prog.key_name,
                'key_pc': prog.key_pc,
                'mode': prog.mode,
                'ii_chord': prog.ii_chord.raw,
                'v_chord': prog.v_chord.raw,
                'i_chord': prog.i_chord.raw,
                'ii_bar': prog.ii_bar,
                'v_bar': prog.v_bar,
                'i_bar': prog.i_bar,
                'chorus_id': prog.chorus_id,
                # Note counts
                'n_notes_ii': len(ii_notes),
                'n_notes_v': len(v_notes),
                'n_notes_i': len(i_notes),
                'n_notes_total': total_notes,
                # Metrics
                'ct_density_ii': ct_ii,
                'ct_density_v': ct_v,
                'ct_density_i': ct_i,
                # Beat-weighted chord-tone density
                'ct_strong_ii': bw_ii_strong,
                'ct_weak_ii': bw_ii_weak,
                'ct_sw_ratio_ii': bw_ii_ratio,
                'ct_strong_v': bw_v_strong,
                'ct_weak_v': bw_v_weak,
                'ct_sw_ratio_v': bw_v_ratio,
                'ct_strong_i': bw_i_strong,
                'ct_weak_i': bw_i_weak,
                'ct_sw_ratio_i': bw_i_ratio,
                'ct_strong_overall': bw_overall_strong,
                'ct_weak_overall': bw_overall_weak,
                'ct_sw_ratio_overall': bw_overall_ratio,
                # Note category rates
                'extension_rate': cat_counts['extension'] / total_notes,
                'avoid_rate': cat_counts['avoid'] / total_notes,
                'chromatic_rate': cat_counts['chromatic'] / total_notes,
                'altered_rate': altered_count / total_notes,
                'chromaticism': chrom,
                'pc_entropy': entropy,
                'vl_smoothness': smoothness,
                'resolution_strength': resolution,
            }
            
            # Add scale-degree distribution columns
            for d in range(12):
                instance[f'deg_{DEGREE_LABELS[d]}'] = int(degree_dist[d])
            
            all_instances.append(instance)

    conn.close()
    
    instances_df = pd.DataFrame(all_instances)
    notes_df = pd.DataFrame(all_notes)
    
    if verbose:
        print(f"\nExtraction complete:")
        print(f"  {len(instances_df)} ii-V-I instances found")
        print(f"  {len(notes_df)} individual notes within ii-V-I segments")
        if len(instances_df) > 0:
            print(f"\n  By mode:")
            print(f"  {instances_df['mode'].value_counts().to_string()}")
            print(f"\n  By style:")
            print(f"  {instances_df['style'].value_counts().to_string()}")
            print(f"\n  Unique performers: {instances_df['performer'].nunique()}")
            print(f"\n  Mean notes per ii-V-I: {instances_df['n_notes_total'].mean():.1f}")
            print(f"\n  ── Initial metric summaries ──")
            for col in ['ct_density_ii', 'ct_density_v', 'ct_density_i',
                         'ct_strong_overall', 'ct_weak_overall', 'ct_sw_ratio_overall',
                         'extension_rate', 'altered_rate', 'avoid_rate', 'chromatic_rate',
                         'chromaticism', 'pc_entropy', 'vl_smoothness',
                         'resolution_strength']:
                vals = instances_df[col].dropna()
                if len(vals) > 0:
                    print(f"  {col:25s}: mean={vals.mean():.3f}  std={vals.std():.3f}  "
                          f"median={vals.median():.3f}")
    
    return instances_df, notes_df


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python extract_251.py /path/to/wjazzd.db")
        sys.exit(1)
    
    db_path = sys.argv[1]
    if not Path(db_path).exists():
        print(f"Error: Database file not found: {db_path}")
        sys.exit(1)
    
    instances_df, notes_df = extract_all_251s(db_path)
    
    # Save outputs
    out_dir = Path('output')
    out_dir.mkdir(exist_ok=True)
    
    instances_df.to_csv(out_dir / '251_instances.csv', index=False)
    notes_df.to_csv(out_dir / '251_notes.csv', index=False)
    
    print(f"\nSaved to {out_dir}/")
    print(f"  251_instances.csv  ({len(instances_df)} rows)")
    print(f"  251_notes.csv      ({len(notes_df)} rows)")
