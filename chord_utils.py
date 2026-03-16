"""
chord_utils.py — Chord symbol parsing and ii-V-I detection for WJD analysis.

Parses chord labels from the WJD beats table into structured representations
(root pitch class, quality, extensions) and identifies ii-V-I progressions
with configurable strictness.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

# ─── Pitch-class helpers ─────────────────────────────────────────────────────

NOTE_TO_PC = {
    'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11,
    'Cb': 11, 'Db': 1, 'Eb': 3, 'Fb': 4, 'Gb': 6, 'Ab': 8, 'Bb': 10,
    'C#': 1, 'D#': 3, 'E#': 5, 'F#': 6, 'G#': 8, 'A#': 10, 'B#': 0,
}

PC_TO_NOTE = {0: 'C', 1: 'Db', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F',
              6: 'F#', 7: 'G', 8: 'Ab', 9: 'A', 10: 'Bb', 11: 'B'}


def interval(pc_from: int, pc_to: int) -> int:
    """Ascending semitone interval between two pitch classes (0-11)."""
    return (pc_to - pc_from) % 12


# ─── Chord parsing ───────────────────────────────────────────────────────────

# Regex that captures:  root (letter + optional accidental) | quality remainder
CHORD_RE = re.compile(
    r'^(?P<root>[A-G][b#]?)'
    r'(?P<quality>.*?)$'
)

@dataclass
class ParsedChord:
    """Structured representation of a WJD chord symbol."""
    raw: str                  # original string from the DB
    root_pc: int              # pitch class 0-11
    root_name: str            # e.g. 'Eb'
    quality: str              # 'min7', 'dom7', 'maj7', 'min7b5', 'dim7', etc.
    quality_class: str        # simplified: 'minor', 'dominant', 'major', 'halfdim', 'dim', 'other'
    is_valid: bool = True

    def __repr__(self):
        return f"ParsedChord({self.raw!r} -> {self.root_name} {self.quality_class})"


# Map WJD quality fragments to a normalized quality class.
# WJD chord symbols use a shorthand: 'j' = major7, '-' = minor, '+' = augmented, etc.
# Common patterns observed in WJD:
#   C-7   = Cm7          Cj7  = Cmaj7       C7   = C dom7
#   C-7b5 = Cm7b5        Co7  = Cdim7       C+7  = Caug7
#   C-    = Cm (triad)   C    = C (triad)   Cj   = Cmaj (triad)

def _classify_quality(q: str) -> tuple[str, str]:
    """
    Given the quality portion of a WJD chord symbol, return
    (normalized_quality, quality_class).
    """
    q = q.strip()
    
    # Half-diminished: -7b5, m7b5, h7, h, ø
    if re.match(r'^[-m]7b5', q) or q.startswith('h') or 'ø' in q:
        return ('min7b5', 'halfdim')
    
    # Diminished: o7, o, dim7, dim
    if q.startswith('o') or q.startswith('dim'):
        if '7' in q:
            return ('dim7', 'dim')
        return ('dim', 'dim')
    
    # Minor: -7, -6, -9, -11, -13, -, m7, m9, m6, min7, etc.
    if q.startswith('-') or q.startswith('m') and not q.startswith('maj'):
        if '7' in q or '9' in q or '11' in q or '13' in q:
            return ('min7', 'minor')
        if '6' in q:
            return ('min6', 'minor')
        return ('min', 'minor')
    
    # Major: j7, j9, j, maj7, maj9, maj, 6 (with no minor prefix), 69
    if q.startswith('j') or q.startswith('maj'):
        return ('maj7', 'major')
    if q == '' or q == '6' or q == '69':
        # Plain triad or 6th chord -> treat as major tonic quality
        return ('maj', 'major')
    
    # Dominant: 7, 9, 13, 7alt, 7#9, 7b9, 7#11, 7sus, 7+, +7, aug, sus
    # Augmented dominant
    if q.startswith('+') or 'aug' in q:
        return ('dom7', 'dominant')
    if q.startswith('sus'):
        return ('sus', 'dominant')  # treat sus as dominant-function
    if re.match(r'^7', q) or re.match(r'^9', q) or re.match(r'^13', q):
        return ('dom7', 'dominant')
    
    # Fallback
    return (q if q else 'unknown', 'other')


def parse_chord(symbol: str) -> ParsedChord:
    """
    Parse a WJD chord symbol string into a ParsedChord.
    
    Examples of WJD symbols: 'Eb-7', 'Ab7', 'Dbj7', 'F-7b5', 'Bb7alt',
    'NC' (no chord), '' (empty).
    """
    symbol = symbol.strip()
    
    if not symbol or symbol.upper() in ('NC', 'N.C.', 'N.C', ''):
        return ParsedChord(raw=symbol, root_pc=-1, root_name='',
                           quality='NC', quality_class='none', is_valid=False)
    
    m = CHORD_RE.match(symbol)
    if not m:
        return ParsedChord(raw=symbol, root_pc=-1, root_name='',
                           quality='??', quality_class='other', is_valid=False)
    
    root_str = m.group('root')
    quality_str = m.group('quality')
    
    if root_str not in NOTE_TO_PC:
        return ParsedChord(raw=symbol, root_pc=-1, root_name=root_str,
                           quality=quality_str, quality_class='other', is_valid=False)
    
    root_pc = NOTE_TO_PC[root_str]
    norm_quality, quality_class = _classify_quality(quality_str)
    
    return ParsedChord(
        raw=symbol,
        root_pc=root_pc,
        root_name=root_str,
        quality=norm_quality,
        quality_class=quality_class,
        is_valid=True
    )


# ─── ii-V-I detection ────────────────────────────────────────────────────────

@dataclass
class TwoFiveOne:
    """A detected ii-V-I progression with its location in the database."""
    melid: int
    # The three chords
    ii_chord: ParsedChord
    v_chord: ParsedChord
    i_chord: ParsedChord
    # Key center (pitch class of the I chord)
    key_pc: int
    key_name: str
    # Whether it's major or minor (major: ii-7 V7 Imaj7; minor: iiø7 V7 i-7)
    mode: str  # 'major' or 'minor'
    # Beat-level location
    ii_bar: int
    ii_beat: int
    v_bar: int
    v_beat: int
    i_bar: int
    i_beat: int
    # Chorus
    chorus_id: Optional[int] = None


def detect_251_in_beats(beat_rows: list[dict], melid: int,
                        allow_minor: bool = True,
                        allow_tritone_sub: bool = False) -> list[TwoFiveOne]:
    """
    Scan a sequence of beat rows (from the beats table for one solo) and
    detect ii-V-I progressions.
    
    Parameters
    ----------
    beat_rows : list of dicts with keys 'bar', 'beat', 'chord', 'chorus_id'
    melid : melody ID
    allow_minor : if True, also detect minor ii-V-i (iiø7 V7 i)
    allow_tritone_sub : if True, accept bII7 as substitute for V7
    
    Returns
    -------
    list of TwoFiveOne instances
    """
    results = []
    
    # First, collapse consecutive beats with the same chord into chord spans.
    # Each span = (parsed_chord, first_bar, first_beat, last_bar, last_beat, chorus_id)
    chord_spans = []
    prev_chord_str = None
    
    for b in beat_rows:
        chord_str = b.get('chord', '')
        if not chord_str:
            continue
        if chord_str != prev_chord_str:
            parsed = parse_chord(chord_str)
            chord_spans.append({
                'chord': parsed,
                'bar': b['bar'],
                'beat': b['beat'],
                'chorus_id': b.get('chorus_id'),
            })
            prev_chord_str = chord_str
    
    # Now slide a window of 3 over chord_spans
    for i in range(len(chord_spans) - 2):
        c1 = chord_spans[i]['chord']
        c2 = chord_spans[i + 1]['chord']
        c3 = chord_spans[i + 2]['chord']
        
        if not (c1.is_valid and c2.is_valid and c3.is_valid):
            continue
        
        # ── Major ii-V-I ──
        # ii = minor (root a major 2nd / 2 semitones above I)
        # V  = dominant (root a perfect 5th / 7 semitones above I)
        # I  = major
        if (c1.quality_class == 'minor' and
            c2.quality_class == 'dominant' and
            c3.quality_class == 'major'):
            
            # Check root relationships
            key_pc = c3.root_pc
            expected_ii_root = (key_pc + 2) % 12
            expected_v_root = (key_pc + 7) % 12
            
            if c1.root_pc == expected_ii_root and c2.root_pc == expected_v_root:
                results.append(TwoFiveOne(
                    melid=melid,
                    ii_chord=c1, v_chord=c2, i_chord=c3,
                    key_pc=key_pc,
                    key_name=PC_TO_NOTE[key_pc],
                    mode='major',
                    ii_bar=chord_spans[i]['bar'],
                    ii_beat=chord_spans[i]['beat'],
                    v_bar=chord_spans[i + 1]['bar'],
                    v_beat=chord_spans[i + 1]['beat'],
                    i_bar=chord_spans[i + 2]['bar'],
                    i_beat=chord_spans[i + 2]['beat'],
                    chorus_id=chord_spans[i]['chorus_id'],
                ))
        
        # ── Minor ii-V-i ──
        # ii = half-diminished (root a major 2nd above i)
        # V  = dominant (root a perfect 5th above i)
        # i  = minor
        if allow_minor:
            if (c1.quality_class == 'halfdim' and
                c2.quality_class == 'dominant' and
                c3.quality_class == 'minor'):
                
                key_pc = c3.root_pc
                expected_ii_root = (key_pc + 2) % 12
                expected_v_root = (key_pc + 7) % 12
                
                if c1.root_pc == expected_ii_root and c2.root_pc == expected_v_root:
                    results.append(TwoFiveOne(
                        melid=melid,
                        ii_chord=c1, v_chord=c2, i_chord=c3,
                        key_pc=key_pc,
                        key_name=PC_TO_NOTE[key_pc],
                        mode='minor',
                        ii_bar=chord_spans[i]['bar'],
                        ii_beat=chord_spans[i]['beat'],
                        v_bar=chord_spans[i + 1]['bar'],
                        v_beat=chord_spans[i + 1]['beat'],
                        i_bar=chord_spans[i + 2]['bar'],
                        i_beat=chord_spans[i + 2]['beat'],
                        chorus_id=chord_spans[i]['chorus_id'],
                    ))
        
        # ── Tritone substitution: ii - bII7 - I ──
        if allow_tritone_sub:
            if (c1.quality_class == 'minor' and
                c2.quality_class == 'dominant' and
                c3.quality_class == 'major'):
                
                key_pc = c3.root_pc
                expected_ii_root = (key_pc + 2) % 12
                expected_ttsub_root = (key_pc + 1) % 12  # bII = semitone above I
                
                if (c1.root_pc == expected_ii_root and
                    c2.root_pc == expected_ttsub_root):
                    results.append(TwoFiveOne(
                        melid=melid,
                        ii_chord=c1, v_chord=c2, i_chord=c3,
                        key_pc=key_pc,
                        key_name=PC_TO_NOTE[key_pc],
                        mode='major_ttsub',
                        ii_bar=chord_spans[i]['bar'],
                        ii_beat=chord_spans[i]['beat'],
                        v_bar=chord_spans[i + 1]['bar'],
                        v_beat=chord_spans[i + 1]['beat'],
                        i_bar=chord_spans[i + 2]['bar'],
                        i_beat=chord_spans[i + 2]['beat'],
                        chorus_id=chord_spans[i]['chorus_id'],
                    ))
    
    return results
