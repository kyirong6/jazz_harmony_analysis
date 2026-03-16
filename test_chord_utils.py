"""
test_chord_utils.py — Tests for chord parsing and ii-V-I detection.

Run with:  python -m pytest test_chord_utils.py -v
Or simply: python test_chord_utils.py
"""

from chord_utils import parse_chord, detect_251_in_beats, interval

# ─── Chord parsing tests ─────────────────────────────────────────────────────

def test_minor_chords():
    c = parse_chord('D-7')
    assert c.root_pc == 2 and c.quality_class == 'minor', f"D-7 failed: {c}"
    
    c = parse_chord('F#-7')
    assert c.root_pc == 6 and c.quality_class == 'minor', f"F#-7 failed: {c}"
    
    c = parse_chord('Eb-7')
    assert c.root_pc == 3 and c.quality_class == 'minor', f"Eb-7 failed: {c}"
    
    c = parse_chord('A-')
    assert c.root_pc == 9 and c.quality_class == 'minor', f"A- failed: {c}"

def test_dominant_chords():
    c = parse_chord('G7')
    assert c.root_pc == 7 and c.quality_class == 'dominant', f"G7 failed: {c}"
    
    c = parse_chord('Bb7')
    assert c.root_pc == 10 and c.quality_class == 'dominant', f"Bb7 failed: {c}"
    
    c = parse_chord('C7alt')
    assert c.root_pc == 0 and c.quality_class == 'dominant', f"C7alt failed: {c}"
    
    c = parse_chord('F#7#9')
    assert c.root_pc == 6 and c.quality_class == 'dominant', f"F#7#9 failed: {c}"

def test_major_chords():
    c = parse_chord('Cj7')
    assert c.root_pc == 0 and c.quality_class == 'major', f"Cj7 failed: {c}"
    
    c = parse_chord('Bbj7')
    assert c.root_pc == 10 and c.quality_class == 'major', f"Bbj7 failed: {c}"
    
    c = parse_chord('F')
    assert c.root_pc == 5 and c.quality_class == 'major', f"F failed: {c}"

def test_halfdim_chords():
    c = parse_chord('E-7b5')
    assert c.root_pc == 4 and c.quality_class == 'halfdim', f"E-7b5 failed: {c}"
    
    c = parse_chord('F#-7b5')
    assert c.root_pc == 6 and c.quality_class == 'halfdim', f"F#-7b5 failed: {c}"

def test_invalid_chords():
    c = parse_chord('NC')
    assert not c.is_valid, f"NC should be invalid: {c}"
    
    c = parse_chord('')
    assert not c.is_valid, f"empty should be invalid: {c}"


# ─── ii-V-I detection tests ──────────────────────────────────────────────────

def make_beats(chords_bars):
    """Helper: create beat rows from (chord, bar) pairs."""
    rows = []
    for i, (chord, bar) in enumerate(chords_bars):
        rows.append({'chord': chord, 'bar': bar, 'beat': 1, 'chorus_id': 1})
        rows.append({'chord': chord, 'bar': bar, 'beat': 2, 'chorus_id': 1})
    return rows

def test_major_251_in_C():
    """D-7 -> G7 -> Cj7 should be detected as a major ii-V-I in C."""
    beats = make_beats([('D-7', 1), ('G7', 2), ('Cj7', 3), ('A-7', 4)])
    results = detect_251_in_beats(beats, melid=1)
    assert len(results) == 1, f"Expected 1 ii-V-I, got {len(results)}"
    assert results[0].key_name == 'C'
    assert results[0].mode == 'major'

def test_major_251_in_Bb():
    """C-7 -> F7 -> Bbj7 should be detected as ii-V-I in Bb."""
    beats = make_beats([('C-7', 1), ('F7', 2), ('Bbj7', 3)])
    results = detect_251_in_beats(beats, melid=1)
    assert len(results) == 1
    assert results[0].key_name == 'Bb'
    assert results[0].mode == 'major'

def test_minor_251():
    """E-7b5 -> A7 -> D-7 should be detected as minor ii-V-i in D."""
    beats = make_beats([('E-7b5', 1), ('A7', 2), ('D-7', 3)])
    results = detect_251_in_beats(beats, melid=1, allow_minor=True)
    assert len(results) == 1
    assert results[0].mode == 'minor'
    assert results[0].key_name == 'D'

def test_no_false_positive():
    """Random chord sequence should not produce a ii-V-I."""
    beats = make_beats([('Ab7', 1), ('D-7', 2), ('G7', 3)])
    results = detect_251_in_beats(beats, melid=1)
    assert len(results) == 0, f"False positive detected: {results}"

def test_chained_251s():
    """Eb-7 Ab7 Dbj7 | D-7 G7 Cj7 should find two ii-V-Is."""
    beats = make_beats([
        ('Eb-7', 1), ('Ab7', 2), ('Dbj7', 3),
        ('D-7', 4), ('G7', 5), ('Cj7', 6),
    ])
    results = detect_251_in_beats(beats, melid=1)
    assert len(results) == 2, f"Expected 2 ii-V-Is, got {len(results)}"
    keys = {r.key_name for r in results}
    assert keys == {'Db', 'C'}, f"Expected keys Db and C, got {keys}"

def test_interval_helper():
    assert interval(0, 7) == 7    # C to G = P5
    assert interval(7, 0) == 5    # G to C = P4
    assert interval(2, 0) == 10   # D to C = minor 7th


# ─── Run all tests ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    tests = [
        test_minor_chords, test_dominant_chords, test_major_chords,
        test_halfdim_chords, test_invalid_chords,
        test_major_251_in_C, test_major_251_in_Bb, test_minor_251,
        test_no_false_positive, test_chained_251s, test_interval_helper,
    ]
    
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
    
    print(f"\n{passed} passed, {failed} failed")
