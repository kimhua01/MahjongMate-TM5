"""Shared random hand generators for the tests."""
MELDS = [("tri", t) for t in range(34)] + [
    ("seq", s * 9 + n) for s in range(3) for n in range(7)]


def meld_tiles(kind, t):
    return [t, t, t] if kind == "tri" else [t, t + 1, t + 2]


def random_complete_hand(rng, n_melds=5):
    """Counts of n_melds random melds + 1 random pair, at most 4 copies each."""
    while True:
        c = [0] * 34
        for _ in range(n_melds):
            kind, t = rng.choice(MELDS)
            for x in meld_tiles(kind, t):
                c[x] += 1
        c[rng.randrange(34)] += 2
        if max(c) <= 4:
            return c


def random_hand(rng, universe, size):
    """`size` random tiles from `universe`, at most 4 copies each."""
    c = [0] * 34
    while sum(c) < size:
        t = rng.choice(universe)
        if c[t] < 4:
            c[t] += 1
    return c


# ---- hand-row layouts (12/08: the shipped config is the touching row) ----------------------
SPACED_ROW = ([457.65, 678.37], [48.02, 278.2])     # method-B spaced row, 12/04 - 12/07


def make_spaced(d: dict) -> dict:
    """Turn a config dict into the spaced row used until 12/07 (35.80 mm boxes), in place:
    tests of the older sessions and of the spaced 11/26 / 12/03 data."""
    lay = d["layout"]
    lay["pitch_mm"], lay["touching"], lay["source"] = 35.8, False, "coordinates"
    lay["method_b_tile1_xy"], lay["method_b_tile17_xy"] = [list(p) for p in SPACED_ROW]
    d["robot"]["row_reach_mm"] = [250.0, 850.0]     # the spaced sessions had no reach check
    # the motion values until 12/10 (arrival wait, 36 deg and push height 27.8 came 12/11)
    d["robot"]["wait_mode"], d["push"]["height_mm"] = "fixed", 24.8
    d["pick"]["release_orientation"], d["pick"]["release_z"] = [178.49, 44.98, 132.87], 129.0
    return d


def write_spaced_config(src: str, dst) -> str:
    """Copy of the config file `src` with the spaced row (make_spaced) at `dst`."""
    import json
    with open(src, encoding="utf-8") as fp:
        d = json.load(fp)
    with open(str(dst), "w", encoding="utf-8") as fp:
        json.dump(make_spaced(d), fp, indent=2, ensure_ascii=False)
    return str(dst)
