import sys, csv, re, bz2, io

def open_pgn(path):
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="ignore")
    if path.endswith(".zst"):
        import zstandard
        r = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(r, encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")

TAG = re.compile(r'\[(\w+) "(.*)"\]')
SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}

def games(path):
    g = {}
    with open_pgn(path) as f:
        for line in f:
            if line.startswith("[Event "):
                if g:
                    yield g
                g = {}
            if line.startswith("["):
                m = TAG.match(line)
                if m:
                    g[m.group(1)] = m.group(2)
    if g:
        yield g

path, out, kind, limit = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
n = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["white_elo", "black_elo", "score"])
    for g in games(path):
        ev = g.get("Event", "")
        if "Rated" not in ev or kind.lower() not in ev.lower():
            continue
        if g.get("Result") not in SCORE:
            continue
        we, be = g.get("WhiteElo", ""), g.get("BlackElo", "")
        if not (we.isdigit() and be.isdigit()):
            continue
        w.writerow([we, be, SCORE[g["Result"]]])
        n += 1
        if n >= limit:
            break
print("saved", n, "games")