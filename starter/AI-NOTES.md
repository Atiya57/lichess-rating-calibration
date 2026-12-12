# AI notes

## What I did or decided
- My question: are Lichess ratings calibrated?
- Chose Lichess blitz games, December 2016 for training and January 2017 as the locked test set.
- Wrote my guess before seeing any results: "I'm 80% sure the standard formula is within 1 percentage point of the truth."
- Downloaded the data and ran every script on my own computer.
- Locked the January file in a LOCKED folder and did not open it.

## What Claude did
- Suggested project ideas.
- Wrote extract.py (reads the PGN files), analyze.py and make_data.py (fit the models and make data.json).
- Wrote the first version of app/App.tsx.
- Helped me fix problems (Python, Node, react-is).