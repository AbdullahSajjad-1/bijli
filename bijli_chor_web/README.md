# Bijli Chor on the web

Live at https://bijli-chor.vercel.app

A plain web page asks a small Python function on Vercel for each answer. The function runs an exact copy of the
submitted code in `../bijli_chor` (same data, same Householder QR), so the website and the Streamlit app give the
same numbers. Measured on 27 Dec 2026 from Pakistan: the page opens in about 1 second and answers in under 1 second.

| File | What it does |
|---|---|
| `public/` | the page: `index.html`, `style.css`, `app.js` (sections), `charts.js` (charts), fonts |
| `api/index.py` | checks each request, calls `scenarios.py`, and `explain.py` for the wording |
| `build.py` | copies the code and data into `lib/` and prepares `public/start.json` |
| `tests/test_matches_app.py` | compares every section with the original Streamlit app |

## After changing anything in ../bijli_chor

    ../bijli_chor/.venv/bin/python build.py
    ../bijli_chor/.venv/bin/python tests/test_matches_app.py
    vercel deploy --prod

## Without the internet (a backup for the presentation)

    ../bijli_chor/.venv/bin/python api/index.py        then open http://localhost:8000

Useful links: `?act=0` to `?act=5` opens a section, `&solve=1` shows its answer at once, `&seed=7` picks a street.
