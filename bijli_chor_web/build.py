"""Gets the website ready: copies the submitted code and its data into lib/, and works out the opening page.

    ../bijli_chor/.venv/bin/python build.py        (any Python with NumPy)

Run it again after any change in ../bijli_chor. Nothing in ../bijli_chor is edited: the website runs the same files.
public/start.json holds the default street and its first section, so the page opens without waiting for the server.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = ['scenarios.py', 'explain.py', 'linalg_core.py', 'data.py', 'simulate.py', 'diagnostics.py', 'blindspots.py', 'defences.py',
        'grid_act.py']


def main():
    homes = sorted(f for f in os.listdir(os.path.join(ROOT, 'data', 'precon_half')) if f.endswith('.f64'))
    assert len(homes) == 41, f'expected 41 homes, found {len(homes)}'
    paths = [f'bijli_chor/{f}' for f in CODE] + ['data/grid/case14.m'] + [f'data/precon_half/{f}' for f in homes]
    lib = os.path.join(HERE, 'lib')
    shutil.rmtree(lib, ignore_errors=True)
    for p in paths:
        os.makedirs(os.path.dirname(os.path.join(lib, p)), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, p), os.path.join(lib, p))
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(HERE, 'api'))
    import index
    import json
    start = {'street': index.street(index.Query('')), 'idea': index.idea(index.Query(''))}
    with open(os.path.join(HERE, 'public', 'start.json'), 'w') as f:
        json.dump(start, f, default=index.plain, allow_nan=False, separators=(',', ':'), ensure_ascii=False)
    print(f'lib: {len(paths)} files, {sum(os.path.getsize(os.path.join(lib, p)) for p in paths) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
