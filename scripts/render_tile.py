"""Render overview tile(s) on demand: python render_tile.py <block> [<block> ...]"""
import sys, os
blocks = [int(b) for b in sys.argv[1:]]
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(__file__))
import overview_tiles as o
for r in o.tiles[o.tiles.block.isin(blocks)].itertuples():
    o.do(r)
    print('rendered', r.block)
