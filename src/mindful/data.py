import pandas as pd 
from pathlib import Path
import numpy as np

CACHE = Path(__file__).resolve().parents[2] / 'datasets' / 'cache'

def get_root(s='train'):
    # s='train', 'test', or 'dev'
    dataset = f'MINDlarge_{s}'
    root = Path(__file__).resolve().parents[2] / 'datasets' / 'MIND dataset' / dataset
    return root 

def load_news(root):
    news = pd.read_csv(
        root / 'news.tsv', sep='\t', header=None,
        names=['news_id', 'category', 'subcategory', 'title',
        'abstract', 'URL', 'title_entities', 'abstract_entities']
    )
    return news

def parse_imps(s):
    # train/dev impressions look like "N123 - 1 N456-0"
    # test impressions have no labels: "N123 N456" 
    if not isinstance(s, str):
        return []
    out = []
    for x in s.split():
        news_id, sep, label = x.rpartition('-')
        out.append((news_id, int(label)) if sep else (x, None))
    return out

def load_behaviors(root):
    behaviors = pd.read_csv(
        root / 'behaviors.tsv', sep='\t', header=None,
        names = ['impression_id', 'user_id', 'time', 'history', 'impressions'],
        parse_dates=['time'] # slows loading a lot
    )

    behaviors['history'] = behaviors['history'].fillna('').str.split()
    behaviors['impressions'] = behaviors['impressions'].map(parse_imps)
    return behaviors 

def load_entity(root):
    entity = {}
    with open(root / "entity_embedding.vec") as f:
        for line in f:
            parts = line.split()
            entity_id = parts.pop(0)
            entity[entity_id] = [float(x) for x in parts if x]
    return entity

def load_relation(root):
    relation = {}
    with open(root / "relation_embedding.vec") as f:
        for line in f:
            parts = line.split()
            rel_id = parts.pop(0)
            relation[rel_id] = [float(x) for x in parts if x]
    return relation

## Caching (Just for behaviors.tsv)

def get_paths(split):
    # split = 'train', 'dev', or 'test'
    paths = {}
    for name in ('imp', 'cand', 'hist'):
        filename = f'{split}_{name}.parquet'
        paths[name] = CACHE / filename
    return paths

def build_cache(split, rebuild=False):
    """
    Run load_behaviors (slow) once and save flat parquet tables.

    imp  - one row per impression (impression_id, user_id, time, n_cand, hist_len)
    cand - one row per candidate (impression_id, pos, news_id, label)
    hist - one row per history click (impression_id, news_id)

    label is -1 when unknown (test split has no labels).
    """
    paths = get_paths(split)
    if all(f.exists() for f in paths.values()) and not rebuild:
        print(f'{split}: cache exists, skipping. Use rebuild=True to rebuild')
        return
    CACHE.mkdir(parents=True, exist_ok=True)

    behav = load_behaviors(get_root(split))
    ids = behav['impression_id'].values # array not lsit

    # one row per impression (no lists)
    imp = behav[['impression_id', 'user_id', 'time']].copy()
    imp['n_cand'] = behav['impressions'].map(len).astype('int32') # smaller int to save data
    imp['hist_len'] = behav['history'].map(len).astype('int32')
    imp.to_parquet(paths['imp'])

    # one row per candidate
    lens = imp['n_cand'].values
    flat = [t for x in behav['impressions'] for t in x]
    starts = np.cumsum(lens) - lens
    # starts tells you the index number where each impression's first candidate sits in 
    cand = pd.DataFrame({
        'impression_id': np.repeat(ids, lens),
        'pos': (np.arange(len(flat)) - np.repeat(starts, lens)).astype('int16'),
        'news_id': pd.Categorical([n for n, _ in flat]), # categorical stores strings more compactly
        'label': np.fromiter(
            (-1 if l is None else l for _, l in flat), dtype='int8', count=len(flat)
        ),
    })
    cand.to_parquet(paths['cand'])

    # one row per history click
    hl = imp['hist_len'].values
    hist = pd.DataFrame({
        'impression_id': np.repeat(ids, hl),
        'news_id': pd.Categorical([n for h in behav['history'] for n in h]),
    })
    hist.to_parquet(paths['hist'])
    print(f'{split}: cache built')


def load_cache(split):
    """Return (imp, cand, hist) for a split. Builds the cache first if missing."""
    p = get_paths(split)
    build_cache(split) 
    return (
        pd.read_parquet(p['imp']),
        pd.read_parquet(p['cand']),
        pd.read_parquet(p['hist']),
    )
