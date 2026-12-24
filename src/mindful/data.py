import pandas as pd 
from pathlib import Path
import numpy as np
import json
from pandas.api.types import union_categoricals

CACHE = Path(__file__).resolve().parents[2] / 'datasets' / 'cache'

def get_root(s='train'):
    # s='train', 'test', or 'dev'
    dataset = f'MINDlarge_{s}'
    root = Path(__file__).resolve().parents[2] / 'datasets' / 'MIND dataset' / dataset
    return root 

## Loading and Cleaning News dataset

def load_news(root):
    news = pd.read_csv(
        root / 'news.tsv', sep='\t', header=None,
        names=['news_id', 'category', 'subcategory', 'title',
        'abstract', 'URL', 'title_entities', 'abstract_entities']
    )
    return news

def clean_news(news):
    out = news.copy()
    out['has_abstract'] = out['abstract'].notna()
    out['abstract'] = out['abstract'].fillna('')
    out[['title_entities', 'abstract_entities']] = out[['title_entities', 'abstract_entities']].fillna('[]')
    return out.drop(columns='URL')

def unpack_entities(news):
    """One row per entity per article. Run on the output of clean_news."""
    rows = []
    for source in ('title', 'abstract'):
        for news_id, s in zip(news['news_id'], news[f'{source}_entities']):
            for e in json.loads(s):
                rows.append((news_id, source, e['Label'], e['Type'],
                             e['WikidataId'], e['Confidence']))
    entities_df = pd.DataFrame(rows, columns=['news_id', 'source', 'entity_name',
                                    'entity_type', 'wikidata_id', 'confidence'])
    return entities_df

def load_clean_news(split):
    """
    Load one split's news, cleaned and ready to use. Returns (news, ents).

    news - one row per article (blanks filled, has_abstract flag, no URL or raw entity columns)
    ents - one row per entity per article, links back to news by news_id
    """
    news = clean_news(load_news(get_root(split)))
    ents = unpack_entities(news)
    # the raw entity JSON is all in ents now
    news = news.drop(columns=['title_entities', 'abstract_entities'])
    return news, ents

## Loading and Cleaning Behaviors dataset 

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

## Caching (Just for behaviors.tsv)

def get_paths(split):
    # split = 'train', 'dev', or 'test'
    paths = {}
    for name in ('imp', 'cand', 'hist'):
        filename = f'{split}_{name}.parquet'
        paths[name] = CACHE / filename
    return paths

def combine(frames):
    # each chunk has its own categories, so merge them explicitly
    out = pd.concat([f.drop(columns='news_id') for f in frames], ignore_index=True)
    out['news_id'] = union_categoricals([f['news_id'] for f in frames])
    return out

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

    # read the TSV in chunks so only ~200k rows of python objects exist at once
    reader = pd.read_csv(
        get_root(split) / 'behaviors.tsv', sep='\t', header=None,
        names=['impression_id', 'user_id', 'time', 'history', 'impressions'],
        dtype={'impression_id': 'int32'},  # half the memory of int64
        chunksize=200_000,
    )
    imps, cands, hists = [], [], []

    for chunk in reader:
        ids = chunk['impression_id'].values
        history = chunk['history'].fillna('').str.split()
        impressions = chunk['impressions'].map(parse_imps)   # still using parse_imps

        # one row per impression
        imp = chunk[['impression_id', 'user_id']].copy()
        imp['time'] = pd.to_datetime(chunk['time'], format='%m/%d/%Y %I:%M:%S %p')
        imp['n_cand'] = impressions.map(len).astype('int32')
        imp['hist_len'] = history.map(len).astype('int32')
        imps.append(imp)

        # one row per candidate
        lens = imp['n_cand'].values
        flat = [t for x in impressions for t in x]
        starts = np.cumsum(lens) - lens
        cands.append(pd.DataFrame({
            'impression_id': np.repeat(ids, lens),
            'pos': (np.arange(len(flat)) - np.repeat(starts, lens)).astype('int16'),
            'news_id': pd.Categorical([n for n, _ in flat]),
            'label': np.fromiter(
                (-1 if l is None else l for _, l in flat), dtype='int8', count=len(flat)
            ),
        }))

        # one row per history click
        hl = imp['hist_len'].values
        hists.append(pd.DataFrame({
            'impression_id': np.repeat(ids, hl),
            'news_id': pd.Categorical([n for h in history for n in h]),
        }))

    pd.concat(imps, ignore_index=True).to_parquet(paths['imp'])
    combine(cands).to_parquet(paths['cand'])
    combine(hists).to_parquet(paths['hist'])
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

## Loading embeddings  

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

def load_all_entity_vecs():
    """Entity vectors from all three splits merged into one dict: {wikidata_id: vector}."""
    vecs = {}
    for split in ('train', 'dev', 'test'):
        vecs.update(load_entity(get_root(split)))
    return vecs
