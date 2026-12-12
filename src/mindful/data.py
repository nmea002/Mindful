import pandas as pd 
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'data' / 'dataset MIND' / 'MINDlarge_train'
def load_news():
    news = pd.read_csv(
        root / 'news.tsv', sep='\t', header=None,
        names=['news_id', 'category', 'subcategory', 'title',
        'abstract', 'URL', 'title_entities', 'abstract_entities']
    )
    return news

def parse_imps(s):
    return [(x.rsplit('-', 1)[0], int(x.rsplit('-', 1)[1])) for x in s.split()]

def load_behaviors():
    behaviors = pd.read_csv(
        root / 'behaviors.tsv', sep='\t', header=None,
        names = ['impression_id', 'user_id', 'time', 'history', 'impressions'],
        parse_dates=['time']
    )

    behaviors['history'] = behaviors['history'].fillna('').str.split()
    behaviors['impressions'] = behaviors['impressions'].map(parse_imps)
    return behaviors 

def load_entity():
    entity = {}
    with open(root / "entity_embedding.vec") as f:
        for line in f:
            parts = line.split()
            entity_id = parts.pop(0)
            entity[entity_id] = [float(x) for x in parts if x]
    return entity

def load_relation():
    relation = {}
    with open(root / "relation_embedding.vec") as f:
        for line in f:
            parts = line.split()
            rel_id = parts.pop(0)
            relation[rel_id] = [float(x) for x in parts if x]
    return relation