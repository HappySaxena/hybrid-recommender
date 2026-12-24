"""Create local display-only assets from the frozen catalogue and aggregate results."""
import gzip
import json
from pathlib import Path
import re
import pandas as pd

root = Path(__file__).resolve().parent.parent
out = root / 'frontend/public/data'
out.mkdir(exist_ok=True, parents=True)


def save(name, data):
    (out / (name + '.json')).write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')


catalogue = pd.read_parquet(root / 'data/processed/catalogue.parquet')
products = pd.read_parquet(root / 'data/processed/products.parquet').set_index('parent_asin')
ids = set(catalogue.parent_asin)
images = {}
with gzip.open(root / 'data/raw/meta_All_Beauty.jsonl.gz') as stream:
    for line in stream:
        item = json.loads(line)
        pid = item['parent_asin']
        if pid in ids:
            for image in item.get('images') or []:
                url = image.get('large') or image.get('hi_res') or ''
                if re.fullmatch(r'https://m\.media-amazon\.com/images/I/[\w.+%-]+\.jpg', url):
                    images[pid] = url
                    break

patterns = {
    'Skincare': 'serum|facial|face |skin|cleanser|toner|moisturi|sunscreen',
    'Makeup': 'lipstick|lip gloss|mascara|eyeliner|foundation|concealer|blush|eyeshadow|makeup',
    'Haircare': 'hair|shampoo|conditioner|scalp',
    'Fragrance': 'parfum|perfume|cologne|fragrance|toilette',
    'Bath & Body': 'body|bath|soap|shower|hand cream|deodorant',
    'Tools': 'brush|comb |dryer|tweezer|razor|sponge|trimmer|curler'
}
shards = [{} for _ in range(128)]
categories = {key: [] for key in patterns}
for pid in sorted(ids):
    row = products.loc[pid]
    matches = [key for key, pattern in patterns.items() if re.search(pattern, row.title, re.I)]
    for key in matches:
        categories[key].append(dict(product_id=pid, title=row.title))
    shards[sum(map(ord, pid)) % 128][pid] = dict(image=images.get(pid, ''),
        description=row.description, categories=matches)
for i, shard in enumerate(shards):
    save(str(i), shard)
for i, entries in enumerate(categories.values()):
    save(f'category-{i}', entries)
print(len(images), 'image links', [len(v) for v in categories.values()])
results = root / 'results'
metrics = pd.read_csv(results / 'metrics.csv')
rows = metrics[metrics.k.eq(10) & metrics.segment.isin(['all','warm','cold'])]
save('study', dict(metrics=json.loads(rows.to_json(orient='records')),
    latency=json.loads(pd.read_csv(results/'benchmark.csv').to_json(orient='records')),
    weights=json.loads((results/'freeze.json').read_text())['variants']['hybrid']['weights']))
