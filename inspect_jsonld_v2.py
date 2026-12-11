"""
Структура JSON-LD графа с учётом псевдонимов из @context ("type" вместо "@type" и т.п.).

Запуск:  python inspect_jsonld_v2.py graph.jsonld [число_примеров_на_тип]

Показывает: префиксы, типы узлов, их свойства, примеры @id, примеры узлов,
термины, которых нет в @context (их JSON-LD-процессор отбрасывает), неиспользуемые
термины, узлы без типа и ссылки на несуществующие узлы.
Вложенные узлы (объект внутри объекта) не разбираются.
"""
import json
import sys
from collections import Counter, defaultdict


def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def term_target(defn):
    return defn.get("@id") if isinstance(defn, dict) else defn


path = sys.argv[1]
n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 1
doc = json.load(open(path, encoding="utf-8"))
if isinstance(doc, list):
    raw_ctx, nodes = None, doc
else:
    raw_ctx = doc.get("@context")
    nodes = as_list(doc.get("@graph")) or [doc]

ctx = {}
for part in as_list(raw_ctx):
    if isinstance(part, dict):
        ctx.update(part)

type_keys = {"@type"} | {k for k, v in ctx.items() if term_target(v) == "@type"}
id_keys = {"@id"} | {k for k, v in ctx.items() if term_target(v) == "@id"}
ref_terms = {k for k, v in ctx.items() if isinstance(v, dict) and v.get("@type") == "@id"}
prefixes = {k for k, v in ctx.items() if isinstance(v, str) and v.endswith(("/", "#"))}
vocab = ctx.get("@vocab")
defined = {k for k in ctx if not k.startswith("@")}

ids = set()
types = Counter()
props = defaultdict(Counter)
sample_ids = defaultdict(list)
samples = defaultdict(list)
untyped = []
used_terms = Counter()
undefined = defaultdict(Counter)
refs = []

for n in nodes:
    if not isinstance(n, dict):
        continue
    nid = next((n[k] for k in id_keys if k in n), None)
    if nid:
        ids.add(nid)
    tlist = [t for k in type_keys for t in as_list(n.get(k))]
    if not tlist:
        untyped.append(nid)
        tlist = ["(без типа)"]
    for t in tlist:
        types[t] += 1
        if len(sample_ids[t]) < 3:
            sample_ids[t].append(nid)
        if len(samples[t]) < n_samples:
            samples[t].append(n)
        for k, v in n.items():
            if k in type_keys or k in id_keys or k.startswith("@"):
                continue
            used_terms[k] += 1
            for item in as_list(v):
                if isinstance(item, dict) and set(item) <= ({"@id"} | id_keys):
                    kind = "ссылка"
                    refs.append(next(iter(item.values())))
                elif k in ref_terms and isinstance(item, str):
                    kind = "ссылка"
                    refs.append(item)
                else:
                    kind = "значение"
                props[t][(k, kind)] += 1
            if k not in defined and ":" not in k and not vocab:
                undefined[k][t] += 1

print("=== Префиксы и настройки контекста ===")
for p in sorted(prefixes):
    print(f"  {p}: {ctx[p]}")
print(f"  @vocab: {vocab or 'не задан'}")
print(f"  псевдонимы @type: {sorted(type_keys - {'@type'}) or 'нет'}")

print(f"\n=== Типы узлов (всего узлов: {len(ids)}) ===")
for t, c in types.most_common():
    print(f"{t}: {c} шт.; примеры @id: {sample_ids[t]}")
    for (k, kind), cnt in props[t].most_common():
        print(f"    {k} [{kind}] x{cnt}")

if undefined:
    print("\n!!! Термины используются в данных, но НЕ определены в @context.")
    print("    Без @vocab JSON-LD-процессор отбрасывает такие свойства при разворачивании,")
    print("    поэтому при импорте в Neo4j они, скорее всего, не попадают в базу:")
    for k, per_type in undefined.items():
        print(f"    {k}: {dict(per_type)}")

unused = sorted(defined - set(used_terms) - type_keys - id_keys - prefixes)
if unused:
    print("\nОпределены в @context, но ни разу не использованы:", unused)

if untyped:
    print(f"\nУзлов без типа: {len(untyped)}; первые @id: {untyped[:20]}")

missing = sorted({r for r in refs if r not in ids})
if missing:
    print(f"\nСсылок на узлы, которых нет в файле: {len(missing)}; примеры: {missing[:15]}")

print("\n=== Примеры узлов (по одному на тип) ===")
for t, lst in samples.items():
    for n in lst:
        print(f"\n# {t}")
        print(json.dumps(n, ensure_ascii=False, indent=2))
