"""
Показывает структуру JSON-LD графа: контекст, типы узлов и какие свойства у каждого типа.

Запуск:  python inspect_jsonld.py graph.jsonld
"""
import json
import sys
from collections import Counter, defaultdict


def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


doc = json.load(open(sys.argv[1], encoding="utf-8"))
if isinstance(doc, list):
    ctx, nodes = None, doc
else:
    ctx = doc.get("@context")
    nodes = as_list(doc.get("@graph")) or [doc]

print("=== @context (префиксы и псевдонимы) ===")
print(json.dumps(ctx, ensure_ascii=False, indent=2)[:3000])

types = Counter()
props = defaultdict(Counter)  # тип -> (свойство, вид) -> число
examples = {}
for n in nodes:
    if not isinstance(n, dict):
        continue
    for t in as_list(n.get("@type")) or ["(без @type)"]:
        types[t] += 1
        examples.setdefault(t, n.get("@id"))
        for k, v in n.items():
            if k.startswith("@"):
                continue
            for item in as_list(v):
                is_ref = isinstance(item, dict) and list(item.keys()) == ["@id"]
                props[t][(k, "ссылка на узел" if is_ref else "значение")] += 1

print("\n=== Типы узлов и их свойства ===")
for t, c in types.most_common():
    print(f"{t}: {c} шт. (пример: {examples[t]})")
    for (k, kind), cnt in props[t].most_common():
        print(f"    {k} [{kind}] x{cnt}")

schema = [t for t in types if any(s in t for s in ("Class", "Property", "Ontology"))]
if schema:
    print("\nВ файле есть описание схемы (классы или свойства):", schema)
else:
    print("\nЯвного описания схемы (owl:Class, ObjectProperty и т.п.) нет: "
          "структура задана только самими данными.")
