"""
Преобразует ответы SciSpace (компактный JSON) в JSON-LD-дополнение к вашему графу.

Запуск:
  python convert_to_jsonld.py graph.jsonld answers.txt additions.jsonld [kg:id_детали]

answers.txt: подряд вставляются ответы SciSpace (можно с пояснениями и ```-блоками).
Последний аргумент необязателен: @id детали (например, kg:support_housing), к которой
НОВЫЕ материалы будут привязаны связью candidateMaterial.

Материалы и критерии находятся в графе по названиям, а не по придуманным идентификаторам.
Результат загружается в Neo4j отдельным файлом (у него свой @context).
"""
import hashlib
import json
import re
import sys
from collections import Counter

# ---------------- Настройки ----------------
# Свойство из запроса -> критерий графа (локальная часть @id). Если свойства здесь нет,
# конвертер ищет в графе критерий с тем же именем; иначе значение сохраняется без ofCriterion.
PROPERTY_TO_CRITERION = {
    "tensile_strength_mpa": "static_strength",
    "flexural_strength_mpa": "static_strength",
    "torsional_strength_mpa": "static_strength",
    "fatigue_limit_mpa": "fatigue_strength",
    "young_modulus_gpa": "stiffness",
    "density": "low_mass",
    "machinability_pct": "machinability",
    "dimensional_stability_heat": "dimensional_stability",
    "sterilization_cycles_retention": "sterilization_compatibility",
}

MATERIAL_CLASS = {
    **{m: "metal" for m in ["6061-T6", "6082-T6", "7075-T6", "AZ91", "Ст3", "S235", "S355",
                            "40Х", "42CrMo4", "Ti-6Al-4V"]},
    **{m: "polymer" for m in ["ABS", "PC/ABS", "PEEK", "PA6", "PA66", "PA12", "POM"]},
    **{m: "composite" for m in ["CFRP", "GFRP", "CF/PEEK", "PA6/CF", "PA12/CF", "PA66/GF30"]},
}

# Ручные соответствия, если автопоиск ошибается: "название из ответа": "kg:id_в_графе"
MATERIAL_MAP = {}

# Термины, которых нет в вашем @context (без них JSON-LD-процессор отбросит свойства)
NEW_TERMS = {
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "materialClass": "kg:materialClass",
    "ofMaterial": {"@id": "kg:ofMaterial", "@type": "@id"},
    "ofCriterion": {"@id": "kg:ofCriterion", "@type": "@id"},
    "property": "kg:property",
    "nominal": {"@id": "kg:nominal", "@type": "xsd:double"},
    "min": {"@id": "kg:min", "@type": "xsd:double"},
    "max": {"@id": "kg:max", "@type": "xsd:double"},
    "unit": "kg:unit",
    "conditions": "kg:conditions",
    "evidenceText": "kg:evidenceText",
    "doi": "kg:doi",
}
# --------------------------------------------

TR = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
      "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
      "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
      "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya"}


def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def local(i):
    return i.split(":", 1)[-1]


def key(s):
    return re.sub(r"[^0-9a-zа-яё]", "", str(s).lower())


def slug(s):
    s = "".join(TR.get(ch, ch) for ch in str(s).lower())
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def num(v):
    if v is None or v == "":
        return None
    try:
        return float(str(v).replace(",", ".").replace(" ", ""))
    except ValueError:
        return None


def parse_answers(text):
    """Достаёт все JSON-массивы и объекты из произвольного текста."""
    text = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    i, items = 0, []
    while i < len(text):
        if text[i] in "[{":
            try:
                obj, j = dec.raw_decode(text, i)
                items.extend(obj if isinstance(obj, list) else [obj])
                i = j
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return [x for x in items if isinstance(x, dict)]


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    graph_path, answers_path, out_path = sys.argv[1:4]
    component = sys.argv[4] if len(sys.argv) > 4 else None

    doc = json.load(open(graph_path, encoding="utf-8"))
    nodes = as_list(doc.get("@graph")) if isinstance(doc, dict) else doc
    ctx = {}
    for part in as_list(doc.get("@context") if isinstance(doc, dict) else None):
        if isinstance(part, dict):
            ctx.update(part)
    type_keys = {"@type"} | {k for k, v in ctx.items()
                             if (v.get("@id") if isinstance(v, dict) else v) == "@type"}

    all_ids, mats, crits = set(), {}, set()
    for n in nodes:
        nid = n.get("@id")
        if not nid:
            continue
        all_ids.add(nid)
        types = [t for k in type_keys for t in as_list(n.get(k))]
        label = n.get("label") or n.get("rdfs:label") or ""
        if "kg:MaterialCandidate" in types:
            mats[nid] = label
        if "kg:SelectionCriterion" in types:
            crits.add(nid)

    res_cache, new_mats = {}, {}

    def resolve(name):
        if name in res_cache:
            return res_cache[name]
        if name in MATERIAL_MAP:
            res = ("ok", MATERIAL_MAP[name])
        else:
            k = key(name)
            hits = [m for m, lab in mats.items()
                    if k and (key(lab).endswith(k) or key(local(m)).endswith(k))]
            if len(hits) == 1:
                res = ("ok", hits[0])
            elif len(hits) > 1:
                res = ("ambiguous", hits)
            else:
                mid = "kg:" + slug(name)
                if mid in all_ids:
                    mid += "_mat"
                all_ids.add(mid)
                new_mats[mid] = name
                res = ("new", mid)
        res_cache[name] = res
        return res

    items = parse_answers(open(answers_path, encoding="utf-8").read())
    problems, ambiguous = [], Counter()
    sources, pvs = {}, []
    unmapped_props, stats = Counter(), Counter()

    for it in items:
        name = str(it.get("material", "")).strip()
        prop = str(it.get("property", "")).strip()
        nom, lo, hi = num(it.get("nominal")), num(it.get("min")), num(it.get("max"))
        text = str(it.get("evidenceText") or "").strip()
        doi = str(it.get("doi") or "").strip()
        src = str(it.get("source") or "").strip()
        if not name or not prop:
            problems.append(("нет material или property", it))
            continue
        if nom is None and lo is None and hi is None and not text:
            problems.append(("нет значения", it))
            continue
        if not doi and not src:
            problems.append(("нет источника (значение не принято)", it))
            continue
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        status, mid = resolve(name)
        if status == "ambiguous":
            ambiguous[name] = len(mid)
            continue

        crit = "kg:" + PROPERTY_TO_CRITERION.get(prop, prop)
        if crit not in crits:
            crit = None
            unmapped_props[prop] += 1

        sid = "kg:src_" + slug(doi or src)[:60]
        sources.setdefault(sid, {"@id": sid, "type": "kg:EvidenceSource",
                                 "label": src or doi, **({"doi": doi} if doi else {})})
        h = hashlib.md5(f"{doi}|{src}|{it.get('conditions')}|{nom}|{lo}|{hi}".encode()).hexdigest()[:6]
        node = {"@id": f"kg:pv_{slug(local(mid))}_{slug(prop)}_{h}", "type": "kg:PropertyValue",
                "label": f"{name}: {prop}", "ofMaterial": {"@id": mid}, "property": prop}
        if crit:
            node["ofCriterion"] = {"@id": crit}
        for k, v in (("nominal", nom), ("min", lo), ("max", hi)):
            if v is not None:
                node[k] = v
        for k in ("unit", "conditions"):
            if it.get(k):
                node[k] = str(it[k])
        if text:
            node["evidenceText"] = text
        node["derivedFrom"] = [{"@id": sid}]
        conf = str(it.get("confidence", "")).lower()
        node["confidence"] = conf if conf in {"high", "medium", "low"} else "low"
        pvs.append(node)
        stats[status] += 1

    new_nodes = [{"@id": mid, "type": "kg:MaterialCandidate", "label": name,
                  "materialClass": MATERIAL_CLASS.get(name, "unspecified"),
                  "recommendationStatus": "candidate_for_screening", "confidence": "low",
                  "notes": "Добавлен автоматически из ответа SciSpace; проверьте название и класс."}
                 for mid, name in new_mats.items()]
    graph = new_nodes + list(sources.values()) + pvs
    if component and new_mats:
        graph.append({"@id": component, "candidateMaterial": [{"@id": m} for m in new_mats]})

    out_ctx = dict(ctx)
    for k, v in NEW_TERMS.items():
        out_ctx.setdefault(k, v)
    json.dump({"@context": out_ctx, "@graph": graph}, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"Принято значений: {len(pvs)}; источников: {len(sources)}; "
          f"новых материалов: {len(new_mats)} {list(new_mats.values())}")
    print(f"Значения для материалов, найденных в графе: {stats['ok']}, для новых: {stats['new']}")
    if ambiguous:
        print("НЕОДНОЗНАЧНЫЕ материалы (пропущены, добавьте в MATERIAL_MAP):", dict(ambiguous))
    if unmapped_props:
        print("Свойства без критерия в графе (сохранены без ofCriterion):", dict(unmapped_props))
        print("Критерии, которые есть в графе:", sorted(local(c) for c in crits))
    if new_mats and not component:
        print("Новые материалы пока не привязаны к детали: укажите @id детали последним аргументом.")
    for why, it in problems[:15]:
        print(f"ОТКЛОНЕНО ({why}):", json.dumps(it, ensure_ascii=False)[:140])
    if len(problems) > 15:
        print(f"... и ещё отклонено: {len(problems) - 15}")
    print("Файл:", out_path)


if __name__ == "__main__":
    main()
