"""
Достаёт из Neo4j всё, что граф знает о детали, и печатает текст для вставки в чат с LLM.

Запуск:
  python graph_context.py "корпус"          # часть названия детали
  python graph_context.py support_housing   # или конец uri

Вставьте результат в чат вместе с вопросом (например, "какой материал выбрать и почему").
Нужно: pip install neo4j
"""
import sys

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

Q_COMPONENTS = """
MATCH (c:ns0__Component)
WHERE toLower(coalesce(c.rdfs__label,'')) CONTAINS toLower($q) OR c.uri ENDS WITH $q
RETURN c.uri AS uri, c.rdfs__label AS label, c.ns0__notes AS notes,
       c.ns0__recommendationStatus AS status, c.ns0__confidence AS confidence
ORDER BY label LIMIT 5
"""
Q_PARENTS = "MATCH (c {uri:$uri})-[:ns0__partOf]->(p) RETURN p.rdfs__label AS label"
Q_CRITERIA = """
MATCH (c {uri:$uri})-[:ns0__requiresCriterion]->(k)
RETURN k.rdfs__label AS label, k.ns0__valueType AS vt ORDER BY label
"""
Q_MATERIALS = """
MATCH (c {uri:$uri})-[:ns0__candidateMaterial]->(m)
OPTIONAL MATCH (m)-[:ns0__hasProperty]->(k)
WITH m, collect(DISTINCT k.rdfs__label) AS props
RETURN m.uri AS uri, m.rdfs__label AS label, m.ns0__materialClass AS cls,
       m.ns0__recommendationStatus AS status, m.ns0__confidence AS confidence,
       m.ns0__notes AS notes, props ORDER BY label
"""
Q_VALUES = """
MATCH (v:ns0__PropertyValue)-[:ns0__ofMaterial]->(m {uri:$uri})
RETURN v.ns0__property AS prop, v.ns0__nominal AS nominal, v.ns0__min AS lo,
       v.ns0__max AS hi, v.ns0__unit AS unit, v.ns0__conditions AS cond,
       v.ns0__confidence AS confidence, v.ns0__evidenceText AS text
ORDER BY prop
"""
Q_PROCESSES = "MATCH (c {uri:$uri})-[:ns0__compatibleProcess]->(x) RETURN x.rdfs__label AS label ORDER BY label"
Q_RISKS = "MATCH (c {uri:$uri})-[:ns0__risk]->(x) RETURN x.rdfs__label AS label ORDER BY label"
Q_SOURCES = "MATCH (c {uri:$uri})-[:ns0__derivedFrom]->(x) RETURN x.rdfs__label AS label ORDER BY label"
Q_RULES = """
MATCH (c {uri:$uri})-[:ns0__requiresCriterion]->(k)<-[:ns0__appliesWhen]-(r:ns0__SelectionRule)
RETURN r.rdfs__label AS label, r.ns0__notes AS notes, r.ns0__confidence AS confidence,
       collect(DISTINCT k.rdfs__label) AS criteria
ORDER BY size(criteria) DESC
"""

HEADER = """Ниже контекст из графа знаний выбора материалов для хирургического манипулятора.
Правила ответа:
1. Опирайся только на этот контекст. Если для вывода данных не хватает, пиши «в графе нет».
2. Всё, что добавляешь из собственных знаний, помечай «вне графа» и не выдавай за факт графа.
3. Отдельно перечисли, каких данных в графе не хватает для уверенного выбора.
4. Для каждого вывода указывай, на какой узел графа (материал, критерий, правило, риск) он опирается.
"""


def val(x, default="не указано"):
    return default if x in (None, "", []) else x


def fetch(session, uri):
    def rows(q):
        return [dict(r) for r in session.run(q, uri=uri)]

    data = {k: rows(q) for k, q in [
        ("parents", Q_PARENTS), ("criteria", Q_CRITERIA), ("materials", Q_MATERIALS),
        ("processes", Q_PROCESSES), ("risks", Q_RISKS), ("sources", Q_SOURCES),
        ("rules", Q_RULES)]}
    for m in data["materials"]:
        try:
            m["values"] = [dict(r) for r in session.run(Q_VALUES, uri=m["uri"])]
        except Exception:
            m["values"] = []
    return data


def render(comp, data):
    L = [f"=== ДЕТАЛЬ: {val(comp['label'])} ({comp['uri']}) ===",
         f"Статус: {val(comp.get('status'))}; достоверность: {val(comp.get('confidence'))}"]
    if comp.get("notes"):
        L.append(f"Примечание: {comp['notes']}")
    if data["parents"]:
        L.append("Входит в: " + "; ".join(p["label"] for p in data["parents"]))

    L.append("\nТребуемые критерии:")
    L += [f"- {k['label']} (тип: {val(k['vt'])})" for k in data["criteria"]] or ["- в графе нет"]

    L.append(f"\nМатериалы-кандидаты ({len(data['materials'])}):")
    for m in data["materials"]:
        L.append(f"- {m['label']} [класс: {val(m['cls'])}; статус: {val(m['status'])}; "
                 f"достоверность: {val(m['confidence'])}]")
        L.append("    известные свойства (качественно): " + (", ".join(m["props"]) or "в графе нет"))
        if m.get("notes"):
            L.append(f"    примечание: {m['notes']}")
        if m["values"]:
            L.append("    числовые значения:")
            for v in m["values"]:
                if v.get("text"):
                    body = v["text"]
                else:
                    rng = f" ({v['lo']}..{v['hi']})" if v.get("lo") is not None or v.get("hi") is not None else ""
                    body = f"{val(v.get('nominal'), '')}{rng} {val(v.get('unit'), '')}".strip()
                L.append(f"      {v['prop']}: {body}; условия: {val(v.get('cond'))}; "
                         f"достоверность: {val(v.get('confidence'))}")
        else:
            L.append("    числовые значения: в графе нет")
    if not data["materials"]:
        L.append("- в графе нет")

    L.append("\nСовместимые технологии: " + ("; ".join(p["label"] for p in data["processes"]) or "в графе нет"))
    L.append("Риски: " + ("; ".join(r["label"] for r in data["risks"]) or "в графе нет"))

    L.append("\nПравила отбора, применимые по критериям детали:")
    for r in data["rules"]:
        L.append(f"- {r['label']} (достоверность: {val(r['confidence'])}); "
                 f"критерии: {', '.join(r['criteria'])}")
        if r.get("notes"):
            L.append(f"    примечание: {r['notes']}")
    if not data["rules"]:
        L.append("- в графе нет")

    L.append("\nИсточники: " + ("; ".join(s["label"] for s in data["sources"]) or "в графе нет"))
    return "\n".join(L)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as s:
        comps = [dict(r) for r in s.run(Q_COMPONENTS, q=sys.argv[1])]
        if not comps:
            raise SystemExit("Деталь не найдена. Проверьте название или конец uri.")
        if len(comps) > 1:
            print("Найдено деталей:", len(comps), "(выводятся все; уточните запрос, чтобы сузить)\n")
        print(HEADER)
        for c in comps:
            print(render(c, fetch(s, c["uri"])))
            print()
        print("ВОПРОС: <впишите вопрос здесь>")
    driver.close()


if __name__ == "__main__":
    main()
