"""
Граф знаний (Neo4j) -> отбор кандидатов -> pandas -> вероятностный фронт Парето.

Запуск:
  python pareto_pipeline.py --csv materials.csv --component "Звено манипулятора"
  python pareto_pipeline.py --csv materials.csv --no-graph      # без графа, все материалы из CSV
  python pareto_pipeline.py --csv materials.csv --component "..." --write-back

Нужно: pip install pandas numpy neo4j
"""
import argparse
import numpy as np
import pandas as pd

# ---------- Настройки (подправьте под свою задачу) ----------
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

# Оси фронта Парето: критерий -> направление. Порядковые шкалы 1-5 сюда не включены.
CRITERIA = {
    "tensile_strength_mpa": "max",
    "young_modulus_gpa": "max",
    "fatigue_limit_mpa": "max",
    "density": "min",
    "cost_kzt_kg": "min",
}

# Жёсткие ограничения (фильтрация до Парето): критерий -> (оператор, порог)
CONSTRAINTS = {
    "fatigue_limit_mpa": (">=", 90),
    "thermal_resistance_c": (">=", 100),
}

# Соответствие: название в графе -> марки в CSV (одна к одной или к нескольким).
# Пустой список = в CSV такого материала нет.
ALIASES = {
    "Нержавеющая сталь 17-4PH": ["17-4PH"],
    "Нержавеющая сталь 316L": ["AISI 316L"],
    "Бронза": ["BrOf"],
    "PEEK без наполнителя": [],
    "Алюминиевый сплав 6061-T6": ["6061-T6"],
    "Алюминиевый сплав 7075-T6": ["7075-T6"],
    "Титановый сплав Ti-6Al-4V": ["Ti-6Al-4V"],
    "Углепластик на эпоксидной матрице": ["CFRP"],
}

DEFAULT_REL_UNC = 0.08  # относительная неопределённость, если confidence неизвестна
N_DRAWS = 5000
SEED = 42
# ------------------------------------------------------------


def graph_candidates(component_label):
    """Достаёт из графа допустимые материалы детали и их confidence."""
    from neo4j import GraphDatabase
    q = """
    MATCH (c:ns0__Component {rdfs__label: $comp})-[:ns0__candidateMaterial]->(m:ns0__MaterialCandidate)
    RETURN m.rdfs__label AS brand, m.ns0__confidence AS conf
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as s:
        rows = s.run(q, comp=component_label).data()
    driver.close()
    return pd.DataFrame(rows)


def conf_to_unc(conf):
    """Переводит confidence в относительную неопределённость свойств (допущение!).
    Число 0..1: чем выше достоверность, тем уже интервал (3%..15%).
    Строка или пусто: значение по умолчанию."""
    try:
        c = float(conf)
        c = min(max(c, 0.0), 1.0)
        return 0.15 - 0.12 * c
    except (TypeError, ValueError):
        return DEFAULT_REL_UNC


def apply_constraints(df):
    ops = {">=": np.greater_equal, "<=": np.less_equal}
    mask = np.ones(len(df), dtype=bool)
    for col, (op, thr) in CONSTRAINTS.items():
        if col in df.columns:
            mask &= ops[op](df[col].to_numpy(dtype=float), thr)
    return df[mask].copy()


def pareto_mask(X):
    """X: n x k, все критерии приведены к минимизации. True = недоминируемая точка."""
    n = len(X)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dominated = np.all(X <= X[i], axis=1) & np.any(X < X[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


def prob_pareto(df, uncertainty):
    """Monte Carlo: доля прогонов, в которых материал входит в фронт Парето."""
    rng = np.random.default_rng(SEED)
    cols = list(CRITERIA)
    sign = np.array([-1.0 if CRITERIA[c] == "max" else 1.0 for c in cols])
    base = df[cols].to_numpy(dtype=float)
    unc = np.asarray(uncertainty, dtype=float)[:, None]
    hits = np.zeros(len(df))
    for _ in range(N_DRAWS):
        sample = base * (1.0 + unc * rng.standard_normal(base.shape))
        hits += pareto_mask(sample * sign)
    return hits / N_DRAWS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--component", default=None, help="rdfs__label детали в графе")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--write-back", action="store_true", help="записать вероятности в граф")
    ap.add_argument("--out", default="pareto_result.csv")
    args = ap.parse_args()

    data = pd.read_csv(args.csv)
    data["brand"] = data["brand"].astype(str).str.strip()
    data["unc"] = DEFAULT_REL_UNC

    # Контроль качества названий
    broken = data[data["brand"].str.contains("пїЅ|\ufffd", regex=True)]
    if len(broken):
        print("ВНИМАНИЕ: испорчена кодировка в названиях (исходные буквы утеряны):")
        print("  ", broken["brand"].tolist())
    dups = data[data["brand"].duplicated(keep=False)]
    if len(dups):
        print("ВНИМАНИЕ: повторяющиеся марки:", dups["brand"].unique().tolist())

    # 1. Отбор кандидатов графом
    if not args.no_graph:
        if not args.component:
            raise SystemExit("Укажите --component или используйте --no-graph")
        cand = graph_candidates(args.component)
        if cand.empty:
            raise SystemExit("В графе нет кандидатов для этой детали. Проверьте название.")
        cand["graph_label"] = cand["brand"].astype(str).str.strip()
        rows = []
        for _, r in cand.iterrows():
            for b in ALIASES.get(r["graph_label"], [r["graph_label"]]):
                rows.append({"brand": b, "conf": r["conf"], "graph_label": r["graph_label"]})
        cand = pd.DataFrame(rows, columns=["brand", "conf", "graph_label"])
        missing = sorted(set(cand["brand"]) - set(data["brand"]))
        no_alias = sorted(set(cand["graph_label"]) - set(ALIASES) - set(data["brand"]))
        if missing:
            print("Есть в графе, но нет в CSV:", missing)
        if no_alias:
            print("Нет соответствия, добавьте в ALIASES:", no_alias)
        data = data.merge(cand, on="brand", how="inner")
        data["unc"] = data["conf"].apply(conf_to_unc)
        print(f"Граф оставил кандидатов: {len(data)}")

    # 2. Жёсткие ограничения
    data = apply_constraints(data)
    print(f"После ограничений: {len(data)}")
    if data.empty:
        raise SystemExit("Ни один материал не прошёл ограничения.")

    # 3. Детерминированный фронт и вероятностный фронт
    cols = list(CRITERIA)
    sign = np.array([-1.0 if CRITERIA[c] == "max" else 1.0 for c in cols])
    data["on_front"] = pareto_mask(data[cols].to_numpy(dtype=float) * sign)
    data["p_pareto"] = prob_pareto(data, data["unc"])

    result = data.sort_values("p_pareto", ascending=False)
    show = ["brand", "on_front", "p_pareto"] + cols
    print(result[show].to_string(index=False))
    result[show].to_csv(args.out, index=False)
    print("Сохранено:", args.out)

    # 4. (по желанию) записать результат обратно в граф
    if args.write_back:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as s:
            for _, r in result.iterrows():
                s.run(
                    "MATCH (m:ns0__MaterialCandidate {rdfs__label:$b}) "
                    "SET m.ns0__paretoProb=$p, m.ns0__onFront=$f",
                    b=r["brand"], p=float(r["p_pareto"]), f=bool(r["on_front"]),
                )
        driver.close()
        print("Результаты записаны в граф.")


if __name__ == "__main__":
    main()