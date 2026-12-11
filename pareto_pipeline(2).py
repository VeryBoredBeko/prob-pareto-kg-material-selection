"""
CSV (все материалы) + граф знаний (Neo4j) -> вероятностный фронт Парето.

Граф НЕ отсекает материалы: в расчёт идут все материалы CSV, а каждому присваивается
явный статус по графу:
  - "кандидат для детали"                    граф рекомендует материал для этой детали
  - "в графе, но не кандидат для этой детали" материал есть в графе, но к детали не привязан
  - "в графе нет информации"                 о материале граф ничего не знает

Запуск:
  python pareto_pipeline.py --csv materials.csv --component "Корпус"
  python pareto_pipeline.py --csv materials.csv --component "Корпус" --graph-only   # старый режим: только кандидаты графа
  python pareto_pipeline.py --csv materials.csv --no-graph                         # без графа
  python pareto_pipeline.py --csv materials.csv --component "Корпус" --write-back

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
    "corrosion_resistance": (">=", 4),
    "sterilization_capability": (">=", 2),
}

# Соответствие: название в графе -> марки в CSV (одна к одной или к нескольким).
# Пустой список = в CSV такого материала нет.
ALIASES = {
    "Нержавеющая сталь 17-4PH": ["17-4PH", "AISI 17-4PH"],  # в CSV дубль: сверьте значения
    "Нержавеющая сталь 316L": ["AISI 316L"],
    "Бронза": ["BrOf"],                       # после починки кодировки добавьте "БрОФ10-1", "БрОФ6.5-0.4"
    "PEEK без наполнителя": [],               # в CSV отсутствует: добавьте строку PEEK
    "Алюминиевый сплав 6061-T6": ["6061-T6"],
    "Алюминиевый сплав 7075-T6": ["7075-T6"],
    "Титановый сплав Ti-6Al-4V": ["Ti-6Al-4V"],
    "Углепластик на эпоксидной матрице": ["CFRP"],
}

ST_CAND = "кандидат для детали"
ST_OTHER = "в графе, но не кандидат для этой детали"
ST_NONE = "в графе нет информации"

DEFAULT_REL_UNC = 0.08  # относительная неопределённость, если confidence неизвестна

# Множители разброса по критериям (ДОПУЩЕНИЕ, обосновать или заменить диапазонами из источников):
# плотность и модуль известны точно, цена колеблется сильно.
UNC_SCALE = {
    "density": 0.15,
    "young_modulus_gpa": 0.4,
    "tensile_strength_mpa": 1.0,
    "fatigue_limit_mpa": 1.2,
    "cost_kzt_kg": 2.0,
}
N_DRAWS = 5000
SEED = 42
# ------------------------------------------------------------


def _session():
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    return driver, driver.session()


def graph_candidates(component_label):
    """Допустимые материалы детали и их confidence."""
    q = """
    MATCH (c:ns0__Component {rdfs__label: $comp})-[:ns0__candidateMaterial]->(m:ns0__MaterialCandidate)
    RETURN m.rdfs__label AS brand, m.ns0__confidence AS conf
    """
    driver, s = _session()
    with s:
        rows = s.run(q, comp=component_label).data()
    driver.close()
    return pd.DataFrame(rows, columns=["brand", "conf"])


def graph_all_labels():
    """Названия всех материалов, которые вообще есть в графе."""
    driver, s = _session()
    with s:
        rows = s.run("MATCH (m:ns0__MaterialCandidate) RETURN m.rdfs__label AS label").data()
    driver.close()
    return [r["label"] for r in rows if r["label"]]


def conf_to_unc(conf):
    """Переводит confidence в относительную неопределённость свойств (допущение!).
    Число 0..1: чем выше достоверность, тем уже интервал (3%..15%).
    Категории графа: high 5%, medium 8%, low 15%. Иначе значение по умолчанию."""
    cat = {"high": 0.05, "medium": 0.08, "low": 0.15}
    if isinstance(conf, str) and conf.strip().lower() in cat:
        return cat[conf.strip().lower()]
    try:
        c = float(conf)
        if np.isnan(c):  # NaN давал неопределённость NaN, и все материалы получали p = 1.0
            return DEFAULT_REL_UNC
        return 0.15 - 0.12 * min(max(c, 0.0), 1.0)
    except (TypeError, ValueError):
        return DEFAULT_REL_UNC


def apply_constraints(df):
    """Возвращает (прошедшие, отсеянные с причиной). Пустое значение = ограничение не проверено."""
    ops = {">=": np.greater_equal, "<=": np.less_equal}
    ok = np.ones(len(df), dtype=bool)
    reason = pd.Series([""] * len(df), index=df.index, dtype=object)
    for col, (op, thr) in CONSTRAINTS.items():
        if col not in df.columns:
            continue
        v = df[col].to_numpy(dtype=float)
        bad_val = np.isnan(v)
        fail = np.zeros(len(df), dtype=bool)
        fail[~bad_val] = ~ops[op](v[~bad_val], thr)
        reason[bad_val & ok] = f"нет значения {col}"
        reason[fail & ok] = f"{col} {op} {thr} не выполнено"
        ok &= ~(bad_val | fail)
    return df[ok].copy(), df[~ok].assign(reason=reason[~ok])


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
    scale = np.array([UNC_SCALE.get(c, 1.0) for c in cols])[None, :]
    unc = np.asarray(uncertainty, dtype=float)[:, None] * scale
    if not (np.isfinite(unc).all() and np.isfinite(base).all()):
        raise ValueError("В неопределённости или критериях есть NaN: вероятности были бы неверными")
    hits = np.zeros(len(df))
    for _ in range(N_DRAWS):
        sample = base * (1.0 + unc * rng.standard_normal(base.shape))
        hits += pareto_mask(sample * sign)
    return hits / N_DRAWS


def label_by_graph(data, component):
    """Добавляет колонки graph_status, graph_label, conf. Возвращает data."""
    cand = graph_candidates(component)
    if cand.empty:
        raise SystemExit("В графе нет кандидатов для этой детали. Проверьте название.")
    cand_rows = {}
    for _, r in cand.iterrows():
        g = str(r["brand"]).strip()
        for b in ALIASES.get(g, [g]):
            cand_rows[b] = (g, r["conf"])
    all_rows = {}
    for g in (str(x).strip() for x in graph_all_labels()):
        for b in ALIASES.get(g, [g]):
            all_rows[b] = g

    csv_brands = set(data["brand"])
    for g in sorted({g for g, _ in cand_rows.values()}):
        if ALIASES.get(g) == []:
            print(f"В графе кандидат «{g}», но в CSV для него нет данных: в расчёте его нет")
    no_alias = sorted(g for g in set(all_rows.values()) | {g for g, _ in cand_rows.values()}
                      if g not in ALIASES and g not in csv_brands)
    if no_alias:
        print("Материалы графа без соответствия в CSV (добавьте в ALIASES, иначе они "
              "будут считаться «в графе нет информации» по CSV-марке):", no_alias)

    def status(b):
        if b in cand_rows:
            return ST_CAND
        return ST_OTHER if b in all_rows else ST_NONE

    data["graph_status"] = data["brand"].map(status)
    data["graph_label"] = data["brand"].map(lambda b: cand_rows[b][0] if b in cand_rows else all_rows.get(b))
    data["conf"] = data["brand"].map(lambda b: cand_rows[b][1] if b in cand_rows else None)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--component", default=None, help="rdfs__label детали в графе")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--graph-only", action="store_true",
                    help="считать только кандидатов графа (прежнее поведение)")
    ap.add_argument("--write-back", action="store_true", help="записать вероятности в граф")
    ap.add_argument("--out", default="pareto_result.csv")
    args = ap.parse_args()

    data = pd.read_csv(args.csv)
    data["brand"] = data["brand"].astype(str).str.strip()

    # Контроль качества названий
    broken = data[data["brand"].str.contains("пїЅ|�", regex=True)]
    if len(broken):
        print("ВНИМАНИЕ: испорчена кодировка в названиях (исходные буквы утеряны):")
        print("  ", broken["brand"].tolist())
    dups = data[data["brand"].duplicated(keep=False)]
    if len(dups):
        print("ВНИМАНИЕ: повторяющиеся марки:", dups["brand"].unique().tolist())

    # 1. Статус каждого материала по графу (граф не отсекает материалы)
    if args.no_graph:
        data["graph_status"], data["graph_label"], data["conf"] = "граф не использовался", None, None
    else:
        if not args.component:
            raise SystemExit("Укажите --component или используйте --no-graph")
        data = label_by_graph(data, args.component)
        if args.graph_only:
            data = data[data["graph_status"] == ST_CAND].copy()
    data["unc"] = pd.to_numeric(data["conf"].apply(conf_to_unc), errors="coerce").fillna(DEFAULT_REL_UNC)
    print(f"Материалов в расчёте до ограничений: {len(data)}")
    for st, n in data["graph_status"].value_counts().items():
        print(f"   {st}: {n}")

    # 2. Жёсткие ограничения и пропуски в критериях
    data, dropped = apply_constraints(data)
    cols = list(CRITERIA)
    nan_rows = data[data[cols].isna().any(axis=1)]
    if len(nan_rows):
        nan_rows = nan_rows.assign(reason="пропуск в критерии Парето")
        dropped = pd.concat([dropped, nan_rows])
        data = data.drop(nan_rows.index)
    print(f"После ограничений: {len(data)}")
    if len(dropped):
        print("Отсеяно (материал, статус по графу, причина):")
        for _, r in dropped.iterrows():
            print(f"   {r['brand']}; {r['graph_status']}; {r['reason']}")
    if data.empty:
        raise SystemExit("Ни один материал не прошёл ограничения.")

    # 3. Фронт Парето по всем материалам и вероятностный фронт
    sign = np.array([-1.0 if CRITERIA[c] == "max" else 1.0 for c in cols])
    X = data[cols].to_numpy(dtype=float) * sign
    data["on_front"] = pareto_mask(X)
    data["p_pareto"] = prob_pareto(data, data["unc"])
    # Фронт только среди кандидатов графа: видно, как рекомендации графа соотносятся с остальными
    is_cand = (data["graph_status"] == ST_CAND).to_numpy()
    data["on_front_candidates_only"] = None
    if is_cand.any():
        data.loc[is_cand, "on_front_candidates_only"] = pareto_mask(X[is_cand])

    odd = data[(~data["on_front"]) & (data["p_pareto"] >= 0.999)]
    if len(odd):
        print("ВНИМАНИЕ: материалы вне детерминированного фронта с p_pareto ≈ 1 (проверьте разброс):",
              odd["brand"].tolist())

    result = data.sort_values("p_pareto", ascending=False)
    show = ["brand", "graph_status", "on_front", "on_front_candidates_only", "p_pareto"] + cols
    print(result[show].to_string(index=False))
    result[show].to_csv(args.out, index=False, encoding="utf-8-sig")
    print("Сохранено:", args.out)

    # Что граф упустил: материалы на фронте, о которых он ничего не знает
    miss = result[(result["on_front"]) & (result["graph_status"] == ST_NONE)]
    if len(miss):
        print("\nНа фронте Парето, но о них в графе нет информации:", miss["brand"].tolist())
        print("Это кандидаты на пополнение графа (свойства, риски, технологии, источники).")

    # 4. (по желанию) записать результат обратно в граф: только материалы, которые в нём есть
    if args.write_back:
        driver, s = _session()
        n = 0
        with s:
            for _, r in result[result["graph_label"].notna()].iterrows():
                s.run(
                    "MATCH (m:ns0__MaterialCandidate {rdfs__label:$b}) "
                    "SET m.ns0__paretoProb=$p, m.ns0__onFront=$f",
                    b=r["graph_label"], p=float(r["p_pareto"]), f=bool(r["on_front"]),
                )
                n += 1
        driver.close()
        print(f"Результаты записаны в граф для {n} материалов; остальные в графе не созданы.")


if __name__ == "__main__":
    main()
