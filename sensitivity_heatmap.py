"""
Рисунок 5: чувствительность вероятностного фронта к разбросу и к порогам ограничений.

Запуск:
  python sensitivity_heatmap.py --csv materials.csv --result pareto_result.csv
  python sensitivity_heatmap.py --csv materials.csv --result pareto_result.csv --n 3000

Вход:
  materials.csv     полный датасет (все марки, колонки критериев и ограничений);
  pareto_result.csv результат pareto_pipeline.py: берутся graph_status и (если есть) колонка unc.
Выход:
  fig5_sensitivity.png, fig5_sensitivity.csv (строки = сценарии, столбцы = материалы, значения = p;
  пусто = материал отсеян ограничениями в этом сценарии).

Ограничения на колонки: имена должны совпадать с CONSTRAINTS_BASE.
Нужно: pip install pandas numpy matplotlib
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CRITERIA = {
    "tensile_strength_mpa": "max",
    "young_modulus_gpa": "max",
    "fatigue_limit_mpa": "max",
    "density": "min",
    "cost_kzt_kg": "min",
}
UNC_SCALE = {"density": 0.15, "young_modulus_gpa": 0.4, "tensile_strength_mpa": 1.0,
             "fatigue_limit_mpa": 1.2, "cost_kzt_kg": 2.0}
DEFAULT_REL_UNC = 0.08
SEED = 42

# Базовые ограничения (как в pareto_pipeline.py)
CONSTRAINTS_BASE = {
    "fatigue_limit_mpa": 90,
    "thermal_resistance_c": 100,
    "corrosion_resistance": 4,
    "sterilization_capability": 2,
}
SPREAD_LEVELS = [0.5, 1.0, 1.5, 2.0]          # множитель на весь разброс
# Варианты порогов строятся по данным: для порядковых шкал (<=6 значений) берутся соседние
# реально существующие значения шкалы, для непрерывных величин порог ×0.8 и ×1.2.
MIN_SCEN_FOR_RANGE = 3   # размах p считается, только если материал есть минимум в стольких сценариях


def threshold_variants(full):
    out = {}
    for col, base in CONSTRAINTS_BASE.items():
        vals = np.sort(full[col].dropna().unique())
        if len(vals) <= 6:
            lo = vals[vals < base]
            hi = vals[vals > base]
            out[col] = ([lo[-1]] if len(lo) else []) + ([hi[0]] if len(hi) else [])
        else:
            out[col] = [round(base * 0.8, 1), round(base * 1.2, 1)]
    return out


def pareto_mask(X):
    keep = np.ones(len(X), dtype=bool)
    for i in range(len(X)):
        if (np.all(X <= X[i], axis=1) & np.any(X < X[i], axis=1)).any():
            keep[i] = False
    return keep


def prob_pareto(df, unc, spread, n_draws):
    cols = list(CRITERIA)
    sign = np.array([-1.0 if CRITERIA[c] == "max" else 1.0 for c in cols])
    base = df[cols].to_numpy(float)
    scale = np.array([UNC_SCALE[c] for c in cols])[None, :]
    s = np.asarray(unc, float)[:, None] * scale * spread
    rng = np.random.default_rng(SEED)
    hits = np.zeros(len(df))
    for _ in range(n_draws):
        hits += pareto_mask((base * (1 + s * rng.standard_normal(base.shape))) * sign)
    return hits / n_draws


def filt(df, thr):
    m = np.ones(len(df), bool)
    for c, t in thr.items():
        if c in df.columns:
            m &= (df[c].to_numpy(float) >= t)   # NaN даёт False: материал отсеивается
    return df[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="fig5_sensitivity")
    a = ap.parse_args()

    full = pd.read_csv(a.csv)
    full["brand"] = full["brand"].astype(str).str.strip()
    res = pd.read_csv(a.result)
    res["brand"] = res["brand"].astype(str).str.strip()
    need = list(CRITERIA) + [c for c in CONSTRAINTS_BASE]
    miss = [c for c in need if c not in full.columns]
    if miss:
        raise SystemExit(f"В materials.csv нет колонок: {miss}")
    if "unc" in res.columns:
        unc_map = dict(zip(res["brand"], pd.to_numeric(res["unc"], errors="coerce")))
    else:
        unc_map = {}
        print(f"В результате нет колонки unc: для всех берётся {DEFAULT_REL_UNC}. "
              "Добавьте 'unc' в список сохраняемых колонок pareto_pipeline.py.")
    full["unc"] = full["brand"].map(unc_map).fillna(DEFAULT_REL_UNC)
    full = full.drop_duplicates(subset=["brand"]).reset_index(drop=True)

    # Сценарии: (подпись, множитель разброса, пороги)
    scen = [(f"разброс ×{s:g}" + (" (база)" if s == 1.0 else ""), s, CONSTRAINTS_BASE)
            for s in SPREAD_LEVELS]
    for col, vals in threshold_variants(full).items():
        print(f"{col}: значения в данных {sorted(full[col].dropna().unique())[:8]}..., варианты порога {vals}")
    for col, vals in threshold_variants(full).items():
        for v in vals:
            thr = dict(CONSTRAINTS_BASE); thr[col] = v
            scen.append((f"{col} ≥ {v:g}", 1.0, thr))

    rows, labels = [], []
    for name, spread, thr in scen:
        sub = filt(full, thr)
        if len(sub) < 2:
            print(f"Сценарий «{name}»: прошло {len(sub)} материалов, пропущен")
            continue
        p = prob_pareto(sub, sub["unc"], spread, a.n)
        rows.append(pd.Series(p, index=sub["brand"].values))
        labels.append(name)
        print(f"{name}: материалов {len(sub)}")
    M = pd.DataFrame(rows, index=labels)

    base_row = M.loc["разброс ×1 (база)"]
    order = base_row.sort_values(ascending=False, na_position="last").index.tolist()
    order += [c for c in M.columns if c not in order]
    M = M[order]
    M.round(3).to_csv(a.out + ".csv", encoding="utf-8-sig")

    # Устойчивость: размах p по сценариям для каждого материала
    cnt = M.notna().sum()
    st = pd.DataFrame({"сценариев": cnt, "p_min": M.min().round(3), "p_max": M.max().round(3),
                       "размах": (M.max() - M.min()).round(3)})
    st.loc[cnt < MIN_SCEN_FOR_RANGE, "размах"] = np.nan   # слишком мало сценариев: размах не информативен
    print(f"\nУстойчивость p (размах считается при >= {MIN_SCEN_FOR_RANGE} сценариев; всего сценариев {M.shape[0]}):")
    print(st.sort_values(["размах", "p_max"], na_position="last").to_string())
    st.to_csv(a.out + "_stability.csv", encoding="utf-8-sig")

    # Рисунок
    fig, ax = plt.subplots(figsize=(max(7, 0.75 * M.shape[1] + 3), 0.45 * M.shape[0] + 2.2))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#dddddd")
    im = ax.imshow(np.ma.masked_invalid(M.to_numpy(float)), aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=45, ha="right")
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v < 0.6 else "black")
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#666666")
    ax.axhline(len(SPREAD_LEVELS) - 0.5, color="white", lw=2)
    fig.colorbar(im, ax=ax, label="p (вероятность входа в фронт)")
    ax.set_title("Чувствительность p к разбросу данных и порогам ограничений\n(серое «—»: материал отсеян ограничениями)")
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=200)
    print(f"\nСохранено: {a.out}.png, {a.out}.csv")


if __name__ == "__main__":
    main()