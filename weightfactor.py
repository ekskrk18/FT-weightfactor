# ============================================================
# Freeze-Thaw Damage Index Weight Optimization
# Representative 3 Figures Only
# ============================================================

from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# ============================================================
# 0. PATH SETTING
# ============================================================

BASE_DIR = Path(
    r"F:\20260426\00 KONKUK\02 Papers\01 SCIE\33th F-T Damage (Weight factor)\python"
)

SMAP_DIR = BASE_DIR / "output_smap_l4_sm_temp_100d_to_10d_2perday"
SMAP_PATTERN = "event_*_SMAP_L4_SPL4SMGP*.csv"

OUTPUT_DIR = BASE_DIR / "weight_optimization_representative_results"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. USER SETTINGS
# ============================================================

TIME_COL = "datetime_kst"
EVENT_TIME_COL = "event_time_kst"
EVENT_ID_COL = "event_id"

SURFACE_TEMP_COL = "surface_temp"
SM_SURFACE_COL = "sm_surface"
SM_ROOTZONE_COL = "sm_rootzone"

SOIL_TEMP_LAYER_COLS = [
    "soil_temp_layer1",
    "soil_temp_layer2",
    "soil_temp_layer3",
    "soil_temp_layer4",
    "soil_temp_layer5",
    "soil_temp_layer6"
]

WEIGHT_STEP = 0.05

PRE_EVENT_DAYS = 10
BASELINE_START_DAYS = 100
BASELINE_END_DAYS = 10

N_BOOTSTRAP = 1000
RANDOM_SEED = 42

FIG_DPI = 600

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def check_required_columns(df, required_cols, file_path):
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(
            f"\nMissing columns in file:\n{file_path}\n\n"
            f"Missing columns: {missing}\n\n"
            f"Available columns:\n{list(df.columns)}"
        )


def extract_event_id_from_filename(file_path):
    stem = file_path.stem
    parts = stem.split("_")

    if len(parts) >= 2 and parts[0].lower() == "event":
        return f"{parts[0]}_{parts[1]}"

    return stem


def minmax_normalize(series):
    values = series.astype(float).values.reshape(-1, 1)

    if np.nanmax(values) - np.nanmin(values) < 1e-12:
        return np.zeros(len(series))

    scaler = MinMaxScaler()
    return scaler.fit_transform(values).flatten()


def generate_weight_grid(n_factors, step):
    values = np.round(np.arange(0, 1 + step, step), 10)

    weight_list = []

    for weights in itertools.product(values, repeat=n_factors):
        if np.isclose(np.sum(weights), 1.0):
            weight_list.append(weights)

    return pd.DataFrame(
        weight_list,
        columns=[f"w{i+1}" for i in range(n_factors)]
    )


def calculate_index(data, factor_cols, weights):
    index = np.zeros(len(data))

    for factor_col, weight in zip(factor_cols, weights):
        index += data[factor_col].values * weight

    return index


def calculate_performance_metrics(event_df, index_col):
    event_time = event_df["event_time"].iloc[0]

    pre_start = event_time - pd.Timedelta(days=PRE_EVENT_DAYS)
    base_start = event_time - pd.Timedelta(days=BASELINE_START_DAYS)
    base_end = event_time - pd.Timedelta(days=BASELINE_END_DAYS)

    pre_df = event_df[
        (event_df["datetime"] >= pre_start) &
        (event_df["datetime"] <= event_time)
    ].copy()

    base_df = event_df[
        (event_df["datetime"] >= base_start) &
        (event_df["datetime"] < base_end)
    ].copy()

    if len(pre_df) < 2 or len(base_df) < 2:
        return None

    pre_values = pre_df[index_col].values
    base_values = base_df[index_col].values

    peak_value = np.nanmax(pre_values)
    peak_idx = np.nanargmax(pre_values)
    peak_time = pre_df["datetime"].iloc[peak_idx]

    baseline_mean = np.nanmean(base_values)
    baseline_std = np.nanstd(base_values)

    peak_intensity_ratio = peak_value / (baseline_mean + 1e-12)
    prominence = peak_value - baseline_mean
    lead_time = (event_time - peak_time).total_seconds() / 86400

    threshold = baseline_mean + baseline_std
    duration = np.sum(pre_values > threshold)

    return {
        "peak_intensity_ratio": peak_intensity_ratio,
        "lead_time": lead_time,
        "duration": duration,
        "prominence": prominence
    }


def normalize_metric(series):
    min_v = series.min()
    max_v = series.max()

    if max_v - min_v < 1e-12:
        return np.zeros(len(series))

    return (series - min_v) / (max_v - min_v)


def identify_pareto_front(df, objective_cols):
    values = df[objective_cols].values
    n = values.shape[0]
    pareto = np.ones(n, dtype=bool)

    for i in range(n):
        dominated_by_any = np.any(
            np.all(values >= values[i], axis=1) &
            np.any(values > values[i], axis=1)
        )

        if dominated_by_any:
            pareto[i] = False

    return pareto


# ============================================================
# 3. LOAD AND PREPROCESS SMAP FILES
# ============================================================

smap_files = sorted(SMAP_DIR.glob(SMAP_PATTERN))

if len(smap_files) == 0:
    raise FileNotFoundError(f"No files found: {SMAP_DIR / SMAP_PATTERN}")

all_event_data = []

required_cols = [
    TIME_COL,
    EVENT_TIME_COL,
    SURFACE_TEMP_COL,
    SM_SURFACE_COL,
    SM_ROOTZONE_COL,
] + SOIL_TEMP_LAYER_COLS

for file_path in smap_files:
    temp_df = pd.read_csv(file_path)

    check_required_columns(temp_df, required_cols, file_path)

    temp_df[TIME_COL] = pd.to_datetime(temp_df[TIME_COL])
    temp_df[EVENT_TIME_COL] = pd.to_datetime(temp_df[EVENT_TIME_COL])

    temp_df = temp_df.sort_values(TIME_COL).reset_index(drop=True)

    if EVENT_ID_COL in temp_df.columns:
        event_id = str(temp_df[EVENT_ID_COL].iloc[0])
    else:
        event_id = extract_event_id_from_filename(file_path)

    event_time = temp_df[EVENT_TIME_COL].iloc[0]

    # --------------------------------------------------------
    # Factor construction
    # --------------------------------------------------------

    # F1: cold intensity
    # surface temperature가 낮을수록 동결 손상 위험 증가
    temp_df["F1_cold_intensity"] = -temp_df[SURFACE_TEMP_COL]

    # F2: soil moisture effect
    # rootzone soil moisture를 대표 토양수분 인자로 사용
    temp_df["F2_soil_moisture"] = temp_df[SM_ROOTZONE_COL]

    # F3: freeze-thaw fluctuation
    # surface temperature 변화율
    temp_df["F3_temp_fluctuation"] = temp_df[SURFACE_TEMP_COL].diff().abs()

    # F4: vertical thermal gradient
    # surface temperature와 layer 1 temperature 차이
    temp_df["F4_vertical_gradient"] = (
        temp_df[SURFACE_TEMP_COL] - temp_df["soil_temp_layer1"]
    ).abs()

    factor_raw_cols = [
        "F1_cold_intensity",
        "F2_soil_moisture",
        "F3_temp_fluctuation",
        "F4_vertical_gradient"
    ]

    temp_df[factor_raw_cols] = temp_df[factor_raw_cols].replace(
        [np.inf, -np.inf],
        np.nan
    )

    temp_df[factor_raw_cols] = temp_df[factor_raw_cols].interpolate(
        limit_direction="both"
    )

    temp_df[factor_raw_cols] = temp_df[factor_raw_cols].fillna(
        temp_df[factor_raw_cols].mean()
    )

    for col in factor_raw_cols:
        temp_df[f"{col}_norm"] = minmax_normalize(temp_df[col])

    temp_df["event_id"] = event_id
    temp_df["event_time"] = event_time
    temp_df["datetime"] = temp_df[TIME_COL]

    keep_cols = (
        ["event_id", "datetime", "event_time"] +
        factor_raw_cols +
        [f"{col}_norm" for col in factor_raw_cols]
    )

    all_event_data.append(temp_df[keep_cols])

data = pd.concat(all_event_data, ignore_index=True)

factor_cols = [
    "F1_cold_intensity_norm",
    "F2_soil_moisture_norm",
    "F3_temp_fluctuation_norm",
    "F4_vertical_gradient_norm"
]

factor_labels = [
    "Cold intensity",
    "Soil moisture",
    "Temperature fluctuation",
    "Vertical thermal gradient"
]

print(f"Loaded files: {len(smap_files)}")
print(f"Total records: {len(data)}")
print(f"Events: {data['event_id'].nunique()}")

# ============================================================
# 4. WEIGHT GRID SEARCH
# ============================================================

weight_grid = generate_weight_grid(
    n_factors=len(factor_cols),
    step=WEIGHT_STEP
)

print(f"Weight combinations: {len(weight_grid)}")

optimization_results = []

for _, weight_row in weight_grid.iterrows():
    weights = weight_row.values.astype(float)

    event_metric_list = []

    for event_id, event_df in data.groupby("event_id"):
        event_df = event_df.copy()

        event_df["FTDI"] = calculate_index(
            event_df,
            factor_cols,
            weights
        )

        metrics = calculate_performance_metrics(
            event_df,
            index_col="FTDI"
        )

        if metrics is not None:
            metrics["event_id"] = event_id
            event_metric_list.append(metrics)

    if len(event_metric_list) == 0:
        continue

    metric_df = pd.DataFrame(event_metric_list)

    result = {
        "w_cold_intensity": weights[0],
        "w_soil_moisture": weights[1],
        "w_temp_fluctuation": weights[2],
        "w_vertical_gradient": weights[3],
        "peak_intensity_ratio": metric_df["peak_intensity_ratio"].mean(),
        "lead_time": metric_df["lead_time"].mean(),
        "duration": metric_df["duration"].mean(),
        "prominence": metric_df["prominence"].mean(),
        "n_events": len(metric_df)
    }

    optimization_results.append(result)

results_df = pd.DataFrame(optimization_results)

if len(results_df) == 0:
    raise ValueError("No valid optimization result was generated.")

# ============================================================
# 5. INTEGRATED SCORE AND BEST WEIGHT
# ============================================================

metric_cols = [
    "peak_intensity_ratio",
    "lead_time",
    "duration",
    "prominence"
]

for col in metric_cols:
    results_df[f"{col}_norm"] = normalize_metric(results_df[col])

results_df["integrated_score"] = (
    results_df["peak_intensity_ratio_norm"] +
    results_df["lead_time_norm"] +
    results_df["duration_norm"] +
    results_df["prominence_norm"]
) / 4

best_idx = results_df["integrated_score"].idxmax()
best_result = results_df.loc[best_idx].copy()

weight_cols = [
    "w_cold_intensity",
    "w_soil_moisture",
    "w_temp_fluctuation",
    "w_vertical_gradient"
]

results_df.to_csv(
    TABLE_DIR / "all_weight_optimization_results.csv",
    index=False,
    encoding="utf-8-sig"
)

best_result.to_frame("value").to_csv(
    TABLE_DIR / "best_weight_result.csv",
    encoding="utf-8-sig"
)

print("\nBest weight combination")
print(best_result[weight_cols + metric_cols + ["integrated_score"]])

# ============================================================
# 6. FIGURE 1: GLOBAL SENSITIVITY HEATMAP
# ============================================================

sensitivity_records = []

for w_col, label in zip(weight_cols, factor_labels):
    for metric in metric_cols + ["integrated_score"]:
        corr, p_value = spearmanr(
            results_df[w_col],
            results_df[metric]
        )

        sensitivity_records.append({
            "factor": label,
            "metric": metric,
            "spearman_r": corr,
            "p_value": p_value
        })

sensitivity_df = pd.DataFrame(sensitivity_records)

sensitivity_df.to_csv(
    TABLE_DIR / "global_weight_sensitivity.csv",
    index=False,
    encoding="utf-8-sig"
)

heatmap_df = sensitivity_df.pivot(
    index="factor",
    columns="metric",
    values="spearman_r"
)

plt.figure(figsize=(8.0, 4.8))

im = plt.imshow(
    heatmap_df.values,
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(im, label="Spearman correlation coefficient")

plt.xticks(
    ticks=np.arange(len(heatmap_df.columns)),
    labels=[
        "Peak intensity",
        "Lead time",
        "Duration",
        "Prominence",
        "Integrated score"
    ],
    rotation=30,
    ha="right"
)

plt.yticks(
    ticks=np.arange(len(heatmap_df.index)),
    labels=heatmap_df.index
)

for i in range(heatmap_df.shape[0]):
    for j in range(heatmap_df.shape[1]):
        plt.text(
            j,
            i,
            f"{heatmap_df.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=9
        )

plt.title("Global sensitivity of FTDI weight factors")
plt.tight_layout()

plt.savefig(
    FIG_DIR / "Figure_1_global_weight_sensitivity.png",
    dpi=FIG_DPI
)

plt.savefig(
    FIG_DIR / "Figure_1_global_weight_sensitivity.tif",
    dpi=FIG_DPI
)

plt.close()

# ============================================================
# 7. FIGURE 2: INTEGRATED PARETO-FRONT ANALYSIS
# ============================================================

objective_cols = [
    "peak_intensity_ratio_norm",
    "lead_time_norm",
    "duration_norm",
    "prominence_norm"
]

results_df["pareto_front"] = identify_pareto_front(
    results_df,
    objective_cols
)

pareto_df = results_df[results_df["pareto_front"]].copy()

results_df.to_csv(
    TABLE_DIR / "all_weight_optimization_results_with_pareto.csv",
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(6.8, 5.2))

scatter_all = plt.scatter(
    results_df["lead_time"],
    results_df["peak_intensity_ratio"],
    c=results_df["integrated_score"],
    s=25,
    alpha=0.45
)

plt.scatter(
    pareto_df["lead_time"],
    pareto_df["peak_intensity_ratio"],
    facecolors="none",
    edgecolors="black",
    s=70,
    linewidths=1.2,
    label="Pareto-front"
)

plt.scatter(
    best_result["lead_time"],
    best_result["peak_intensity_ratio"],
    marker="*",
    s=180,
    edgecolors="black",
    label="Best integrated weight"
)

plt.colorbar(scatter_all, label="Integrated score")

plt.xlabel("Lead time")
plt.ylabel("Peak intensity ratio")
plt.title("Integrated Pareto-front analysis of FTDI weights")
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig(
    FIG_DIR / "Figure_2_integrated_pareto_front.png",
    dpi=FIG_DPI
)

plt.savefig(
    FIG_DIR / "Figure_2_integrated_pareto_front.tif",
    dpi=FIG_DPI
)

plt.close()

# ============================================================
# 8. FIGURE 3: BOOTSTRAP VIOLIN PLOT
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_records = []
event_ids = data["event_id"].unique()

for b in range(N_BOOTSTRAP):
    sampled_events = rng.choice(
        event_ids,
        size=len(event_ids),
        replace=True
    )

    boot_data = pd.concat(
        [
            data[data["event_id"] == event_id].copy()
            for event_id in sampled_events
        ],
        ignore_index=True
    )

    boot_results = []

    for _, weight_row in weight_grid.iterrows():
        weights = weight_row.values.astype(float)
        metric_list = []

        for event_id, event_df in boot_data.groupby("event_id"):
            event_df = event_df.copy()

            event_df["FTDI"] = calculate_index(
                event_df,
                factor_cols,
                weights
            )

            metrics = calculate_performance_metrics(
                event_df,
                index_col="FTDI"
            )

            if metrics is not None:
                metric_list.append(metrics)

        if len(metric_list) == 0:
            continue

        metric_df = pd.DataFrame(metric_list)

        boot_results.append({
            "w_cold_intensity": weights[0],
            "w_soil_moisture": weights[1],
            "w_temp_fluctuation": weights[2],
            "w_vertical_gradient": weights[3],
            "peak_intensity_ratio": metric_df["peak_intensity_ratio"].mean(),
            "lead_time": metric_df["lead_time"].mean(),
            "duration": metric_df["duration"].mean(),
            "prominence": metric_df["prominence"].mean()
        })

    boot_df = pd.DataFrame(boot_results)

    if len(boot_df) == 0:
        continue

    for col in metric_cols:
        boot_df[f"{col}_norm"] = normalize_metric(boot_df[col])

    boot_df["integrated_score"] = (
        boot_df["peak_intensity_ratio_norm"] +
        boot_df["lead_time_norm"] +
        boot_df["duration_norm"] +
        boot_df["prominence_norm"]
    ) / 4

    best_boot = boot_df.loc[boot_df["integrated_score"].idxmax()]

    for w_col, label in zip(weight_cols, factor_labels):
        bootstrap_records.append({
            "bootstrap_id": b,
            "factor": label,
            "optimal_weight": best_boot[w_col]
        })

bootstrap_df = pd.DataFrame(bootstrap_records)

bootstrap_df.to_csv(
    TABLE_DIR / "bootstrap_optimal_weights.csv",
    index=False,
    encoding="utf-8-sig"
)

bootstrap_summary = bootstrap_df.groupby("factor")["optimal_weight"].agg(
    ["mean", "std", "median", "min", "max"]
).reset_index()

bootstrap_summary.to_csv(
    TABLE_DIR / "bootstrap_optimal_weight_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(7.2, 4.8))

violin_data = [
    bootstrap_df.loc[
        bootstrap_df["factor"] == label,
        "optimal_weight"
    ].values
    for label in factor_labels
]

plt.violinplot(
    violin_data,
    showmeans=True,
    showmedians=True
)

plt.xticks(
    ticks=np.arange(1, len(factor_labels) + 1),
    labels=factor_labels,
    rotation=20,
    ha="right"
)

plt.ylabel("Optimal weight")
plt.xlabel("FTDI component")
plt.title("Bootstrap-based robustness of optimal FTDI weights")
plt.tight_layout()

plt.savefig(
    FIG_DIR / "Figure_3_bootstrap_optimal_weight_violin.png",
    dpi=FIG_DPI
)

plt.savefig(
    FIG_DIR / "Figure_3_bootstrap_optimal_weight_violin.tif",
    dpi=FIG_DPI
)

plt.close()

# ============================================================
# 9. SAVE FINAL SUMMARY
# ============================================================

summary_text = f"""
Freeze-Thaw Damage Index Weight Optimization Summary

Number of SMAP files: {len(smap_files)}
Number of events: {data['event_id'].nunique()}
Number of weight combinations: {len(weight_grid)}
Weight step: {WEIGHT_STEP}

Best weight combination:
Cold intensity weight: {best_result['w_cold_intensity']:.3f}
Soil moisture weight: {best_result['w_soil_moisture']:.3f}
Temperature fluctuation weight: {best_result['w_temp_fluctuation']:.3f}
Vertical thermal gradient weight: {best_result['w_vertical_gradient']:.3f}

Performance:
Peak intensity ratio: {best_result['peak_intensity_ratio']:.3f}
Lead time: {best_result['lead_time']:.3f}
Duration: {best_result['duration']:.3f}
Prominence: {best_result['prominence']:.3f}
Integrated score: {best_result['integrated_score']:.3f}

Generated representative figures:
Figure 1: Global sensitivity of FTDI weight factors
Figure 2: Integrated Pareto-front analysis
Figure 3: Bootstrap-based violin plot of optimal weights
"""

with open(
    OUTPUT_DIR / "weight_optimization_summary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(summary_text)

print("\nAll analyses completed.")
print(f"Results saved to: {OUTPUT_DIR}")
print(f"Figures saved to: {FIG_DIR}")
print(f"Tables saved to: {TABLE_DIR}")