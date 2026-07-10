import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PREDICTION_DIR = PROJECT_ROOT / "prediction"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

NAME_FIX = {"DR Congo": "Congo DR"}


def get_project_root():
    return PROJECT_ROOT


def get_data_path(name: str) -> Path:
    return DATA_DIR / name


def get_prediction_dir() -> Path:
    return PREDICTION_DIR


def fix_name(name):
    return NAME_FIX.get(str(name).strip(), str(name).strip())


def load_data():
    ranking = pd.read_csv(get_data_path("fifa_ranking_2026-06-08.csv"))
    ranking.columns = [c.strip().lower() for c in ranking.columns]

    ranking_2022 = pd.read_csv(get_data_path("fifa_ranking_2022-10-06.csv"))
    ranking_2022.columns = [c.strip().lower() for c in ranking_2022.columns]

    matches = pd.read_csv(get_data_path("matches_1930_2022.csv"), encoding="utf-8")
    wc = pd.read_csv(get_data_path("world_cup.csv"))
    return ranking, ranking_2022, matches, wc


def compute_team_stats(matches):
    round_rank = {
        "Group stage": 0,
        "Round of 16": 1,
        "Quarter-finals": 2,
        "Semi-finals": 3,
        "Third-place match": 3,
        "Final": 4,
    }
    best_finish = {}
    for _, row in matches.iterrows():
        rnd = str(row["Round"]).strip()
        rr = round_rank.get(rnd, 0)
        for tc in ["home_team", "away_team"]:
            team = str(row[tc]).strip()
            best_finish[team] = max(best_finish.get(team, 0), rr)

    stats = {}
    all_teams = set(matches["home_team"].dropna().unique()) | set(matches["away_team"].dropna().unique())
    overall_gf = matches["home_score"].sum() + matches["away_score"].sum()
    total_matches = len(matches)
    overall_avg_gf = overall_gf / total_matches if total_matches else 0

    for team in all_teams:
        t = str(team).strip()
        hm = matches[matches["home_team"] == t]
        am = matches[matches["away_team"] == t]
        total = len(hm) + len(am)
        if total == 0:
            stats[t] = {"total": 0}
            continue

        wins = int((hm["home_score"] > hm["away_score"]).sum() + (am["away_score"] > am["home_score"]).sum())
        draws = int((hm["home_score"] == hm["away_score"]).sum() + (am["away_score"] == am["home_score"]).sum())
        gf = float(hm["home_score"].sum() + am["away_score"].sum())
        ga = float(hm["away_score"].sum() + am["home_score"].sum())
        apps = matches[((matches["home_team"] == t) | (matches["away_team"] == t))]["Year"].nunique()

        recent_gf = 0
        recent_ga = 0
        recent_n = 0
        for y in [2018, 2022]:
            ym = matches[(matches["Year"] == y) & ((matches["home_team"] == t) | (matches["away_team"] == t))]
            for _, r in ym.iterrows():
                if str(r["home_team"]).strip() == t:
                    recent_gf += r["home_score"]
                    recent_ga += r["away_score"]
                else:
                    recent_gf += r["away_score"]
                    recent_ga += r["home_score"]
                recent_n += 1

        stats[t] = {
            "total": total,
            "wins": wins,
            "draws": draws,
            "gf": gf,
            "ga": ga,
            "win_rate": wins / total,
            "draw_rate": draws / total,
            "avg_gf": gf / total,
            "avg_ga": ga / total,
            "apps": apps,
            "best_finish": best_finish.get(t, 0),
            "recent_avg_gf": recent_gf / recent_n if recent_n else 0,
            "recent_avg_ga": recent_ga / recent_n if recent_n else 0,
        }

    return stats, overall_avg_gf


def get_2022_perf(matches):
    round_rank = {
        "Group stage": 0,
        "Round of 16": 1,
        "Quarter-finals": 2,
        "Semi-finals": 3,
        "Third-place match": 3,
        "Final": 4,
    }
    perf = {}
    m22 = matches[matches["Year"] == 2022]
    all_teams = set(m22["home_team"].dropna().unique()) | set(m22["away_team"].dropna().unique())
    for team in all_teams:
        t = str(team).strip()
        tm = m22[(m22["home_team"] == t) | (m22["away_team"] == t)]
        if len(tm) == 0:
            perf[t] = {"round": -1, "pts": 0}
            continue

        wr = 0
        pts = 0
        for _, r in tm.iterrows():
            rnd = str(r["Round"]).strip()
            wr = max(wr, round_rank.get(rnd, 0))
            if str(r["home_team"]).strip() == t:
                if r["home_score"] > r["away_score"]:
                    pts += 3
                elif r["home_score"] == r["away_score"]:
                    pts += 1
            else:
                if r["away_score"] > r["home_score"]:
                    pts += 3
                elif r["away_score"] == r["home_score"]:
                    pts += 1

        perf[t] = {"round": wr, "pts": pts, "pts_per_game": pts / len(tm)}
    return perf


def build_training_data(matches, ranking_2022, stats, perf2022):
    rank_map = dict(zip(ranking_2022["team"].str.strip(), ranking_2022["rank"]))
    pts_map = dict(zip(ranking_2022["team"].str.strip(), ranking_2022["points"]))
    round_rank = {
        "Group stage": 0,
        "Round of 16": 1,
        "Quarter-finals": 2,
        "Semi-finals": 3,
        "Third-place match": 3,
        "Final": 4,
    }
    rows = []
    for _, row in matches.iterrows():
        t1 = str(row["home_team"]).strip()
        t2 = str(row["away_team"]).strip()
        hs = row["home_score"]
        aws = row["away_score"]
        if pd.isna(hs) or pd.isna(aws):
            continue

        r1 = rank_map.get(t1)
        r2 = rank_map.get(t2)
        p1 = pts_map.get(t1)
        p2 = pts_map.get(t2)
        if r1 is None or r2 is None:
            continue

        s1 = stats.get(t1, {})
        s2 = stats.get(t2, {})
        pf1 = perf2022.get(t1, {})
        pf2 = perf2022.get(t2, {})
        rv = round_rank.get(str(row["Round"]).strip(), 0)

        rows.append(
            {
                "rank1": r1,
                "rank2": r2,
                "pts1": p1,
                "pts2": p2,
                "rank_diff": r2 - r1,
                "pts_diff": p1 - p2,
                "wr1": s1.get("win_rate", 0),
                "wr2": s2.get("win_rate", 0),
                "avg_gf1": s1.get("avg_gf", 0),
                "avg_gf2": s2.get("avg_gf", 0),
                "avg_ga1": s1.get("avg_ga", 0),
                "avg_ga2": s2.get("avg_ga", 0),
                "apps1": s1.get("apps", 0),
                "apps2": s2.get("apps", 0),
                "best1": s1.get("best_finish", 0),
                "best2": s2.get("best_finish", 0),
                "perf22_1": pf1.get("round", -1),
                "perf22_2": pf2.get("round", -1),
                "pts22_1": pf1.get("pts_per_game", 0),
                "pts22_2": pf2.get("pts_per_game", 0),
                "recent_gf1": s1.get("recent_avg_gf", 0),
                "recent_gf2": s2.get("recent_avg_gf", 0),
                "recent_ga1": s1.get("recent_avg_ga", 0),
                "recent_ga2": s2.get("recent_avg_ga", 0),
                "stage": rv,
                "year": row["Year"],
                "t1_goals": hs,
                "t2_goals": aws,
            }
        )

    return pd.DataFrame(rows)


FEATURES = [
    "rank_diff",
    "pts_diff",
    "rank1",
    "rank2",
    "pts1",
    "pts2",
    "wr1",
    "wr2",
    "avg_gf1",
    "avg_gf2",
    "avg_ga1",
    "avg_ga2",
    "apps1",
    "apps2",
    "best1",
    "best2",
    "perf22_1",
    "perf22_2",
    "pts22_1",
    "pts22_2",
    "recent_gf1",
    "recent_gf2",
    "recent_ga1",
    "recent_ga2",
    "stage",
]


def build_model():
    return xgb.XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.035,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        tree_method="hist",
        verbosity=0,
    )


def train_models(train_df):
    X = train_df[FEATURES].fillna(0)
    y_outcome = np.where(
        train_df["t1_goals"] > train_df["t2_goals"],
        0,
        np.where(train_df["t1_goals"] == train_df["t2_goals"], 1, 2),
    )
    clf = build_model()
    clf.fit(X, y_outcome)
    return clf


def cross_validate(train_df):
    train_df = train_df.sort_values("year").reset_index(drop=True)
    years = sorted(train_df["year"].unique())
    accs = []
    results = []

    for test_year in years:
        if test_year < 1998:
            continue
        train_mask = train_df["year"] < test_year
        test_mask = train_df["year"] == test_year
        if train_mask.sum() < 60 or test_mask.sum() < 5:
            continue

        X_tr = train_df[train_mask][FEATURES].fillna(0)
        y_tr = np.where(
            train_df.loc[train_mask, "t1_goals"] > train_df.loc[train_mask, "t2_goals"],
            0,
            np.where(train_df.loc[train_mask, "t1_goals"] == train_df.loc[train_mask, "t2_goals"], 1, 2),
        )
        X_te = train_df[test_mask][FEATURES].fillna(0)
        y_te = np.where(
            train_df.loc[test_mask, "t1_goals"] > train_df.loc[test_mask, "t2_goals"],
            0,
            np.where(train_df.loc[test_mask, "t1_goals"] == train_df.loc[test_mask, "t2_goals"], 1, 2),
        )
        if len(np.unique(y_tr)) < 3:
            continue

        clf = build_model()
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        accs.append(acc)
        results.append({"year": int(test_year), "accuracy": acc, "samples": int(test_mask.sum())})

    if results:
        accuracy_df = pd.DataFrame(results)
        plot_path = OUTPUT_DIR / "accuracy_by_year.png"
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(accuracy_df["year"], accuracy_df["accuracy"] * 100, marker="o", linewidth=2, color="#2563eb")
        ax.set_title("Rolling FIFA World Cup Outcome Accuracy by Year")
        ax.set_xlabel("Tournament Year")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return np.mean(accs) * 100 if accs else 0, accuracy_df, plot_path

    return 0, pd.DataFrame(columns=["year", "accuracy", "samples"]), OUTPUT_DIR / "accuracy_by_year.png"


def compute_poisson_scores(t1, t2, stats, ranking, overall_avg_gf):
    rank_map = dict(zip(ranking["team"].str.strip(), ranking["rank"]))
    r1 = rank_map.get(t1, 100)
    r2 = rank_map.get(t2, 100)
    s1 = stats.get(t1, {})
    s2 = stats.get(t2, {})
    if not s1 or not s2:
        return 0, 0

    base_goals = max(overall_avg_gf, 1.2)
    att1 = s1.get("avg_gf", base_goals) / base_goals if base_goals else 1
    att2 = s2.get("avg_gf", base_goals) / base_goals if base_goals else 1
    def1 = s2.get("avg_ga", base_goals) / base_goals if base_goals else 1
    def2 = s1.get("avg_ga", base_goals) / base_goals if base_goals else 1
    rank_ratio = (r2 / r1) if r1 > 0 else 1
    rank_factor = np.clip(rank_ratio, 0.5, 2.0)
    exp1 = base_goals * att1 * def1 * rank_factor
    exp2 = base_goals * att2 * def2 / rank_factor
    return np.clip(exp1, 0, 8), np.clip(exp2, 0, 8)


def predict_scores_consistent(t1, t2, winner_label, confidence, stats, ranking, overall_avg_gf):
    e1, e2 = compute_poisson_scores(t1, t2, stats, ranking, overall_avg_gf)
    if confidence > 0.5:
        if winner_label == 0:
            s1, s2 = max(1, round(e1)), max(0, round(e2))
            if s1 <= s2:
                s1 = s2 + 1
        elif winner_label == 1:
            avg = round((e1 + e2) / 2)
            s1, s2 = avg, avg
        else:
            s1, s2 = max(0, round(e1)), max(1, round(e2))
            if s2 <= s1:
                s2 = s1 + 1
    else:
        s1, s2 = round(e1), round(e2)
    return max(0, s1), max(0, s2)


def build_prediction_features(df_pred, ranking, stats, perf2022):
    rank_map = dict(zip(ranking["team"].str.strip(), ranking["rank"]))
    pts_map = dict(zip(ranking["team"].str.strip(), ranking["points"]))
    round_rank = {
        "Group stage": 0,
        "Round of 16": 1,
        "Quarter-finals": 2,
        "Semi-finals": 3,
        "Third-place match": 3,
        "Final": 4,
    }

    rows = []
    for _, row in df_pred.iterrows():
        t1 = fix_name(str(row["Team1"]).strip())
        t2 = fix_name(str(row["Team2"]).strip())
        r1 = rank_map.get(t1, 100)
        r2 = rank_map.get(t2, 100)
        p1 = pts_map.get(t1, 1500)
        p2 = pts_map.get(t2, 1500)
        s1 = stats.get(t1, {})
        s2 = stats.get(t2, {})
        pf1 = perf2022.get(t1, {})
        pf2 = perf2022.get(t2, {})
        stage_value = round_rank.get(str(row.get("Stage", "")).strip(), 0)

        rows.append(
            {
                "match_id": row.get("MatchID", ""),
                "team1": t1,
                "team2": t2,
                "rank1": r1,
                "rank2": r2,
                "pts1": p1,
                "pts2": p2,
                "rank_diff": r2 - r1,
                "pts_diff": p1 - p2,
                "wr1": s1.get("win_rate", 0),
                "wr2": s2.get("win_rate", 0),
                "avg_gf1": s1.get("avg_gf", 0),
                "avg_gf2": s2.get("avg_gf", 0),
                "avg_ga1": s1.get("avg_ga", 0),
                "avg_ga2": s2.get("avg_ga", 0),
                "apps1": s1.get("apps", 0),
                "apps2": s2.get("apps", 0),
                "best1": s1.get("best_finish", 0),
                "best2": s2.get("best_finish", 0),
                "perf22_1": pf1.get("round", -1),
                "perf22_2": pf2.get("round", -1),
                "pts22_1": pf1.get("pts_per_game", 0),
                "pts22_2": pf2.get("pts_per_game", 0),
                "recent_gf1": s1.get("recent_avg_gf", 0),
                "recent_gf2": s2.get("recent_avg_gf", 0),
                "recent_ga1": s1.get("recent_avg_ga", 0),
                "recent_ga2": s2.get("recent_avg_ga", 0),
                "stage": stage_value,
            }
        )
    return pd.DataFrame(rows)


def save_predictions(rows, output_path):
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Train and run the FIFA World Cup predictor")
    parser.add_argument("--prediction-file", default=None, help="Optional prediction CSV file to use")
    args = parser.parse_args()

    print("=" * 70)
    print("  FIFA 2026 World Cup Match Predictor")
    print("=" * 70)
    print("\nLoading data...")
    ranking, ranking_2022, matches, wc = load_data()
    print("  Matches (1930-2022):", len(matches))

    print("Computing team statistics...")
    stats, overall_avg_gf = compute_team_stats(matches)
    perf2022 = get_2022_perf(matches)
    print(f"  Teams in data: {len(stats)}")
    print(f"  Overall avg goals per match: {overall_avg_gf:.2f}")

    print("Building training features...")
    train_df = build_training_data(matches, ranking_2022, stats, perf2022)
    print(f"  Training samples: {len(train_df)}")

    print("Running rolling accuracy evaluation...")
    cv_acc, accuracy_df, plot_path = cross_validate(train_df)
    print(f"  Historical CV Accuracy: {cv_acc:.1f}%")
    print(f"  Accuracy chart saved to: {plot_path}")
    accuracy_df.to_csv(OUTPUT_DIR / "accuracy_metrics.csv", index=False)

    print("Training final model...")
    clf = train_models(train_df)

    print("Loading prediction file...")
    if args.prediction_file:
        prediction_path = Path(args.prediction_file)
        if not prediction_path.is_absolute():
            prediction_path = PROJECT_ROOT / args.prediction_file
    else:
        prediction_path = sorted(PREDICTION_DIR.glob("*fifa_prediction.csv"))[-1]
    df_pred = pd.read_csv(prediction_path, encoding="utf-8")
    print(f"  Prediction file: {prediction_path.name}")
    print(f"  Matches to predict: {len(df_pred)}")

    print("Building prediction features...")
    pred_features = build_prediction_features(df_pred, ranking, stats, perf2022)
    X_pred = pred_features[FEATURES].fillna(0)
    y_proba = clf.predict_proba(X_pred)
    classes = clf.classes_

    print("\n" + "=" * 70)
    print(f"  FIFA 2026 - Match Predictions for {prediction_path.stem}")
    print("=" * 70)
    print(f"  Model: XGBoost | Historical CV Accuracy: {cv_acc:.1f}%")
    print("-" * 70)

    prediction_rows = []
    for i in range(len(df_pred)):
        t1 = fix_name(str(df_pred.iloc[i]["Team1"]).strip())
        t2 = fix_name(str(df_pred.iloc[i]["Team2"]).strip())
        probs = y_proba[i]
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        winner_label = int(classes[best_idx])
        confidence = best_prob

        s1, s2 = predict_scores_consistent(t1, t2, winner_label, confidence, stats, ranking, overall_avg_gf)

        if winner_label == 0:
            winner_str = t1
            conf_label = "HIGH" if confidence > 0.6 else ("MED" if confidence > 0.4 else "LOW")
        elif winner_label == 1:
            winner_str = "Draw"
            conf_label = "HIGH" if confidence > 0.4 else ("MED" if confidence > 0.3 else "LOW")
        else:
            winner_str = t2
            conf_label = "HIGH" if confidence > 0.6 else ("MED" if confidence > 0.4 else "LOW")

        print(f"\n  Match: {t1} vs {t2}")
        print(f"  --------------------------------------------------")
        print(f"    Winner:      {winner_str}")
        print(f"    Confidence:  {confidence * 100:.1f}% ({conf_label})")
        print(f"    Score:       {s1} - {s2}")
        probs_str = ", ".join(
            [f"{['T1 Win', 'Draw', 'T2 Win'][int(c)]}: {p * 100:.0f}%" for c, p in zip(classes, probs)]
        )
        print(f"    Breakdown:  {probs_str}")

        prediction_rows.append(
            {
                "match_id": df_pred.iloc[i].get("MatchID", ""),
                "team1": t1,
                "team2": t2,
                "predicted_winner": winner_str,
                "prob_team1": float(probs[0]) if len(probs) > 0 else 0.0,
                "prob_draw": float(probs[1]) if len(probs) > 1 else 0.0,
                "prob_team2": float(probs[2]) if len(probs) > 2 else 0.0,
                "confidence": confidence,
                "predicted_score": f"{s1}-{s2}",
            }
        )

    output_csv = PREDICTION_DIR / f"{prediction_path.stem}_predictions.csv"
    save_predictions(prediction_rows, output_csv)
    print(f"\nSaved predictions to: {output_csv}")
    print("\n" + "-" * 70)
    print("  ACCURACY NOTE:")
    print("    The model uses rolling historical validation so you can see how it performs over time.")
    print("-" * 70)


if __name__ == "__main__":
    main()