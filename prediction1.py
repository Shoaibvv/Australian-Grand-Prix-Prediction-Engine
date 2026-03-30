import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor


# ── Step 1: Enter the qualifying results ──────────────────────────────────────

drivers = [
    "RUS", "ANT", "HAD", "LEC", "PIA", "NOR", "HAM",
    "LAW", "LIN", "BOR", "HUL", "BEA", "OCO", "GAS",
    "ALB", "COL", "ALO", "PER", "BOT", "VER", "SAI", "STR"
]

qualifying_times = [
    78.518, 78.811, 79.303, 79.327, 79.380, 79.475, 79.478,
    79.994, 81.247, 80.221, 80.303, 80.311, 80.491, 80.501,
    80.941, 81.270, 81.969, 82.605, 83.244, 82.500, 83.000, 85.000
]

grid_positions = list(range(1, 23))  # 1st to 22nd

# Put it all in a table (DataFrame)
df = pd.DataFrame({
    "Driver": drivers,
    "QualifyingTime": qualifying_times,
    "GridPosition": grid_positions
})


# ── Step 2: Add team names for each driver ────────────────────────────────────

driver_team = {
    "RUS": "Mercedes",      "ANT": "Mercedes",
    "VER": "Red Bull",      "HAD": "Red Bull",
    "LEC": "Ferrari",       "HAM": "Ferrari",
    "NOR": "McLaren",       "PIA": "McLaren",
    "ALB": "Williams",      "SAI": "Williams",
    "ALO": "Aston Martin",  "STR": "Aston Martin",
    "BEA": "Haas",          "OCO": "Haas",
    "LAW": "Racing Bulls",  "LIN": "Racing Bulls",
    "HUL": "Audi",          "BOR": "Audi",
    "GAS": "Alpine",        "COL": "Alpine",
    "PER": "Cadillac",      "BOT": "Cadillac",
}

df["Team"] = df["Driver"].map(driver_team)


# ── Step 3: Add team strength scores ─────────────────────────────────────────
# Based on 2025 constructor standings points
# Higher score = stronger team

team_points = {
    "McLaren": 800,  "Mercedes": 459,  "Red Bull": 426,  "Ferrari": 382,
    "Williams": 137, "Racing Bulls": 92, "Aston Martin": 80, "Haas": 73,
    "Audi": 68,      "Alpine": 22,     "Cadillac": 5,
}

# Turn points into a score between 0 and 1
best_team_points = max(team_points.values())

team_score = {}
for team, points in team_points.items():
    team_score[team] = points / best_team_points

df["TeamScore"] = df["Team"].map(team_score)


# ── Step 4: Create the target column (what we want to predict) ────────────────
# Race pace is roughly 5.5% slower than qualifying pace

df["RacePace"] = df["QualifyingTime"] * 1.055


# ── Step 5: Split data into features (X) and target (y) ──────────────────────

X = df[["QualifyingTime", "GridPosition", "TeamScore"]]
y = df["RacePace"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ── Step 6: Train the model ───────────────────────────────────────────────────

model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)
model.fit(X_train, y_train)


# ── Step 7: Make predictions ──────────────────────────────────────────────────

df["PredictedRaceTime"] = model.predict(X)


# ── Step 8: Sort by predicted race time (fastest first) ──────────────────────

results = df.sort_values("PredictedRaceTime").reset_index(drop=True)


# ── Step 9: Print the results ─────────────────────────────────────────────────

mae = mean_absolute_error(y_test, model.predict(X_test))

print("=" * 50)
print("  2026 AUSTRALIAN GP — PREDICTED RESULTS")
print("=" * 50)
print(f"{'Pos':<5} {'Driver':<8} {'Team':<16} {'Time (s)'}")
print("-" * 50)

position = 1
for _, row in results.iterrows():
    print(f"{position:<5} {row['Driver']:<8} {row['Team']:<16} {row['PredictedRaceTime']:.3f}")
    position += 1

print("=" * 50)
print(f"  Model error (MAE): {mae:.3f} seconds")
print("=" * 50)

print("\n  PODIUM:")
print(f"  1st: {results.iloc[0]['Driver']} ({results.iloc[0]['Team']})")
print(f"  2nd: {results.iloc[1]['Driver']} ({results.iloc[1]['Team']})")
print(f"  3rd: {results.iloc[2]['Driver']} ({results.iloc[2]['Team']})")
