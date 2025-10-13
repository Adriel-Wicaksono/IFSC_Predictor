import pandas as pd

qualis = pd.read_csv("IFSC_WC_Mens_Qualifications")
semis = pd.read_csv("IFSC_WC_Mens_Semis")
finals = pd.read_csv("IFSC_WC_Mens_Finals")

# Works on Qualification table
qualis.drop('Unnamed: 0', axis=1, inplace=True)
semis.drop('Unnamed: 0', axis=1, inplace=True)
finals.drop('Unnamed: 0', axis=1, inplace=True)

# Deals with NaNs for all tables
qualis['Name'] = qualis['Name'].fillna('Unknown')
qualis.isna().sum()

mode = qualis['Rank'].mode()[0]
qualis['Rank'] = qualis['Rank'].fillna(mode)

semis['Name'] = semis['Name'].fillna('Unknown')

finals['Name'] = finals['Name'].fillna('Unknown')

qualis

# Cleans the qualis table
qualis['Result'].unique()

qualis['Result'] = qualis['Result'].str.replace('TOP', '100')

# Extract all numbers
qualis['results_clean'] = qualis['Result'].str.findall(r'\d+\.?\d*[+-]?')

# Keep only the scores
qualis['results_clean'] = qualis['results_clean'].apply(lambda x: [x[1], x[4]] if len(x) > 4 else x)

def convert_score(s):
    if not s:
        return 0.0
    if s.endswith('+'):
        return float(s[:-1]) + 0.5  # treat '+' as +0.5
    elif s.endswith('-'):
        return float(s[:-1]) - 0.5  # treat '-' as -0.5
    else:
        return float(s)


qualis['results_clean'] = qualis['results_clean'].apply(lambda x: list(x))
qualis['results_clean'] = qualis['results_clean'].apply(lambda x: [convert_score(i) for i in x])
qualis['Q_Results'] = qualis['results_clean'].apply(lambda x: (sum(x) / len(x)) if len(x) > 0 else 0)

qualis.drop(['Round', 'Result', 'results_clean'], axis=1, inplace=True)
qualis.rename(columns={'Rank': 'Q_Rank'}, inplace=True)
qualis

# Cleans Semis table
semis['Result'] = semis['Result'].replace({'Top': '100', 'TOP': '100'})
semis['S_Results'] = semis['Result'].apply(lambda x: convert_score(x))

semis.drop(['Round', 'Result'], axis=1, inplace=True)
semis.rename(columns={'Rank': 'S_Rank'}, inplace=True)
semis

# Cleans Finals table
finals['Result'] = finals['Result'].replace({'Top': '100', 'TOP': '100'})
finals['F_Results'] = finals['Result'].apply(lambda x: convert_score(x))

finals.drop(['Round', 'Result'], axis=1, inplace=True)
finals.rename(columns={'Rank': 'F_Rank'}, inplace=True)
finals

qualis.duplicated(subset=['Name', 'Year', 'Competition']).sum()
semis.duplicated(subset=['Name', 'Year', 'Competition']).sum()
finals.duplicated(subset=['Name', 'Year', 'Competition']).sum()

qualis_agg = qualis.groupby(['Name', 'Year', 'Competition']).agg({'Q_Results': 'max'}).reset_index()
semis_agg  = semis.groupby(['Name', 'Year', 'Competition']).agg({'S_Results': 'max'}).reset_index()
finals_agg = finals.groupby(['Name', 'Year', 'Competition']).agg({'F_Results': 'max'}).reset_index()

# 2️⃣ Merge the tables together
# Start with qualis + semis
combined = pd.merge(qualis_agg, semis_agg, on=['Name', 'Year', 'Competition'], how='inner')

# Merge in finals
combined = pd.merge(combined, finals_agg, on=['Name', 'Year', 'Competition'], how='inner')

# Fixes the Competition Name
combined['Competition'] = combined['Competition'].str.replace(
    r"IFSC Climbing Worldcup.*-\s*([^(]+)",  # capture everything up to '('
    r"IFSC World Cup \1",
    regex=True
)
combined['Competition'] = combined['Competition'].str.split('(').str[0].str.strip()
combined

combined['Winner'] = combined.groupby('Competition')['F_Results'].transform(lambda x: x == x.max())
combined['Year'] = combined['Year'].astype(int)
combined

# Predict the next winner
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score

X = combined[['Q_Results', 'S_Results']]  # input features
y = combined['Winner']  # True/False target
names = combined['Name']  # climber names

# Train/test split
train_mask = combined['Year'] < 2024
test_mask = combined['Year'] >= 2024

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]
names_test = names[test_mask]
comp_test = combined.loc[test_mask, 'Competition']

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)

# Predict probabilities of winning
probs = rf.predict_proba(X_test)[:, 1]

# Create DataFrame with all info
test_df = X_test.copy()
test_df['Name'] = names_test
test_df['Competition'] = comp_test
test_df['prob'] = probs
test_df['actual'] = y_test

# Pick the climber with the highest probability per competition
pred_winner_idx = test_df.groupby('Competition')['prob'].idxmax()
predicted_winners = test_df.loc[pred_winner_idx, ['Competition', 'Name', 'prob', 'actual']]
predicted_winners.sort_values('Competition')

y_true = predicted_winners['actual']

# Predicted labels: we predicted them as winner
y_pred = [True] * len(predicted_winners)  # all predicted winners are True

# Accuracy: fraction of competitions where the predicted winner actually won
accuracy = accuracy_score(y_true, y_pred)

# Precision: of all predicted winners, how many actually won
precision = precision_score(y_true, y_pred)

accuracy
precision