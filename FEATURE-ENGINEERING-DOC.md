# FEATURE-ENGINEERING-DOC

### 1. Feature Creation

We created **10 new features** from the cleaned data (`final.csv`). These are

| Feature | How it is made | Why we made it |
| --- | --- | --- |
| `FamilySize` | `SibSp + Parch + 1` | Did small families Survive more? |
| `IsAlone` | 1 if `FamilySize == 1`, else 0 | Does Passengers travelling alone survived less? |
| `Title` | Text between "," and "." in `Name` (Mlle/Ms → Miss, Mme → Mrs, others → Rare) |  Tells if the person is a man, woman or boy. Who among them survived more? |
| `Fare_log` | `log(1 + Fare)` | Reduces the right skew of `Fare` (skew 1.08 → −0.24). `1 +` avoids `log(0)` for free tickets. |
| `FarePerPerson` | `Fare / FamilySize` | One ticket was often bought for a whole family, so this shows the real price per person. |
| `AgeGroup` | child (<12), teen (12–17), adult (18–59), senior (60+) | Did Children were saved first? |
| `IsChild` | 1 if `Age < 16`, else 0 | Simple yes/no for the "women and children first" rule. |
| `Sex_Pclass` | e.g. `female_1`, `male_3` | how many females survived in first class? |
| `Age_x_Pclass` | `Age * Pclass` | has information of class and age |
| `NameLength` | Number of characters in `Name` | Longer names usually include extra titles or a spouse's name, a sign of wealth |
| `isMother` | female, `Age`>18 and `Parch`>0 | how many mothers were save? |
- **Date/time and text features (TF-IDF, embeddings):** not applicable. The data has no date column, and `Name` is already used through `Title` and `NameLength`.

<aside>
💡

**Note:** `Has_Cabin` was created on Day 1 during cleaning and is also used as a feature.

</aside>

### 2. Splitting

We split the data into a **train set** (to teach the model) and a **test set** (to check how well it learned on data it has never seen).

| Item | Value |
| --- | --- |
| Total rows | 891 |
| Train set | 712 rows (80%) |
| Test set | 179 rows (20%) |
| Survival rate in train | 38.3% |
| Survival rate in test | 38.5% |

### 3. Encoding and scaling

### Step 1: Sort every column into a type

Looked at each column and asked one question: **what kind of values does it hold?**

| Type | Columns | What we did |
| --- | --- | --- |
| ID or raw text | `PassengerId`, `Name`, `Ticket` | Removed: no pattern a model can learn |
| Text categories | `Sex`, `Embarked`, `Title`, `AgeGroup`, `Sex_Pclass` | Encoded with One-Hot |
| Real numbers | `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `Fare_log`, `FarePerPerson`, `FamilySize`, `Age_x_Pclass`, `NameLength` | Scaled with StandardScaler |
| Yes/no flags (0/1) | `Has_Cabin`, `IsAlone`, `IsChild`, `IsMother` | Left as they are |

### Step 2: Encoding: why these columns and why One-Hot

**Why these columns:** models only understand numbers. These 5 columns hold text (like "male" or "S"), so they must be turned into numbers.

**Why One-Hot:**

1. **No order in the categories.** Ports C, Q and S have no ranking. One-Hot gives each category its own 0/1 column, so the model does not think one is "bigger".
2. **Few categories.** Each column has only 2 to 6 values, so One-Hot adds just 15 columns. That is easy for the model to handle.
3. **The other methods did not fit:**
    - *Label encoding* (C = 0, Q = 1, S = 2) creates a fake order.
    - *Ordinal encoding* is only for columns with a real order; `Pclass` already is one and is kept as 1, 2, 3.
    - *Target encoding* is for columns with many values (like 100 cities), and it uses the target, which can leak into training.

### Step 3: Scaling: why these columns and why StandardScaler

**Why these columns:** these 10 columns hold real amounts (age, money, counts) with very different ranges, from 0–6 (`Parch`) to 0–222 (`Age_x_Pclass`). Models like Logistic Regression would give more weight to the bigger numbers, so they need to be on the same range.

**Why not the 0/1 columns:** flags and one-hot columns are already on a small, fixed range. Scaling them would turn 0/1 into numbers like −0.7 and 1.4, which are harder to read and do not help the model.

**Why StandardScaler:**

1. **Handles large values better.** `Fare`, `Age_x_Pclass` and `NameLength` have some large values. MinMaxScaler would push all other values close to 0; StandardScaler is affected less.
2. **Centred data helps learning.** Logistic Regression and Neural Networks (Day 3) learn better when data has mean 0.
3. **MinMaxScaler is better for fixed ranges**, like image pixels (0–255), which we do not have.

### 4. Feature Selection

Feature selection was done on the **train set only**, in three steps. This section covers the first two.

### Step 1: Correlation threshold

**What it does:** finds pairs of features that move together almost perfectly and removes one of them, because both carry the same information.

**Threshold used:** 0.9 (absolute correlation).

**Top correlated pairs:**

| Feature pair | Correlation | Action |
| --- | --- | --- |
| `Fare` & `Fare_log` | 0.91 | Above threshold → `Fare_log` dropped |
| `IsChild` & `AgeGroup_child` | 0.90 | Just below threshold → kept |
| `SibSp` & `FamilySize` | 0.87 | Kept |
| `Sex_male` & `Title_Mr` | 0.87 | Kept |
| `Parch` & `FamilySize` | 0.79 | Kept |

**Insights:**

- Only **one pair** was above 0.9: `Fare` and `Fare_log`. This is expected, because `Fare_log` is made directly from `Fare`.
- Several engineered features are strongly linked to the columns they were built from (`FamilySize` with `SibSp`/`Parch`, `IsChild` with `AgeGroup_child`, `Title_Mr` with `Sex_male`). They stayed because they are below 0.9, and RFE (step 3) decides which of them are really needed.
- **Result:** 29 → 28 features.

### Step 2: Mutual information

**What it does:** gives each feature a score for how much it tells about survival. 0 = tells nothing on its own; higher = more useful. Unlike correlation, it also catches non-straight-line patterns (for example, children and seniors behaving differently).

**Top 5 features:**

| Rank | Feature | MI score |
| --- | --- | --- |
| 1 | `Title_Mr` | 0.182 |
| 2 | `Fare` | 0.156 |
| 3 | `Sex_male` | 0.134 |
| 4 | `FarePerPerson` | 0.134 |
| 5 | `Age_x_Pclass` | 0.102 |

**Features with score 0:** `IsMother`, `Title_Rare`, `Embarked_Q`, `AgeGroup_child`, `Sex_Pclass_female_3`.

**Insights:**

- **Gender is the strongest signal.** `Title_Mr` and `Sex_male` are both in the top 3: men survived much less than women and children.
- **Money comes next.** `Fare` and `FarePerPerson` are in the top 4: passengers who paid more had a better chance.
- **Engineered features helped.** `Title_Mr`, `FarePerPerson` and `Age_x_Pclass` were created on Day 2 and are in the top 5.
- **Zero-score features add nothing new on their own.** For example, `IsMother` is already covered by `Sex`, `Title` and `Age`, and very few passengers were in `Title_Rare` or `Embarked_Q`.
- **No features were removed in this step.** Mutual information only ranks features; the final removal is done by RFE in step 3.

### Step 3: RFE

- RFE (Recursive Feature Elimination) trains a model on all features, removes the weakest one, and repeats until one feature is left.
- We used RFECV with Logistic Regression and 5-fold stratified cross-validation, so the best number of features is chosen automatically by accuracy.
- RFE gave the best CV accuracy, 0.8314, compared with about 0.82 for the other sets, so its selected features were saved to JSON for training.
- Selected Features:
    - 'Pclass', 'Age',
    - 'Fare',
    - 'Has_Cabin',
    - 'FamilySize',
    - 'Sex_male',
    - 'Embarked_S',
    - 'Title_Mr',
    - 'Title_Rare',
    - 'Sex_Pclass_female_2',
    - 'Sex_Pclass_female_3',
    - 'Sex_Pclass_male_1',
    - 'Sex_Pclass_male_2’