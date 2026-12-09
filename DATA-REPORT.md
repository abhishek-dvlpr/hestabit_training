# EDA Report — Titanic Survival Dataset

### **1. Dataset Description**

- **Basic Info**

| **Item** | **Value** |
| --- | --- |
| Raw File | data/raw/titanic.csv |
| Processed file | data/processed/final.csv |
| Rows × Columns (raw) | 891 × 12 |
| Target | `Survived` (0 = died, 1 = survived) |
| Entries | 891 |
- **DataTypes**
    - float64 (2)
    - int64(5)
    - object (5)
- **Column Description**
    
    
    | **Column** | **Dtype** | **Description** |
    | --- | --- | --- |
    | **PassengerId** | int64 | Unique ID of each passenger (not a feature) |
    | **Survived** | int64 | Target: 0 = died, 1 = survived |
    | **Pclass** | int64 | Ticket class: 1 = upper, 2 = middle, 3 = lower |
    | **Name** | object | Passenger's full name, including title (Mr, Mrs, Miss) |
    | **Sex** | object | Gender: male / female |
    | **Age** | float64 | Age in years |
    | **SibSp** | int64 | Number of siblings / spouses aboard |
    | **Parch** | int64 | Number of parents / children aboard |
    | **Ticket** | object | Ticket number |
    | **Fare** | float64 | Ticket price paid |
    | **Cabin** | object | Cabin number |
    | **Embarked** | object | Port of boarding: C = Cherbourg, Q = Queenstown, S = Southampton |

### 2. Data Quality

- **Missing values (raw)**
    - Total missing values: 866
    - Rows with at least one missing value: 708
    
    | **Column** | **Missing** | **Missing %** | Fix |
    | --- | --- | --- | --- |
    | Cabin | 687 | 77.1 | Too Sparse data to fix, but can use to say if person had cabin or not. |
    | Age | 177 | 19.9 | Use Median for filling the values, as age is important and median provides a reasonable age. |
    | Embarked | 2 | 0.2 | Use Mode to fill the values, using most common embarked port |
- **Outliers**
    - **Columns checked:** `Age`, `Fare`, `SibSp`, `Parch`. These are the only columns that measure a real quantity, so only they can have outliers.
    - **Outliers**
    
    | **Column** | **Min** | **Max** | **IQR lower** | **IQR upper** | **IQR outliers** | **IQR %** | **Z-score outliers** |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | Age | 0.42 | 80.0000 | -6.69 | 64.81 | 11 | 1.5 | 2 |
    | Fare | 0.00 | 512.3292 | -26.72 | 65.63 | 116 | 13.0 | 20 |
    | SibSp | 0.00 | 8.0000 | -1.50 | 2.50 | 46 | 5.2 | 30 |
    | Parch | 0.00 | 6.0000 | 0.00 | 0.00 | 213 | 23.9 | 15 |
    - **Treatment**
        - `Fare` has the most outliers (116, 13%) because a few passengers paid very high fares (up to 512).
        - `Age` outliers are passengers aged 65–80; these are real values and are kept.
        - IQR flags 213 outliers in `Parch` only because most values are 0; these are not real outliers.
        - IQR is used instead of Z-score because the data is **skewed**.
        - Only `Fare` is capped.
- **Duplicates**
    - duplicates per column basis
    
    | **Column** | **Duplicate values** |
    | --- | --- |
    | PassengerId | 0 |
    | Survived | 889 |
    | Pclass | 888 |
    | Name | 0 |
    | Sex | 889 |
    | Age | 802 |
    | SibSp | 884 |
    | Parch | 884 |
    | Ticket | 210 |
    | Fare | 643 |
    | Cabin | 743 |
    | Embarked | 887 |
    - `Ticket` has 210 repeated values, but these are families and groups sharing one ticket, not errors.
    - **High duplicate counts in categorical columns** like Sex,Survived, Pclass, Age, Embarked, etc are expected, since they have only a few possible values
    - There are no duplicates in the dataset.
    
    | **Check** | Count |
    | --- | --- |
    | Full-row duplicates | 0 |
    | Duplicates ignoring PassengerId | 0 |
    | Duplicate PassengerId | 0 |

### 3. Key EDA findings

- **Target distribution**
    - classes are **moderately imbalanced**.
    
    ![Screenshot from 2026-12-04 09-48-56.png](EDA%20Report%20%E2%80%94%20Titanic%20Survival%20Dataset/Screenshot_from_2026-12-04_09-48-56.png)
    
- **Feature Distribution**
    - **Overall survival rate**: **38.4%**
    - **Sex matters most**: 74.2% of females survived vs 18.9% of males.
    - **Higher class means higher surviva**l: 63.0% in 1st class vs 24.2% in 3rd.
    - **Children under 16 survived more** (59.0%) than adults (38.7%).
    - **Small families (1–3 members) survived most** (57.9%); people alone (30.4%) and large families (16.1%) survived less.
    - **Passengers from Cherbourg survived more** (55.4%), likely because more of them were in 1st class.
    
    | **Feature** | **Group** | **Passengers** | **Survival rate %** |
    | --- | --- | --- | --- |
    | **Sex** | female | 314 | 74.2 |
    | **Sex** | male | 577 | 18.9 |
    | **Pclass** | 1 | 216 | 63.0 |
    | **Pclass** | 2 | 184 | 47.3 |
    | **Pclass** | 3 | 491 | 24.2 |
    | **Embarked** | C | 168 | 55.4 |
    | **Embarked** | Q | 77 | 39.0 |
    | **Embarked** | S | 644 | 33.7 |
    | **AgeGroup** | child (<16) | 83 | 59.0 |
    | **AgeGroup** | adult (16-60) | 605 | 38.7 |
    | **AgeGroup** | senior (60+) | 26 | 26.9 |
    | **FamilySize** | alone | 537 | 30.4 |
    | **FamilySize** | small (1-3) | 292 | 57.9 |
    | **FamilySize** | large (4+) | 62 | 16.1 |
    - **Age Group insight is Based on 714 passengers with known age.**

![Screenshot from 2026-12-04 09-51-31.png](EDA%20Report%20%E2%80%94%20Titanic%20Survival%20Dataset/Screenshot_from_2026-12-04_09-51-31.png)

- **Correlation Matrix**
    - - `Sex` has the strongest relation with survival (−0.54).
    - - `Pclass` and `Fare` are strongly related to each other (−0.55), so they carry similar information.
    
    ![Screenshot from 2026-12-04 09-58-03.png](EDA%20Report%20%E2%80%94%20Titanic%20Survival%20Dataset/Screenshot_from_2026-12-04_09-58-03.png)
    
    |  | **Correlation with Survived** |
    | --- | --- |
    | Sex_male | -0.54 |
    | Pclass | -0.34 |
    | Fare | 0.26 |
    | Age | -0.08 |
    | Parch | 0.08 |
    | SibSp | -0.04 |

### 4. After cleaning (`data/processed/final.csv`)

- **Shape:** 891 rows × 12 columns. No rows were dropped.
- **Missing values:** 0 in every column (raw data had 866).
- **Duplicates:** 0.
- **Cabin → Has_Cabin:** `Cabin` was replaced by a `Has_Cabin` flag (204 passengers = 1, 687 = 0).
- **Age:** 177 missing values filled with the median (28). The mean moved only slightly (29.70 → 29.36), but there is now a spike at 28 (202 passengers vs 25 before).
- **Embarked:** 2 missing values filled with `S` (S count 644 → 646).
- **Fare:** 116 outliers capped at 65.63 (max was 512.33) → Skew dropped.
- **Target:** unchanged (549 died, 342 survived), so cleaning did not change the class balance.