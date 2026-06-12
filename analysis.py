"""
Comprehensive Data Analysis Script
- Data exploration and anomaly detection across groups
- Visualization of anomalies
- Group similarity analysis (Group 3 as reference)
- Data quality and reasonableness assessment
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import euclidean, cityblock
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# ============================================================
# 1. LOAD DATA
# ============================================================
course = pd.read_csv('course.csv')
student = pd.read_csv('student.csv')
sc = pd.read_csv('sc.csv')

GROUP_NO = 3  # Our group

# ============================================================
# 2. BASIC STATISTICS PER TABLE PER GROUP
# ============================================================
print("=" * 80)
print("PART 1: BASIC OVERVIEW")
print("=" * 80)

for name, df in [('course', course), ('student', student), ('sc', sc)]:
    print(f"\n{'='*40}")
    print(f"Table: {name} - Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Dtypes:\n{df.dtypes}")

# Record counts per group per table
print("\n\n=== RECORD COUNTS PER GROUP ===")
all_groups = set()
for df in [course, student, sc]:
    all_groups.update(df['group_no'].dropna().unique())
all_groups = sorted([g for g in all_groups if not np.isnan(g)])

counts = pd.DataFrame(index=all_groups)
counts.index.name = 'group_no'
for name, df in [('course', course), ('student', student), ('sc', sc)]:
    c = df.groupby('group_no').size()
    counts[name] = c
counts = counts.fillna(0).astype(int)
print(counts.to_string())

# Detect groups with unusual counts (z-score > 2)

for col in counts.columns:
    vals = counts[col].astype(float).dropna()
    if len(vals) == 0:
        continue
    z = np.abs((vals - vals.mean()) / vals.std())
    for g, zval in z.items():
        if zval > 2:
            print(f"  [ANOMALY] Table {col}, Group {g}: {int(vals[g])} records (z={zval:.2f})")

# ============================================================
# 3. DATA QUALITY ISSUES PER GROUP
# ============================================================
print("\n" + "=" * 80)
print("PART 2: DATA QUALITY ANOMALIES PER GROUP")
print("=" * 80)

# --- 3a. Course table anomalies ---
print("\n--- Course Table Issues ---")

# Check share_flag values
print("\nshare_flag unique values:", course['share_flag'].dropna().unique())

# Missing values in class_hours and practice_hours per group
print("\nMissing class_hours per group:")
missing_ch = course.groupby('group_no')['class_hours'].apply(lambda x: x.isnull().sum())
missing_ch = missing_ch[missing_ch > 0]
if len(missing_ch) > 0:
    print(missing_ch.to_string())
else:
    print("  None")

print("\nMissing practice_hours per group:")
missing_ph = course.groupby('group_no')['practice_hours'].apply(lambda x: x.isnull().sum())
missing_ph = missing_ph[missing_ph > 0]
if len(missing_ph) > 0:
    print(missing_ph.to_string())
else:
    print("  None")

# Check credit anomalies
print("\nCredit distribution:")
print(course['credit'].describe())
credit_outliers = course[(course['credit'] < 0.5) | (course['credit'] > 6)]
if len(credit_outliers) > 0:
    print(f"  [ANOMALY] {len(credit_outliers)} records with unusual credit values:")
    print(credit_outliers[['course_id', 'credit', 'group_no']].to_string())

# Check class_hours anomalies
ch = course['class_hours'].dropna()
print(f"\nclass_hours: min={ch.min()}, max={ch.max()}, mean={ch.mean():.1f}")
ch_bad = course[(course['class_hours'] < 8) | (course['class_hours'] > 80)]
if len(ch_bad) > 0:
    print(f"  [ANOMALY] Class hours out of expected range (8-80):")
    print(ch_bad[['course_id', 'course_name', 'class_hours', 'group_no']].head(20).to_string())

# Check practice_hours anomalies
ph = course['practice_hours'].dropna()
print(f"\npractice_hours: min={ph.min()}, max={ph.max()}, mean={ph.mean():.1f}")

# Course ID format check - do all groups follow a consistent pattern?
course['course_id_len'] = course['course_id'].str.len()
print("\nCourse ID length distribution:")
print(course['course_id_len'].value_counts().sort_index())

# --- 3b. Student table anomalies ---
print("\n\n--- Student Table Issues ---")

# Gender encoding inconsistency
print("\nGender values:", student['gender'].unique())
gender_by_group = student.groupby('group_no')['gender'].apply(lambda x: x.unique())
print("\nGender encoding per group:")
for g, vals in gender_by_group.items():
    print(f"  Group {int(g)}: {vals}")

# Check which groups use Chinese vs English
gender_issues = {}
for g in student['group_no'].unique():
    gdata = student[student['group_no'] == g]
    genders = set(gdata['gender'].dropna().unique())
    if genders == {'男', '女'}:
        gender_issues[g] = 'Chinese only'
    elif genders == {'M', 'F'}:
        gender_issues[g] = 'English only'
    else:
        gender_issues[g] = f'Mixed: {genders}'
print("\nGender encoding by group summary:")
for g, issue in sorted(gender_issues.items()):
    if 'Mixed' in issue or 'Chinese' in issue:
        print(f"  Group {int(g)}: {issue}")

# Department naming consistency
print(f"\nTotal unique department names: {student['department'].nunique()}")
dept_by_group = student.groupby('group_no')['department'].apply(lambda x: sorted(x.unique()))
for g, depts in dept_by_group.items():
    print(f"  Group {int(g)}: {len(depts)} departments -> {depts}")

# Missing account/password
print("\nMissing account/password per group:")
missing_auth = student.groupby('group_no')[['account', 'password']].apply(lambda x: x.isnull().sum())
missing_auth = missing_auth[missing_auth.sum(axis=1) > 0]
if len(missing_auth) > 0:
    print(missing_auth.to_string())

# Duplicate student names or IDs within groups
for g in sorted(student['group_no'].unique()):
    gdata = student[student['group_no'] == g]
    dup_ids = gdata['student_id'].duplicated().sum()
    if dup_ids > 0:
        print(f"  [ANOMALY] Group {int(g)}: {dup_ids} duplicate student IDs")

# Student ID length/format check
student['id_len'] = student['student_id'].astype(str).str.len()
print("\nStudent ID length distribution:")
print(student['id_len'].value_counts().sort_index())

# Check department_no
print("\nDept_no values in student table:", sorted(student['dept_no'].dropna().unique()))

# --- 3c. SC table anomalies ---
print("\n\n--- SC Table Issues ---")

# Score is object - need to check non-numeric values
print("Score column dtype is object - checking non-numeric values...")
def is_numeric_score(s):
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False

sc['score_numeric'] = sc['score'].apply(lambda x: float(x) if is_numeric_score(x) else np.nan)
non_numeric = sc[sc['score'].notna() & ~sc['score'].apply(is_numeric_score)]
if len(non_numeric) > 0:
    print(f"  [ANOMALY] {len(non_numeric)} non-numeric score values found:")
    print(non_numeric[['course_id', 'student_id', 'score', 'group_no']].head(30).to_string())
    print("\n  Non-numeric score groups:", sorted(non_numeric['group_no'].unique()))

# Score distribution
valid_scores = sc['score_numeric'].dropna()
print(f"\nValid scores: min={valid_scores.min()}, max={valid_scores.max()}, mean={valid_scores.mean():.1f}, median={valid_scores.median():.1f}")
print(f"Missing scores: {sc['score'].isnull().sum()}")

# Scores outside 0-100
score_outliers = sc[(sc['score_numeric'] < 0) | (sc['score_numeric'] > 100)]
if len(score_outliers) > 0:
    print(f"\n  [ANOMALY] {len(score_outliers)} scores outside 0-100:")
    print(score_outliers[['course_id', 'student_id', 'score', 'group_no']].to_string())

# Missing scores per group
print("\nMissing scores per group:")
ms = sc.groupby('group_no')['score_numeric'].apply(lambda x: x.isnull().sum())
ms = ms[ms > 0]
if len(ms) > 0:
    print(ms.to_string())

# Score statistics per group
print("\nScore statistics per group:")
score_stats = sc.groupby('group_no')['score_numeric'].agg(['mean', 'std', 'min', 'max', 'count'])
print(score_stats.round(1).to_string())

# Check if course_id in SC exists in course table
course_ids = set(course['course_id'].dropna())
sc_course_ids = set(sc['course_id'].dropna())
orphan_courses = sc_course_ids - course_ids
if len(orphan_courses) > 0:
    print(f"\n  [ANOMALY] {len(orphan_courses)} course_ids in SC not found in course table")
    orphan_by_group = sc[sc['course_id'].isin(orphan_courses)].groupby('group_no').size()
    print("  Orphan course references per group:")
    print(orphan_by_group.to_string())

# Check if student_id in SC exists in student table
student_ids = set(student['student_id'].dropna())
sc_student_ids = set(sc['student_id'].dropna())
orphan_students = sc_student_ids - student_ids
if len(orphan_students) > 0:
    print(f"\n  [ANOMALY] {len(orphan_students)} student_ids in SC not found in student table")
    orphan_by_group = sc[sc['student_id'].isin(orphan_students)].groupby('group_no').size()
    print("  Orphan student references per group:")
    print(orphan_by_group.to_string())

# Check referential integrity: how many sc records have both course and student valid
sc['ref_ok'] = sc['course_id'].isin(course_ids) & sc['student_id'].isin(student_ids)
ref_by_group = sc.groupby('group_no')['ref_ok'].agg(['sum', 'count'])
ref_by_group['pct_ok'] = (ref_by_group['sum'] / ref_by_group['count'] * 100).round(1)
print("\nReferential integrity (course_id AND student_id both valid):")
print(ref_by_group.to_string())

# Duplicate SC records (same course_id + student_id)
dup_sc = sc.groupby(['group_no', 'course_id', 'student_id']).size().reset_index(name='count')
dup_sc = dup_sc[dup_sc['count'] > 1]
dup_by_group = dup_sc.groupby('group_no').size()
if len(dup_by_group) > 0:
    print("\nDuplicate (course_id, student_id) entries per group:")
    print(dup_by_group.to_string())

# ============================================================
# 4. GROUP FEATURE VECTOR (for similarity analysis)
# ============================================================
print("\n" + "=" * 80)
print("PART 3: GROUP FEATURE EXTRACTION")
print("=" * 80)

def extract_group_features(course_df, student_df, sc_df):
    """Extract numerical features for each group"""
    features = {}

    # Course features
    for g in course_df['group_no'].unique():
        if g not in features:
            features[g] = {}
        gcourse = course_df[course_df['group_no'] == g]
        features[g]['n_courses'] = len(gcourse)
        features[g]['avg_credit'] = gcourse['credit'].mean()
        features[g]['std_credit'] = gcourse['credit'].std()
        features[g]['avg_class_hours'] = gcourse['class_hours'].mean()
        features[g]['avg_practice_hours'] = gcourse['practice_hours'].mean()
        features[g]['share_flag_ratio'] = gcourse['share_flag'].apply(
            lambda x: 1 if str(x) in ['1', '1.0'] else 0).mean()
        features[g]['missing_course_hours'] = gcourse['class_hours'].isnull().sum() / len(gcourse)

    # Student features
    for g in student_df['group_no'].unique():
        if g not in features:
            features[g] = {}
        gstudent = student_df[student_df['group_no'] == g]
        features[g]['n_students'] = len(gstudent)
        features[g]['n_departments'] = gstudent['department'].nunique()
        features[g]['dept_diversity'] = gstudent['department'].nunique() / len(gstudent)
        features[g]['male_ratio'] = gstudent['gender'].apply(
            lambda x: 1 if str(x) in ['男', 'M'] else 0).mean()
        features[g]['missing_auth'] = gstudent['account'].isnull().sum() / len(gstudent)
        features[g]['avg_student_id_len'] = gstudent['student_id'].astype(str).str.len().mean()

    # SC features
    for g in sc_df['group_no'].unique():
        if g not in features:
            features[g] = {}
        gsc = sc_df[sc_df['group_no'] == g]
        valid = gsc['score_numeric'].dropna()
        features[g]['n_sc'] = len(gsc)
        features[g]['avg_score'] = valid.mean() if len(valid) > 0 else np.nan
        features[g]['std_score'] = valid.std() if len(valid) > 0 else np.nan
        features[g]['min_score'] = valid.min() if len(valid) > 0 else np.nan
        features[g]['max_score'] = valid.max() if len(valid) > 0 else np.nan
        features[g]['missing_score_ratio'] = gsc['score'].isnull().sum() / len(gsc)
        features[g]['sc_per_student'] = len(gsc) / features[g].get('n_students', 1) if features[g].get('n_students', 0) > 0 else 0
        features[g]['sc_per_course'] = len(gsc) / features[g].get('n_courses', 1) if features[g].get('n_courses', 0) > 0 else 0
        features[g]['ref_integrity'] = gsc['ref_ok'].mean() if 'ref_ok' in gsc.columns else 1.0

    # Ensure all groups have all feature keys (fill missing with defaults)
    all_keys = ['n_courses', 'avg_credit', 'std_credit', 'avg_class_hours', 'avg_practice_hours',
                'share_flag_ratio', 'missing_course_hours', 'n_students', 'n_departments',
                'dept_diversity', 'male_ratio', 'missing_auth', 'avg_student_id_len',
                'n_sc', 'avg_score', 'std_score', 'min_score', 'max_score',
                'missing_score_ratio', 'sc_per_student', 'sc_per_course', 'ref_integrity']
    defaults = {k: 0 for k in all_keys}
    for k in ['avg_score', 'std_score', 'min_score', 'max_score']:
        defaults[k] = np.nan
    for g in list(features.keys()):
        for k in all_keys:
            if k not in features[g]:
                features[g][k] = defaults[k]

    return pd.DataFrame(features).T

feat_df = extract_group_features(course, student, sc)
feat_df.index.name = 'group_no'
feat_df = feat_df.fillna(0)
print(feat_df.round(3).to_string())

# ============================================================
# 5. SIMILARITY ANALYSIS (VS GROUP 3)
# ============================================================
print("\n" + "=" * 80)
print("PART 4: SIMILARITY TO GROUP 3")
print("=" * 80)

# Normalize features
scaler = StandardScaler()
feat_cols = [c for c in feat_df.columns]
feat_scaled = pd.DataFrame(
    scaler.fit_transform(feat_df[feat_cols]),
    index=feat_df.index,
    columns=feat_cols
)

ref_group = feat_scaled.loc[GROUP_NO]
print(f"\nReference: Group {GROUP_NO}")
print(f"Features: {feat_df.loc[GROUP_NO].to_dict()}")

# Compute distances
distances = {}
for g in feat_scaled.index:
    if g == GROUP_NO:
        continue
    d_euc = euclidean(ref_group, feat_scaled.loc[g])
    d_man = cityblock(ref_group, feat_scaled.loc[g])
    distances[g] = {'euclidean': d_euc, 'manhattan': d_man}

dist_df = pd.DataFrame(distances).T
dist_df.index.name = 'group_no'
dist_df = dist_df.sort_values('euclidean')

print("\nGroups ranked by Euclidean distance to Group 3 (closest first):")
print(dist_df.round(4).to_string())

print("\nGroups ranked by Manhattan distance to Group 3 (closest first):")
print(dist_df.sort_values('manhattan').round(4).to_string())

# ============================================================
# 6. DATA QUALITY SCORE PER GROUP
# ============================================================
print("\n" + "=" * 80)
print("PART 5: DATA QUALITY SCORING")
print("=" * 80)

def compute_quality_scores(course_df, student_df, sc_df):
    """Score each group on data quality (0-100, higher = better).
    Penalties are proportional to group size where appropriate."""
    scores = {}
    # Include all groups, not just those with course data
    all_grps = set(course_df['group_no'].unique()) | set(student_df['group_no'].unique()) | set(sc_df['group_no'].unique())

    for g in sorted(all_grps):
        gc = course_df[course_df['group_no'] == g]
        gs = student_df[student_df['group_no'] == g] if g in student_df['group_no'].values else pd.DataFrame()
        gsc = sc_df[sc_df['group_no'] == g] if g in sc_df['group_no'].values else pd.DataFrame()

        score = 100
        penalties = []

        if len(gc) == 0 and len(gs) == 0 and len(gsc) == 0:
            continue

        # Course quality (only if group has course data)
        if len(gc) > 0:
            nc = len(gc)
            # 1. Missing class_hours
            miss_ch_pct = gc['class_hours'].isnull().sum() / nc
            if miss_ch_pct > 0:
                pen = min(int(miss_ch_pct * 60), 30)
                score -= pen
                penalties.append(f"Missing class_hours: {miss_ch_pct:.0%} ({-pen})")

            # 2. Unusual credit values
            bad_credit_pct = len(gc[(gc['credit'] < 0.5) | (gc['credit'] > 6)]) / nc
            if bad_credit_pct > 0:
                pen = min(int(bad_credit_pct * 50), 25)
                score -= pen
                penalties.append(f"Bad credit values: {bad_credit_pct:.0%} ({-pen})")

            # 3. Missing practice_hours
            miss_ph_pct = gc['practice_hours'].isnull().sum() / nc
            if miss_ph_pct > 0:
                pen = min(int(miss_ph_pct * 40), 20)
                score -= pen
                penalties.append(f"Missing practice_hours: {miss_ph_pct:.0%} ({-pen})")

            # 4. Unusual class_hours
            bad_ch_pct = len(gc[(gc['class_hours'].notna()) & ((gc['class_hours'] < 8) | (gc['class_hours'] > 80))]) / nc
            if bad_ch_pct > 0:
                pen = min(int(bad_ch_pct * 50), 25)
                score -= pen
                penalties.append(f"Unusual class_hours: {bad_ch_pct:.0%} ({-pen})")

        # Student quality
        if len(gs) > 0:
            ns = len(gs)
            # 5. Gender encoding consistency
            genders = set(gs['gender'].dropna().unique())
            if len(genders) > 2:
                score -= 10
                penalties.append(f"Inconsistent gender encoding ({-10})")

            # 6. Missing auth
            miss_auth_pct = gs['account'].isnull().sum() / ns
            if miss_auth_pct > 0:
                pen = min(int(miss_auth_pct * 50), 25)
                score -= pen
                penalties.append(f"Missing auth: {miss_auth_pct:.0%} ({-pen})")

            # 7. Excessive departments
            dept_count = gs['department'].nunique()
            if dept_count > 20:
                score -= 5
                penalties.append(f"Excessive departments: {dept_count} ({-5})")

            # 8. Duplicate student IDs
            dup_ids = gs['student_id'].duplicated().sum()
            if dup_ids > 0:
                pen = min(dup_ids * 5, 15)
                score -= pen
                penalties.append(f"Duplicate student IDs: {dup_ids} ({-pen})")

        # SC quality
        if len(gsc) > 0:
            nsc = len(gsc)
            # 9. Missing scores
            miss_score_pct = gsc['score'].isnull().sum() / nsc
            if miss_score_pct > 0:
                pen = min(int(miss_score_pct * 50), 30)
                score -= pen
                penalties.append(f"Missing scores: {miss_score_pct:.0%} ({-pen})")

            # 10. Non-numeric scores
            non_num_pct = len(gsc[gsc['score'].notna() & ~gsc['score'].apply(is_numeric_score)]) / nsc
            if non_num_pct > 0:
                pen = min(int(non_num_pct * 60), 35)
                score -= pen
                penalties.append(f"Non-numeric scores: {non_num_pct:.0%} ({-pen})")

            # 11. Scores outside 0-100
            valid = gsc['score_numeric'].dropna()
            if len(valid) > 0:
                bad_score_pct = len(valid[(valid < 0) | (valid > 100)]) / len(valid)
                if bad_score_pct > 0:
                    pen = min(int(bad_score_pct * 50), 25)
                    score -= pen
                    penalties.append(f"Out-of-range scores: {bad_score_pct:.0%} ({-pen})")

                # 12. Score distribution
                if valid.std() < 2:
                    score -= 10
                    penalties.append("Score std too small (-10)")
                elif valid.std() > 35:
                    score -= 5
                    penalties.append("Score std very high (-5)")

            # 13. Referential integrity
            if 'ref_ok' in gsc.columns:
                ref_pct = gsc['ref_ok'].mean()
                if ref_pct < 1.0:
                    pen = int((1 - ref_pct) * 80)
                    score -= pen
                    penalties.append(f"Poor ref integrity: {ref_pct:.1%} ({-pen})")

            # 14. Duplicate SC records
            dup = gsc.groupby(['course_id', 'student_id']).size()
            dup_count = (dup > 1).sum()
            if dup_count > 0:
                pen = min(dup_count * 3, 15)
                score -= pen
                penalties.append(f"Duplicate SC: {dup_count} ({-pen})")

        scores[g] = {
            'score': max(0, score),
            'penalties': penalties
        }

    return scores

quality = compute_quality_scores(course, student, sc)
print("\nData Quality Scores (higher = better):")
print("-" * 70)
print(f"{'Group':<8} {'Score':<8} {'Issues'}")
print("-" * 70)
for g in sorted(quality.keys()):
    q = quality[g]
    issues = '; '.join(q['penalties'][:3])
    if len(q['penalties']) > 3:
        issues += f' ... (+{len(q["penalties"])-3} more)'
    if not issues:
        issues = 'None'
    print(f"{int(g):<8} {q['score']:<8.1f} {issues}")

# ============================================================
# 7. VISUALIZATIONS
# ============================================================
print("\n" + "=" * 80)
print("PART 6: GENERATING VISUALIZATIONS")
print("=" * 80)

# --- Fig 1: Record counts per group ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, df) in zip(axes, [('course', course), ('student', student), ('sc', sc)]):
    cnts = df.groupby('group_no').size()
    colors = ['#ff6b6b' if i == GROUP_NO else '#4ecdc4' if i == 2 else '#45b7d1'
              for i in cnts.index]
    ax.bar(cnts.index.astype(str), cnts.values, color=colors, edgecolor='white')
    ax.set_title(f'{name} Records per Group', fontsize=13, fontweight='bold')
    ax.set_xlabel('Group No')
    ax.set_ylabel('Count')
    ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('fig1_record_counts.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig1_record_counts.png")

# --- Fig 2: Score distributions by group ---
fig, ax = plt.subplots(figsize=(16, 6))
score_data = []
group_labels = []
for g in sorted(sc['group_no'].unique()):
    gscores = sc[(sc['group_no'] == g)]['score_numeric'].dropna()
    if len(gscores) > 0:
        score_data.append(gscores.values)
        group_labels.append(f'G{int(g)}')

bp = ax.boxplot(score_data, labels=group_labels, patch_artist=True)
for i, (patch, label) in enumerate(zip(bp['boxes'], group_labels)):
    if f'G{GROUP_NO}' == label:
        patch.set_facecolor('#ff6b6b')
    else:
        patch.set_facecolor('#45b7d1')
ax.set_title('Score Distributions by Group', fontsize=14, fontweight='bold')
ax.set_xlabel('Group')
ax.set_ylabel('Score')
ax.axhline(y=60, color='gray', linestyle='--', alpha=0.5)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('fig2_score_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig2_score_distributions.png")

# --- Fig 3: Data quality scores ---
fig, ax = plt.subplots(figsize=(14, 5))
groups = sorted(quality.keys())
q_scores = [quality[g]['score'] for g in groups]
colors = ['#ff6b6b' if g == GROUP_NO else '#2ecc71' if quality[g]['score'] >= 95
          else '#f39c12' if quality[g]['score'] >= 70 else '#e74c3c' for g in groups]
bars = ax.bar([str(int(g)) for g in groups], q_scores, color=colors, edgecolor='white')
ax.set_title('Data Quality Score by Group', fontsize=14, fontweight='bold')
ax.set_xlabel('Group')
ax.set_ylabel('Quality Score (higher = better)')
ax.axhline(y=100, color='green', linestyle='--', alpha=0.4)
ax.axhline(y=70, color='orange', linestyle='--', alpha=0.4)
ax.tick_params(axis='x', rotation=45)
for bar, val in zip(bars, q_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.0f}',
            ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig('fig3_quality_scores.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig3_quality_scores.png")

# --- Fig 4: Feature similarity heatmap ---
fig, ax = plt.subplots(figsize=(16, 12))
# Exclude groups with no real data (just placeholder entries)
exclude_groups = [g for g in feat_scaled.index if feat_df.loc[g, 'n_courses'] == 0 and feat_df.loc[g, 'n_students'] <= 1]
common_groups = sorted([g for g in feat_scaled.index if g not in exclude_groups])
sim_matrix = pd.DataFrame(index=common_groups, columns=common_groups, dtype=float)
for i in common_groups:
    for j in common_groups:
        sim_matrix.loc[i, j] = euclidean(feat_scaled.loc[i], feat_scaled.loc[j])

mask = np.zeros_like(sim_matrix, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True
sns.heatmap(sim_matrix, annot=True, fmt='.2f', cmap='RdYlGn_r', center=sim_matrix.values.mean(),
            mask=mask, ax=ax, cbar_kws={'label': 'Euclidean Distance'})
ax.set_title('Group Feature Similarity Matrix (Euclidean Distance)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig4_similarity_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig4_similarity_heatmap.png")

# --- Fig 5: Key feature comparison (Group 3 vs closest groups) ---
closest_groups = dist_df.head(4).index.tolist()
compare_groups = [GROUP_NO] + closest_groups

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
key_features = [
    ('avg_score', 'Average Score'),
    ('std_score', 'Score Std Dev'),
    ('avg_credit', 'Average Credit'),
    ('avg_class_hours', 'Avg Class Hours'),
    ('dept_diversity', 'Dept Diversity'),
    ('sc_per_student', 'SC per Student'),
]

for ax, (feat, title) in zip(axes.flatten(), key_features):
    vals = [feat_df.loc[g, feat] if g in feat_df.index else 0 for g in compare_groups]
    colors = ['#ff6b6b' if g == GROUP_NO else '#45b7d1' for g in compare_groups]
    ax.bar([f'G{int(g)}' for g in compare_groups], vals, color=colors, edgecolor='white')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.axhline(y=feat_df.loc[GROUP_NO, feat], color='red', linestyle='--', alpha=0.6, linewidth=1)

plt.suptitle(f'Group {GROUP_NO} vs Closest Groups - Key Metrics', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('fig5_group_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig5_group_comparison.png")

# --- Fig 6: Missing data heatmap ---
fig, ax = plt.subplots(figsize=(14, 10))
missing_data = pd.DataFrame(index=sorted(all_groups))
for g in sorted(all_groups):
    gc = course[course['group_no'] == g]
    gs = student[student['group_no'] == g] if g in student['group_no'].values else pd.DataFrame()
    gsc = sc[sc['group_no'] == g] if g in sc['group_no'].values else pd.DataFrame()

    missing_data.loc[g, 'Course: class_hours %'] = gc['class_hours'].isnull().mean() * 100 if len(gc) > 0 else 100
    missing_data.loc[g, 'Course: practice_hours %'] = gc['practice_hours'].isnull().mean() * 100 if len(gc) > 0 else 100
    missing_data.loc[g, 'Student: account/pw %'] = gs['account'].isnull().mean() * 100 if len(gs) > 0 else 100
    missing_data.loc[g, 'SC: score %'] = gsc['score'].isnull().mean() * 100 if len(gsc) > 0 else 100

missing_data = missing_data.astype(float)
sns.heatmap(missing_data, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': 'Missing %'})
ax.set_title('Missing Data Percentage by Group and Column', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig6_missing_data.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig6_missing_data.png")

# --- Fig 7: Radar chart for Group 3 vs closest ---
from math import pi

radar_features = ['avg_credit', 'avg_class_hours', 'avg_practice_hours',
                  'n_departments', 'dept_diversity', 'avg_score', 'std_score']
radar_labels = ['Avg Credit', 'Class Hours', 'Practice Hours',
                'N Departments', 'Dept Diversity', 'Avg Score', 'Score Std']

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
N = len(radar_features)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

# Normalize radar data
radar_data = feat_df[radar_features].copy()
for col in radar_data.columns:
    mx = radar_data[col].max()
    mn = radar_data[col].min()
    if mx > mn:
        radar_data[col] = (radar_data[col] - mn) / (mx - mn)

ax.set_theta_offset(pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_labels, fontsize=10)

for g in compare_groups:
    if g in radar_data.index:
        vals = radar_data.loc[g].values.flatten().tolist()
        vals += vals[:1]
        if g == GROUP_NO:
            ax.fill(angles, vals, alpha=0.3, color='#ff6b6b', label=f'Group {int(g)} (Ours)')
            ax.plot(angles, vals, color='#ff6b6b', linewidth=2.5)
        else:
            ax.plot(angles, vals, linewidth=1.5, label=f'Group {int(g)}')

ax.set_title(f'Feature Radar: Group {GROUP_NO} vs Closest Groups', fontsize=13, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig('fig7_radar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig7_radar.png")

# ============================================================
# 8. FINAL SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("PART 7: FINAL SUMMARY & ASSESSMENT")
print("=" * 80)

print("\n=== Top 3 Closest Groups to Group 3 ===")
for i, (g, row) in enumerate(dist_df.head(3).iterrows()):
    print(f"  {i+1}. Group {int(g)} (Euclidean: {row['euclidean']:.4f}, Manhattan: {row['manhattan']:.4f})")
    q = quality[int(g)]
    print(f"     Quality Score: {q['score']:.0f} | Issues: {len(q['penalties'])}")

print("\n=== Top 5 Highest Quality Groups ===")
sorted_q = sorted(quality.items(), key=lambda x: x[1]['score'], reverse=True)
for i, (g, q) in enumerate(sorted_q[:5]):
    print(f"  {i+1}. Group {int(g)}: Score {q['score']:.0f}")

print(f"\n=== Group {GROUP_NO} (Our Group) ===")
q3 = quality[GROUP_NO]
print(f"  Quality Score: {q3['score']:.0f}")
if q3['penalties']:
    print(f"  Issues: {'; '.join(q3['penalties'])}")
else:
    print("  Issues: None")

print("\n=== Most Effective/Reasonable Groups ===")
# Groups with high quality scores AND reasonable data characteristics
for i, (g, q) in enumerate(sorted_q[:8]):
    if g == GROUP_NO:
        continue
    print(f"  Group {int(g)}: Score {q['score']:.0f}")
    if q['penalties']:
        print(f"    Minor issues: {'; '.join(q['penalties'][:2])}")
    else:
        print(f"    No quality issues detected")

print("\n" + "=" * 80)
print("Analysis complete! Check generated PNG files for visualizations.")
print("=" * 80)
