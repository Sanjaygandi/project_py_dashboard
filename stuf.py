# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('ggplot')   # Global style

# ==============================
# 2. LOAD DATASET
# ==============================
df = pd.read_csv(r"C:\Users\G H V Sanjay\Downloads\UPVillageSchedule.csv")

# ==============================
# 3. BASIC INFO
# ==============================
print("Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nPreview:\n", df.head())

# ==============================
# 4. DATA CLEANING
# ==============================
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

numeric_cols = [
    'geographical_area',
    'cultivable_area',
    'net_sown_area',
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season',
    'gross_irrigated_area_perennial_season',
    'gross_irrigated_area_other_season',
    'gross_irrigated_area_total',
    'net_irrigated_area',
    'avg_ground_water_level_pre_monsoon',
    'avg_ground_water_level_post_monsoon'
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()

# ==============================
# 5. FEATURE ENGINEERING
# ==============================
df['irrigation_efficiency'] = df['net_irrigated_area'] / df['net_sown_area']

df['groundwater_change'] = (
    df['avg_ground_water_level_post_monsoon'] -
    df['avg_ground_water_level_pre_monsoon']
)

# ==============================
# 6. VISUALIZATION (COLORFUL)
# ==============================

# ------------------------------
# 6.1 District-wise Irrigation
# ------------------------------
district_irrigation = df.groupby('district_name')['gross_irrigated_area_total'].sum().sort_values(ascending=False)

plt.figure(figsize=(12,6))
colors = plt.cm.viridis(np.linspace(0,1,10))

district_irrigation.head(10).plot(kind='bar', color=colors)
plt.title("Top 10 Districts by Irrigated Area", fontsize=14)
plt.xticks(rotation=0)
plt.ylabel("Irrigated Area")
plt.show()


# ------------------------------
# 6.2 Season-wise Irrigation
# ------------------------------
season_data = df[[
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season',
    'gross_irrigated_area_perennial_season',
    'gross_irrigated_area_other_season'
]].sum()

colors = ['#FF6F61', '#6B5B95', '#88B04B', '#F7CAC9']

season_data.plot(kind='bar', color=colors)
plt.title("Season-wise Irrigation Distribution", fontsize=14)
plt.xticks(rotation=0)
plt.ylabel("Area")
plt.show()


# ------------------------------
# 6.3 Top Villages
# ------------------------------
top_villages = df.sort_values(by='net_sown_area', ascending=False).head(10)

plt.figure(figsize=(12,6))
colors = plt.cm.plasma(np.linspace(0,1,10))

plt.bar(top_villages['village_name'], top_villages['net_sown_area'], color=colors)
plt.xticks(rotation=0)
plt.title("Top 10 Villages by Net Sown Area", fontsize=14)
plt.ylabel("Net Sown Area")
plt.show()


# ------------------------------
# 6.4 Groundwater Change
# ------------------------------
plt.figure(figsize=(8,5))
plt.hist(df['groundwater_change'], bins=20, color='#00A8E8', edgecolor='black')
plt.title("Groundwater Level Change Distribution", fontsize=14)
plt.xlabel("Change")
plt.ylabel("Frequency")
plt.show()


# ------------------------------
# 6.5 Irrigation Efficiency
# ------------------------------
plt.figure(figsize=(8,5))
plt.hist(df['irrigation_efficiency'], bins=20, color='#F95738', edgecolor='black')
plt.title("Irrigation Efficiency Distribution", fontsize=14)
plt.xlabel("Efficiency")
plt.ylabel("Frequency")
plt.show()


# ------------------------------
# 6.6 Correlation Heatmap
# ------------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap", fontsize=14)
plt.show()


# ------------------------------
# 6.7 Scheme Analysis
# ------------------------------
scheme_analysis = df['major_medium_scheme_name'].value_counts().head(10)

plt.figure(figsize=(12,6))
colors = plt.cm.Set2(np.linspace(0,1,10))

scheme_analysis.plot(kind='bar', color=colors)
plt.title("Top Irrigation Schemes", fontsize=14)
plt.xticks(rotation=0)
plt.ylabel("Count")
plt.show()
# ------------------------------
# 6.8 Pie Chart - Irrigation Share
# ------------------------------
season_data = df[[
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season',
    'gross_irrigated_area_perennial_season',
    'gross_irrigated_area_other_season'
]].sum()

labels = ['Kharif', 'Rabi', 'Perennial', 'Other']
colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']

plt.figure(figsize=(7,7))
plt.pie(season_data, labels=labels, autopct='%1.1f%%', colors=colors)
plt.title("Irrigation Distribution by Season", fontsize=14)
plt.show()
# ------------------------------
# 6.10 Scatter Plot
# ------------------------------
plt.figure(figsize=(8,6))

plt.scatter(
    df['net_sown_area'],
    df['net_irrigated_area'],
    alpha=0.6,
    color='#ff5733'
)

plt.title("Net Sown Area vs Net Irrigated Area", fontsize=14)
plt.xlabel("Net Sown Area")
plt.ylabel("Net Irrigated Area")
plt.show()


# ------------------------------
# 6.12 Line Chart - Groundwater Levels
# ------------------------------
gw_data = df[[
    'avg_ground_water_level_pre_monsoon',
    'avg_ground_water_level_post_monsoon'
]].mean()

plt.figure(figsize=(8,5))

plt.plot(
    ['Pre-Monsoon', 'Post-Monsoon'],
    gw_data,
    marker='o',
    linewidth=2
)

plt.title("Average Groundwater Level Trend", fontsize=14)
plt.xlabel("Season")
plt.ylabel("Water Level")
plt.show()


# ------------------------------
# 6.13 Bar + Line Chart
# ------------------------------
district_data = df.groupby('district_name').agg({
    'net_sown_area': 'sum',
    'net_irrigated_area': 'sum'
}).sort_values(by='net_sown_area', ascending=False).head(10)

x = np.arange(len(district_data.index))

plt.figure(figsize=(12,6))

# Bar chart
plt.bar(x, district_data['net_sown_area'], label='Net Sown Area')

# Line chart
plt.plot(x, district_data['net_irrigated_area'], marker='o', label='Net Irrigated Area')

plt.xticks(x, district_data.index, rotation=0)
plt.title("District-wise Sown vs Irrigated Area", fontsize=14)
plt.xlabel("District")
plt.ylabel("Area")
plt.legend()

plt.show()

# ------------------------------
# 6.14 Multi-Line Chart (Season Comparison)
# ------------------------------
season_df = df[[
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season',
    'gross_irrigated_area_perennial_season',
    'gross_irrigated_area_other_season'
]].mean()

labels = ['Kharif', 'Rabi', 'Perennial', 'Other']

plt.figure(figsize=(8,5))

plt.plot(labels, season_df, marker='o', linewidth=2)

plt.title("Average Irrigation Across Seasons", fontsize=14)
plt.xlabel("Season")
plt.ylabel("Irrigated Area")
plt.show()


# ------------------------------
# 6.16 Stacked Bar Chart
# ------------------------------
stack_data = df.groupby('district_name')[[
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season'
]].sum().head(10)

stack_data.plot(
    kind='bar',
    stacked=True,
    figsize=(12,6)
)

plt.title("Stacked Bar: Kharif vs Rabi Irrigation", fontsize=14)
plt.xticks(rotation=0)
plt.ylabel("Area")
plt.show()


# ------------------------------
# 6.18 Group Heatmap
# ------------------------------
group_data = df.groupby('district_name')[[
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season',
    'gross_irrigated_area_perennial_season'
]].mean().head(10)

plt.figure(figsize=(10,6))

sns.heatmap(
    group_data,
    annot=True,
    cmap='YlGnBu'
)

plt.title("District vs Season Heatmap", fontsize=14)
plt.show()


# ------------------------------
# 6.20 Multi-group Comparison
# ------------------------------
efficiency_data = df.groupby('district_name')['irrigation_efficiency'].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(12,6))

efficiency_data.plot(kind='bar')

plt.title("Top Districts by Irrigation Efficiency", fontsize=14)
plt.xticks(rotation=0)
plt.ylabel("Efficiency")
plt.show()



# ------------------------------
# Treemap Alternative (No Library)
# ------------------------------
treemap_data = df.groupby('district_name')['gross_irrigated_area_total'].sum().sort_values(ascending=True).head(10)

plt.figure(figsize=(10,6))

colors = plt.cm.viridis(np.linspace(0,1,len(treemap_data)))

plt.barh(treemap_data.index, treemap_data.values, color=colors)

plt.title("District-wise Irrigation (Treemap Style)", fontsize=14)
plt.xlabel("Irrigated Area")
plt.ylabel("District")
plt.show()
# ==============================
# 7. FINAL INSIGHTS
# ==============================
print("\nTop District:", district_irrigation.idxmax())
print("Average Irrigation Efficiency:", df['irrigation_efficiency'].mean())
print("Average Groundwater Change:", df['groundwater_change'].mean())
# ==============================
# KPI METRICS (Dashboard Style)
# ==============================

total_irrigated_area = df['gross_irrigated_area_total'].sum()
avg_efficiency = df['irrigation_efficiency'].mean()
avg_groundwater = df['groundwater_change'].mean()

print("\n===== KPI DASHBOARD =====")
print(f"Total Irrigated Area: {total_irrigated_area:,.2f}")
print(f"Avg Irrigation Efficiency: {avg_efficiency:.2f}")
print(f"Avg Groundwater Change: {avg_groundwater:.2f}")

# ==============================
# SIMPLE SLICERS (FILTERS)
# ==============================

# Filter by District (simulate slicer)
selected_district = input("\nEnter District Name (or 'all'): ").lower()

if selected_district != 'all':
    df = df[df['district_name'].str.lower() == selected_district]

# Filter by Season
season_choice = input("Choose Season (kharif/rabi/perennial/other/all): ").lower()

if season_choice != 'all':
    season_map = {
        'kharif': 'gross_irrigated_area_kharif_season',
        'rabi': 'gross_irrigated_area_rabi_season',
        'perennial': 'gross_irrigated_area_perennial_season',
        'other': 'gross_irrigated_area_other_season'
    }
    
    selected_col = season_map.get(season_choice)
    if selected_col:

        df = df[df[selected_col] > 0]



# ==============================
# KPI VISUALIZATION
# ==============================

kpi_values = [total_irrigated_area, avg_efficiency, avg_groundwater]
kpi_labels = ['Total Irrigated Area', 'Efficiency', 'Groundwater Change']

plt.figure(figsize=(8,4))
plt.bar(kpi_labels, kpi_values)
plt.title("Key Performance Indicators")
plt.show()




# ==============================
# FINAL INSIGHTS (ENHANCED)
# ==============================

print("\n===== FINAL INSIGHTS =====")

top_district = df.groupby('district_name')['gross_irrigated_area_total'].sum().idxmax()

print(f"1. Top Performing District: {top_district}")

print(f"2. Irrigation Efficiency Average: {df['irrigation_efficiency'].mean():.2f}")
print("   → Higher efficiency indicates better water utilization.")

print(f"3. Groundwater Trend: {df['groundwater_change'].mean():.2f}")
print("   → Positive value = improvement after monsoon.")

print("4. Seasonal Insight:")
season_totals = df[[
    'gross_irrigated_area_kharif_season',
    'gross_irrigated_area_rabi_season',
    'gross_irrigated_area_perennial_season'
]].sum()

print(season_totals)

print("5. Key Observation:")
print("   → Regions with higher net sown area generally have higher irrigation dependency.")
