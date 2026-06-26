import os
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, roc_auc_score
)

path = r'geo_dataset_dirty.csv'

df = pd.read_csv(path)
#%% Inspect DataFrame

df.info()
df.isna().sum()

df['ProjectID'].duplicated().sum()

#%% Cleaning

# Strip the columns meant to be strings

string_col = [
    'ProjectID',
    'HomeownerName',
    'Address',
    'City',
    'County',
    'State',
    'ZipCode',
    'Region',
    'SalesRep',
    'ProjectManager',
    'UtilityCompany',
    'BuildingDepartment',
    'InstallStatus',
    'ElectricalStatus'
]

for col in string_col:
    df[col] = df[col].astype(str).str.strip()
    
    
# Convert columns meant to be in datetime format

date_time  = [
    'InstallReadyDate',
    'InstallScheduledDate',
    'InstallCompleteDate',
    'ElectricalReadyDate',
    'ElectricalScheduledDate'
]


for dates in date_time:
    df[dates]= pd.to_datetime(df[dates], errors='coerce')
    

# Confirm statuses align


df['InstallStatus'].value_counts()
df['ElectricalStatus'].value_counts()

# Confirm no null values for Longitude and Latitude Coordinates for later analysis

df[['Latitude', 'Longitude']].isna().sum()


"""
The SQL Query Organized this data pretty cleanly so I spent the first process just
validating if everything imported cleanly and making sure date types were aligning accordingly
"""

#%% Date Building / Engineering

today = datetime.today().strftime("%Y-%m-%d")
today = pd.to_datetime(today, errors='coerce')

# Create the days since ready for install and electrical ready

df['Days Since Install Ready']=(today - df['InstallReadyDate']).dt.days
df['Days Since Electrical Ready']=(today-df['ElectricalReadyDate']).dt.days

# Calculate the revenue if the install is not yet completed

def no_install_revenue(row):
    if row['InstallStatus'] in ['Install Ready to Schedule', 'Install Scheduled']:
        return row['EstimatedContractValue']
    else:
        return 0
    
df['Revenue Ready to Install'] = df.apply(no_install_revenue, axis=1)

# Calculate the revenue that is ready but not scheduled

def unscheduled_ready_revenue(row):
    if row["InstallStatus"] == "Install Ready to Schedule":
        return row["EstimatedContractValue"]
    else:
        return 0

df["Unscheduled Ready Revenue"] = df.apply(unscheduled_ready_revenue, axis=1)

# Creating A Install Scheduling Priority Indication

def install_scheduling_priority(row):
    if row["InstallStatus"] == "Install Complete":
        return "Completed"
    
    elif row["InstallStatus"] == "Install Scheduled":
        return "Scheduled"
    
    elif row["InstallStatus"] == "Install Ready to Schedule" and row["Days Since Install Ready"] > 14:
        return "High Priority"
    
    elif row["InstallStatus"] == "Install Ready to Schedule" and row["Days Since Install Ready"] > 7:
        return "Medium Priority"
    
    elif row["InstallStatus"] == "Install Ready to Schedule":
        return "Low Priority"
    
    else:
        return "Review Needed"

df["Install Scheduling Priority"] = df.apply(install_scheduling_priority, axis=1)

# Creating A Electrical Scheduling Priority Indication

def electrical_scheduling_priority(row):
    if row["ElectricalStatus"] == "No Electrical Work Needed":
        return "Not Needed"
    
    elif row["ElectricalStatus"] == "Electrical Work Scheduled":
        return "Scheduled"
    
    elif row["ElectricalStatus"] == "Electrical Work Ready to Schedule" and row["Days Since Electrical Ready"] > 14:
        return "High Priority"
    
    elif row["ElectricalStatus"] == "Electrical Work Ready to Schedule" and row["Days Since Electrical Ready"] > 7:
        return "Medium Priority"
    
    elif row["ElectricalStatus"] == "Electrical Work Ready to Schedule":
        return "Low Priority"
    
    else:
        return "Review Needed"

df["Electrical Scheduling Priority"] = df.apply(electrical_scheduling_priority, axis=1)

#%% Feature Checks

df["InstallStatus"].value_counts()
df["ElectricalStatus"].value_counts()

df["Install Scheduling Priority"].value_counts()
df["Electrical Scheduling Priority"].value_counts()

df["Revenue Ready to Install"].sum()
df["Unscheduled Ready Revenue"].sum()

df.groupby("County")["Revenue Ready to Install"].sum().sort_values(ascending=False)
df.groupby("Install Scheduling Priority")["Unscheduled Ready Revenue"].sum().sort_values(ascending=False)

#%% Klustering 

"""
Klustering Helps us understand where these groups of jobs are efficiently to
deploy crew memebers out. We use projects locations to create center points for groups which
will be based around distance.
"""

# Grab Longitude and Latitude Coordinates from dataset

cluster_data = df[['Latitude', 'Longitude']].copy()

# Create the K-means model with 5 groups placing centroids at random places. Trying 10 different spots to identify best spots

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

# Create the territory group using the assigned clusters

df['Crew Cluster'] = kmeans.fit_predict(cluster_data) + 1

# Briefly assess the clusters

df['Crew Cluster'].value_counts().sort_index()

# Make the column more readable to stakeholders or operation team to understand

df['Recommended Territory'] = 'Territory ' + df['Crew Cluster'].astype(str)

df['Recommended Territory'].value_counts().sort_index()

#%% Checking clusters


territory_county_review = df.groupby(['Recommended Territory', 'County']).agg(
    Job_Count=('ProjectID', 'count'),
    Revenue_Ready_To_Install=('Revenue Ready to Install', 'sum'),
    Unscheduled_Ready_Revenue=('Unscheduled Ready Revenue', 'sum')
).reset_index().sort_values(['Recommended Territory', 'Job_Count'],ascending=[True, False])

territory_county_review.to_csv('territory_group.csv', index=False)


#%%% Export Final Dataset

df.to_csv("install_territory_final.csv", index=False)

#%% Export Tables So Dashboarding on Tableau Streamlined

#%% KPI Summary Table

kpi_summary = pd.DataFrame({
    "Metric": [
        "Total Jobs",
        "Install Ready to Schedule",
        "Install Scheduled",
        "Install Complete",
        "Electrical Ready to Schedule",
        "Electrical Scheduled",
        "Revenue Ready to Install",
        "Unscheduled Ready Revenue"
    ],
    "Value": [
        df["ProjectID"].nunique(),
        (df["InstallStatus"] == "Install Ready to Schedule").sum(),
        (df["InstallStatus"] == "Install Scheduled").sum(),
        (df["InstallStatus"] == "Install Complete").sum(),
        (df["ElectricalStatus"] == "Electrical Work Ready to Schedule").sum(),
        (df["ElectricalStatus"] == "Electrical Work Scheduled").sum(),
        df["Revenue Ready to Install"].sum(),
        df["Unscheduled Ready Revenue"].sum()
    ]
})

kpi_summary.to_csv("install_kpi_summary.csv", index=False)
kpi_summary

#%% Territory Summary

territory_summary = df.groupby("Recommended Territory").agg(
    Job_Count=("ProjectID", "count"),
    Install_Ready_Count=("InstallStatus", lambda x: (x == "Install Ready to Schedule").sum()),
    Install_Scheduled_Count=("InstallStatus", lambda x: (x == "Install Scheduled").sum()),
    Install_Complete_Count=("InstallStatus", lambda x: (x == "Install Complete").sum()),
    Electrical_Ready_Count=("ElectricalStatus", lambda x: (x == "Electrical Work Ready to Schedule").sum()),
    Electrical_Scheduled_Count=("ElectricalStatus", lambda x: (x == "Electrical Work Scheduled").sum()),
    Revenue_Ready_To_Install=("Revenue Ready to Install", "sum"),
    Unscheduled_Ready_Revenue=("Unscheduled Ready Revenue", "sum"),
    Avg_Days_Since_Install_Ready=("Days Since Install Ready", "mean"),
    Avg_Days_Since_Electrical_Ready=("Days Since Electrical Ready", "mean")
).reset_index().sort_values("Unscheduled_Ready_Revenue", ascending=False)

territory_summary.to_csv("territory_summary.csv", index=False)
territory_summary

#%% County Summary

county_summary = df.groupby("County").agg(
    Job_Count=("ProjectID", "count"),
    Install_Ready_Count=("InstallStatus", lambda x: (x == "Install Ready to Schedule").sum()),
    Install_Scheduled_Count=("InstallStatus", lambda x: (x == "Install Scheduled").sum()),
    Install_Complete_Count=("InstallStatus", lambda x: (x == "Install Complete").sum()),
    Revenue_Ready_To_Install=("Revenue Ready to Install", "sum"),
    Unscheduled_Ready_Revenue=("Unscheduled Ready Revenue", "sum"),
    Avg_Days_Since_Install_Ready=("Days Since Install Ready", "mean")
).reset_index().sort_values("Unscheduled_Ready_Revenue", ascending=False)

county_summary.to_csv("county_summary.csv", index=False)
county_summary

#%% Install Scheduling Priority Summary

install_priority_summary = df.groupby("Install Scheduling Priority").agg(
    Job_Count=("ProjectID", "count"),
    Revenue_Ready_To_Install=("Revenue Ready to Install", "sum"),
    Unscheduled_Ready_Revenue=("Unscheduled Ready Revenue", "sum"),
    Avg_Days_Since_Install_Ready=("Days Since Install Ready", "mean")
).reset_index().sort_values("Unscheduled_Ready_Revenue", ascending=False)

install_priority_summary.to_csv("install_priority_summary.csv", index=False)
install_priority_summary

#%% Electrical Scheduling Priority Summary

electrical_priority_summary = df.groupby("Electrical Scheduling Priority").agg(
    Job_Count=("ProjectID", "count"),
    Avg_Days_Since_Electrical_Ready=("Days Since Electrical Ready", "mean")
).reset_index().sort_values("Job_Count", ascending=False)

electrical_priority_summary.to_csv("electrical_priority_summary.csv", index=False)
electrical_priority_summary

#%% Priority Job List

priority_job_list = df[df["Install Scheduling Priority"].isin(["High Priority", "Medium Priority"])].copy()

priority_job_list = priority_job_list.sort_values(
    ["Install Scheduling Priority", "Unscheduled Ready Revenue", "Days Since Install Ready"],
    ascending=[True, False, False]
)

priority_job_list.to_csv("priority_job_list.csv", index=False)
priority_job_list.head()

