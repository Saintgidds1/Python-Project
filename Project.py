#!/usr/bin/env python
# coding: utf-8

# # ANALYSIS OF INCIDENTS, ACCIDENTS AND VIOLENCE IN NIGERIA
# 
# ### Python Data Analysis Project
# 
# Project Overview
# 
# This project analyses incidents, accidents and violence recorded in Nigeria. The analysis focuses on identifying common incident types, examining their distribution across Nigerian states, understanding trends over time, and investigating the number of deaths associated with reported incidents.
# 
# The project uses Python libraries for data preparation, cleaning, exploratory data analysis and data visualisation. The results will be used to develop findings and recommendations relating to public safety and incident monitoring.

# ## 1. RESEARCH QUESTIONS
# 
# The following research questions will guide the analysis:
# 
# 1. What is the total number of incidents recorded in the dataset?
# 2. Which types of incidents occur most frequently in Nigeria?
# 3. Which Nigerian states have the highest number of recorded incidents?
# 4. Which states have the highest total number of deaths?
# 5. How has the number of incidents changed over the years?
# 6. Which types of incidents are associated with the highest number of deaths?
# 7. What is the average number of deaths recorded per incident?
# 8. What patterns can be identified from the distribution of incidents and deaths?

# # Data preparation and cleaning

# In[1]:


dataset = "incidents_updated.csv"


# In[81]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import streamlit as st


# In[82]:


import os
print(os.getcwd())


# In[85]:


df = pd.read_csv("./incidents_updated.csv")


# In[86]:


# Display complete dataset
st.subheader("Complete Incidents Dataset")

st.write("Total Records:", len(df))

st.dataframe(
    df,
    use_container_width=True,
    height=600
)


# In[87]:


# Examine the dataset


# In[88]:


df.shape


# In[89]:


df.columns


# In[90]:


df.info()


# In[91]:


# Statistical summary


# In[92]:


df.describe()


# In[93]:


df.isnull().sum()


# In[94]:


df.duplicated().sum()


# In[95]:


# Remove exact duplicate records


# In[96]:


df = df.drop_duplicates()
print("Exact duplicates removed successfully")
print("New dataset shape:", df.shape)


# In[97]:


# Investigate conflicting identifiers


# In[98]:


conflicting_ids = df.loc[df.duplicated(subset='Identifier', keep=False),'Identifier'
    ].unique()

print("Conflicting identifiers:", len(conflicting_ids))


# In[99]:


df = df[~df['Identifier'].isin(conflicting_ids)].copy()
print("Cleaned dataset shape:", df.shape)


# In[100]:


# Convert the dates


# In[101]:


df['Start date'] = pd.to_datetime(
    df['Start date'],
    errors='coerce'
)

df['End date'] = pd.to_datetime(
    df['End date'],
    errors='coerce'
)


# In[102]:


# Verify


# In[103]:


df[['Start date', 'End date']].dtypes


# In[104]:


df['Year'] = df['Start date'].dt.year

df.head()


# In[105]:


import re

states = [
    'Abia', 'Adamawa', 'Akwa Ibom', 'Anambra', 'Bauchi',
    'Bayelsa', 'Benue', 'Borno', 'Cross River', 'Delta',
    'Ebonyi', 'Edo', 'Ekiti', 'Enugu', 'FCT', 'Gombe',
    'Imo', 'Jigawa', 'Kaduna', 'Kano', 'Katsina', 'Kebbi',
    'Kogi', 'Kwara', 'Lagos', 'Nasarawa', 'Niger',
    'Ogun', 'Ondo', 'Osun', 'Oyo', 'Plateau', 'Rivers',
    'Sokoto', 'Taraba', 'Yobe', 'Zamfara'
]

def extract_state(title):

    if pd.isna(title):
        return 'Unknown'

    title = str(title).strip()

    # Check longer state names first
    for state in sorted(states, key=len, reverse=True):

        pattern = r'[,.\s]' + re.escape(state) + r'\s*$'

        if re.search(pattern, title, flags=re.IGNORECASE):
            return state

    # Handle FCT (Abuja)
    if re.search(r'FCT\s*\(Abuja\)\s*$', title, flags=re.IGNORECASE):
        return 'FCT'

    return 'Unknown'


# In[106]:


df['State'] = df['Title'].apply(extract_state)

df[['Title', 'State']].head(10)


# In[107]:


def remove_state(title, state):

    if state == 'Unknown':
        return title

    if pd.isna(title):
        return title

    pattern = r'[,.\s]+' + re.escape(state) + r'\s*$'

    return re.sub(
        pattern,
        '',
        str(title),
        flags=re.IGNORECASE
    ).strip()


# In[108]:


df['Title'] = df.apply(
    lambda row: remove_state(row['Title'], row['State']),
    axis=1
)

df[['Title', 'State']].head(10)


# In[109]:


df['State'].value_counts()


# In[110]:


# Reorder the columns
columns = list(df.columns)

columns.remove('State')

title_position = columns.index('Title')

columns.insert(title_position + 1, 'State')

df = df[columns]


# In[111]:


# Display the updated columns
df.head(10)


# # 2. EXPLORATORY DATA ANALYSIS (EDA)
# 
# Exploratory Data Analysis involves examining and summarising the dataset to understand its structure, identify patterns, investigate relationships and discover possible irregularities before creating visualisations.

# # Final Dataset Size

# In[112]:


df.shape


# In[113]:


df.columns


# In[114]:


df.isnull().sum()


# In[115]:


df.duplicated().sum()


# In[160]:


# Number of Unknown States


# In[117]:


print("Unknown state records:", (df['State'] == 'Unknown').sum())


# In[118]:


df.loc[
    df['State'] == 'Unknown',
    ['Title', 'State']
].head(10)

# Total Number of Incidents
# In[119]:


total_incidents = len(df)
print("Total Number of Incidents:", total_incidents)


# In[120]:


# Total Number of Deaths


# In[121]:


total_deaths = df['Number of deaths'].sum()
print("Total Number of Deaths:", total_deaths)


# In[122]:


# Average Number of Deaths


# In[123]:


average_deaths = df['Number of deaths'].mean()

print("Average Number of Deaths:", round(average_deaths, 2))


# In[124]:


# Maximum and Minimum Deaths


# In[125]:


print("Maximum deaths:", df['Number of deaths'].max())

print("Minimum deaths:", df['Number of deaths'].min())


# In[126]:


# Statistical Distribution of Deaths


# In[127]:


df['Number of deaths'].describe()


# In[128]:


# Most Common Incident Types


# In[129]:


incident_types = df['Title'].value_counts()

print(incident_types.head(10))


# In[130]:


# Incidents by State


# In[131]:


incidents_by_state = df[
    df['State'] != 'Unknown'
]['State'].value_counts()

print(incidents_by_state.head(10))


# In[132]:


# Deaths by State


# In[133]:


deaths_by_state = (
    df[df['State'] != 'Unknown']
    .groupby('State')['Number of deaths']
    .sum()
    .sort_values(ascending=False)
)

print(deaths_by_state.head(10))


# In[134]:


# Incidents by Year


# In[135]:


incidents_by_year = (
    df['Year']
    .value_counts()
    .sort_index()
)

print(incidents_by_year)


# In[136]:


# Deaths by Year


# In[137]:


deaths_by_year = (
    df.groupby('Year')['Number of deaths']
    .sum()
)

print(deaths_by_year)


# In[138]:


# Incident Types with the Highest Death Totals


# In[139]:


deaths_by_incident = (
    df.groupby('Title')['Number of deaths']
    .sum()
    .sort_values(ascending=False)
)

print(deaths_by_incident.head(10))


# In[140]:


# Duration of Incidents


# In[141]:


df['Incident Duration'] = (
    df['End date'] - df['Start date']
).dt.days

df['Incident Duration'].describe()


# In[142]:


# Unusually high Death Counts


# In[143]:


df.nlargest(
    10,
    'Number of deaths'
)[
    ['Title', 'State', 'Start date', 'Number of deaths']
]


# #### Charts and Graphs

# # 3. DATA VISUALISATION
# 
# This section presents graphical representations of the results obtained from the Exploratory Data Analysis. The visualisations make it easier to identify patterns, compare incident frequencies across states, examine yearly trends and understand the distribution of recorded deaths.

# In[144]:


plt.figure(figsize=(10, 6))

sns.set_theme(style="whitegrid")


# In[163]:


#1. Top 10 states by Incidents


# In[146]:


top_10_states = incidents_by_state.head(10)

plt.figure(figsize=(12, 6))

top_10_states.plot(kind='bar')

plt.title('Top 10 Nigerian States by Number of Incidents')

plt.xlabel('State')

plt.ylabel('Number of Incidents')

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# In[164]:


#2. Most Common Incident Types


# In[148]:


top_incidents = incident_types.head(10)

plt.figure(figsize=(12, 6))

top_incidents.plot(kind='bar')

plt.title('Top 10 Most Common Incident Types')

plt.xlabel('Incident Type')

plt.ylabel('Frequency')

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# In[165]:


#3. Incidents by Year


# In[150]:


plt.figure(figsize=(10, 6))

incidents_by_year.plot(
    kind='line',
    marker='o'
)

plt.title('Number of Incidents Recorded Each Year')

plt.xlabel('Year')

plt.ylabel('Number of Incidents')

plt.grid(True)

plt.tight_layout()

plt.show()


# In[166]:


# 4.Top 10 States by Death


# In[152]:


top_10_deaths = deaths_by_state.head(10)

plt.figure(figsize=(12, 6))

top_10_deaths.plot(kind='bar')

plt.title('Top 10 States by Total Number of Deaths')

plt.xlabel('State')

plt.ylabel('Total Deaths')

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# In[167]:


#5. Distribution of deaths


# In[154]:


plt.figure(figsize=(10, 6))

sns.histplot(
    df['Number of deaths'],
    bins=30,
    kde=True
)

plt.title('Distribution of Deaths per Incident')

plt.xlabel('Number of Deaths')

plt.ylabel('Frequency')

plt.tight_layout()

plt.show()


# In[169]:


#6. Incident types with the highest deaths


# In[170]:


top_death_incidents = deaths_by_incident.head(10)

plt.figure(figsize=(12, 6))

top_death_incidents.plot(kind='bar')

plt.title('Top 10 Incident Types by Total Deaths')

plt.xlabel('Incident Type')

plt.ylabel('Total Deaths')

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# In[171]:


#7. Proportion of Incidents by State


# In[172]:


top_10_states = incidents_by_state.head(10)
plt.figure(figsize=(10, 8))
plt.pie(
    top_10_states,
    labels=top_10_states.index,
    autopct='%1.1f%%',
    startangle=90
)
plt.title('Incident Proportions by Top 10 Nigerian States')
plt.tight_layout()
plt.show()


# In[ ]:


#8. Relationship Between Incident Duration and Number of Deaths


# In[173]:


plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x='Incident Duration',
    y='Number of deaths'
)
plt.title('Relationship Between Incident Duration and Number of Deaths')
plt.xlabel('Incident Duration (Days)')
plt.ylabel('Number of Deaths')
plt.tight_layout()
plt.show()


# In[ ]:


#9. Distribution of Deaths Using Box Plot


# In[174]:


plt.figure(figsize=(10, 6))
sns.boxplot(
    y=df['Number of deaths']
)
plt.title('Box Plot Showing Distribution of Deaths per Incident')
plt.ylabel('Number of Deaths')
plt.tight_layout()
plt.show()


# In[162]:


# 3. DATA VISUALISATION

st.header("INCIDENTS DATA VISUALISATION")

st.write("Visual analysis of incidents, accidents and violence in Nigeria.")

# 1. TOP 10 STATES BY INCIDENTS
st.subheader("1. Top 10 States by Number of Incidents")

top_10_states = incidents_by_state.head(10)

fig1 = px.bar(
    x=top_10_states.index,
    y=top_10_states.values,
    labels={'x': 'State', 'y': 'Number of Incidents'},
    title='Top 10 Nigerian States by Incidents'
)

st.plotly_chart(fig1, use_container_width=True)


# 2. MOST COMMON INCIDENT TYPES
st.subheader("2. Most Common Incident Types")

top_incidents = incident_types.head(10)

fig2 = px.bar(
    x=top_incidents.values,
    y=top_incidents.index,
    orientation='h',
    labels={'x': 'Frequency', 'y': 'Incident Type'},
    title='Top 10 Most Common Incident Types'
)

st.plotly_chart(fig2, use_container_width=True)


# 3. INCIDENTS RECORDED EACH YEAR
st.subheader("3. Incidents Recorded Each Year")

fig3 = px.line(
    x=incidents_by_year.index,
    y=incidents_by_year.values,
    markers=True,
    labels={'x': 'Year', 'y': 'Number of Incidents'},
    title='Yearly Trend of Incidents'
)

st.plotly_chart(fig3, use_container_width=True)


# 4. TOP 10 STATES BY DEATHS
st.subheader("4. Top 10 States by Total Deaths")

top_10_deaths = deaths_by_state.head(10)

fig4 = px.bar(
    x=top_10_deaths.index,
    y=top_10_deaths.values,
    labels={'x': 'State', 'y': 'Total Deaths'},
    title='Top 10 States by Deaths'
)

st.plotly_chart(fig4, use_container_width=True)


# 5. DISTRIBUTION OF DEATHS
st.subheader("5. Distribution of Deaths per Incident")

fig5 = px.histogram(
    df,
    x='Number of deaths',
    nbins=30,
    title='Distribution of Deaths per Incident'
)

st.plotly_chart(fig5, use_container_width=True)


# 6. INCIDENT TYPES WITH HIGHEST DEATHS
st.subheader("6. Incident Types with Highest Deaths")

top_death_incidents = deaths_by_incident.head(10)

fig6 = px.bar(
    x=top_death_incidents.values,
    y=top_death_incidents.index,
    orientation='h',
    labels={'x': 'Total Deaths', 'y': 'Incident Type'},
    title='Top 10 Incident Types by Total Deaths'
)

st.plotly_chart(fig6, use_container_width=True)


# 7. PIE CHART: INCIDENTS BY STATE
st.subheader("7. Proportion of Incidents by State")

fig7 = px.pie(
    values=top_10_states.values,
    names=top_10_states.index,
    title='Incident Distribution Across Top 10 States'
)

st.plotly_chart(fig7, use_container_width=True)


# 8. SCATTER GRAPH: INCIDENT DEATHS AND DURATION
st.subheader("8. Relationship Between Incident Duration and Deaths")

scatter_data = df.dropna(
    subset=['Incident Duration', 'Number of deaths']
)

fig8 = px.scatter(
    scatter_data,
    x='Incident Duration',
    y='Number of deaths',
    title='Incident Duration vs Number of Deaths',
    labels={
        'Incident Duration': 'Duration (Days)',
        'Number of deaths': 'Number of Deaths'
    }
)

st.plotly_chart(fig8, use_container_width=True)


# 9. BOX PLOT: DISTRIBUTION OF DEATHS
st.subheader("9. Box Plot of Deaths per Incident")

fig9 = px.box(
    df,
    y='Number of deaths',
    title='Distribution and Outliers of Deaths'
)

st.plotly_chart(fig9, use_container_width=True)


# ### FINDINGS

# # FINDINGS
# 
# The analysis of incidents, accidents and violence in Nigeria provides insights into the frequency, distribution and severity of recorded incidents.
# 
# The findings will be based on the results obtained from the cleaned dataset and visualisations.
# 
# The analysis examines:
# 
# 1. The overall number of incidents recorded.
# 2. The most frequently reported incident types.
# 3. The states with the highest recorded incident counts.
# 4. The states with the highest cumulative deaths.
# 5. Changes in recorded incidents across different years.
# 6. Incident types associated with the highest death totals.
# 7. The distribution and severity of deaths across incident records.
# 
# These findings help identify patterns in the available incident records and areas that may require further investigation and public-safety attention.

# # RECOMMEDATIONS

# # RECOMMENDATIONS
# 
# Based on the analysis, the following recommendations are proposed:
# 
# 1. **Improved Incident Monitoring:** Relevant authorities should strengthen systems for monitoring and documenting incidents across Nigerian states.
# 
# 2. **Targeted Public-Safety Measures:** States with high recorded incident counts should investigate the patterns and circumstances contributing to those records.
# 
# 3. **Improved Emergency Response:** Emergency response services should be adequately equipped to respond to incidents associated with high fatalities.
# 
# 4. **Accurate Data Collection:** Incident reporting systems should maintain accurate dates, locations, incident descriptions and death records.
# 
# 5. **Regular Data Analysis:** Government agencies and relevant organisations should conduct regular analyses to identify emerging incident patterns.
# 
# 6. **Further Research:** Future studies should incorporate population figures and additional contextual information to support more meaningful comparisons between states.

# # CONCLUSION
# 

# # CONCLUSION
# 
# This project examined recorded incidents, accidents and violence in Nigeria using Python for data preparation, cleaning, exploratory data analysis and visualisation.
# 
# The analysis provides an overview of incident frequencies, geographical distribution, yearly patterns and recorded deaths.
# 
# The results demonstrate the importance of accurate incident reporting and data-driven analysis in understanding public-safety challenges.
# 
# The findings can support further research and help relevant stakeholders identify areas that require improved monitoring, investigation and emergency-response planning.
# 
# However, the results should be interpreted in light of the dataset's coverage, state-classification accuracy and the limitations of the available information.

# In[ ]:




