# Anxiety Hospitalizations Project

This is the code for an exercise I completed looking to find patterns in frequency of hospitalizations for mental health based on a prior anxiety diagnosis.

### Data
The main data set contained 10 years of data from over 100,000 hospital stays for patients with anxiety; I am unsure of my authorization to share it, so for the time being, it is not included. 
The data available in the `00_data` folder is from external references on ICD-9 and ICD-10 codes.

### Code
In the `01_code` folder contains the following scripts:
- `anx_hosp_cleaning.sql` which is a SQL script for basic database structuring
- `anxiety_hospitalizations.ipynb` a Jupyter notebook featuring data cleaning, model generation and analysis
- `RAG_anx_clean.py` a first attempt at a RAG with streamlit interface for looking up anxiety treatment guidelines. This was an optional exploratory exercise.

### Writeups
In `02_reports` you can find `RAG_writeup.pdf`, which is an explanation of the logic behind the RAG model selected and executed. 
The model writeup is considered to be contained in `anxiety_hospitalizations.ipynb`.
