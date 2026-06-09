# Project "credit_scoring"

## Description
This project was made during SHIFT-ML course. For this project was used [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset from kaggle.

### Project structure

```sh
├───notebooks
├───pipeline
│ 
└───src
    ├───app
    │   ├───antifraud
    │   ├───core
    │   ├───hw_6
    │   ├───metrics
    │   ├───modelling
    |   |   └───features
    │   ├───scoring
    │   └───utils
    ├───config   
    └───tests
        └───app
             └───core
```

## Homeworks done during this project

### Homework 1 - Create repository structure
### Homework 2 - Load data into PostgreSQL database and select data from it
Jupyter notebooks Creating_Tables and Select_Data
### Homework 3.1 - Log parsing
src/app/utils/log_parsing - file to parse data from json-format strings
### Homework 3.2 - Data processing
Jupyter notebook Data_Processing
### Homework 4 - Generating features with Pandas
src/app/modelling/features - There are 3 files with features generation for 3 different dataset files
### Homework 5 - Statistic hypothesis
Jupyter notebook Statistic_Hypothesis
### Homework 6 - ML Algorithms
src/app/hw_6 - scripts for training different models
### Homework 7 - Model validation
Jupyter Notebook validation_metrics
### Homework 8 - DVC
pipeline and .dvc directories
### Homework 9 - Credit scoring
src/app/core - scripts with credit sum calculator and Decision model
### Homework 10 - Linter and Tests
/src/tests - directory with tests for credit sum calculator
### Homework 11 - Antifraud
Jupyter Notebook Antifraud with antifraud rules search
