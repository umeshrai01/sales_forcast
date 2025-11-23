# Sales Forecasting Web Application

A machine-learning powered web application that predicts future sales using historical data, seasonality, and engineered features.  
This helps businesses with **inventory planning**, **demand forecasting**, and **data-driven decision making**.

 **Live Demo:**  
 https://huggingface.co/spaces/umeshrai01/sales_forcast

---

## Project Overview

This web app analyzes past sales data and generates reliable forecasts using statistical and machine learning models.  
It offers an intuitive UI to upload your dataset, visualize trends, and download the predicted values.

### **Key Features**
-  **Exploratory Data Analysis (EDA)**  
  Trend analysis, seasonality detection, outlier checks, moving averages.
-  **Feature Engineering**  
  Lag features, rolling windows, date-time extraction, and optional external regressors.
-  **Forecasting Models**  
  Regression-based models and/or time-series models for future predictions.
-  **Interactive Web App**  
  Built using Streamlit (or equivalent UI), deployed on Hugging Face Spaces.
-  **Upload & Predict**  
  Users can upload CSV sales data and instantly view predictions.
-  **Export**  
  Downloadable prediction files for business use.

---

##  Installation & Setup (Local)

Follow these steps to run the project locally:

```bash
# 1. Clone the repository
git clone https://github.com/umeshrai01/sales_forcast.git
cd sales_forcast

# 2. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
# or use the corresponding entry file if different

# 5. Open your browser and go to:
# http://localhost:8501
