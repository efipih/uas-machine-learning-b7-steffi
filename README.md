\# Machine Learning UAS Project â€“ Group 7



\## 1. Project Overview



This project is developed to fulfill the Final Examination (UAS) assignment for the Machine Learning course.



The project implements two machine learning algorithms using two different datasets:



1\. \*\*Agglomerative Hierarchical Clustering\*\* using the Online Retail dataset.

2\. \*\*AdaBoost Classification\*\* using the Dry Bean dataset.



The application is developed using Python and Streamlit to provide an interactive interface for exploring datasets, understanding machine learning processes, evaluating models, and viewing visualization results.



\## 2. Project Features



\### A. Agglomerative Hierarchical Clustering



\- Dataset: Online Retail.

\- Method: Agglomerative Hierarchical Clustering.

\- Linkage method: Ward.

\- Features: Recency, Frequency, and Monetary (RFM).

\- Data preprocessing and standardization.

\- Evaluation using Silhouette Score.

\- Interactive cluster selection.

\- Cluster distribution and RFM visualization.

\- Downloadable clustering results.



\### B. AdaBoost Classification



\- Dataset: Dry Bean.

\- Algorithm: AdaBoost Classifier.

\- Base estimator: Decision Tree.

\- Number of estimators: 50.

\- Classification of seven dry bean classes.

\- Model evaluation using accuracy, precision, recall, and F1-score.

\- Confusion matrix and feature importance visualization.

\- Interactive prediction based on input features.

\- Downloadable prediction results.



\## 3. Technologies Used



\- Python 3.12

\- Streamlit

\- Pandas

\- NumPy

\- Scikit-learn

\- SciPy

\- Matplotlib

\- Seaborn

\- Plotly

\- Joblib

\- OpenPyXL



\## 4. Project Structure



```text

uas-machine-learning-b7/

â”‚

â”œâ”€â”€ app.py

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ README.md

â”‚

â”œâ”€â”€ assets/

â”‚   â”œâ”€â”€ clustering/

â”‚   â””â”€â”€ classification/

â”‚

â”œâ”€â”€ data/

â”‚   â”œâ”€â”€ raw/

â”‚   â””â”€â”€ processed/

â”‚

â”œâ”€â”€ models/

â”‚

â”œâ”€â”€ pages/

â”‚   â”œâ”€â”€ 1\_Agglomerative\_Clustering.py

â”‚   â””â”€â”€ 2\_AdaBoost\_Classification.py

â”‚

â”œâ”€â”€ src/

â”‚   â”œâ”€â”€ preprocessing.py

â”‚   â”œâ”€â”€ clustering.py

â”‚   â”œâ”€â”€ visualization.py

â”‚   â”œâ”€â”€ classification.py

â”‚   â””â”€â”€ classification\_visualization.py

â”‚

â””â”€â”€ notebooks/

```



\## 5. Installation and Setup



\### Step 1: Clone the Repository



```bash

git clone https://github.com/efipih/uas-machine-learning-b7-steffi.git

cd uas-machine-learning-b7-steffi

```



\### Step 2: Create a Virtual Environment



```bash

python -m venv .venv

```



Activate the environment on Windows:



```bash

.venv\\Scripts\\activate

```



\### Step 3: Install Dependencies



```bash

python -m pip install -r requirements.txt

```



\### Step 4: Run the Application



```bash

python -m streamlit run app.py

```



The application will open in your browser at the local Streamlit address, usually:



```text

http://localhost:8501

```



\## 6. Model Evaluation



The current model evaluation results are:



| Model | Evaluation Metric | Result |

|---|---|---:|

| Agglomerative Clustering | Silhouette Score | 0.4040 |

| AdaBoost Classification | Accuracy | 88.78% |

| AdaBoost Classification | Precision | 89.27% |

| AdaBoost Classification | Recall | 88.78% |

| AdaBoost Classification | F1-Score | 88.67% |



These results represent the current project evaluation and can be updated if the models are retrained.



\## 7. Application Deployment



The application is designed to be deployed using Streamlit Community Cloud.



Deployment URL:



https://uas-machine-learning-b7-steffi.streamlit.app/



\## 8. Project Team



\*\*Group 7 â€“ Class 3B\*\*



This project was developed as part of the Machine Learning course Final Examination (UAS).