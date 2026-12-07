
<div align="center">

# 🧠 NLP Topic Modeling using LDA

### Discovering Hidden Topics in News Articles using Natural Language Processing

<p>
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/NLP-Topic%20Modeling-purple" />
  <img src="https://img.shields.io/badge/Algorithm-LDA-orange" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-f7931e?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

</div>

---

## 📌 Overview

**NLP Topic Modeling using Latent Dirichlet Allocation (LDA)** is an unsupervised machine learning project that automatically discovers hidden topics from a collection of news articles.

The project uses the NPR News Dataset to identify patterns and relationships between words across multiple documents.

Using NLP preprocessing techniques and the LDA algorithm, the system discovers four underlying topics and groups news articles according to their topic probability distributions.

The primary objective is to transform unstructured text into meaningful topic groups without requiring manually labeled training data.

---

## 🎯 Project Objectives

- Perform text preprocessing on unstructured news articles.
- Remove unnecessary words and noise from textual data.
- Convert textual data into numerical representations.
- Discover hidden topics using Latent Dirichlet Allocation.
- Identify the most representative keywords for each topic.
- Assign news articles to their most probable topics.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical operations |
| NLTK | NLP preprocessing |
| Scikit-learn | CountVectorizer and LDA |
| PyTorch | GPU availability check |
| Jupyter Notebook | Development environment |

---

## 📂 Dataset

**NPR News Dataset (`npr.csv`)**

The project uses a collection of news articles from NPR.

The article text is processed to identify recurring word patterns and discover meaningful topics.

---

## ⚙️ NLP Techniques & Methodology

### 1. Text Preprocessing

Raw news articles are cleaned using several NLP techniques:

- **Regular Expressions:** Removes punctuation, numbers, and unwanted characters.
- **Lowercase Conversion:** Converts all text into lowercase.
- **Tokenization:** Splits articles into individual words.
- **Stopword Removal:** Removes common English words that contribute little to topic identification.
- **Lemmatization:** Converts words into their dictionary base forms.

### 2. Feature Extraction

**CountVectorizer (Bag of Words)**

Converts the cleaned text corpus into a numerical Document-Term Matrix (DTM).

Each row represents a document, and each column represents a word from the vocabulary.

### 3. Topic Modeling

**Latent Dirichlet Allocation (LDA)**

LDA is a probabilistic unsupervised learning algorithm that discovers hidden topics within a collection of documents.

Implementation:

```python
from sklearn.decomposition import LatentDirichletAllocation

model = LatentDirichletAllocation(n_components=4)

model.fit(X)
```

The model identifies four topics based on word co-occurrence patterns.

### 4. Topic Assignment

The trained model generates topic probability distributions for every article.

```python
topic_results = model.transform(X)
```

The most probable topic is assigned to each article using:

```python
npr["group"] = topic_results.argmax(axis=1)
```

### 5. Topic Keyword Extraction

The top 10 words associated with each topic are extracted using the learned topic-word weights.

These keywords help interpret and understand the discovered topics.

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A["NPR News Dataset"] --> B["Text Preprocessing"]
    B --> C["Lowercase & Cleaning"]
    C --> D["Tokenization"]
    D --> E["Stopword Removal"]
    E --> F["Lemmatization"]
    F --> G["Cleaned Text Corpus"]
    G --> H["CountVectorizer"]
    H --> I["Document-Term Matrix"]
    I --> J["LDA Model"]
    J --> K["Topic Probability Distribution"]
    K --> L["Topic Assignment"]
    L --> M["Top Keywords Extraction"]
```

---

## 📊 Results

The LDA model discovers **4 topics** from the NPR news articles.

The project generates:

- Topic probability distributions for individual documents.
- Topic assignments based on the highest probability.
- Top 10 representative keywords for each discovered topic.
- A new `group` column containing the assigned topic number for every article.

Each document can have probabilities across multiple topics, while the highest-probability topic is selected as its primary group.

---

## 📁 Project Structure

```text
NLP-Topic-Modeling-LDA/
│
├── 📓 Text_Clustering_nlp.ipynb
│
├── 📄 npr.csv
│
├── 📄 requirements.txt
│
└── 📄 README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/kalyanuppula/Text-Clustering-Using-LDA.git
```

### 2. Navigate to the Project Directory

```bash
cd Text-Clustering-Using-LDA
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Resources

Run the following Python code:

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
```

### 5. Run the Notebook

Open Jupyter Notebook:

```bash
jupyter notebook
```

Run `Text_Clustering_nlp.ipynb` to execute the complete NLP pipeline.

---

## 🔮 Future Enhancements

- Determine the optimal number of topics using topic coherence.
- Visualize discovered topics using PyLDAvis.
- Experiment with TF-IDF and other feature extraction techniques.
- Implement automatic topic labeling.
- Develop an interactive topic exploration dashboard using Streamlit.

---

## 🧠 Key Concepts Learned

- Natural Language Processing (NLP)
- Text Preprocessing
- Tokenization and Lemmatization
- Stopword Removal
- Bag of Words
- Document-Term Matrix
- CountVectorizer
- Latent Dirichlet Allocation
- Unsupervised Machine Learning
- Topic Modeling

---

## 👨‍💻 Author

**Kalyan Uppula**

GitHub: [@kalyanuppula](https://github.com/kalyanuppula)

---

<div align="center">

### ⭐ If you find this project useful, consider giving it a star!

**Built with Python and Natural Language Processing.**

</div>
