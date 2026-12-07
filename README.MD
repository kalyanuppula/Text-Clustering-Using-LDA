
# NLP Topic Modeling using Latent Dirichlet Allocation (LDA)

## Project Overview

This project implements an unsupervised Natural Language Processing (NLP) pipeline to discover hidden topics from news articles using Latent Dirichlet Allocation (LDA).

The NPR news dataset is processed using text preprocessing techniques such as regular expression cleaning, lowercase conversion, stopword removal, and lemmatization. The cleaned text is converted into numerical features using CountVectorizer.

Finally, the LDA model identifies four hidden topics and assigns each news article to its most probable topic.

## Objectives

- Perform text preprocessing on news articles.
- Convert unstructured text into numerical features.
- Discover hidden topics using LDA.
- Assign topic groups to news articles.
- Extract the top keywords associated with each topic.

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- PyTorch
- Jupyter Notebook

## Dataset

**Dataset:** NPR News Dataset (`npr.csv`)

The dataset contains news articles from NPR and is used to discover topics through unsupervised learning.

## NLP Techniques

- Text Cleaning using Regular Expressions
- Lowercase Conversion
- Tokenization
- Stopword Removal
- Lemmatization
- Bag of Words
- CountVectorizer
- Topic Modeling

## Machine Learning Algorithm

### Latent Dirichlet Allocation (LDA)

LDA is a probabilistic unsupervised learning algorithm used for topic modeling.

In this project:
- `n_components=4` is used to discover four topics.
- Each document is represented by a probability distribution over topics.
- Each topic is represented by a distribution over words.
- The most probable topic is assigned to each article.

## Project Workflow

1. Load the NPR dataset using Pandas.
2. Inspect the dataset.
3. Clean the article text using Regular Expressions.
4. Convert text to lowercase.
5. Remove English stopwords.
6. Apply lemmatization.
7. Create a cleaned text corpus.
8. Convert text into a Document-Term Matrix using CountVectorizer.
9. Train the LDA model.
10. Generate topic probabilities for each article.
11. Assign topic groups using `argmax()`.
12. Extract the top 10 keywords for each topic.

## Project Structure

```text
NLP-Topic-Modeling-LDA/
│
├── Text_Clustering_nlp.ipynb
├── npr.csv
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/kalyanuppula/Text-Clustering-Using-LDA.git
```

Navigate to the project directory:

```bash
cd NLP-Topic-Modeling-LDA
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the required NLTK datasets:

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
```

## Results

The LDA model discovers four topics from the news articles.

The project:
- Generates topic probability distributions for documents.
- Assigns a topic group to each article.
- Displays the top 10 keywords for each topic.

The discovered topics can be interpreted by examining their representative keywords.

## Future Improvements

- Optimize the number of topics using topic coherence.
- Visualize topics using pyLDAvis.
- Improve text preprocessing.
- Implement topic labeling.
- Build an interactive application using Streamlit.

## Author

Kalyan Uppula
