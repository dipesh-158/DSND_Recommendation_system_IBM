# Recommendation System Project: IBM Watson Studio

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [File Descriptions](#file-descriptions)
4. [Installation](#installation)
5. [Methodology](#methodology)
6. [Results](#results)
7. [Licensing and Acknowledgements](#licensing-and-acknowledgements)

## Project Overview

This project builds a recommendation engine for articles on the IBM Watson Studio platform. Users on the platform interact with articles, datasets, notebooks, and other AI/ML assets. The goal is to analyze these user-article interactions and recommend new articles that users are likely to engage with, personalizing the experience for each user.

Four different recommendation approaches are implemented and compared, ranging from simple popularity-based methods to machine learning techniques like matrix factorization.

## Problem Statement

Given a dataset of user-article interactions on the IBM Watson Studio platform (with no explicit ratings), build a system that can:

- Recommend the most popular articles to any user (cold-start solution).
- Find users with similar reading patterns and recommend articles based on what similar users have read.
- Cluster articles by title content and recommend articles from the same topic group.
- Use matrix factorization (SVD) to discover latent features in the interaction data and recommend articles with similar latent representations.

## File Descriptions

```
dsnd-recommendation-systems-project/
├── starter/
│   ├── data/
│   │   └── user-item-interactions.csv   # Raw interaction data (45,993 interactions)
│   ├── Recommendations_with_IBM.ipynb   # Main project notebook with all implementations
│   ├── project_tests.py                 # Unit tests provided by Udacity
│   ├── top_5.p                          # Pickle file for testing top 5 articles
│   ├── top_10.p                         # Pickle file for testing top 10 articles
│   ├── top_20.p                         # Pickle file for testing top 20 articles
│   └── README.md                        # Starter README
├── CODEOWNERS
├── LICENSE.txt
└── README.md                            # This file
```

**Dataset summary:**

- **45,993** user-article interactions
- **5,149** unique users
- **714** unique articles
- No explicit ratings — interactions are binary (read or not read)

## Installation

This project uses Python 3.x. Install the required libraries with:

```bash
pip install pandas numpy matplotlib scikit-learn
```

To run the notebook:

```bash
cd starter
jupyter notebook Recommendations_with_IBM.ipynb
```

Run all cells in order. All test assertions should pass.

## Methodology

### Part I — Exploratory Data Analysis

Explored the interaction dataset to understand user behavior and article popularity. Key findings include that 50% of users interact with 3 or fewer articles, while the most active user read 364 articles. The most popular article was viewed 937 times. The interaction data is highly skewed — most users have very few interactions and most articles receive very few reads.

### Part II — Rank-Based Recommendations

Built a simple recommendation function that returns the most popular articles by total interaction count. This serves as the baseline approach and is especially useful for new users who have no interaction history (cold-start problem).

### Part III — User-User Collaborative Filtering

Constructed a binary user-item interaction matrix (5,149 × 714) and computed pairwise cosine similarity between users. For a given user, the system finds the most similar users and recommends articles those neighbors have read that the target user has not. An improved version ranks neighbors by similarity first, then by total number of interactions, and ranks candidate articles by popularity to produce more consistent recommendations.

### Part IV — Content-Based Recommendations

Applied TF-IDF vectorization to article titles, reduced dimensionality with Latent Semantic Analysis (TruncatedSVD to 50 components), and clustered articles into 50 groups using KMeans. For a given article, the system finds all articles in the same cluster and ranks them by popularity. This approach works independently of user history and can recommend articles for any known article.

### Part V — Matrix Factorization (SVD)

Performed Singular Value Decomposition on the user-item matrix using TruncatedSVD. Evaluated accuracy, precision, and recall across 10–700 latent features. Since the matrix is ~99% sparse, accuracy and precision reach near-perfect values quickly while recall climbs gradually. Using 200 latent features, computed cosine similarity between article vectors in the latent space to find similar articles. Discussed limitations of evaluating on training data and the need for train/test splits.

## Results

| Approach | Strengths | Limitations |
|---|---|---|
| Rank-Based | Simple, works for all users including new ones | Not personalized |
| Collaborative Filtering | Personalized based on similar users' behavior | Cannot handle new users (cold-start); computationally expensive at scale |
| Content-Based (KMeans + TF-IDF) | Works with article metadata alone; handles cold-start for articles | Limited by title text quality; ignores user preferences |
| Matrix Factorization (SVD) | Captures latent interaction patterns; scalable | Evaluation on training data is misleading; sparse matrix limits generalization |

A production system would ideally combine these approaches: rank-based for brand-new users, collaborative filtering for active users, content-based for surfacing topically similar articles, and matrix factorization for discovering non-obvious patterns. Proper evaluation would require a train/test split or online A/B testing.

## Licensing and Acknowledgements

- This project is part of the [Udacity Data Science Nanodegree](https://www.udacity.com/course/data-scientist-nanodegree--nd025).
- The dataset is provided by [IBM Watson Studio](https://www.ibm.com/watson-studio).
- Licensed under the terms included in `LICENSE.txt`.
