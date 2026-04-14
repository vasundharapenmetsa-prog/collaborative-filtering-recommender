# Collaborative Filtering Recommendation System

Built a matrix factorization-based recommendation system using PyTorch embeddings to predict user-item ratings, implementing the core algorithm behind platforms like Netflix and Spotify.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

---

## Business Problem

Recommendation systems are the backbone of modern digital platforms — they power Netflix's "You Might Also Like," Amazon's "Customers Also Bought," and Spotify's Discover Weekly. This project implements **collaborative filtering**, which predicts a user's preference for an item based on the preferences of similar users, without needing to know anything about the items themselves.

## Methodology

### 1. Collaborative Filtering Approach
- Implemented **matrix factorization** to decompose the sparse user-item ratings matrix into low-dimensional latent factor representations
- Each user and item is represented as a dense embedding vector in learned latent space

### 2. Model Architecture (PyTorch)
- **User embeddings** and **item embeddings** learned jointly during training
- Dot product of user and item vectors produces predicted rating
- Added bias terms for both users and items to capture individual tendencies
- Trained with MSE loss and Adam optimizer

### 3. Training & Evaluation
- Split data into training and validation sets
- Monitored training loss and validation RMSE across epochs
- Evaluated recommendation quality through predicted vs. actual rating comparison

### 4. Analysis
- Explored learned embedding space to understand latent preference dimensions
- Analyzed which user-item pairs the model struggled with most (cold start, sparse ratings)

## Project Structure

```
collaborative-filtering-recommender/
|-- notebooks/
|   |-- collaborative_filtering.ipynb
|-- reports/
|   |-- team_writeup.pdf
|-- README.md
```

## Tools Used

**Language:** Python
**Framework:** PyTorch (nn.Embedding, nn.Module)
**Libraries:** pandas, numpy, matplotlib
**Techniques:** Matrix Factorization, Embedding Learning, Collaborative Filtering
**Domain:** Recommendation Systems, Personalization

## Key Takeaways

- Collaborative filtering is elegant in its simplicity — it requires zero feature engineering on items, relying entirely on user behavior patterns
- The quality of recommendations degrades sharply for users and items with few interactions (the **cold start problem**), which is why hybrid approaches combining collaborative and content-based filtering are used in production
- Embedding representations learned through matrix factorization capture meaningful latent factors that can be interpreted as implicit preferences (e.g., genre preference, complexity tolerance)

---

*Duke University — MQM Program | Modern Analytics (Deep Learning)*
