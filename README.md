# Adding AI to Your Online Store (E-Commerce NLP & Recommender Suite)

A three-module **Applied NLP & Deep Learning Suite** for E-Commerce built with **Hugging Face Transformers**, **PyTorch**, and **Sentence-Transformers**, covering **Customer Sentiment Analysis**, **Semantic Product Recommendations**, and a **Fine-Tuned Store Q&A Chatbot**.

---

## Suite Architecture

```mermaid
flowchart TD
    EC[E-Commerce AI Suite]

    EC --> M1[1. Customer Feedback Analysis]
    M1 --> M1A[Fine-Tuned RoBERTa-base<br/>RobertaForSequenceClassification]
    M1 --> M1B[Pretrained Benchmark<br/>cardiffnlp/twitter-roberta-base-sentiment]

    EC --> M2[2. Semantic Product Recommendations]
    M2 --> M2A[Flipkart Catalog + Spec Parser]
    M2A --> M2B[SentenceTransformer: all-mpnet-base-v2]
    M2B --> M2C[Cosine Similarity Top-N Retrieval]

    EC --> M3[3. E-Commerce Support Chatbot]
    M3 --> M3A[Store FAQ Dataset: estore_qa.csv]
    M3A --> M3B[Fine-Tuned GPT-2 Causal LM<br/>AutoModelForCausalLM]
```

---

## Modules Included

### 1. Customer Feedback Sentiment Analysis (`CustomerFeedbackAnalysis/`)
- **Notebooks:** `CustomerFeedbackAnalysis.ipynb`, `UseModel.ipynb`, `UsePretrainedModel.ipynb`
- **Dataset:** `ProductsReviews.zip`
- **Highlights:**
  - Fine-tunes **`roberta-base`** (`RobertaForSequenceClassification`) with Hugging Face `Trainer` on customer product reviews and saves reusable model/tokenizer artifacts.
  - Evaluates and compares fine-tuned performance against the pretrained **`cardiffnlp/twitter-roberta-base-sentiment`** checkpoint.
  - Includes a standalone inference notebook (`UseModel.ipynb`) for classifying unseen customer reviews.

### 2. Semantic Product Recommendation Engine (`ProductRecommendations/`)
- **Notebooks:** `product_rec.ipynb`, `product_rec_UseModel.ipynb`
- **Dataset:** `flipkart_com-ecommerce_sample.zip`
- **Highlights:**
  - Parses nested product specifications (`key => value` regex extraction) and combines titles, descriptions, and attributes into rich product text representations.
  - Encodes the catalog into dense vectors using **`sentence-transformers/all-mpnet-base-v2`** and persists `embeddings.npy`.
  - Performs fast **cosine similarity** search (`get_products`) returning the top-`N` semantically matching products for any natural-language query (e.g., *"bluetooth wireless headphones"*).

### 3. E-Commerce Q&A Chatbot (`chatbot/`)
- **Notebooks:** `chabot-1.ipynb` (Training), `chatbot-2.ipynb` (Inference)
- **Dataset:** `estore_qa.csv` / `estore_qa.zip`
- **Highlights:**
  - Fine-tunes **`gpt2`** (`AutoModelForCausalLM`) using `DataCollatorForLanguageModeling` and Hugging Face `Trainer` on store customer-service Q&A pairs.
  - Answers common customer inquiries (shipping, physical store locations, order policies) via `answer_question()`.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Transformer Models** | `roberta-base`, `cardiffnlp/twitter-roberta-base-sentiment`, `gpt2` |
| **Semantic Embeddings** | `sentence-transformers` (`all-mpnet-base-v2`), `scikit-learn` (`cosine_similarity`) |
| **Training & Data** | PyTorch, Hugging Face `transformers`, `datasets`, `pandas`, `numpy` |

---

## Project Structure

```text
Adding-artificial-intelligence-to-your-online-store/
├── CustomerFeedbackAnalysis/
│   ├── CustomerFeedbackAnalysis.ipynb   # Fine-tune RoBERTa-base on product reviews
│   ├── UseModel.ipynb                   # Inference with saved fine-tuned model
│   ├── UsePretrainedModel.ipynb         # Pretrained Twitter-RoBERTa sentiment benchmark
│   └── ProductsReviews.zip
├── ProductRecommendations/
│   ├── product_rec.ipynb                # Catalog parsing & all-mpnet-base-v2 embedding build
│   ├── product_rec_UseModel.ipynb       # Real-time cosine-similarity product search
│   └── flipkart_com-ecommerce_sample.zip
├── chatbot/
│   ├── chabot-1.ipynb                   # Fine-tune GPT-2 on store FAQ dataset
│   ├── chatbot-2.ipynb                  # Load checkpoint & run Q&A inference
│   ├── estore_qa.csv
│   └── estore_qa.zip
└── README.md
```

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/ZiadAdelKhalifa/Adding-artificial-intelligence-to-your-online-store.git
cd Adding-artificial-intelligence-to-your-online-store
```

### 2. Install Dependencies

```bash
pip install torch transformers datasets sentence-transformers scikit-learn pandas numpy jupyter
```

### 3. Run Any Module

Open the training and inference notebooks for your chosen module in **Google Colab** (GPU recommended for RoBERTa/GPT-2 fine-tuning) or **Jupyter Lab**, update `working_folder` to your local/Drive directory, and execute all cells.
