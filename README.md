# CiteCheck — Evidence-Grounded Fact Verification

**Verify claims. Retrieve evidence. Generate explainable verdicts.**

CiteCheck is an evidence-grounded fact verification system that checks factual claims against a large-scale Wikipedia knowledge base. It combines **hybrid information retrieval, NLP, and Large Language Models (LLMs)** to determine whether a claim is supported, refuted, or lacks sufficient evidence.

Unlike a claim-only language model, CiteCheck retrieves relevant evidence and provides citations to the exact sentences used to support its verdict.

**Live Demo:** https://huggingface.co/spaces/paravi/citecheck

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Dataset and Processing](#dataset-and-processing)
- [Retrieval Pipeline](#retrieval-pipeline)
- [Verdict Generation](#verdict-generation)
- [Evaluation and Results](#evaluation-and-results)
- [Error Analysis](#error-analysis)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Demo](#demo)

---

## Overview

Misinformation and unsupported claims are difficult to identify without reliable evidence. CiteCheck addresses this problem by building a scalable fact-verification pipeline over **5.4 million Wikipedia pages containing approximately 25.2 million sentences**.

Given a factual claim, the system retrieves relevant passages, identifies supporting or contradicting evidence, and uses an LLM to generate a structured verdict.

Each prediction belongs to one of three categories:

| Verdict | Meaning |
|---|---|
| **Supported** | Retrieved evidence supports the claim. |
| **Refuted** | Retrieved evidence contradicts the claim. |
| **Not Enough Information** | Available evidence is insufficient to determine the claim's validity. |

The system is evaluated using the FEVER fact-verification benchmark.

## Key Features

- **Large-scale knowledge processing:** Processes 5.4 million Wikipedia pages and extracts 25.2 million sentences.
- **Hybrid retrieval:** Combines dense vector search using FAISS with lexical retrieval using BM25.
- **Evidence reranking:** Uses a cross-encoder to identify the most relevant evidence sentences.
- **LLM-based verification:** Generates evidence-grounded verdicts using Qwen2.5-7B-Instruct.
- **Source citations:** Returns references to the exact evidence sentences used in verification.
- **Scalable data pipeline:** Uses PySpark for distributed data processing and MapReduce-style document-frequency computation.
- **Quantized inference:** Uses 4-bit NF4 quantization to reduce model memory requirements.

## How It Works

The verification process follows these steps:

1. **Claim Input:** The user submits a factual statement.
2. **Candidate Retrieval:** FAISS dense retrieval and BM25 lexical retrieval independently identify potentially relevant Wikipedia passages.
3. **Rank Fusion:** Reciprocal Rank Fusion combines the retrieval results.
4. **Evidence Reranking:** A cross-encoder reranks candidate sentences based on their relevance to the claim.
5. **Verdict Generation:** The LLM evaluates the claim against the retrieved evidence.
6. **Citation Validation:** The output is checked to ensure that cited evidence corresponds to retrieved sentences.
7. **Final Output:** The system returns a verdict along with supporting evidence.

## System Architecture

```text
             User Claim
                 |
                 v
        Query Processing
                 |
          +------+------+
          |             |
          v             v
     FAISS Search    BM25 Search
          |             |
          +------+------+
                 |
                 v
     Reciprocal Rank Fusion
                 |
                 v
       Cross-Encoder Reranking
                 |
                 v
       Top Evidence Sentences
                 |
                 v
        LLM-Based Verification
                 |
                 v
         Citation Validation
                 |
                 v
       Structured JSON Output
                 |
       +---------+---------+
       |         |         |
       v         v         v
   Supported  Refuted  Not Enough
                        Information
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Large-Scale Processing | PySpark |
| Data Storage | Parquet |
| Dense Retrieval | FAISS |
| Embedding Model | all-MiniLM-L6-v2 |
| Lexical Retrieval | BM25 |
| Retrieval Fusion | Reciprocal Rank Fusion |
| Evidence Reranking | MS MARCO Cross-Encoder |
| Language Model | Qwen2.5-7B-Instruct |
| Model Quantization | 4-bit NF4 |
| Evaluation Dataset | FEVER |
| Deployment | Hugging Face Spaces |

## Dataset and Processing

CiteCheck uses the Wikipedia corpus and the FEVER fact-verification dataset.

### Wikipedia Knowledge Base

The data-processing pipeline handles:

- 5.4 million Wikipedia pages.
- Approximately 7.6 GB of raw Wikipedia data.
- 25.2 million extracted sentences.
- Text cleaning, tokenization, and sentence extraction.
- Partitioned and sorted Parquet storage.

The PySpark pipeline processes the Wikipedia dump in approximately **312 seconds**.

A custom offset-based approach is used for sentence identification rather than relying on a single-partition global row-number operation.

### FEVER Dataset

The FEVER dataset contains 165,447 claims labeled as Supported, Refuted, or Not Enough Information.

It is used to evaluate the system's fact-verification performance.

## Retrieval Pipeline

CiteCheck uses a hybrid retrieval strategy to improve evidence discovery.

### 1. Dense Retrieval — FAISS

- Uses the `all-MiniLM-L6-v2` sentence embedding model.
- Converts claims and passages into vector representations.
- Uses a compressed FAISS IVF-PQ index for efficient similarity search.
- Applies exact reranking to improve candidate selection.

The compressed index achieves approximately **26.5× compression**.

### 2. Lexical Retrieval — BM25

BM25 identifies passages based on lexical relevance and term frequency.

This complements dense retrieval by capturing important keyword matches that semantic search may miss.

### 3. Reciprocal Rank Fusion

The results from FAISS and BM25 are combined using Reciprocal Rank Fusion (RRF), producing a unified candidate ranking.

### 4. Cross-Encoder Reranking

A cross-encoder based on the MS MARCO model reranks retrieved sentences by jointly evaluating the claim and candidate evidence.

This helps prioritize the most relevant evidence for the final verification stage.

## Verdict Generation

The retrieved evidence is passed to **Qwen2.5-7B-Instruct**, which evaluates the claim and generates a structured response.

The model is run using 4-bit NF4 quantization on a Kaggle NVIDIA T4 GPU.

The output follows a strict JSON structure containing:

- Verification verdict.
- Relevant evidence.
- Evidence citations.
- Explanation of the decision.

The system validates citations against retrieved evidence to reduce unsupported references.

**Note:** The hosted demo uses a Groq-hosted LLM rather than the exact quantized model used in the evaluation pipeline.

## Evaluation and Results

CiteCheck was evaluated on a balanced sample of 1,000 FEVER claims.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | **87.9%** |
| FEVER Score | **68.7%** |
| Hybrid Page Recall@20 | **83.5%** |
| Evidence Recall@5 | **77.1%** |
| Wikipedia Pages Processed | **5.4 million** |
| Sentences Extracted | **25.2 million** |
| Data Processing Time | **312 seconds** |
| FAISS Index Compression | **26.5×** |

### Baseline Comparison

| Approach | Accuracy |
|---|---:|
| Claim-only baseline | 75.8% |
| Same language model without retrieved evidence | 77.9% |
| **CiteCheck with evidence retrieval** | **87.9%** |

The results indicate that incorporating retrieved evidence improves verification performance compared with the claim-only and no-evidence baselines under the same evaluation setup.

## Error Analysis

An error analysis of verifiable claims identified two major sources of failure:

| Error Category | Share |
|---|---:|
| Retrieval Failures | 46% |
| Reasoning Failures | 54% |

- **Retrieval failures:** The system fails to retrieve the evidence needed to verify a claim.
- **Reasoning failures:** Relevant evidence is retrieved, but the model interprets it incorrectly or produces an incorrect verdict.

This analysis highlights the importance of improving both retrieval quality and evidence-based reasoning.

## Limitations

- The Wikipedia corpus is based on a 2017 snapshot and may not reflect recent information.
- Evaluation was conducted on a balanced sample of 1,000 FEVER claims.
- The compressed FAISS index may introduce some information loss.
- A multi-node Spark cluster was not tested.
- The hosted demo uses a different LLM configuration from the evaluation pipeline.
- Performance on the FEVER benchmark does not guarantee equivalent accuracy on arbitrary real-world claims.

## Future Improvements

Potential improvements include:

- Updating the knowledge base with more recent and diverse sources.
- Improving retrieval recall through better embeddings and indexing strategies.
- Reducing reasoning errors through improved evidence-grounded prompting.
- Expanding evaluation to larger and more diverse datasets.
- Testing distributed processing on a multi-node Spark cluster.
- Exploring more efficient local LLM inference.
- Improving citation validation and confidence estimation.

## Demo

Try CiteCheck here:

**[Launch CiteCheck on Hugging Face Spaces](https://huggingface.co/spaces/paravi/citecheck)**

Submit a factual claim and receive a Supported, Refuted, or Not Enough Information verdict with retrieved evidence.

---

## Author

**Paravi Bhatia**

GitHub: [Add your GitHub profile link]

Project Demo: https://huggingface.co/spaces/paravi/citecheck

---

*Built as an exploration of large-scale data processing, information retrieval, NLP, and evidence-grounded LLM applications.*
