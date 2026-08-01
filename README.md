# Federated Learning with Flower

(New updated) This repository is organised as a **progressive exploration of Federated Learning (FL)** using the **Flower framework**, starting from basic client–server communication and extending to full FL pipelines, including **secure and privacy-preserving implementations**.

---

## Folder Structure

### 1. `FlowerBasics`

Introductory examples demonstrating the **core mechanics of Flower** without implementing machine learning.

#### Characteristics
- Simple client–server communication
- Exchange of numbers, arrays, and basic data structures
- No model training or aggregation logic

#### Purpose
- Understand how Flower handles:
  - Client registration
  - Parameter exchange
  - Rounds and orchestration
- Serves as a foundation before introducing ML models and FL logic

---

### 2. `FlowerFL`

Full **Federated Learning implementations** using Flower across multiple machine learning models and data-partitioning strategies.

#### Models Implemented
- Neural Networks (NN)
- Logistic Regression
- Decision Trees

#### Federated Settings
- **Horizontal FL (HFL)**
- **Vertical FL (VFL)**
- **Combined FL (HFL + VFL)**

#### Characteristics
- Server holds **no training data**
- Clients perform local computation
- Server coordinates aggregation and message passing
- Multiple design choices explored based on:
  - Feature ownership
  - Label (output) ownership
  - Model architecture

#### Purpose
- Research-oriented implementations
- Benchmarking different FL paradigms
- Studying behaviour differences across models and data distributions

---

### 3. `SecureFlowerFL`

Secure and privacy-enhanced Federated Learning implementations focused on **defending against Gradient Inversion Attacks (GIA)**.

#### Models Implemented
- Neural Networks only

#### Federated Settings
- Horizontal FL
- Vertical FL
- Combined FL

#### Security Techniques
- Encryption
- Masking

#### Characteristics
- Designed to prevent reconstruction of private training data
- Secure exchange of activations and gradients
- Server remains honest-but-curious

#### Purpose
- Study privacy leakage in FL
- Evaluate effectiveness of defense strategies against GIA
- Provide secure FL baselines for NN-based models

---

### 4. `NectarImplementation`

This folder contains the documentation and resources to implement FL on Nectar addressing the challenges of communication burden.

---

## Summary

| Folder          | Focus Area | Models | Security |
|-----------------|-----------|--------|----------|
| FlowerBasics    | Flower fundamentals | None | No |
| FlowerFL        | Federated Learning | NN, LR, DT | No |
| SecureFlowerFL  | Secure FL | NN | Yes |
| NectarImplementation  | Communication  | NN, LR, DT | Yes |

---

## Overall Objective

This repository provides a **layered learning and research framework** to:
- Understand Flower from first principles
- Implement and compare FL paradigms
- Analyse privacy risks in FL
- Design and evaluate secure FL systems

It is intended for **research, experimentation, and educational purposes** in federated and privacy-preserving machine learning.

---
