# 🧠 Self-Pruning Neural Network with Sigmoid Gating

## 📌 Overview
This project implements a self-pruning neural network where each weight is controlled by a learnable gate parameter.

The model learns:
- Weights (for prediction)
- Gates (to decide which connections to prune)

This enables automatic pruning during training.

---

## 🚀 Core Idea

Each weight is modified as:

W' = W × sigmoid(G)

Where:
- W = original weight  
- G = gate score  
- sigmoid(G) = value between 0 and 1  

If gate ≈ 0 → weight removed  
If gate ≈ 1 → weight kept  

---

## 🏗️ Model Architecture

Input (3072)
   ↓
PrunableLinear (128)
   ↓
ReLU
   ↓
PrunableLinear (64)
   ↓
ReLU
   ↓
PrunableLinear (10)
   ↓
Output (10 classes)

---

## 🔄 Training Flow

```mermaid
flowchart TD
    A[Input Image] --> B[Flatten]
    B --> C[Layer 1 + Sigmoid Gating]
    C --> D[ReLU]
    D --> E[Layer 2 + Sigmoid Gating]
    E --> F[ReLU]
    F --> G[Layer 3 + Sigmoid Gating]
    G --> H[Output Scores]
    H --> I[Cross Entropy Loss]
    C --> J[Sparsity Loss]
    E --> J
    G --> J
    I --> K[Total Loss]
    J --> K
    K --> L[Backpropagation]
```
---

## ⚙️ Loss Function

Total Loss = CrossEntropyLoss + λ × SparsityLoss

SparsityLoss = (1/N) × sum(sigmoid(G))

This encourages gate values to move toward 0, effectively pruning unnecessary weights.

---

## 📊 Results

Lambda | Accuracy | Sparsity
-------|----------|---------
0.001  | High     | Low
0.01   | Medium   | Medium
0.05   | Lower    | High

---

## 📉 Trade-off

```mermaid
graph LR
    A[Low Lambda] --> B[High Accuracy]
    A --> C[Low Sparsity]
    D[High Lambda] --> E[Lower Accuracy]
    D --> F[High Sparsity]
```
---

## 🔍 Layer-wise Insight

- Early layers retain more connections  
- Deeper layers prune more aggressively  
- Indicates redundancy in deeper features  

---

## 📈 Gate Behavior

- Many gates move toward 0 → pruned  
- Some remain near 1 → important connections  

---

## 💡 Key Insights

- Sigmoid gating enables differentiable pruning  
- L1 sparsity reduces model size  
- There is a clear trade-off between accuracy and sparsity  

---

## ⚠️ Limitations

- Sigmoid does not produce exact zero  
- Pruning is approximate  
- Can be improved using:
  - Hard thresholding
  - L0 regularization  

---

## 🚀 Applications

- Model compression  
- Edge devices (mobile, IoT)  
- Faster inference systems  

---

## 🧠 Conclusion

This project demonstrates how neural networks can:
- Learn efficiently  
- Remove unnecessary connections  
- Maintain performance while reducing complexity  

---


## 📂 How to Run

pip install torch torchvision matplotlib  
python your_script.py  

---

## 🏁 Final Thought

Deep Learning → Efficient AI Systems

---


## AUTHOR

SPARSH GUPTA
COMPUTER SCIENCE ENGINEER
