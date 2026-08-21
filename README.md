# 🔐 DeFiTail: Detecting DeFi Protocol Exploits Through Cross-Contract Analysis

### Hybrid BERT + GCN Framework for Smart Contract Access-Control Vulnerability Detection

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![BERT](https://img.shields.io/badge/BERT-Transformer-orange.svg)](https://huggingface.co/)
[![GCN](https://img.shields.io/badge/GCN-Graph%20Neural%20Network-purple.svg)](https://arxiv.org/abs/1609.02907)
[![Solidity](https://img.shields.io/badge/Solidity-Smart%20Contracts-363636.svg)](https://soliditylang.org/)

> A deep-learning-based smart contract vulnerability detection system inspired by the **DeFiTail** framework, combining **BERT** and **Graph Convolutional Networks (GCN)** to learn both sequential and structural representations of Solidity smart contracts.

---

## 📌 Overview

Decentralized Finance (DeFi) protocols rely heavily on smart contracts to manage financial assets and execute critical operations. Vulnerabilities in these contracts can allow unauthorized users to manipulate sensitive functionality, potentially resulting in significant financial losses.

Traditional vulnerability detection techniques often analyze smart contracts individually and may struggle to capture the structural relationships and execution patterns that occur across complex contract logic.

This project implements a vulnerability detection pipeline inspired by the **DeFiTail** framework. It focuses on detecting **access control vulnerabilities** by combining two complementary representations of smart contract code:

* **BERT** captures contextual and sequential information from contract source code.
* **GCN** captures structural relationships represented as a graph.
* The learned representations are combined for binary classification into:

  * `SAFE`
  * `VULNERABLE`

### ⚠️ Difference from the Original DeFiTail

The original DeFiTail framework primarily operates on **EVM bytecode and attack paths**.

This implementation instead works with **Solidity (`.sol`) source files**, making it an experimental adaptation of the original approach rather than an exact reproduction.

---

## 🎯 Objectives

The project aims to:

1. Detect access-control vulnerabilities in DeFi smart contracts.
2. Implement a hybrid **BERT + GCN** vulnerability-classification architecture.
3. Construct graph representations from Solidity smart contracts.
4. Learn sequential representations using a pretrained transformer.
5. Learn structural relationships using graph convolution.
6. Combine textual and graph representations for vulnerability classification.
7. Evaluate the model using standard binary-classification metrics.

---

# 🧠 Methodology

The complete pipeline consists of several stages.

```text
                 Solidity Smart Contracts
                           │
                           ▼
                ┌─────────────────────┐
                │ Data Preprocessing  │
                └──────────┬──────────┘
                           │
                 ┌─────────┴─────────┐
                 │                   │
                 ▼                   ▼
        ┌────────────────┐    ┌─────────────────┐
        │ BERT           │    │ Graph           │
        │ Feature        │    │ Construction    │
        │ Extraction     │    │                 │
        └───────┬────────┘    └────────┬────────┘
                │                      │
                ▼                      ▼
        Contextual BERT         Contract Graph
        Representations                │
                                       ▼
                              ┌─────────────────┐
                              │ 2-Layer GCN     │
                              └────────┬────────┘
                                       │
                                       ▼
                               Graph Embeddings
                │                      │
                └──────────┬───────────┘
                           ▼
                  Hybrid Representation
                           │
                           ▼
                 ┌─────────────────────┐
                 │ Binary Classifier   │
                 └──────────┬──────────┘
                            │
                  ┌─────────┴─────────┐
                  ▼                   ▼
                SAFE             VULNERABLE
```

---

# 🔎 Step 1 — Smart Contract Collection

The dataset consists of Solidity smart contracts divided into two categories:

* **SAFE**
* **VULNERABLE**

The project specifically focuses on **Access Control** vulnerabilities.

The repository contains sample contract data under:

```text
sample_data/
```

The preprocessing scripts are responsible for preparing Solidity contracts for graph construction and model training.

---

# 🔄 Step 2 — Data Preprocessing

The project contains multiple preprocessing utilities for preparing smart contracts.

Important scripts include:

```text
convert.py
convert_dataset.py
prepare_data.py
build_graph.py
```

The preprocessing pipeline transforms Solidity contracts into representations suitable for graph construction and deep-learning-based analysis.

```text
.sol files
    │
    ▼
Preprocessing
    │
    ▼
Contract representation
    │
    ▼
Graph construction
    │
    ▼
BERT + GCN input
```

---

# 🕸️ Step 3 — Graph Construction

Smart contracts contain structural relationships between functions, statements, operations, and execution flows.

To capture this structure, the project constructs a graph representation of the contracts.

Each graph consists of:

* **Nodes** representing elements of contract execution/code structure.
* **Edges** representing relationships between those elements.

### Graph Statistics

The generated graph contains approximately:

| Property    |         Value |
| ----------- | ------------: |
| Total Nodes |   **108,079** |
| Total Edges | **8,329,213** |

This graph representation allows the model to learn relationships that cannot be captured by treating Solidity code purely as a sequence of tokens.

---

# 🤗 Step 4 — BERT Feature Extraction

The project uses the pretrained:

```text
bert-base-uncased
```

model to extract contextual representations from smart contract code.

BERT captures relationships between tokens based on their surrounding context.

Conceptually:

```text
Solidity Code
     │
     ▼
Tokenizer
     │
     ▼
BERT
     │
     ▼
Contextual Embeddings
```

This allows the system to learn sequential and contextual patterns associated with vulnerable and safe contracts.

---

# 🧠 Step 5 — Graph Convolutional Network

While BERT captures sequential information, it does not explicitly model the structural relationships between nodes in a contract graph.

A **2-layer Graph Convolutional Network (GCN)** is therefore used to learn structural representations.

```text
Contract Graph
     │
     ▼
GCN Layer 1
     │
     ▼
Hidden Representation
     │
     ▼
GCN Layer 2
     │
     ▼
Graph Representation
```

The GCN aggregates information from neighboring nodes, allowing the model to capture relationships within the contract's structural representation.

---

# 🔗 Step 6 — Hybrid BERT + GCN Classification

The core idea of the project is to combine:

```text
        BERT
         │
         │ Sequential / Contextual Features
         ▼
   ┌───────────────┐
   │               │
   │ Hybrid Model  │
   │               │
   └───────────────┘
         ▲
         │ Structural Features
         │
        GCN
```

The BERT and GCN representations are combined and passed to the classification stage.

The final model predicts:

```text
0 → SAFE
1 → VULNERABLE
```

---

# 📊 Dataset

The implementation uses Solidity source files rather than the EVM bytecode representation used by the original DeFiTail framework.

### Training Dataset

| Class      | Samples |
| ---------- | ------: |
| Vulnerable | **253** |
| Safe       | **216** |
| **Total**  | **469** |

### Testing Dataset

| Class      | Samples |
| ---------- | ------: |
| Vulnerable | **200** |
| Safe       | **204** |
| **Total**  | **404** |

### Vulnerability Category

The current implementation focuses on:

```text
Access Control
```

---

# ⚙️ Training Configuration

The model was trained using the following configuration:

| Parameter          | Value               |
| ------------------ | ------------------- |
| BERT Model         | `bert-base-uncased` |
| Batch Size         | `16`                |
| Epochs             | `100`               |
| BERT Learning Rate | `2 × 10⁻⁶`          |
| GCN Learning Rate  | `1 × 10⁻⁴`          |
| GCN Layers         | `2`                 |
| Hidden Dimension   | `200`               |
| Dropout            | `0.5`               |

---

# 🚀 Training

The main training script is:

```text
train_bert_gcn.py
```

Example training command:

```bash
python train_bert_gcn.py \
    --dataset np_Access_Control \
    --batch_size 16 \
    --gcn_lr 0.0001 \
    --bert_lr 2e-06 \
    --bert_init bert-base-uncased \
    --m 1 \
    --nb_epochs 100 \
    --checkpoint_dir checkpt_sol
```

The trained checkpoint is stored in the specified checkpoint directory.

---

# 🧪 Evaluation

The evaluation pipeline processes unseen Solidity smart contracts through the same representation-learning pipeline used during training.

```text
Test Solidity Contract
          │
          ▼
     Preprocessing
          │
          ▼
    Graph Generation
          │
          ├──────────────┐
          ▼              ▼
        BERT            GCN
          │              │
          └──────┬───────┘
                 ▼
          Hybrid Features
                 │
                 ▼
          Classification
                 │
          ┌──────┴──────┐
          ▼             ▼
        SAFE       VULNERABLE
```

Evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

---

# 📈 Results

The final evaluated model achieved:

| Metric        |      Score |
| ------------- | ---------: |
| **Accuracy**  | **75.50%** |
| **Precision** | **78.38%** |
| **Recall**    | **71.08%** |
| **F1-Score**  | **74.55%** |

### Confusion Matrix

```text
                 Predicted
                SAFE  VULNERABLE

Actual SAFE      160      40

Actual VULNERABLE 59     145
```

Or:

```text
[[160, 40],
 [ 59, 145]]
```

### Interpretation

The model correctly identified:

* **160** safe contracts.
* **145** vulnerable contracts.

It produced:

* **40 false positives** — safe contracts classified as vulnerable.
* **59 false negatives** — vulnerable contracts classified as safe.

The precision of **78.38%** indicates that a substantial proportion of contracts classified as vulnerable were actually vulnerable.

The recall of **71.08%** also shows that the model successfully identified a majority of vulnerable samples, although some vulnerable contracts were missed.

---

# 🔬 Why Does This Differ From the Original DeFiTail?

This implementation should be considered an **adaptation inspired by DeFiTail**, rather than an exact reproduction.

Several factors contribute to the difference in results.

### 1. Solidity Source Code Instead of EVM Bytecode

The original framework primarily works with EVM bytecode.

This implementation uses:

```text
Solidity (.sol)
```

Source code contains additional syntax, comments, declarations, and high-level constructs that can introduce more complexity into the generated representations.

---

### 2. Larger Graph Complexity

The Solidity-based representation generated a graph with:

```text
108,079 nodes
8,329,213 edges
```

This significantly increases the computational and learning complexity compared with a more compact representation.

---

### 3. Smaller Dataset

The implementation uses a relatively small dataset compared with the much larger datasets used in the original research.

A larger and more diverse dataset could improve generalization.

---

### 4. Limited Vulnerability Scope

The current implementation focuses specifically on:

```text
Access Control
```

rather than attempting to detect a broad range of DeFi vulnerabilities.

---

### 5. Reproduction Constraints

The original implementation contains specialized preprocessing, datasets, attack-path representations, and tuning procedures that are difficult to reproduce exactly.

Therefore, differences in preprocessing and representation can have a significant effect on the final performance.

---

# 🗂️ Repository Structure

```text
DeFiTail/
│
├── data/
│
├── model/
│
├── sample_data/
│
├── utils/
│
├── build_graph.py
├── convert.py
├── convert_dataset.py
├── finetune_bert.py
├── prepare_data.py
├── t_sol2.py
├── test_code.py
├── test_sol.py
├── train_bert_gcn.py
│
├── .gitignore
└── README.md
```

### Important Files

| File                 | Purpose                            |
| -------------------- | ---------------------------------- |
| `train_bert_gcn.py`  | Main BERT + GCN training pipeline  |
| `build_graph.py`     | Constructs graph representations   |
| `convert.py`         | Contract representation/conversion |
| `convert_dataset.py` | Dataset-level preprocessing        |
| `prepare_data.py`    | Data preparation                   |
| `finetune_bert.py`   | BERT fine-tuning                   |
| `test_code.py`       | Testing utilities                  |
| `test_sol.py`        | Solidity testing/evaluation        |
| `t_sol2.py`          | Solidity processing utility        |
| `data/`              | Processed/data-related resources   |
| `model/`             | Model-related components           |
| `utils/`             | Supporting utilities               |
| `sample_data/`       | Sample smart contracts             |

---

# 🛠️ Technologies Used

### Programming

* Python 3.10
* Solidity

### Deep Learning

* PyTorch
* Hugging Face Transformers
* BERT
* Graph Convolutional Networks

### Graph Processing

* DGL
* NetworkX

### Smart Contract Analysis

* Solidity tooling
* EVM-related preprocessing utilities
* Smart contract graph construction

### Data Science

* NumPy
* Pandas
* Scikit-learn

---

# 💻 Environment

The implementation was developed and evaluated in a GPU-based Linux environment.

A GPU is strongly recommended because graph construction and BERT-based processing can be computationally expensive.

The model can be adapted to other CUDA-compatible environments depending on the installed PyTorch and DGL versions.

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/vaishnavi0950/DeFiTail.git
cd DeFiTail
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

### Linux / macOS

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install the required dependencies according to the project environment.

> **Note:** Graph-learning libraries such as DGL can require a version compatible with your installed PyTorch and CUDA versions.

---

# 🔐 Security Scope

The current implementation is designed specifically to study **access-control vulnerability detection** in smart contracts.

It should **not** be treated as a replacement for:

* Professional smart-contract audits
* Formal verification
* Static analysis tools
* Dynamic security testing
* Manual security review

The predictions should be interpreted as research outputs rather than definitive security guarantees.

---

# 🚧 Limitations

Current limitations include:

* Relatively small dataset.
* Focus on a single vulnerability category.
* Solidity source-code representation rather than EVM bytecode.
* High graph complexity.
* Limited cross-contract behavioral modeling compared with the original framework.
* No guarantee that every real-world exploit will be detected.
* Performance may vary significantly with preprocessing and graph-construction strategies.
* The current implementation is primarily a research prototype.

---

# 🔮 Future Work

Potential improvements include:

* [ ] Expand the dataset to thousands of smart contracts.
* [ ] Support multiple vulnerability categories.
* [ ] Incorporate EVM bytecode representations.
* [ ] Improve cross-contract graph construction.
* [ ] Model explicit inter-contract call relationships.
* [ ] Add attention mechanisms to the graph model.
* [ ] Experiment with Graph Attention Networks (GAT).
* [ ] Fine-tune BERT specifically on Solidity source code.
* [ ] Perform extensive hyperparameter optimization.
* [ ] Add explainability for vulnerable predictions.
* [ ] Compare against traditional static-analysis tools.
* [ ] Evaluate on additional real-world DeFi contracts.
* [ ] Develop a contract-level vulnerability explanation system.

---

# 📚 Research Inspiration

This project is inspired by the **DeFiTail** research framework for detecting DeFi protocol exploits through cross-contract analysis.

The implementation adapts the core idea of combining language-model representations with graph-based structural representations while using Solidity source code as the primary input.

---

# 👩‍💻 Author

**Vaishnavi Reddy**

B.Tech — Computer Science and Engineering
Indian Institute of Technology Patna

---

# ⭐ Acknowledgements

This project builds upon research and open-source technologies in:

* Transformer-based language modeling
* Graph neural networks
* Smart contract analysis
* DeFi security
* Vulnerability detection

---

# 📄 Disclaimer

This project is intended for **educational and research purposes**.

A `SAFE` prediction does **not** guarantee that a smart contract is free from vulnerabilities. Similarly, a `VULNERABLE` prediction should be independently verified using appropriate security-analysis techniques.

---

## 🔗 Repository

**GitHub:**
https://github.com/vaishnavi0950/DeFiTail

