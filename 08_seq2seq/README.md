# Module 08: Sequence-to-Sequence (Seq2Seq) Architectures

This module covers the **Sequence-to-Sequence (Seq2Seq)** framework, introduced by Sutskever et al. in 2014. Classical sequence architectures are limited to mapping inputs to outputs of identical lengths (e.g. sequence labeling). Seq2Seq solves this constraint, enabling applications like Machine Translation, Text Summarization, and Question Answering where input and output lengths vary.

---

## 1. Encoder-Decoder Architecture

A Seq2Seq model splits sequence transduction into two distinct networks (typically LSTMs or GRUs):

```mermaid
graph LR
    subgraph Encoder
        x1[x1] --> E1[LSTM 1]
        x2[x2] --> E2[LSTM 2]
        x3[x3] --> E3[LSTM 3]
        E1 --> E2
        E2 --> E3
    end
    E3 -- Context Vector h_E --> D1
    subgraph Decoder
        D1[LSTM 1] --> y1[y1]
        y1 --> D2[LSTM 2]
        D2 --> y2[y2]
        y2 --> D3[LSTM 3]
        D3 --> y3[y3]
    end
```

### A. The Encoder
The Encoder processes the variable-length source sequence $X = [x_1, x_2, \dots, x_T]$ step-by-step, updating its recurrent hidden state:
$$h_{E, t} = \text{RecurrentStep}(x_t, h_{E, t-1})$$

The final hidden state $h_{E, T}$ serves as a compressed **context vector** (or "thought vector") summarizing the entire semantic meaning of the source sequence.

### B. The Decoder
The Decoder acts as a conditional autoregressive language model. It initializes its recurrent memory state using the Encoder's context vector:
$$h_{D, 0} = h_{E, T}$$

It then auto-regressively predicts the target sequence step-by-step:
$$h_{D, t} = \text{RecurrentStep}(y_{t-1}, h_{D, t-1})$$
$$\hat{y}_t = \text{Softmax}(W_y h_{D, t} + b_y)$$

Where:
- $y_{t-1}$ is the input token to the decoder step.
- $\hat{y}_t$ is the predicted probability distribution over the target vocabulary.

---

## 2. Training with Teacher Forcing

During inference, the decoder is autoregressive: the input at step $t$ is the model's own predicted token from step $t-1$:
$$y_{t-1} = \text{argmax}(\hat{y}_{t-1})$$

If we train the model this way, early training is extremely slow and unstable. If the decoder makes a mistake at step 1, the input to step 2 is wrong, causing subsequent predictions to drift off-course. This compounding error makes optimization difficult.

### The Solution: Teacher Forcing
During training, we feed the **ground-truth target token** $y_{t-1}^*$ as the input to the decoder at step $t$, instead of the model's actual prediction $\hat{y}_{t-1}$:
$$y_{t-1} = y_{t-1}^*$$

### Exposure Bias Trade-off
While Teacher Forcing stabilizes training, it creates a discrepancy known as **Exposure Bias**:
- **During Training:** The model is "exposed" only to perfect, ground-truth history.
- **During Inference:** The model is exposed to its own generated predictions, which can contain errors.

To address this, modern implementations use **Scheduled Sampling**, where the training process starts with 100% Teacher Forcing and gradually decays the probability of using ground truth over epochs, exposing the model to its own predictions.
