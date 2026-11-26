# Modeling a Digital Transmission Channel — MNIST + CNN

Final project for the **Information Theory and Applications (ITA)** course at Tongji University (Shanghai).

The project simulates a complete digital communication chain, using handwritten digits from the MNIST dataset as the information source. A convolutional neural network (CNN) then measures how the transmission parameters affect automatic digit recognition at the receiver.

![System block diagram](results/figures/block_diagram.jpg)

```
Image → Huffman (source coding) → Repetition code R_N (channel coding) → 4-QAM modulation
      → AWGN channel (or BSC) → Demodulation → Majority-vote decoding → Huffman decoding → Image → CNN
```

The full analysis is in the report: **[report/Report_ITA_VF.pdf](report/Report_ITA_VF.pdf)**.

## Repository structure

```
.
├── notebooks/
│   └── projectITA_VF.ipynb   # all the code: simulation + neural network (with saved outputs)
├── report/
│   └── Report_ITA_VF.pdf     # final report with the full analysis
├── results/
│   └── figures/              # figures produced by the notebook and used in the report
├── requirements.txt
└── README.md
```

## What the notebook does

| Section | Content |
|---|---|
| I | Imports and loading of MNIST |
| II | Random sampling of N test images (seed 17) |
| III | Image ↔ bitstream conversion (8 bits/pixel), lossless check |
| IV | Uncoded transmission over a Binary Symmetric Channel (BSC) with flip probability `f` |
| V–VI | Repetition code `R_N` with majority-vote decoding, compared for several `N` and `f` |
| VII | Huffman compression (entropy H(X) vs. average code length L) |
| VIII–IX | 4-QAM (QPSK) modulation and AWGN channel, tested at different SNRs |
| X | Huffman + repetition over BSC: catastrophic error propagation |
| XI / XIb | Full transmission chain, with and without Huffman |
| XII | Checking the full chain on sample images |
| XIII | Training a simple CNN on MNIST (baseline accuracy ≈ 99.2%) |
| XIV | CNN accuracy on received images vs. SNR for R1, R3 and R5 |

## Installation

Python 3.10+ is recommended (the notebook was run with Python 3.12).

```bash
git clone https://github.com/<your-user>/ita-transmission-channel.git
cd ita-transmission-channel

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the MNIST dataset

The dataset is **not** included in this repository. The notebook loads it with Keras:

```python
from tensorflow.keras.datasets import mnist
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()
```

### Option 1: automatic download (recommended)

Nothing to do. The first time `mnist.load_data()` runs, Keras downloads `mnist.npz` (~11 MB) and caches it in:

- Linux / macOS: `~/.keras/datasets/mnist.npz`
- Windows: `C:\Users\<user>\.keras\datasets\mnist.npz`

To download it before opening the notebook:

```bash
python -c "from tensorflow.keras.datasets import mnist; mnist.load_data(); print('MNIST ready')"
```

### Option 2: manual download (offline machines or firewalls)

Download the same file Keras uses and put it in the Keras cache folder. Keras will then use it without going online.

Linux / macOS:

```bash
mkdir -p ~/.keras/datasets
curl -L -o ~/.keras/datasets/mnist.npz \
  https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
```

Windows (PowerShell):

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.keras\datasets"
Invoke-WebRequest https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz `
  -OutFile "$env:USERPROFILE\.keras\datasets\mnist.npz"
```

The dataset has 60,000 training images and 10,000 test images. Each image is 28×28 pixels in grayscale (values 0–255).

> The `.gitignore` excludes `*.npz` and the raw IDX files (`*-ubyte`), so the dataset cannot be committed by accident.

## Running

```bash
jupyter notebook notebooks/projectITA_VF.ipynb
```

Run the cells in order. Each cell is commented. Parameters you can change:

- `n_samples`: number of sampled images (section II)
- `f_values`: BSC flip probabilities (section IV)
- `n_repetition` / `repetition_factors`: repetition code `N`
- `snr_db_values` / `snr_values`: AWGN SNR in dB
- `n_batch`: number of test images in the CNN experiment (section XIV). The notebook ships with `5` for a quick run. The report uses **500**.

### Reproducing the report's scenarios

- **With or without Huffman**: in sections XII and XIV, switch between `transmission(...)` (with Huffman) and `transmission_no_huffman(...)`.
- **Huffman decoder**: in section VII (`huffman_decoding`), choose *Decompression V1* (returns a black image when decoding fails) or *Decompression V2* (`safe_reshape_image`, pads the decoded array with zeros so a scrambled image is always returned). Comment out the one you don't want.

## Main results

**Uncoded transmission over a BSC** (f = 0.05 … 0.4, and 1). At f = 1 every bit is flipped, so the colors are inverted:

![BSC without coding](results/figures/fig3.png)

**Repetition codes** R1, R3, R5, R11, R33 against f = 0.1 … 0.4. The residual bit error drops as N grows, but the code rate 1/N makes this very inefficient:

![Repetition codes](results/figures/fig5.png)
![Residual error vs f](results/figures/fig6.png)

**Huffman compression.** For the 3 sampled images, H(X) ≈ 1.73 bits/pixel and L ≈ 2.03 bits/pixel, against 8 bits/pixel uncompressed (a ~4× reduction, lossless). The cost is that variable-length codes are fragile: a few bit errors can destroy the whole image (catastrophic error propagation):

![Huffman catastrophic error](results/figures/fig9.png)

**4-QAM over AWGN** at 20 dB and 0 dB:

![4-QAM AWGN](results/figures/fig8.png)

**CNN.** Baseline test accuracy is **≈ 99.2%** on noiseless images:

![Learning curves](results/figures/fig13.png)

Accuracy of the CNN on received images vs. SNR (−10 to 20 dB) for R1, R3 and R5, 500 test images:

![CNN accuracy vs SNR](results/figures/fig18.png)

Key takeaways (details in the report):

- With the zero-padding Huffman decoder, at 5 dB the accuracy is about **92% with R5** and **16% with R1**. From 15 dB on, even R1 reaches about 99%.
- Without Huffman (fixed-length 8-bit code), errors stay local to each pixel, so the image degrades gradually and the CNN stays much more accurate at low SNR. The price is a much higher bit rate.
- An efficient system needs both compression and protection against channel noise, chosen for the source and the channel conditions.

## References

- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, 2003.
- M. Nielsen, *Neural Networks and Deep Learning*, Determination Press, 2015.
- Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits*.

## Author

Daniel Cury, INSA Lyon / Tongji University
