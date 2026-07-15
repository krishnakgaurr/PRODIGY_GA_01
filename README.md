# PRODIGY_GA_01

# Text Generation with GPT-2

This project demonstrates how to fine-tune the GPT-2 language model on a custom motivational quotes dataset using Hugging Face Transformers and PyTorch. After fine-tuning, the model generates contextually relevant motivational text based on user input.

---

## Project Objective

The objective of this project is to fine-tune the GPT-2 language model on a custom dataset and generate coherent, contextually relevant text.

---

## Features

- Fine-tuned GPT-2 model
- Custom motivational quotes dataset
- Text generation from user prompts
- Built using Hugging Face Transformers and PyTorch
- Interactive prompt-based text generation

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Pandas

---

## Dataset

The model was fine-tuned on a custom dataset containing **199 motivational quotes**.

Dataset Location:

```
dataset/quotes.csv
```

---

## Project Structure

```
PRODIGY_GA_01
│
├── dataset/
│   ├── quotes.csv
│   └── data.txt
│
├── train.py
├── generate.py
├── requirements.txt
├── README.md
├── sample_output.txt
└── .gitignore
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/PRODIGY_GA_01.git
```

Move into the project directory:

```bash
cd PRODIGY_GA_01
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Train the Model

Run:

```bash
python train.py
```

The trained model will be generated locally.

---

## Generate Text

Run:

```bash
python generate.py
```

Example Prompt:

```
Success
```

Example Output:

```
Success:
To love another human being with equal, or greater respect than he is worth.
Love your neighbor as much and always make him partaker of you in the same way that a friend makes his friends.
Never give up hope and continue working hard to build a better life.
```

---

## Note

Due to GitHub's file size limitations, the following folders are **not included** in this repository:

- `model/`
- `outputs/`
- `venv/`

To regenerate the trained model locally, simply run:

```bash
python train.py
```

---

## Future Improvements

- Train on a larger dataset
- Reduce repetitive text generation
- Improve text coherence
- Experiment with larger GPT models
- Deploy as a web application

---

## Project Outcome

- Successfully fine-tuned GPT-2 on a custom dataset.
- Generated contextually relevant motivational text.
- Saved the trained model locally for inference.

---

## Author

**Krishna Kant Gaur**

---

## Internship

This project was completed as **Task-01** for the **Generative AI Internship** at **Prodigy InfoTech**.