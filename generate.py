from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch

# Load trained model
model = GPT2LMHeadModel.from_pretrained("model")
tokenizer = GPT2Tokenizer.from_pretrained("model")

# Evaluation mode
model.eval()

# Prompt
prompt = input("Enter Prompt: ")

# Tokenize input
inputs = tokenizer(prompt, return_tensors="pt")

# Generate text
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_length=80,
        min_length=20,
        do_sample=True,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.4,
        no_repeat_ngram_size=3,
        num_return_sequences=1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

# Decode output
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\n==============================")
print("Generated Text")
print("==============================\n")
print(generated_text)