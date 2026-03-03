# For each feature, find top-activating examples
feature_idx = 42  # arbitrary feature
top_examples = []

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        model(**inputs)
        activation = activations[-1]  # captured via hook
        _, hidden = sae(activation)
        
    if hidden[0, -1, feature_idx] > threshold:
        top_examples.append((prompt, hidden[0, -1, feature_idx].item()))

# Sort and inspect
top_examples.sort(key=lambda x: x[1], reverse=True)
print(top_examples[:10])