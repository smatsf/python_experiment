def generate_with_steering(prompt, feature_idx, multiplier=5.0):
    def steering_hook(module, input, output):
        # Get activation, pass through SAE
        activation = output[0]
        reconstruction, hidden = sae(activation)
        
        # Amplify target feature
        hidden[:, :, feature_idx] *= multiplier
        
        # Decode back and replace
        steered = sae.decoder(hidden)
        return (steered,) + output[1:]
    
    # Register steering hook
    handle = model.gpt_neox.layers[6].mlp.register_forward_hook(steering_hook)
    
    # Generate with steering
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=50)
    
    handle.remove()
    return tokenizer.decode(outputs[0])

# Test it
baseline = generate_with_steering("I think that", feature_idx=42, multiplier=1.0)
steered = generate_with_steering("I think that", feature_idx=42, multiplier=10.0)

print("Baseline:", baseline)
print("Steered:", steered)