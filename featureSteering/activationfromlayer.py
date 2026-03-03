class SparseAutoencoder(torch.nn.Module):
    def __init__(self, d_model=2048, d_hidden=16384):
        super().__init__()
        self.encoder = torch.nn.Linear(d_model, d_hidden)
        self.decoder = torch.nn.Linear(d_hidden, d_model, bias=False)
        
    def forward(self, x):
        # Encode with ReLU for sparsity
        hidden = torch.nn.functional.relu(self.encoder(x))
        # Decode back to original space
        reconstruction = self.decoder(hidden)
        return reconstruction, hidden

# Loss: reconstruction + L1 sparsity penalty
def loss_fn(original, reconstruction, hidden, l1_coeff=1e-3):
    mse_loss = torch.nn.functional.mse_loss(reconstruction, original)
    l1_loss = l1_coeff * hidden.abs().sum(dim=-1).mean()
    return mse_loss + l1_loss