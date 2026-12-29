from flax import nnx

class AutoEncoder(nnx.Module):
    """A simple autoencoder module that consists of an encoder and a decoder."""
    def __init__(self, encoder, decoder):
        self.encoder = encoder
        self.decoder = decoder

    def __call__(self, x):
        return self.decode(self.encode(x))
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, x):
        return self.decoder(x)
