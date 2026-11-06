# Recipe prototype, transcribed as received (comments trimmed).
# The bottom of __main__ adds diagnostics. `--patch` truncates the ragged demo
# sentences so it runs at all. Kept for the record; see README for findings.
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

class StatisticallyConstructedLayer(nn.Module):
    def __init__(self, d_model=128, n_prototypes=512):
        super().__init__()
        self.d_model = d_model
        self.n_prototypes = n_prototypes
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.proto_proj = nn.Linear(d_model, n_prototypes, bias=True)
        self.out_proj = nn.Linear(n_prototypes, d_model, bias=False)

    @torch.no_grad()
    def fit_layer_statistically(self, X_seq, Y_target):
        B, T, D = X_seq.shape
        X_past = X_seq[:, :-1, :].reshape(-1, D)
        X_curr = X_seq[:, 1:, :].reshape(-1, D)
        X_past_c = X_past - X_past.mean(0, keepdim=True)
        X_curr_c = X_curr - X_curr.mean(0, keepdim=True)
        cov_qk = (X_curr_c.T @ X_past_c) / X_curr_c.size(0)
        U, S, Vh = torch.linalg.svd(cov_qk)
        self.W_q.weight.copy_(U.T)
        self.W_k.weight.copy_(Vh)
        self.W_v.weight.copy_(torch.eye(D, device=X_seq.device))
        H_attn = self.forward_attention(X_seq)
        Z = H_attn.reshape(-1, D)
        Target_residual = (Y_target - H_attn).reshape(-1, D)
        idx = torch.randperm(Z.size(0), device=Z.device)[:self.n_prototypes]
        mu = Z[idx].clone()
        var = torch.ones(self.n_prototypes, D, device=Z.device)
        for _ in range(5):
            inv_std = (var + 1e-3).rsqrt()
            prec = inv_std.pow(2)
            term1 = Z.pow(2) @ prec.T
            term2 = 2.0 * (Z @ (mu * prec).T)
            term3 = (mu.pow(2) * prec).sum(dim=-1, keepdim=True).T
            dists_sq = (term1 - term2 + term3).clamp(min=0.0) / D
            resp = F.softmax(-dists_sq * 2.0, dim=-1)
            nk = resp.sum(0, keepdim=True).T.clamp(min=1e-4)
            mu = (resp.T @ Z) / nk
            E_z2 = (resp.T @ Z.pow(2)) / nk
            var = (E_z2 - mu.pow(2)).clamp(min=0.1)
        inv_std = var.rsqrt()
        W_mahal = F.normalize(mu * inv_std, dim=-1) * inv_std.mean(dim=-1, keepdim=True)
        b_mahal = -(W_mahal * mu).sum(dim=-1)
        self.proto_proj.weight.copy_(W_mahal)
        self.proto_proj.bias.copy_(b_mahal)
        H_proto = self.forward_proto_responsibilities(Z)
        reg = 1e-2 * torch.eye(self.n_prototypes, device=Z.device)
        W_out = torch.linalg.solve(H_proto.T @ H_proto + reg, H_proto.T @ Target_residual)
        self.out_proj.weight.copy_(W_out.T)
        return self.forward(X_seq)

    def forward_attention(self, x):
        B, T, D = x.shape
        q = self.W_q(x); k = self.W_k(x); v = self.W_v(x)
        dists_sq = torch.cdist(q, k, p=2.0).pow(2) / (D ** 0.5)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = -dists_sq.masked_fill(mask, float('inf'))
        attn_resp = F.softmax(scores, dim=-1)
        return x + (attn_resp @ v)

    def forward_proto_responsibilities(self, z):
        mahal_proj = torch.abs(self.proto_proj(z))
        return F.softmax(-mahal_proj, dim=-1)

    def forward(self, x):
        h = self.forward_attention(x)
        B, T, D = h.shape
        resp = self.forward_proto_responsibilities(h.reshape(-1, D)).view(B, T, -1)
        return h + self.out_proj(resp)


@torch.no_grad()
def build_spectral_token_embeddings(sequences, vocab_size, d_model, window=3):
    A = torch.eye(vocab_size) * 1e-3
    for seq in sequences:
        L = len(seq)
        for i in range(L):
            for j in range(max(0, i - window), min(L, i + window + 1)):
                if i != j:
                    A[seq[i], seq[j]] += 1.0
    deg_inv_sqrt = A.sum(dim=-1).clamp(min=1e-6).pow(-0.5)
    A_tilde = deg_inv_sqrt.unsqueeze(1) * A * deg_inv_sqrt.unsqueeze(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(A_tilde)
    top_vecs = eigenvectors[:, -d_model:].flip(dims=[1])
    return F.normalize(top_vecs, dim=-1) * (d_model ** 0.5)


class StatisticalNanoLLM(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_layers=4, n_prototypes=128, max_len=32):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([StatisticallyConstructedLayer(d_model, n_prototypes) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    @torch.no_grad()
    def compile_from_statistics(self, sequences):
        B, T = sequences.shape
        E_platonic = build_spectral_token_embeddings(sequences, self.vocab_size, self.d_model)
        self.token_emb.weight.copy_(E_platonic)
        pos = torch.arange(T).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2) * (-3.0 / self.d_model))
        pe = torch.zeros(T, self.d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.pos_emb.weight[:T].copy_(pe * 0.25)
        X_idx = sequences[:, :-1]
        Y_idx = sequences[:, 1:]
        H = self.token_emb(X_idx) + self.pos_emb(torch.arange(T - 1))
        Y_target_emb = self.token_emb(Y_idx)
        print(f"Initial Latent MSE: {F.mse_loss(H, Y_target_emb).item():.4f}")
        for idx, layer in enumerate(self.layers):
            H = layer.fit_layer_statistically(H, Y_target_emb)
            print(f"After Layer {idx+1}: Latent MSE = {F.mse_loss(H, Y_target_emb).item():.4f}")
        self.lm_head.weight.copy_(self.token_emb.weight)
        self.Y_idx = Y_idx; self.H = H

    @torch.no_grad()
    def generate(self, prefix_ids, max_new_tokens=6):
        idx = prefix_ids.clone()
        for _ in range(max_new_tokens):
            T = idx.size(1)
            h = self.token_emb(idx) + self.pos_emb(torch.arange(T))
            for layer in self.layers:
                h = layer(h)
            last_h = h[:, -1:, :]
            dists = torch.cdist(last_h, self.lm_head.weight.unsqueeze(0)).squeeze(1)
            next_id = dists.argmin(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    torch.manual_seed(42)
    corpus = [
        "the black dog chased the red ball across the green yard",
        "a dark hound ran after a crimson sphere in the grassy field",
        "the small cat slept on the warm mat near the bright fire",
        "a tiny kitten rested upon a cozy rug beside the blazing hearth",
        "the fast car drove down the long road toward the tall city",
        "a rapid auto sped along the highway into the high metropolis",
    ] * 40
    words = sorted(list(set(" ".join(corpus).split())))
    stoi = {w: i for i, w in enumerate(words)}
    itos = {i: w for w, i in stoi.items()}
    toks = [[stoi[w] for w in s.split()] for s in corpus]
    if "--patch" in sys.argv:  # minimal fix: truncate to shortest length so it runs at all
        m = min(map(len, toks)); toks = [t[:m] for t in toks]
    sequences = torch.tensor(toks)
    model = StatisticalNanoLLM(vocab_size=len(words), d_model=16, n_layers=4, n_prototypes=32)
    model.compile_from_statistics(sequences)

    # Diagnostics the recipe doesn't report
    E = model.token_emb.weight
    print("emb cov diag (should be ~1 if whitened):", (E.T @ E / E.size(0)).diag()[:4])
    print("first eigvec std across vocab (trivial if ~0 after norm):", E[:, 0].std().item())
    d = torch.cdist(model.H.reshape(-1, 16), E)
    acc = (d.argmin(-1) == model.Y_idx.reshape(-1)).float().mean().item()
    print(f"train next-token nearest-neighbor accuracy: {acc:.3f}")
    for p in (["the", "black", "dog"], ["a", "dark", "hound"], ["the", "small", "cat"]):
        out = model.generate(torch.tensor([[stoi[w] for w in p]]), max_new_tokens=8)
        print(" ->", " ".join(itos[i.item()] for i in out[0]))
