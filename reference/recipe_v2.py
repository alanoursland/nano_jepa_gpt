# Gemini's "repaired" code, transcribed verbatim except:
#   (1) the stray-indent line `     evecs = evecs.flip(...)` is fixed so it parses;
#   (2) a runner + diagnostics is added at the bottom (none was supplied);
#   (3) `--unit-whiten` divides singular values by sqrt(N) so the CCA whitening
#       yields unit variance (as written, q/k are ~0.08 and attention is uniform).
import math, sys
UNIT_WHITEN = '--unit-whiten' in sys.argv
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def build_good_view_spectral_embeddings(view_pairs, vocab_size, d_model, return_raw=False):
    A = torch.eye(vocab_size) * 1e-4
    for seq_a, seq_b in view_pairs:
        len_a, len_b = len(seq_a), len(seq_b)
        for idx_a, tok_a in enumerate(seq_a):
            center_b = int(round(idx_a * (len_b - 1) / max(1, len_a - 1)))
            for idx_b in range(max(0, center_b - 1), min(len_b, center_b + 2)):
                tok_b = seq_b[idx_b]
                A[tok_a, tok_b] += 1.0
                A[tok_b, tok_a] += 1.0
    deg = A.sum(dim=-1).clamp(min=1e-6)
    p = deg / deg.sum()
    deg_inv_sqrt = deg.pow(-0.5)
    A_tilde = deg_inv_sqrt.unsqueeze(1) * A * deg_inv_sqrt.unsqueeze(0)
    evals, evecs = torch.linalg.eigh(A_tilde)
    evecs = evecs.flip(dims=[1])  # FIX: was indented one space too far
    evals = evals.flip(0)
    non_trivial_vecs = evecs[:, 1 : d_model + 1]
    E_whitened = p.pow(-0.5).unsqueeze(1) * non_trivial_vecs
    raw = E_whitened.clone()
    E_whitened = E_whitened / E_whitened.std()
    if return_raw:
        return E_whitened, raw, p, evals
    return E_whitened


class RepairedStatisticalLayer(nn.Module):
    def __init__(self, d_model=16, n_prototypes=32):
        super().__init__()
        self.d_model = d_model
        self.n_prototypes = n_prototypes
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.mu = nn.Parameter(torch.zeros(n_prototypes, d_model))
        self.log_var = nn.Parameter(torch.zeros(n_prototypes, d_model))
        self.out_proj = nn.Linear(n_prototypes, d_model, bias=False)

    def compute_attention_weights(self, x):
        B, T, D = x.shape
        q = self.W_q(x)
        k = self.W_k(x)
        dists_sq = torch.cdist(q, k, p=2.0).pow(2) / D
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = -0.5 * dists_sq.masked_fill(mask, float('inf'))
        return F.softmax(scores, dim=-1)

    def compute_proto_responsibilities(self, z):
        var = torch.exp(self.log_var).clamp(min=1e-2)
        prec = 1.0 / var
        term1 = z.pow(2) @ prec.T
        term2 = 2.0 * (z @ (self.mu * prec).T)
        term3 = (self.mu.pow(2) * prec).sum(dim=-1, keepdim=True).T
        dists_sq = (term1 - term2 + term3).clamp(min=0.0)
        log_det = self.log_var.sum(dim=-1).unsqueeze(0)
        logits = -0.5 * (dists_sq + log_det) / (self.d_model ** 0.5)
        return F.softmax(logits, dim=-1)

    @torch.no_grad()
    def fit_layer_statistically(self, X_seq, Y_target):
        B, T, D = X_seq.shape
        Residual_1 = (Y_target - X_seq).reshape(-1, D)
        tril = torch.tril(torch.ones(T, T, device=X_seq.device))
        tril = tril / tril.sum(dim=-1, keepdim=True)
        X_ctx = (tril @ X_seq).reshape(-1, D)
        X_flat = X_seq.reshape(-1, D)
        U_x, S_x, Vh_x = torch.linalg.svd(X_flat - X_flat.mean(0), full_matrices=False)
        U_c, S_c, Vh_c = torch.linalg.svd(X_ctx - X_ctx.mean(0), full_matrices=False)
        sx = S_x / X_flat.size(0) ** 0.5 if UNIT_WHITEN else S_x
        W_whiten_x = Vh_x.T @ torch.diag((sx + 1e-2).pow(-1)) @ Vh_x
        sc = S_c / X_ctx.size(0) ** 0.5 if UNIT_WHITEN else S_c
        W_whiten_c = Vh_c.T @ torch.diag((sc + 1e-2).pow(-1)) @ Vh_c
        cov = (X_flat @ W_whiten_x).T @ (X_ctx @ W_whiten_c)
        U, _, Vh = torch.linalg.svd(cov)
        self.W_q.weight.copy_((W_whiten_x @ U).T)
        self.W_k.weight.copy_((W_whiten_c @ Vh.T).T)
        attn_weights = self.compute_attention_weights(X_seq)
        attn_mixed = (attn_weights @ X_seq).reshape(-1, D)
        reg_d = 1e-2 * torch.eye(D, device=X_seq.device)
        W_v_opt = torch.linalg.solve(attn_mixed.T @ attn_mixed + reg_d, attn_mixed.T @ Residual_1)
        self.W_v.weight.copy_(W_v_opt.T)
        H_attn = X_seq + (attn_weights @ self.W_v(X_seq))
        Z = H_attn.reshape(-1, D)
        Residual_2 = (Y_target - H_attn).reshape(-1, D)
        perm = torch.randperm(Z.size(0), device=Z.device)[:self.n_prototypes]
        self.mu.copy_(Z[perm] + 0.05 * torch.randn_like(self.mu))
        self.log_var.zero_()
        for _ in range(8):
            resp = self.compute_proto_responsibilities(Z)
            nk = resp.sum(0, keepdim=True).T.clamp(min=1e-3)
            new_mu = (resp.T @ Z) / nk
            diff_sq = (Z.unsqueeze(1) - new_mu.unsqueeze(0)).pow(2)
            new_var = ((resp.unsqueeze(-1) * diff_sq).sum(0) / nk).clamp(min=0.05)
            self.mu.copy_(new_mu)
            self.log_var.copy_(torch.log(new_var))
        H_proto = self.compute_proto_responsibilities(Z)
        reg_k = 1e-2 * torch.eye(self.n_prototypes, device=Z.device)
        W_out = torch.linalg.solve(H_proto.T @ H_proto + reg_k, H_proto.T @ Residual_2)
        self.out_proj.weight.copy_(W_out.T)
        # diagnostics stash
        self._attn = attn_weights; self._resp = H_proto; self._Hattn = H_attn
        return self.forward(X_seq)

    def forward(self, x):
        attn_w = self.compute_attention_weights(x)
        h = x + (attn_w @ self.W_v(x))
        B, T, D = h.shape
        resp = self.compute_proto_responsibilities(h.reshape(-1, D)).view(B, T, -1)
        return h + self.out_proj(resp)


# ===================== runner + diagnostics (ours) =====================
def entropy(p, dim=-1):
    return -(p.clamp_min(1e-12).log() * p).sum(dim)

def ridge_onehot_acc(H, y, V, lam=1e-2):
    Hb = torch.cat([H, torch.ones(H.size(0), 1)], 1)
    Y = F.one_hot(y, V).float()
    W = torch.linalg.solve(Hb.T @ Hb + lam * torch.eye(Hb.size(1)), Hb.T @ Y)
    return ((Hb @ W).argmax(-1) == y).float().mean().item()

if __name__ == "__main__":
    torch.manual_seed(42)
    corpus = [
        "the black dog chased the red ball across the green yard",
        "a dark hound ran after a crimson sphere in the grassy field",
        "the small cat slept on the warm mat near the bright fire",
        "a tiny kitten rested upon a cozy rug beside the blazing hearth",
        "the fast car drove down the long road toward the tall city",
        "a rapid auto sped along the highway into the high metropolis",
    ]
    corpus = [" ".join(c.split()[:11]) for c in corpus]  # truncate BEFORE building vocab
    words = sorted(set(" ".join(corpus).split()))
    stoi = {w: i for i, w in enumerate(words)}; V = len(words)
    toks = [[stoi[w] for w in s.split()] for s in corpus]
    T = min(map(len, toks)); toks = [t[:T] for t in toks]  # ragged -> equal length
    D, K, L = 16, 32, 4
    pairs = [(toks[0], toks[1]), (toks[2], toks[3]), (toks[4], toks[5])]
    E, raw, p, evals = build_good_view_spectral_embeddings(pairs, V, D, return_raw=True)

    print(f"vocab={V}  d={D}  T={T}")
    print("top eigenvalues:", [round(x, 3) for x in evals[:6].tolist()])
    Cp = (raw * p[:, None]).T @ raw
    print(f"whitening  ||E_p[ee^T] - I||_max = {(Cp - torch.eye(D)).abs().max():.2e}  (p-weighted, before /std)")

    seqs = torch.tensor(toks * 40)
    pos = torch.arange(T).unsqueeze(1)
    div = torch.exp(torch.arange(0, D, 2) * (-3.0 / D))
    pe = torch.zeros(T, D); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    pe = pe * 0.25
    X = E[seqs[:, :-1]] + pe[: T - 1]
    Y = E[seqs[:, 1:]]
    y = seqs[:, 1:].reshape(-1)

    def nn_acc(H):
        return (torch.cdist(H.reshape(-1, D), E).argmin(-1) == y).float().mean().item()

    H = X
    print(f"\nlayer 0: MSE={F.mse_loss(H, Y):.4f}  NN-acc={nn_acc(H):.3f}  ridge1hot-acc={ridge_onehot_acc(H.reshape(-1, D), y, V):.3f}")
    layers = [RepairedStatisticalLayer(D, K) for _ in range(L)]
    Tm1 = T - 1
    unif_ent = torch.tensor([math.log(t + 1) for t in range(Tm1)]).mean().item()
    for i, layer in enumerate(layers):
        H = layer.fit_layer_statistically(H, Y)
        a = layer._attn
        ent = entropy(a).mean().item()
        maxw = a.max(-1).values.mean().item()
        r = layer._resp
        used = (r.sum(0) > 1.0).sum().item()
        print(f"layer {i+1}: MSE={F.mse_loss(H, Y):.4f}  NN-acc={nn_acc(H):.3f}  ridge1hot-acc={ridge_onehot_acc(H.reshape(-1, D), y, V):.3f}"
              f" | attn H={ent:.3f} (uniform-causal {unif_ent:.3f}) max-w={maxw:.3f}"
              f" | protos used {used}/{K}, resp max {r.max(-1).values.mean():.3f}")

    # reference points: n-gram memorizers on the same (train) data
    from collections import Counter, defaultdict
    def ngram_acc(n):
        c = defaultdict(Counter)
        for s in toks:
            for t in range(1, T):
                c[tuple(s[max(0, t - n + 1):t])][s[t]] += 1
        hit = tot = 0
        for s in toks:
            for t in range(1, T):
                hit += c[tuple(s[max(0, t - n + 1):t])].most_common(1)[0][0] == s[t]; tot += 1
        return hit / tot
    print(f"\nreference (train-set) accuracy: bigram={ngram_acc(2):.3f}  trigram={ngram_acc(3):.3f}")
    # control: ridge on token one-hot + position one-hot (no compilation at all)
    Xc = torch.cat([F.one_hot(seqs[:, :-1], V).float(), F.one_hot(torch.arange(Tm1), Tm1).float().expand(seqs.size(0), -1, -1)], -1)
    print(f"control: ridge1hot on [token onehot, position onehot] = {ridge_onehot_acc(Xc.reshape(-1, V + Tm1), y, V):.3f}")
