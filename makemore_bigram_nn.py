import torch
import torch.nn.functional as F

words = open('data/names.txt').read().splitlines()

chars = sorted(list(set(''.join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}

# dataset: το xs[i] είναι το γράμμα εισόδου και το ys[i] το επόμενο γράμμα
xs, ys = [], []
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print('παραδείγματα:', num)

# βάρη: ένα στρώμα 27 -> 27
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True)

# η είσοδος δεν εξαρτάται από τα βάρη, οπότε τη φτιάχνουμε μία φορά
xenc = F.one_hot(xs, num_classes=27).float()

# εκπαίδευση
for k in range(200):
    # forward pass
    logits = xenc @ W
    counts = logits.exp()                              # softmax, βήμα 1
    probs = counts / counts.sum(1, keepdim=True)       # softmax, βήμα 2
    loss = -probs[torch.arange(num), ys].log().mean() + 0.01 * (W**2).mean()

    # backward pass
    W.grad = None
    loss.backward()

    # update
    W.data += -50 * W.grad

    if k % 20 == 0:
        print(k, loss.item())

print('loss:', loss.item())

# παραγωγή ονομάτων από το νευρωνικό
g = torch.Generator().manual_seed(2147483647)
for _ in range(5):
    out = []
    ix = 0
    while True:
        x = F.one_hot(torch.tensor([ix]), num_classes=27).float()
        logits = x @ W
        counts = logits.exp()
        p = counts / counts.sum(1, keepdim=True)
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))