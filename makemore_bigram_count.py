import torch

words = open('data/names.txt').read().splitlines()

# γράμματα <-> αριθμοί ('.' = αρχή και τέλος ονόματος)
chars = sorted(list(set(''.join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}

# πίνακας μετρήσεων: N[i, j] = πόσες φορές το γράμμα j ακολουθεί το γράμμα i
N = torch.zeros((27, 27), dtype=torch.int32)
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        N[stoi[ch1], stoi[ch2]] += 1

# έλεγχοι ορθότητας του μετρήματος
assert N.sum().item() == sum(len(w) + 1 for w in words)
assert N[0].sum().item() == len(words)       # πόσα ονόματα ξεκινούν
assert N[:, 0].sum().item() == len(words)    # πόσα ονόματα τελειώνουν

# πίνακας πιθανοτήτων
# το +1 (ομαλοποίηση) εξασφαλίζει ότι κανένα bigram δεν έχει πιθανότητα 0
P = (N + 1).float()
P /= P.sum(1, keepdim=True)

# παραγωγή ονομάτων
g = torch.Generator().manual_seed(2147483647)
for _ in range(5):
    out = []
    ix = 0
    while True:
        ix = torch.multinomial(P[ix], num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))

# αξιολόγηση: negative log likelihood σε ένα όνομα
for w in ["athanasia"]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        prob = P[stoi[ch1], stoi[ch2]].item()
        print(f'{ch1}{ch2}: prob={prob:.4f}')

# αξιολόγηση σε ΟΛΑ τα ονόματα (ο αριθμός που συγκρίνεται με το νευρωνικό)
log_likelihood = 0.0
n = 0
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        log_likelihood += torch.log(P[stoi[ch1], stoi[ch2]])
        n += 1

nll = -log_likelihood
print(f'average nll = {(nll / n).item():.4f}')   # περίπου 2.45