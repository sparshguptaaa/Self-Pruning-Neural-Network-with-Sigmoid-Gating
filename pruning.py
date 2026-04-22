import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features) * 0.1)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        return F.linear(x, self.weight * gates, self.bias)



class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 256)
        self.fc2 = PrunableLinear(256, 128)
        self.fc3 = PrunableLinear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)



def sparsity_loss(model):
    total, count = 0, 0
    for layer in model.modules():
        if isinstance(layer, PrunableLinear):
            g = torch.sigmoid(layer.gate_scores)
            total += g.sum()
            count += g.numel()
    return total / count



# Training

def train(model, loader, optimizer, lambda_):
    model.train()
    
    for i, (x, y) in enumerate(loader):
        if i > 80:   # limit batches → fast
            break
        
        optimizer.zero_grad()
        
        out = model(x)
        
        ce_loss = F.cross_entropy(out, y)
        sp_loss = sparsity_loss(model)
        
        loss = ce_loss + lambda_ *  sp_loss   
        
        loss.backward()
        optimizer.step()



#accuracy

def test_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i > 10:
                break
            
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    
    return 100 * correct / total


#sparsity
def calculate_sparsity(model):
    total, zero = 0, 0
    for layer in model.modules():
        if isinstance(layer, PrunableLinear):
            g = torch.sigmoid(layer.gate_scores)
            total += g.numel()
            zero += (g < 0.5).sum().item()   # 🔥 key fix
    return 100 * zero / total

def layerwise_sparsity(model):
    print("\nLayer-wise Sparsity:")
    for i, layer in enumerate(model.modules()):
        if isinstance(layer, PrunableLinear):
            g = torch.sigmoid(layer.gate_scores)
            sparsity = (g < 0.5).float().mean().item() * 100
            print(f"Layer {i}: {sparsity:.2f}%")

transform = transforms.ToTensor()

train_data = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_data = Subset(train_data, range(8000))
test_data = Subset(test_data, range(2000))

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)



lambdas = [0.001, 0.01, 0.05]

results = []

for lambda_ in lambdas:
    print(f"\nRunning lambda = {lambda_}")
    
    model = Net()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(5):
        print("Epoch:", epoch)
        train(model, train_loader, optimizer, lambda_)
    
    acc = test_accuracy(model, test_loader)
    sp = calculate_sparsity(model)
    
    print("Accuracy:", round(acc, 2))
    print("Sparsity:", round(sp, 2))

    layerwise_sparsity(model)
    
    results.append((lambda_, acc, sp))


print("\nFinal Results:")
print("Lambda\tAccuracy\tSparsity")

for r in results:
    print(f"{r[0]}\t{r[1]:.2f}%\t\t{r[2]:.2f}%")