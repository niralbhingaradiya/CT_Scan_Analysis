import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Fix for deprecated warning
from torchvision.models import resnet18, ResNet18_Weights


# 1. Simulated CT scan transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# 2. Fake CT dataset
train_data = datasets.FakeData(size=100, image_size=(3, 224, 224), num_classes=2, transform=transform)
test_data = datasets.FakeData(size=20, image_size=(3, 224, 224), num_classes=2, transform=transform)

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
test_loader = DataLoader(test_data, batch_size=8)


# 3. Model
class CTScanClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)  
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)

    def forward(self, x):
        return self.model(x)


# 4. Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CTScanClassifier().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()


# 5. Train function (returns loss)
def train():
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# 6. Evaluation (returns accuracy)
def evaluate():
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


# 7. Training loop with tracking
train_losses = []
test_accuracies = []

for epoch in range(1, 6):
    loss = train()
    acc = evaluate()

    train_losses.append(loss)
    test_accuracies.append(acc)

    print(f"Epoch {epoch} | Loss: {loss:.4f} | Accuracy: {acc:.2f}")


# 8. Plot graph
plt.figure(figsize=(8, 5))

plt.plot(train_losses, marker='o', label="Train Loss")
plt.plot(test_accuracies, marker='s', label="Test Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("CT Scan Model Performance")
plt.legend()
plt.grid()
plt.show()

# Optional save
# plt.savefig("ct_scan_graph.png")