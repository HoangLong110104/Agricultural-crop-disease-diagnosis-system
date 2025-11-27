import os
import pandas as pd
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
from tqdm import tqdm
from torchvision.models import resnet50, ResNet50_Weights

# ==========================
# CONFIG
# ==========================
CSV_PATH = r"D:\ĐA\dataset_labels.csv"
EPOCHS = 10
BATCH_SIZE = 4
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Đang chạy trên:", DEVICE)


# ==========================
#Dataset class
# ==========================
class PlantDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.labels = sorted(self.data['label'].unique())
        self.label2id = {l: i for i, l in enumerate(self.labels)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx, 0]
        label_name = self.data.iloc[idx, 1]
        label = self.label2id[label_name]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


# ==========================
# Data loading
# ==========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
dataset = PlantDataset(CSV_PATH, transform=transform)
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
print(f"Dataset: {len(dataset)} ảnh (Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)})")

# ==========================
# Model setup
# ==========================
num_classes = len(dataset.labels)
model = resnet50(weights=ResNet50_Weights.DEFAULT)
in_features = model.fc.in_features
model.fc = torch.nn.Linear(in_features, num_classes)
model.to(DEVICE)


# ==========================
# Hàm đánh giá độ chính xác (MỚI)
# ==========================
@torch.no_grad()
def evaluate_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    model.train()
    return 100 * correct / total


# ==========================
# Training + Accuracy
# ==========================
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = model(images)
        losses = criterion(outputs, labels)

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        running_loss += losses.item()

    # Tính accuracy trên validation
    val_accuracy = evaluate_accuracy(model, val_loader, DEVICE)

    print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {running_loss / len(train_loader):.4f} | Val Acc: {val_accuracy:.2f}%")

# ==========================
# Save model
# ==========================
save_path = r"D:\ĐA\resnet50_classification.pth"
torch.save(model.state_dict(), save_path)
print(f"Model đã được lưu tại: {save_path}")