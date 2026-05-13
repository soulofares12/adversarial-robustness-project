import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# dataset
transform = transforms.ToTensor()

trainset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=False,
    transform=transform
)

trainloader = torch.utils.data.DataLoader(
    trainset,
    batch_size=64,
    shuffle=True
)

# CNN model
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3)

        self.fc1 = nn.Linear(64 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.view(-1, 64 * 6 * 6)

        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x

# load previous model
model = Net().to(device)

model.load_state_dict(
    torch.load("model.pth", weights_only=True)
)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

epsilon = 0.1

# adversarial training
epochs = 3

for epoch in range(epochs):

    running_loss = 0.0

    for images, labels in trainloader:

        images = images.to(device)
        labels = labels.to(device)

        images.requires_grad = True

        # normal forward
        outputs = model(images)

        loss = criterion(outputs, labels)

        model.zero_grad()

        loss.backward()

        # generate FGSM adversarial images
        data_grad = images.grad.data

        adv_images = images + epsilon * data_grad.sign()

        adv_images = torch.clamp(adv_images, 0, 1)

        # train on adversarial images
        optimizer.zero_grad()

        adv_outputs = model(adv_images)

        adv_loss = criterion(adv_outputs, labels)

        adv_loss.backward()

        optimizer.step()

        running_loss += adv_loss.item()

    print(f"Epoch {epoch+1}, Loss: {running_loss:.3f}")

print("Adversarial Training Complete")

# save robust model
torch.save(model.state_dict(), "robust_model.pth")