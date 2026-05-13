import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# dataset
transform = transforms.ToTensor()

testset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=False,
    transform=transform
)

testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=1,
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

# load ROBUST model
model = Net().to(device)

model.load_state_dict(
    torch.load("robust_model.pth", weights_only=True)
)

model.eval()

criterion = nn.CrossEntropyLoss()

# PGD parameters
epsilon = 0.1
alpha = 0.01
iterations = 10

correct = 0
total = 0

for images, labels in testloader:

    images = images.to(device)
    labels = labels.to(device)

    original_images = images.clone().detach()

    perturbed_images = images.clone().detach()

    for i in range(iterations):

        perturbed_images.requires_grad = True

        outputs = model(perturbed_images)

        loss = criterion(outputs, labels)

        model.zero_grad()

        loss.backward()

        data_grad = perturbed_images.grad.data

        # PGD update
        perturbed_images = perturbed_images + alpha * data_grad.sign()

        # projection step
        eta = torch.clamp(
            perturbed_images - original_images,
            min=-epsilon,
            max=epsilon
        )

        perturbed_images = torch.clamp(
            original_images + eta,
            0,
            1
        ).detach()

    # final prediction
    outputs = model(perturbed_images)

    _, predicted = torch.max(outputs, 1)

    total += 1

    correct += (predicted == labels).sum().item()

print(
    "Robust Model Accuracy under PGD attack:",
    100 * correct / total
)