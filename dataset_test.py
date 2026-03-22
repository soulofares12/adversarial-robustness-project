import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

transform = transforms.ToTensor()

trainset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=False,
    transform=transform
)
testset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)


print("Training samples:", len(trainset))
print("Test samples:", len(testset))

classes = trainset.classes

# show 6 images
for i in range(6):
    image, label = trainset[i]
    plt.subplot(2,3,i+1)
    plt.imshow(image.permute(1,2,0))
    plt.title(classes[label])
    plt.axis("off")

plt.show()