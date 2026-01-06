### IMPORT LIBRARIES
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from neural_network import DigitNeuralNetwork
import os


### TRAIN
def train_model(epochs=15, batch_size=128, learning_rate=0.001):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    #  data augmentation for better generalization
    train_transform = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomAffine(0, translate=(0.15, 0.15), scale=(0.9, 1.1)),  # Added scale
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    print("Downloading MNIST dataset...")
    
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # initialize model, loss, and optimizer
    model = DigitNeuralNetwork().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    best_accuracy = 0.0
    
    # training loop
    print(f"\nStarting training for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # print progress
            if (batch_idx + 1) % 100 == 0:
                avg_loss = running_loss / 100
                accuracy = 100. * correct / total
                print(f"Epoch [{epoch+1}/{epochs}], "
                      f"Step [{batch_idx+1}/{len(train_loader)}], "
                      f"Loss: {avg_loss:.4f}, "
                      f"Accuracy: {accuracy:.2f}%")
                running_loss = 0.0
        
        # evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        test_accuracy = 100. * test_correct / test_total
        print(f"Epoch {epoch + 1} completed")
        print(f"Test Accuracy: {test_accuracy:.2f}%")
        
        # check if learning rate was reduced
        current_lr = optimizer.param_groups[0]['lr']
        if epoch > 0 and current_lr < learning_rate:
            print(f"Learning rate reduced to: {current_lr:.6f}")
        
        # update learning rate based on test accuracy
        scheduler.step(test_accuracy)
        
        # save best model
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), 'mnist_model.pth')
            print(f"New best model saved! Accuracy: {best_accuracy:.2f}%\n")
    
    print(f"\nTraining completed!")
    print(f"Best Test Accuracy: {best_accuracy:.2f}%")
    return model


### TEST
def test_model(model_path='mnist_model.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = DigitNeuralNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # test
    correct = 0
    total = 0
    
    # per-class accuracy
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # per-class statistics
            for i in range(len(labels)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == labels[i]:
                    class_correct[label] += 1
    
    accuracy = 100. * correct / total
    print(f"Overall Test Accuracy: {accuracy:.2f}%")
    print(f"Correct Predictions: {correct}/{total}")
    
    print("Per-digit accuracy:")
    for i in range(10):
        acc = 100. * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"  Digit {i}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})")


if __name__ == "__main__":
    # check if model already exists
    if os.path.exists('mnist_model.pth'):
        print("Model already exists.")
        response = input("Do you want to retrain? (y/n): ")
        if response.lower() != 'y':
            print("Testing existing model...")
            test_model()
            exit()
    
    # train the model
    print("Training neural network...")
    model = train_model(epochs=15, batch_size=128, learning_rate=0.001)
    
    # test the trained model
    print("\nTesting trained model...")
    test_model()