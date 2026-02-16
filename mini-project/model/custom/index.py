import torch
from torch import nn
from pathlib import Path
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from utils import logger, train_model
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

def model(
    model_name: str,
    data_dir: Path,
    output_dir: Path,
    tensorboard_dir: Path,
    batch_size: int = 32,
    epochs: int = 20
):
    """
    Train a custom PyTorch model on the pizza, steak, sushi dataset and log the training and testing metrics. The function will return a dictionary containing the epoch values, training loss values, testing loss values, training accuracy values, and testing accuracy values.
    Args:
    model_name (str): The name of the model to be saved.
    data_dir (Path): The directory where the data is located.
    output_dir (Path): The directory where the model and logs should be saved.
    batch_size (int, optional): The batch size to use for training the model. Defaults to 32.
    epochs (int, optional): The number of epochs to train the model for. Defaults to 20.
    
    Returns: dict: A dictionary containing the epoch values, training loss values, testing loss values, training accuracy values, and testing accuracy values. The dictionary also contains the path to the saved model.
    """
    logger.info(f"Training {model_name} model with data from {data_dir} and saving outputs to {output_dir}...")
    
    # Load train and test data
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    logger.debug(f"Loading training data from {train_dir}...")
    logger.debug(f"Loading testing data from {test_dir}...")
    
    # Define transforms for data augmentation and normalization (if needed)
    transformer = transforms.Compose([
        # resize image into 224x224 (if needed)
        transforms.Resize((224, 224)),
        # do auto augmentation (if needed)
        transforms.AutoAugment(),
        # convert image to tensor
        transforms.ToTensor(),
        # normalize image (if needed)
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Load data using DataLoader
    train_data = DataLoader(
        dataset=datasets.ImageFolder(root=train_dir, transform=transformer),
        batch_size=batch_size,
        shuffle=True
    )
    
    test_data = DataLoader(
        dataset=datasets.ImageFolder(root=test_dir, transform=transformer),
        batch_size=batch_size,
        shuffle=False
    )
    
    # Define the model
    class CustomModel(torch.nn.Module):
        def __init__(self,input_shape: int, output_shape: int, hidden_units: int = 128):
            super().__init__()
            
            # Define the layers of the model here
            self.conv_block_1 = nn.Sequential(
                nn.Conv2d(in_channels=input_shape, out_channels=hidden_units*2, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=hidden_units*2, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2)
            )
        
            self.conv_block_2 = nn.Sequential(
                nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units*2, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=hidden_units*2, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2)
            )
            
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_features=hidden_units*56*56, out_features=output_shape*2),
                nn.ReLU(),
                nn.Linear(in_features=output_shape*2, out_features=output_shape)
            )
            
        def forward(self, x):
            # Define the forward pass here
            x = self.conv_block_1(x)
            x = self.conv_block_2(x)
            x = self.classifier(x)
            return x
        
    # Instantiate the model
    model = CustomModel(input_shape=3, output_shape=len(train_data.dataset.classes), hidden_units=128)
    
    # Define the loss function and optimizer
    learning_rate = 0.01
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Set SummaryWriter for logging with unique identifier
    run_name = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_bs{batch_size}_ep{epochs}_lr{learning_rate}"
    writer = SummaryWriter(
        log_dir=tensorboard_dir / run_name,
        comment=f"_{model_name}_batch{batch_size}_epochs{epochs}"
    )
    
    # Log hyperparameters to TensorBoard
    writer.add_text("Model", model_name)
    writer.add_text("Hyperparameters/Batch_Size", str(batch_size))
    writer.add_text("Hyperparameters/Epochs", str(epochs))
    writer.add_text("Hyperparameters/Learning_Rate", str(learning_rate))
    writer.add_text("Hyperparameters/Optimizer", "Adam")
    writer.add_text("Hyperparameters/Loss_Function", "CrossEntropyLoss")
    writer.add_text("Hyperparameters/Hidden_Units", "128")
    
    # Train the model (this is a very basic training loop, you can add more features like validation, early stopping, etc.)
    return train_model(
        model=model,
        model_save_path=output_dir,
        model_name="custom_model.pth",
        epochs=epochs,
        train_dataloader=train_data,
        test_dataloader=test_data,
        optimizer=optimizer,
        writer=writer,
        loss_fn=loss_fn,
        accuracy_fn=lambda y_true, y_pred: ((y_true == y_pred.argmax(dim=1)).sum().item() / len(y_true))*100,
        log_every=2,
        device=torch.device("cuda" if torch.cuda.is_available() else "mps")
    )
    