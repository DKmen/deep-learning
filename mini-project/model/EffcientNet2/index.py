import torch
from torch import nn
from pathlib import Path
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import efficientnet_v2_l, EfficientNet_V2_L_Weights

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
    
    # Inilialize the pretrained weights for the model
    weights = EfficientNet_V2_L_Weights.DEFAULT
    
    # Define transforms for data augmentation and normalization (if needed)
    transformer = weights.transforms()
    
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
    model = efficientnet_v2_l(weights=weights)
    
    # freeze the pretrained weights
    for param in model.parameters():
        param.requires_grad = False
        
    # Change the output layer to match the number of classes in our dataset
    model.classifier = nn.Linear(in_features=1280, out_features=3, bias=True)
    
    # Define the loss function and optimizer
    learning_rate = 0.001
    loss_fn = nn.CrossEntropyLoss()
    # Only optimize parameters that require gradients (the new classifier layer)
    optimizer = torch.optim.Adam( params=model.parameters(), lr=learning_rate)
    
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
    
    # Train the model (this is a very basic training loop, you can add more features like validation, early stopping, etc.)
    return train_model(
        model=model,
        model_save_path=output_dir,
        model_name=model_name,
        epochs=epochs,
        train_dataloader=train_data,
        test_dataloader=test_data,
        optimizer=optimizer,
        writer=writer,
        loss_fn=loss_fn,
        accuracy_fn=lambda y_true, y_pred: ((y_true == y_pred).sum().item() / len(y_true))*100,
        log_every=2,
        device=torch.device("cuda" if torch.cuda.is_available() else "mps")
    )
    