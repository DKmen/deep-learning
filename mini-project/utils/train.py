from pathlib import Path
import torch
from torch import nn
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .logger import logger

def train_model(
    model: nn.Module,
    model_save_path: Path,
    model_name: str,
    epochs: int,
    train_dataloader: DataLoader,
    test_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    writer: SummaryWriter,
    loss_fn: nn.Module = nn.CrossEntropyLoss(),
    infer_fn: nn.Module = lambda y_logits: torch.softmax(y_logits, dim=1).argmax(dim=1),
    accuracy_fn = lambda y_true, y_pred: (y_true == y_pred).sum().item() / len(y_true),
    log_every: int = 10,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "mps")
):
    """
    Train a PyTorch model and log the training and testing metrics. The function will return a dictionary containing the epoch values, training loss values, testing loss values, training accuracy values, and testing accuracy values.
    Args:
    model (nn.Module): The PyTorch model to be trained.
    epochs (int): The number of epochs to train the model for.
    train_dataloader (DataLoader): The DataLoader for the training data.
    test_dataloader (DataLoader): The DataLoader for the testing data.
    optimizer (torch.optim.Optimizer): The optimizer to use for training the model.
    loss_fn (nn.Module, optional): The loss function to use for training the model. Defaults to nn.CrossEntropyLoss().
    infer_fn (nn.Module, optional): The function to use for inference. Defaults to nn.Softmax(dim=1).
    accuracy_fn (function, optional): The function to use for calculating accuracy. Defaults to a lambda function that calculates the accuracy as the number of correct predictions divided by the total number of predictions.
    log_every (int, optional): The frequency (in epochs) at which to log the training and testing metrics. Defaults to 10.
    device (torch.device, optional): The device to use for training the model. Defaults to torch.device("cuda" if torch.cuda.is_available() else "mpu").
    
    Returns: dict: A dictionary containing the epoch values, training loss values, testing loss values, training accuracy values, and testing accuracy values. The dictionary also contains the path to the saved model.
    """
    
    epoch_values = []
    train_loss_values = []
    test_loss_values = []
    train_acc_values = []
    test_acc_values = []
    
    # Move the model to the specified device
    model = model.to(device)
    
    for epoch in tqdm(range(epochs)):
        # Set the model to training mode
        model.train()
        train_loss = 0
        train_correct = 0
        
        # Iterate over the training data
        for _, (X_train, y_train) in enumerate(train_dataloader):
            X_train, y_train = X_train.to(device), y_train.to(device)
            
            # Forward pass
            y_logits = model(X_train)
            y_pred = infer_fn(y_logits)
            
            # Compute the loss
            loss = loss_fn(y_logits, y_train)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_correct += accuracy_fn(y_true=y_train, y_pred=y_pred)
        
        train_loss /= len(train_dataloader)
        train_acc = train_correct / len(train_dataloader)
        
        model.eval()
        
        test_loss = 0
        test_correct = 0
        with torch.no_grad():
            for _, (X, y) in enumerate(test_dataloader):
                X, y = X.to(device), y.to(device)
                # Forward pass
                y_logits = model(X)
                y_pred = infer_fn(y_logits)
                
                # Compute the loss
                loss = loss_fn(y_logits, y)
                test_loss += loss.item()
                test_correct += accuracy_fn(y_true=y, y_pred=y_pred)
        
        test_loss /= len(test_dataloader)
        test_acc = test_correct / len(test_dataloader)
        
        epoch_values.append(epoch)
        train_loss_values.append(train_loss)
        test_loss_values.append(test_loss)
        train_acc_values.append(train_acc)
        test_acc_values.append(test_acc)
        
        # Log metrics to TensorBoard for every epoch
        writer.add_scalars(main_tag="Loss", tag_scalar_dict={"train_loss": train_loss, "test_loss": test_loss}, global_step=epoch)

        # Add accuracy results to SummaryWriter
        writer.add_scalars(main_tag="Accuracy", tag_scalar_dict={"train_acc": train_acc, "test_acc": test_acc}, global_step=epoch)        
        
        if epoch % log_every == 0:
            logger.info(f"Epoch: {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    
    # Save the model
    model_save_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_save_path / model_name)
    
    # Track the PyTorch model architecture
    writer.add_graph(model=model, input_to_model=torch.randn(32, 3, 224, 224).to(device))
    
    # close the SummaryWriter
    writer.close()
            
    return {
        "epoch_values": epoch_values,
        "train_loss_values": train_loss_values,
        "test_loss_values": test_loss_values,
        "train_acc_values": train_acc_values,
        "test_acc_values": test_acc_values,
        "model_save_path": model_save_path / model_name
    }
    