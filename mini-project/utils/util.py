import torch

def accuracy_fn(y_true, y_pred):
    """
    Computes the accuracy of predictions.
    
    Args:
        y_true (torch.Tensor): The true labels.
        y_pred (torch.Tensor): The predicted labels.
    
    Returns:
        float: The accuracy of the predictions.
    """
    correct = (y_true == y_pred).sum().item()
    total = len(y_true)
    accuracy = correct / total
    return accuracy

def logit_to_pred(logits):
    """
    Converts logits to predicted class labels.
    
    Args:
        logits (torch.Tensor): The output logits from a model.
    
    Returns:
        torch.Tensor: The predicted class labels.
    """
    return torch.argmax(logits, dim=1)
