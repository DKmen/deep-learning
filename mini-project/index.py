from pathlib import Path
from utils import download_data
from model import custom_model, custom_efficientnet_b0, custom_regnet, custom_efficientnet_v2_l
from multiprocessing import Process

# Function to train a model (must be at module level for multiprocessing)
def train_model(model_func, model_name, data_dir, output_dir, tensorboard_dir, batch_size, epochs):
    model_func(
        model_name=model_name,
        data_dir=data_dir,
        output_dir=output_dir,
        tensorboard_dir=tensorboard_dir,
        batch_size=batch_size,
        epochs=epochs
    )

def main():
    # Define the output directory for the data
    output_dir = Path("data")
    model_output_dir = Path("results")
    tensorboard_dir = Path("outputs")

    # Call download_data function
    download_data(
        output_dir=output_dir,
        data_url="https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip",
        prefix="pizza_steak_sushi"
    )
    
    # Define training configurations
    training_configs = [
        # Custom Model
        # ("custom_model", "custom_model_base.pth", 100),
        # EfficientNet_B0 Models
        # ("custom_efficientnet_b0", "custom_efficientnet_b0_base100.pth", 100),
        # ("custom_efficientnet_b0", "custom_efficientnet_b0_base400.pth", 400),
        ("custom_efficientnet_b0", "custom_efficientnet_b0_base800.pth", 800),
        # RegNet Models
        # ("custom_regnet", "custom_regnet_y_400mf_base100.pth", 100),
        # ("custom_regnet", "custom_regnet_y_400mf_base400.pth", 400),
        ("custom_regnet", "custom_regnet_y_400mf_base800.pth", 800),
        # EfficientNet_V2_L Models
        # ("custom_efficientnet_v2_l", "custom_efficientnet_v2_l_base100.pth", 100),
        # ("custom_efficientnet_v2_l", "custom_efficientnet_v2_l_base400.pth", 400),
        ("custom_efficientnet_v2_l", "custom_efficientnet_v2_l_base800.pth", 800),
    ]
    
    # Map function names to actual functions
    model_functions = {
        "custom_model": custom_model,
        "custom_efficientnet_b0": custom_efficientnet_b0,
        "custom_regnet": custom_regnet,
        "custom_efficientnet_v2_l": custom_efficientnet_v2_l
    }
    
    # Create and start processes
    processes = []
    for func_name, model_name, epochs in training_configs:
        p = Process(
            target=train_model,
            args=(
                model_functions[func_name],
                model_name,
                output_dir,
                model_output_dir,
                tensorboard_dir,
                32,
                epochs
            )
        )
        processes.append(p)
        p.start()
        print(f"Started training: {model_name}")
    
    # Wait for all processes to complete
    for p in processes:
        p.join()
    
    print("All training processes completed!")

if __name__ == "__main__":
    main()
