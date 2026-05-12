from models.train_model import train_model


def launch_training(X, y, model_path):
    return train_model(X, y, model_path=model_path)