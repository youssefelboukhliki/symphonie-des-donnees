from models.train_model import train_model


def launch_training(X, y):

    result = train_model(X, y)

    return result