def create_dataset_version(files):
    
    train = []
    validation = []
    test = []

    for index, file in enumerate(files):

        if index % 3 == 0:
            test.append(file)

        elif index % 3 == 1:
            validation.append(file)

        else:
            train.append(file)

    return {
        "train": train,
        "validation": validation,
        "test": test
    }