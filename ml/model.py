def build(config):
    import keras
    from keras import layers, ops

    inputs = keras.Input((config["length"], 7), name="sequence")
    mask = ops.greater(inputs[:, :, 0], 0)
    vocabulary = len(config["skills"]) + 2
    skill_embedding = layers.Embedding(vocabulary, 32, name="skill_embedding")
    previous = skill_embedding(ops.cast(inputs[:, :, 1], "int32"))
    response = layers.Embedding(3, 8, name="interaction")(ops.cast(inputs[:, :, 2], "int32"))
    target = skill_embedding(ops.cast(inputs[:, :, 3], "int32"))
    combined = layers.Concatenate()([previous, response, target, inputs[:, :, 4:]])
    hidden = layers.LSTM(128, return_sequences=True)(combined, mask=mask)
    hidden = layers.Dropout(.3)(hidden)
    hidden = layers.LSTM(64)(hidden, mask=mask)
    hidden = layers.Dense(64, activation="relu")(hidden)
    hidden = layers.Dropout(.2)(hidden)
    predictions = layers.Dense(1, activation="sigmoid")(hidden)
    model = keras.Model(inputs, predictions)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", keras.metrics.AUC()])
    return model