"""Candidate sequence architectures for the fixed-holdout experiment."""

ARCHITECTURES = ("lstm", "stacked_lstm", "lstm_attention", "gru_attention", "transformer")


def build(config, params):
    import keras
    from keras import layers, ops

    length, units, dim = params["length"], params["units"], params["embedding"]
    architecture, dropout = params["architecture"], params["dropout"]
    vocab = config["vocabularies"]
    sequence = keras.Input((length, 5), name="sequence")
    target = keras.Input((3,), dtype="int32", name="target")
    context = keras.Input((17,), name="context")
    mask = sequence[:, :, 4] > 0
    key_mask = ops.expand_dims(mask, 1)
    skill = layers.Embedding(len(vocab["skill_id"]) + 2, dim, name="skill")
    question = layers.Embedding(len(vocab["question_id"]) + 2, dim, name="question")
    topic = layers.Embedding(len(vocab["topic_id"]) + 2, 8, name="topic")
    interaction = layers.Embedding(3, 8, name="interaction")
    hidden = layers.Concatenate()([
        skill(ops.cast(sequence[:, :, 0], "int32")), question(ops.cast(sequence[:, :, 1], "int32")),
        interaction(ops.cast(sequence[:, :, 2], "int32")), sequence[:, :, 3:],
    ])
    position = ops.cast(ops.cumsum(ops.ones_like(sequence[:, :, 4]), axis=1), "float32") / length
    hidden = layers.Concatenate()([hidden, ops.expand_dims(position, -1)])
    if architecture == "transformer":
        hidden = layers.Dense(units)(hidden)
        for _ in range(2):
            attended = layers.MultiHeadAttention(4, units // 4, dropout=dropout)(
                hidden, hidden, attention_mask=key_mask, use_causal_mask=True)
            hidden = layers.LayerNormalization()(hidden + attended)
            residual = layers.Dense(units)(layers.Dense(units * 2, activation="relu")(hidden))
            hidden = layers.LayerNormalization()(hidden + layers.Dropout(dropout)(residual))
    else:
        recurrent = layers.GRU if architecture == "gru_attention" else layers.LSTM
        hidden = recurrent(units, return_sequences=True)(hidden, mask=mask)
        if architecture != "lstm":
            hidden = layers.LayerNormalization()(hidden)
            hidden = recurrent(max(16, units // 2), return_sequences=True)(
                layers.Dropout(dropout)(hidden), mask=mask)
        if architecture.endswith("attention"):
            attended = layers.MultiHeadAttention(2, max(8, units // 4), dropout=dropout)(
                hidden, hidden, attention_mask=key_mask, use_causal_mask=True)
            hidden = layers.LayerNormalization()(hidden + attended)
    pooled = layers.GlobalAveragePooling1D()(hidden, mask=mask)
    joined = layers.Concatenate()([pooled, skill(target[:, 0]), question(target[:, 1]),
                                   topic(target[:, 2]), context])
    features = layers.Dense(128, activation="relu")(joined)
    features = layers.Dropout(dropout)(features)
    features = layers.Dense(64, activation="relu")(features)
    probability = layers.Dense(1, activation="sigmoid")(features)
    model = keras.Model([sequence, target, context], probability)
    optimizer = keras.optimizers.AdamW if params["optimizer"] == "adamw" else keras.optimizers.Adam
    model.compile(optimizer=optimizer(params["learning_rate"]), loss="binary_crossentropy", metrics=["accuracy"])
    return model