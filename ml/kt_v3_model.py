"""Target-query retrieval architectures for the v3 fixed-holdout benchmark."""

ARCHITECTURES = ("lstm_attention", "bilstm_attention", "gru", "sakt", "akt")


def build(config, params):
    import keras
    from keras import layers, ops

    units, dim = params["units"], params["embedding"]
    dropout, architecture = params["dropout"], params["architecture"]
    vocabulary = config["vocabularies"]
    sequence = keras.Input((None, 5), name="sequence")
    target = keras.Input((3,), dtype="int32", name="target")
    context = keras.Input((17,), name="context")
    mask = sequence[:, :, 4] > 0
    key_mask = ops.expand_dims(mask, 1)
    skill = layers.Embedding(len(vocabulary["skill_id"]) + 2, dim)
    item = layers.Embedding(len(vocabulary["question_id"]) + 2, dim)
    interaction = layers.Embedding(3, 8)
    period = layers.Embedding(params["length"] + 1, 8)
    position = ops.cast(ops.cumsum(ops.cast(mask, "int32"), axis=1), "int32")
    distance = ops.max(position, axis=1, keepdims=True) - position + 1
    historical_skill = ops.cast(sequence[:, :, 0], "int32")
    historical_item = ops.cast(sequence[:, :, 1], "int32")
    target_skill = skill(target[:, 0])
    target_item = item(target[:, 1])
    keys = [skill(historical_skill), item(historical_item), period(distance)]
    query = layers.Dense(units)(layers.Concatenate()([target_skill, target_item, context]))
    if architecture == "akt":
        difficulty = layers.Embedding(len(vocabulary["question_id"]) + 2, 1, embeddings_initializer="zeros",
                                      embeddings_regularizer=keras.regularizers.l2(1e-5))
        difference = layers.Embedding(len(vocabulary["skill_id"]) + 2, dim)
        keys[0] = keys[0] + difficulty(historical_item) * difference(historical_skill)
        contextual_skill = target_skill + difficulty(target[:, 1]) * difference(target[:, 0])
        query = layers.Dense(units)(layers.Concatenate()([contextual_skill, target_item, context]))

    question_history = layers.Dense(units)(layers.Concatenate()(keys))
    answers = interaction(ops.cast(sequence[:, :, 2], "int32"))
    response_history = layers.Dense(units)(layers.Concatenate()([question_history, answers, sequence[:, :, 3:]]))
    if architecture in {"lstm", "lstm_attention", "bilstm_attention", "gru"}:
        recurrent = layers.GRU if architecture == "gru" else layers.LSTM
        encoder = recurrent(units, return_sequences=True)
        if architecture == "bilstm_attention":
            # A prediction has exactly one target. Both directions encode its completed prefix only.
            encoder = layers.Bidirectional(encoder, merge_mode="sum")
        response_history = encoder(response_history, mask=mask)
        question_history = response_history
    elif architecture == "akt":
        # Causal context encoders and context-dependent monotone decay in the retriever.
        question_attention = layers.MultiHeadAttention(2, units // 2, dropout=dropout)(
            question_history, question_history, attention_mask=key_mask, use_causal_mask=True)
        response_attention = layers.MultiHeadAttention(2, units // 2, dropout=dropout)(
            response_history, response_history, attention_mask=key_mask, use_causal_mask=True)
        question_history = layers.LayerNormalization()(question_history + question_attention)
        response_history = layers.LayerNormalization()(response_history + response_attention)

    if architecture in {"lstm", "gru"}:
        recent_index = ops.cast(mask & (position == ops.max(position, axis=1, keepdims=True)), "float32")
        pooled = ops.sum(response_history * ops.expand_dims(recent_index, -1), axis=1)
    elif architecture == "akt":
        raw = ops.sum(question_history * ops.expand_dims(query, 1), axis=-1) / units ** .5
        weights = ops.softmax(ops.where(mask, raw, -1e4), axis=-1)
        tail_mass = ops.flip(ops.cumsum(ops.flip(weights, axis=1), axis=1), axis=1)
        contextual_distance = ops.stop_gradient(ops.sqrt(ops.maximum(
            (tail_mass - weights) * ops.cast(distance, "float32"), 1e-7)))
        gamma = layers.Dense(1, activation="softplus")(query)
        decayed = raw * ops.exp(-gamma * contextual_distance)
        attention = ops.softmax(ops.where(mask, decayed, -1e4), axis=-1)
        pooled = ops.sum(response_history * ops.expand_dims(attention, -1), axis=1)
    else:
        q = ops.expand_dims(query, 1)
        retrieved = layers.MultiHeadAttention(2, units // 2, dropout=dropout)(
            q, response_history, key=question_history, attention_mask=key_mask)
        pooled = ops.squeeze(layers.LayerNormalization()(q + retrieved), axis=1)
    output = layers.Concatenate()([pooled, target_skill, target_item, context])
    output = layers.Dense(64, activation="relu")(output)
    output = layers.Dropout(dropout)(output)
    prediction = layers.Dense(1, activation="sigmoid")(output)
    model = keras.Model([sequence, target, context], prediction)
    model.compile(optimizer=keras.optimizers.AdamW(params["learning_rate"], weight_decay=.0001, clipnorm=1),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
