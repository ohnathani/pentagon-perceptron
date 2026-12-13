/* Forward pass of the exported MLP.
 *
 * Plain script rather than an ES module so that the same file can be loaded by
 * a <script> tag (no MIME-type gamble) and evaluated by node in
 * scripts/check_web_model.mjs. Everything hangs off globalThis.MLPWeb.
 *
 * Weights in model.json are row-major: W[i * fan_out + j] connects input i to
 * output j, matching the (fan_in, fan_out) arrays in models/mlp.py.
 */
(function (global) {
  "use strict";

  function relu(values) {
    for (let i = 0; i < values.length; i += 1) {
      if (values[i] < 0) values[i] = 0;
    }
    return values;
  }

  function softmax(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i += 1) {
      if (logits[i] > max) max = logits[i];
    }
    const probabilities = new Float64Array(logits.length);
    let total = 0;
    for (let i = 0; i < logits.length; i += 1) {
      const value = Math.exp(logits[i] - max);
      probabilities[i] = value;
      total += value;
    }
    for (let i = 0; i < probabilities.length; i += 1) {
      probabilities[i] /= total;
    }
    return probabilities;
  }

  function createModel(payload) {
    if (!payload || !Array.isArray(payload.layers) || payload.layers.length === 0) {
      throw new Error("model.json has no layers");
    }
    const layers = payload.layers.map(function (layer) {
      const [fanIn, fanOut] = layer.shape;
      if (layer.W.length !== fanIn * fanOut || layer.b.length !== fanOut) {
        throw new Error("layer " + layer.name + " has inconsistent shapes");
      }
      return { name: layer.name, fanIn: fanIn, fanOut: fanOut, W: layer.W, b: layer.b };
    });
    return {
      layerSizes: payload.layer_sizes,
      parameterCount: payload.parameter_count,
      testAccuracy: payload.test_accuracy,
      source: payload.source,
      layers: layers,
    };
  }

  /* Returns { activations: Float64Array[], logits, probabilities, prediction }.
   * activations holds one entry per hidden layer, after its ReLU. */
  function forward(model, input) {
    if (input.length !== model.layers[0].fanIn) {
      throw new Error("expected " + model.layers[0].fanIn + " inputs, got " + input.length);
    }
    let activation = Float64Array.from(input);
    const activations = [];

    model.layers.forEach(function (layer, index) {
      const output = new Float64Array(layer.fanOut);
      output.set(layer.b);
      for (let i = 0; i < layer.fanIn; i += 1) {
        const value = activation[i];
        if (value === 0) continue;
        const offset = i * layer.fanOut;
        for (let j = 0; j < layer.fanOut; j += 1) {
          output[j] += value * layer.W[offset + j];
        }
      }
      const isLast = index === model.layers.length - 1;
      activation = isLast ? output : relu(output);
      if (!isLast) activations.push(activation);
    });

    const logits = activation;
    const probabilities = softmax(logits);
    let prediction = 0;
    for (let i = 1; i < probabilities.length; i += 1) {
      if (probabilities[i] > probabilities[prediction]) prediction = i;
    }
    return { activations: activations, logits: logits, probabilities: probabilities, prediction: prediction };
  }

  global.MLPWeb = { createModel: createModel, forward: forward, softmax: softmax };
})(globalThis);
