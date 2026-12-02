import 'dart:math';

/// The result of one prediction. Given.
class Prediction {
  const Prediction(this.label, this.probabilities);
  final String label;

  /// class name -> probability (they sum to 1)
  final Map<String, double> probabilities;
}

/// Part 2: a multinomial logistic regression exported from scikit-learn (model.json).
///
///   z_j     = (x_j - mean_j) / scale_j
///   logit_k = intercept_k + sum_j coef_kj * z_j
///   p_k     = softmax(logits)_k
class LogisticModel {
  LogisticModel({
    required this.features,
    required this.mean,
    required this.scale,
    required this.classes,
    required this.coef,
    required this.intercept,
  });

  final List<String> features;
  final List<double> mean;
  final List<double> scale;
  final List<String> classes;
  final List<List<double>> coef;
  final List<double> intercept;

  /// Reads the map written by the notebook.
  /// Numbers may be ints or doubles in JSON.
  /// Throws a FormatException if a key is missing
  /// or the sizes do not fit.
  factory LogisticModel.fromJson(Map<String, dynamic> json) {
    try {
      final features = List<String>.from(json['features'] as List);

      final mean = (json['mean'] as List)
          .map((x) => (x as num).toDouble())
          .toList();

      final scale = (json['scale'] as List)
          .map((x) => (x as num).toDouble())
          .toList();

      final classes = List<String>.from(json['classes'] as List);

      final coef = (json['coef'] as List)
          .map((row) => (row as List)
              .map((x) => (x as num).toDouble())
              .toList())
          .toList();

      final intercept = (json['intercept'] as List)
          .map((x) => (x as num).toDouble())
          .toList();

      // Checks whether the dimensions match.
      if (mean.length != features.length ||
          scale.length != features.length ||
          coef.length != classes.length ||
          intercept.length != classes.length ||
          coef.any((row) => row.length != features.length)) {
        throw FormatException('Invalid model dimensions');
      }

      return LogisticModel(
        features: features,
        mean: mean,
        scale: scale,
        classes: classes,
        coef: coef,
        intercept: intercept,
      );
    } on TypeError {
      throw FormatException('Missing or invalid model data');
    }
  }

  /// (x - mean) / scale, element by element.
  List<double> standardise(List<double> x) {
    List<double> result = [];

    for (int i = 0; i < x.length; i++) {
      result.add((x[i] - mean[i]) / scale[i]);
    }

    return result;
  }

  /// Softmax that does not overflow:
  /// subtract the largest logit before exp().
  static List<double> softmax(List<double> logits) {
    double maxLogit = logits.reduce(max);

    List<double> values = logits
        .map((x) => exp(x - maxLogit))
        .toList();

    double sum = values.reduce((a, b) => a + b);

    return values.map((x) => x / sum).toList();
  }

  /// Predicts the class of one feature vector:
  /// standardise -> logits -> softmax -> the most likely class.
  /// Throws an ArgumentError if x.length != features.length.
  Prediction predict(List<double> x) {
    if (x.length != features.length) {
      throw ArgumentError('Invalid feature vector length');
    }

    List<double> z = standardise(x);
    List<double> logits = [];

    // Calculates the score of each activity.
    for (int k = 0; k < classes.length; k++) {
      double score = intercept[k];

      for (int j = 0; j < features.length; j++) {
        score += coef[k][j] * z[j];
      }

      logits.add(score);
    }

    List<double> probs = softmax(logits);

    Map<String, double> probabilities = {};
    int bestIndex = 0;

    // Stores probabilities and finds the most likely class.
    for (int i = 0; i < classes.length; i++) {
      probabilities[classes[i]] = probs[i];

      if (probs[i] > probs[bestIndex]) {
        bestIndex = i;
      }
    }

    return Prediction(classes[bestIndex], probabilities);
  }
}