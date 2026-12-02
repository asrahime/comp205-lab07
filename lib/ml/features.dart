import 'dart:math';

/// Part 1: the same 6 features as window_features() in the Lab 7 notebook.
/// If the app computes them differently, the model gets numbers it has never seen.

/// Feature order - must match "features" in model.json.
const featureNames = [
  'mag_mean',
  'mag_std',
  'mag_range',
  'ax_mean',
  'ay_mean',
  'az_mean'
];

/// Samples per window: 2 s at 50 Hz.
const windowSize = 100;

/// One accelerometer reading (m/s²).
class Acc {
  const Acc(this.x, this.y, this.z);
  final double x, y, z;

  /// Length of the vector: sqrt(x² + y² + z²).
  double get magnitude {
    return sqrt(x * x + y * y + z * z);
  }
}

/// Sample standard deviation (divide by n - 1), like pandas .std().
/// 0 for fewer than 2 values.
double sampleStd(List<double> v) {
  if (v.length < 2) {
    return 0;
  }

  double mean = v.reduce((a, b) => a + b) / v.length;
  double sum = 0;

  for (double value in v) {
    sum += pow(value - mean, 2).toDouble();
  }

  return sqrt(sum / (v.length - 1));
}

/// The 6 features of one window, in the order of [featureNames]:
/// mean, sample std and (max - min) of the magnitudes,
/// then the means of x, y and z.
/// Throws an ArgumentError for an empty window.
List<double> windowFeatures(List<Acc> window) {
  if (window.isEmpty) {
    throw ArgumentError('Window cannot be empty');
  }

  List<double> mag = window.map((a) => a.magnitude).toList();

  double magMean = mag.reduce((a, b) => a + b) / mag.length;
  double magStd = sampleStd(mag);
  double magRange = mag.reduce(max) - mag.reduce(min);

  double axMean = 0;
  double ayMean = 0;
  double azMean = 0;

  for (Acc a in window) {
    axMean += a.x;
    ayMean += a.y;
    azMean += a.z;
  }

  axMean /= window.length;
  ayMean /= window.length;
  azMean /= window.length;

  return [
    magMean,
    magStd,
    magRange,
    axMean,
    ayMean,
    azMean
  ];
}

/// Splits [samples] into consecutive, non-overlapping windows
/// of [size]; an incomplete rest is dropped.
/// Hint: sublist(start, start + size).
List<List<T>> windows<T>(List<T> samples, {int size = windowSize}) {
  if (size <= 0) {
    throw ArgumentError('Window size must be positive');
  }

  List<List<T>> result = [];

  for (int i = 0; i + size <= samples.length; i += size) {
    result.add(samples.sublist(i, i + size));
  }

  return result;
}