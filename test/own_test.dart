// Part 5: your own tests (at least 2, besides the example).
// They must test real code.
// Ideas: a constant window has std 0 (use closeTo); softmax of equal logits is uniform;
// predict with a model you build by hand; windows() with size 3.

import 'package:flutter_test/flutter_test.dart';
import 'package:lab07_activity_predictor/ml/features.dart';
import 'package:lab07_activity_predictor/ml/logistic_model.dart';

void main() {
  test('example: a still phone has a magnitude of about 9.81', () {
    expect(const Acc(0, 9.81, 0).magnitude, closeTo(9.81, 1e-12));
  });

  // Test 1: A constant window has zero standard deviation.
  test('constant window has zero standard deviation', () {
    List<Acc> window = List.filled(100, const Acc(0, 9.81, 0));

    List<double> features = windowFeatures(window);

    expect(features[1], closeTo(0, 1e-12));
  });

  // Test 2: Equal logits produce equal probabilities.
  test('softmax of equal logits is uniform', () {
    List<double> logits = [2.0, 2.0, 2.0, 2.0];

    List<double> probabilities = LogisticModel.softmax(logits);

    for (double p in probabilities) {
      expect(p, closeTo(0.25, 1e-12));
    }
  });
}