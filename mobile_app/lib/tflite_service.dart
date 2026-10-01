import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class TFLiteService {
  Interpreter? _interpreter;

  final List<String> classNames = [
    'glioma',
    'meningioma',
    'notumor',
    'pituitary',
  ];

  Future<void> loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset(
        'assets/models/brain_tumor_efficientnetb0_v4_focal.tflite',
      );

      print('====================================');
      print('TFLite model loaded successfully!');
      print('Input shape: ${_interpreter!.getInputTensor(0).shape}');
      print('Output shape: ${_interpreter!.getOutputTensor(0).shape}');
      print('====================================');
    } catch (e) {
      print('====================================');
      print('TFLite model loading FAILED!');
      print('Error: $e');
      print('====================================');
      rethrow;
    }
  }

  Future<List<double>> predict(Float32List input) async {
    if (_interpreter == null) {
      throw Exception('TFLite model is not loaded.');
    }

    var output = List.generate(1, (_) => List.filled(4, 0.0));

    _interpreter!.run(input.reshape([1, 224, 224, 3]), output);

    return List<double>.from(output[0]);
  }

  void close() {
    _interpreter?.close();
    _interpreter = null;
  }
}
