import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

class ProgressionService {
  // Android Emulator -> Windows host computer
  static const String baseUrl = 'http://10.0.2.2:8001';

  // ----------------------------------------------------------
  // MANUAL VOLUME PROGRESSION
  // ----------------------------------------------------------

  static Future<Map<String, dynamic>> analyzeProgression({
    required double baseline,
    required double followup,
  }) async {
    final url = Uri.parse('$baseUrl/progression');

    final response = await http
        .post(
          url,
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'baseline': baseline, 'followup': followup}),
        )
        .timeout(const Duration(minutes: 2));

    if (response.statusCode == 200) {
      return jsonDecode(response.body) as Map<String, dynamic>;
    }

    throw Exception(
      'Progression analysis failed: '
      '${response.statusCode} ${response.body}',
    );
  }

  // ----------------------------------------------------------
  // AUTOMATIC MRI PROGRESSION
  // ----------------------------------------------------------

  static Future<Map<String, dynamic>> analyzeMRIProgression({
    required File baselineFile,
    required File followupFile,
  }) async {
    // Check files
    if (!await baselineFile.exists()) {
      throw Exception('Baseline MRI file not found.');
    }

    if (!await followupFile.exists()) {
      throw Exception('Follow-up MRI file not found.');
    }

    if (await baselineFile.length() == 0 || await followupFile.length() == 0) {
      throw Exception('One of the selected MRI files is empty.');
    }

    // Validate NIfTI extensions
    bool isValidNifti(String path) {
      final lowerPath = path.toLowerCase();

      return lowerPath.endsWith('.nii') || lowerPath.endsWith('.nii.gz');
    }

    if (!isValidNifti(baselineFile.path)) {
      throw Exception('Baseline file must be .nii or .nii.gz');
    }

    if (!isValidNifti(followupFile.path)) {
      throw Exception('Follow-up file must be .nii or .nii.gz');
    }

    final url = Uri.parse('$baseUrl/progression/mri');

    final request = http.MultipartRequest('POST', url);

    request.files.add(
      await http.MultipartFile.fromPath('baseline_file', baselineFile.path),
    );

    request.files.add(
      await http.MultipartFile.fromPath('followup_file', followupFile.path),
    );

    try {
      final streamedResponse = await request.send().timeout(
        const Duration(minutes: 5),
      );

      final response = await http.Response.fromStream(streamedResponse);

      print('MRI PROGRESSION API STATUS: ${response.statusCode}');

      print('MRI PROGRESSION API RESPONSE: ${response.body}');

      if (response.statusCode == 200) {
        return jsonDecode(response.body) as Map<String, dynamic>;
      }

      throw Exception(
        'MRI progression failed: '
        '${response.statusCode} ${response.body}',
      );
    } on SocketException {
      throw Exception(
        'Cannot connect to the API server. '
        'Check whether the backend is running.',
      );
    } on HttpException catch (e) {
      throw Exception('HTTP error: ${e.message}');
    }
  }
}
