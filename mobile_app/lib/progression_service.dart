import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

class ProgressionService {
  static const String baseUrl = 'http://172.20.10.5:8000';

  // Existing manual-volume progression analysis
  static Future<Map<String, dynamic>> analyzeProgression({
    required double baseline,
    required double followup,
  }) async {
    final url = Uri.parse('$baseUrl/progression');

    final response = await http.post(
      url,
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'baseline': baseline, 'followup': followup}),
    );

    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }

    throw Exception('Progression analysis failed: ${response.statusCode}');
  }

  // Automatic MRI-based progression analysis
  static Future<Map<String, dynamic>> analyzeMRIProgression({
    required File baselineFile,
    required File followupFile,
  }) async {
    final url = Uri.parse('$baseUrl/progression/mri');

    final request = http.MultipartRequest('POST', url);

    request.files.add(
      await http.MultipartFile.fromPath('baseline_file', baselineFile.path),
    );

    request.files.add(
      await http.MultipartFile.fromPath('followup_file', followupFile.path),
    );

    final streamedResponse = await request.send();

    final response = await http.Response.fromStream(streamedResponse);

    print('MRI PROGRESSION API STATUS: ${response.statusCode}');
    print('MRI PROGRESSION API RESPONSE: ${response.body}');

    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }

    throw Exception(
      'MRI progression analysis failed: '
      '${response.statusCode} ${response.body}',
    );
  }
}
