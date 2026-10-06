import 'dart:convert';
import 'package:http/http.dart' as http;

class ProgressionService {
  // Laptop IP address
  static const String baseUrl = 'http://172.20.10.5:8000';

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

    // Debug information
    print('PROGRESSION API STATUS: ${response.statusCode}');
    print('PROGRESSION API RESPONSE: ${response.body}');

    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }

    throw Exception('Progression analysis failed: ${response.statusCode}');
  }
}
